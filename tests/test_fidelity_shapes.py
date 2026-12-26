"""Training directions share useful work but not their launch geometry."""

from collections import Counter
from math import prod
from pathlib import Path

import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_kernels import Flash, Gemm, KernelEstimator, MegaMoE
from supernode_sim.fidelity_shapes import _row_splits, linear_axes
from supernode_sim.training_fidelity import load_fidelity_study


def estimator(level=4, **moe):
    doc = read_data(Path(__file__).resolve().parents[1] / 'examples/training_dag_study.yaml')
    doc['operator_model'].update(gemm_policy='dataflow', fused_policy='staged')
    doc['operator_model']['moe'].update({'projection_policy': 'grouped', **moe})
    return KernelEstimator(load_fidelity_study(doc), level)


def test_projection_axes_and_real_dataflow_directional_differences():
    e = estimator()
    times = []
    for name, axes in [
        ('forward', (4096, 16384, 1280)),
        ('recompute', (4096, 16384, 1280)),
        ('dgrad', (4096, 1280, 16384)),
        ('wgrad', (1280, 16384, 4096)),
    ]:
        assert linear_axes(4096, 1280, 16384, name) == axes
        m, n, k = axes
        g = e.evaluate(
            Gemm(
                implementation='q',
                phase=name,
                dtype='bf16',
                output='fp32' if name == 'wgrad' else 'bf16',
                m=m,
                n=n,
                k=k,
            )
        )
        assert g['flops'] == 2 * 4096 * 1280 * 16384
        assert g['tile'] and g['waves'] > 0
        times.append(g['service_s'])
    assert times[0] == times[1] and len(set(times)) == 3
    for args in [(1, 2, 3, 'unknown'), (1, 0, 2, 'dgrad')]:
        with pytest.raises(ValueError):
            linear_axes(*args)


@pytest.mark.parametrize('level', range(5))
@pytest.mark.parametrize('dtype', ['fp8', 'bf16'])
def test_grouped_axes_change_row_tails_and_preserve_mathematical_work(level, dtype):
    e = estimator(level, gate_cache='recompute', backward=dict(wgrad_dtype='bf16'))
    x = MegaMoE(rows=[0, 1, 130, 130], hidden=272, intermediate=160, dtype=dtype)
    f = e.evaluate(x)
    b = e.evaluate(x.model_copy(update=dict(phase='backward')))
    assert b['flops'] == 2 * f['flops'] == 12 * 261 * 272 * 160
    assert f['active_experts'] == b['active_experts'] == 3
    for item in [f, b]:
        for st in item['stages']:
            if not st['executed_flops']:
                assert 'matrix_shapes' not in st
                continue
            assert st['executed_flops'] >= st['matrix_logical_flops']
            assert st['solo_s'] >= st['wave_floor_s']
            assert sum(g['count'] for g in st['matrix_shapes']) == 3
            if level >= 2:
                assert 0 < st['matrix_occupancy'] <= 1
                assert st['matrix_waves'] >= 1
                assert st['executed_flops'] == sum(
                    2 * prod(g['padded']) * g['count'] for g in st['matrix_shapes']
                )
            else:
                assert st['matrix_logical_flops'] == st['executed_flops']
    stages = {s['name']: s for s in b['stages']}
    assert stages['gate_up_recompute']['recompute_flops'] == b['recompute_flops']
    assert stages['down_wgrad']['matrix_dtype'] == 'bf16'
    for key, axes in [
        ('gate_up_recompute', (130, 320, 272)),
        ('gate_up_dgrad', (130, 272, 320)),
        ('gate_up_wgrad', (272, 320, 130)),
        ('down_dgrad', (130, 160, 272)),
        ('down_wgrad', (160, 272, 130)),
    ]:
        group = stages[key]['matrix_shapes'][-1]
        assert tuple(group[k] for k in ('m', 'n', 'k')) == axes
    if level >= 2:
        assert stages['gate_up_wgrad']['matrix_shapes'][-1]['padded'][2] == 192
        assert stages['gate_up_dgrad']['matrix_shapes'][-1]['padded'][0] == 256


def test_ragged_work_same_row_count_different_fwd_and_dw_geometry():
    e = estimator(backward=dict(split_k=2))
    a = MegaMoE(rows=[128, 128], hidden=256, intermediate=128)
    b = a.model_copy(update={'rows': [1, 255]})
    for phase in ['forward', 'backward']:
        x, y = (e.evaluate(item.model_copy(update={'phase': phase})) for item in (a, b))
        assert x['flops'] == y['flops']
        assert x['executed_flops'] < y['executed_flops']
        # A single underfilled wave costs the same in forward for these
        # shapes. dW has a second K partition and needs a reduction.
        if phase == 'forward':
            assert x['service_s'] == pytest.approx(y['service_s'])
        else:
            assert x['service_s'] < y['service_s']
    assert x['partial_gradients'] == 0 and y['partial_gradients'] == 2
    assert (
        sum(
            g['k'] * g['count']
            for g in next(s['matrix_shapes'] for s in y['stages'] if s['name'] == 'gate_up_wgrad')
        )
        == 256
    )


def test_partial_split_k_preserves_rows_for_short_and_empty_tail_tiles():
    assert _row_splits(520, 3, 128) == Counter({256: 2, 8: 1})
    for rows in [1, 17, 64, 65, 128, 4092, 4096]:
        for parts in [1, 2, 3, 64, 1024]:
            pieces = _row_splits(rows, parts, 128)
            assert sum(k * v for k, v in pieces.items()) == rows
            assert min(pieces) > 0 and sum(pieces.values()) == min((rows + 127) // 128, parts)


def test_flash_shapes_describe_masked_work_without_materializing_scores():
    e = estimator()
    g = Flash(
        lengths=[384, 384, 128], heads=8, kv_heads=2, qk_dim=128, v_dim=64, window=32, phase='backward'
    )
    result = e.evaluate(g)
    assert result['score_hbm_bytes'] == 0
    by = {s['name']: s for s in result['stages']}
    for name, axes in [
        ('qk_recompute', (384, 384, 128)),
        ('dv', (384, 64, 384)),
        ('dp', (384, 384, 64)),
        ('dk', (384, 128, 384)),
    ]:
        last = by[name]['unmasked_shapes'][-1]
        assert tuple(last[k] for k in ('m', 'n', 'k')) == axes
        assert last['documents'] == 2 and last['window'] == 32


@pytest.mark.parametrize('level', range(5))
def test_oriented_panel_reads_never_duplicate_hbm_or_shrink_the_peak_bound(level):
    args = dict(backward=dict(wgrad_dtype='bf16', accumulate=True, split_k=2))
    g = MegaMoE(rows=[0, 127, 384], hidden=512, intermediate=256, phase='backward')
    prev = estimator(level, **args).evaluate(g)
    model = estimator(level, projection_policy='dataflow', efficiency=0.33, **args)
    detailed = model.evaluate(g)
    assert detailed == estimator(level, projection_policy='dataflow', efficiency=0.96, **args).evaluate(g)
    for key in ('flops', 'hbm_bytes', 'executed_flops', 'promoted_bf16_flops', 'vector_ops'):
        assert detailed[key] == prev[key]
    assert detailed['l2_bytes'] >= prev['l2_bytes']
    w = next(s for s in detailed['stages'] if s['name'] == 'down_wgrad')
    assert w['matrix_rate'] == model.peak['bf16']
    if level < 2:
        assert 'panel_a_bytes' not in w and w['wave_floor_s'] == 0
    else:
        # dW down is [256, 512, T] with 128x128 outputs: four copies
        # of A, two of B. Only the 127-row expert is not split.
        assert w['panel_a_bytes'] == 2 * (127 + 384) * 256 * 4
        assert w['panel_b_bytes'] == 2 * (127 + 384) * 512 * 2
        assert w['l2_read_bytes'] == w['panel_a_bytes'] + w['panel_b_bytes'] + 4 * 256 * 512
        assert w['solo_s'] >= (w['l2_read_bytes'] + w['l2_write_bytes']) / model.compute.l2_Bps
    assert detailed['service_s'] >= detailed['arithmetic_s']
    assert detailed['service_s'] >= detailed['memory_s']
