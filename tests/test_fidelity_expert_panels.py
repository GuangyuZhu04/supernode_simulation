"""Paired local expert columns preserve the mathematical projection."""

from pathlib import Path

import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_kernels import Gemm, KernelEstimator, MegaMoE
from supernode_sim.training_fidelity import load_fidelity_study


def study(*, policy=None, **compute):
    doc = read_data(Path(__file__).resolve().parents[1] / 'examples/training_dag_study.yaml')
    doc['operator_model'].update(gemm_policy='dataflow', fused_policy='staged')
    moe = doc['operator_model']['moe']
    moe.update(projection_policy='dataflow')
    if policy is not None:
        moe['panel_policy'] = policy
    doc['compute'].update(compute)
    return load_fidelity_study(doc)


@pytest.mark.parametrize('dtype', ['bf16', 'fp8'])
@pytest.mark.parametrize('phase', ['forward', 'recompute'])
def test_only_activation_panel_reads_are_shared(dtype, phase):
    # Together, the ragged experts occupy 32 blocks of 128 activation rows.
    op = MegaMoE(hidden=1024, intermediate=512, dtype=dtype, phase=phase, rows=[0, 2303, 1792])
    base = KernelEstimator(study()).evaluate(op)
    estimator = KernelEstimator(study(policy='paired'))
    paired = estimator.evaluate(op)
    assert estimator.compute.tile_n == 128
    assert paired['l1_panel_bytes'] <= estimator.compute.l1_bytes
    assert paired['accumulator_bytes'] == 2 * base['accumulator_bytes']
    assert paired['l2_bytes'] < base['l2_bytes']
    assert paired['pipeline_waves'] * 2 == base['pipeline_waves']
    for key in ('flops', 'executed_flops', 'vector_ops', 'hbm_bytes', 'weight_reads_total',
                'gate_cache_bytes', 'rows', 'padded_rows'):
        assert paired[key] == base[key]
    for before, after in zip(base['stages'], paired['stages'], strict=True):
        if not before['executed_flops']:
            assert after == before
            continue
        assert after['matrix_tile'] == [128, 256, 64]
        assert 2 * after['matrix_waves'] == before['matrix_waves']
        assert 2 * after['panel_a_bytes'] == before['panel_a_bytes']
        assert after['panel_b_bytes'] == before['panel_b_bytes']
        assert after['l2_read_bytes'] >= after['hbm_read_bytes']
        assert after['l2_write_bytes'] == before['l2_write_bytes']
        assert after['solo_s'] >= max(after['cube_s'], after['memory_s'], after['wave_floor_s'])


@pytest.mark.parametrize('level', range(5))
def test_fallback_for_lower_fidelity_and_independence_of_gradients_and_ordinary_gemm(level):
    op = MegaMoE(hidden=1024, intermediate=512, rows=[4096])
    dense = Gemm(implementation='dense', dtype='bf16', m=4096, n=1024, k=512)
    base = KernelEstimator(study(), level)
    paired = KernelEstimator(study(policy='paired'), level)
    if level < 2:
        assert base.evaluate(op) == paired.evaluate(op)
    assert base.evaluate(dense) == paired.evaluate(dense)
    grad = op.model_copy(update={'phase': 'backward'})
    assert base.evaluate(grad) == paired.evaluate(grad)


@pytest.mark.parametrize('compute', [dict(l0b_bytes=32768), dict(l0c_bytes=65536)])
def test_insufficient_double_buffer_or_accumulator_capacity_uses_original_width(compute):
    op = MegaMoE(hidden=1024, intermediate=512, rows=[4096], dtype='bf16')
    assert KernelEstimator(study(**compute)).evaluate(op) == KernelEstimator(
        study(policy='paired', **compute)
    ).evaluate(op)


def test_gate_and_down_can_choose_different_widths():
    # The two branches need twice as much live weight storage in L1 as down.
    op = MegaMoE(hidden=1024, intermediate=512, rows=[4096], dtype='bf16')
    result = KernelEstimator(study(policy='paired', l1_bytes=98304)).evaluate(op)
    assert result['stages'][0]['matrix_tile'][1] == 128
    assert result['stages'][-1]['matrix_tile'][1] == 256
    assert result['l1_panel_bytes'] <= 98304


def test_cache_capacity_and_recomputed_forward_are_checked_independently_from_gradients():
    op = MegaMoE(hidden=1024, intermediate=512, rows=[4096])
    # Active L2 fits two single-column B panels, or the down pair, but not
    # both sets of paired gate/up weights.
    small = KernelEstimator(study(policy='paired', l2_sets=32)).evaluate(op)
    assert [s['matrix_tile'][1] for s in small['stages'] if 'matrix_tile' in s] == [128, 256]
    s = study(policy='paired')
    s.operator_model.moe.gate_cache = 'recompute'
    b = KernelEstimator(s).evaluate(op.model_copy(update={'phase': 'backward'}))
    widths = {p['name']: p['matrix_tile'][1] for p in b['stages'] if 'matrix_tile' in p}
    assert widths.pop('gate_up_recompute') == 256
    assert set(widths.values()) == {128}


@pytest.mark.parametrize('rows,n', [(128, 512), (4096, 385)])
def test_no_pairing_when_grid_underfills_or_n_has_an_unpaired_tail(rows, n):
    op = MegaMoE(hidden=n, intermediate=n, rows=[rows])
    assert KernelEstimator(study()).evaluate(op) == KernelEstimator(study(policy='paired')).evaluate(op)


def test_only_staged_dataflow_can_request_pairs_and_ablation_disables_them():
    s = study(policy='paired')
    raw = s.operator_model.model_dump()
    raw['moe']['projection_policy'] = 'grouped'
    with pytest.raises(ValueError, match='projection_policy=dataflow'):
        type(s.operator_model).model_validate(raw)
    op = MegaMoE(hidden=512, intermediate=256, rows=[4096])
    graph = Graph(
        source={}, positions=1, rank=0, cards=8, groups={},
        recipes={'moe': dict(parts=[dict(name='moe', kernel=op)])},
        nodes=[dict(op='moe', recipe='moe', id=0, phase='F', stream='0')],
    )
    c = Compiler(s, graph, 4, Mechanisms())
    assert c.est.options.moe.panel_policy == 'tile'
    assert s.operator_model.moe.panel_policy == 'paired'
