"""Conservation and dependency checks without performance samples."""

from pathlib import Path
import csv
import json

import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_fused import _merges, _panels
from supernode_sim.fidelity_kernels import Flash, KernelEstimator, MegaMoE
from supernode_sim.training_fidelity import (
    load_fidelity_study,
    run_training_fidelity,
    write_fidelity_report,
)


def config():
    doc = read_data(Path(__file__).resolve().parents[1] / 'examples/training_fidelity_operators.yaml')
    doc['operator_model'].update(rules=[], fused_policy='staged')
    return doc


def estimator(level=4, **kw):
    doc = config()
    doc['operator_model'].update(kw)
    return KernelEstimator(load_fidelity_study(doc), level)


def verify(result, e):
    stages = result['stages']
    for key in [
        'flops',
        'executed_flops',
        'recompute_flops',
        'hbm_bytes',
        'l2_bytes',
        'vector_ops',
        'cube_s',
        'vector_s',
        'memory_s',
    ]:
        assert sum(s[key] for s in stages) == pytest.approx(result[key])
    assert result['executed_flops'] >= result['flops'] + result['recompute_flops']
    assert result['memory_s'] == pytest.approx(result['hbm_bytes'] / e.bandwidth)
    assert result['l2_bytes'] >= result['hbm_bytes']
    assert result['service_s'] == pytest.approx(
        result['launch_s'] + max(result['arithmetic_s'], result['memory_s'], result['floor_s'])
    )
    assert result['service_s'] <= sum(s['solo_s'] for s in stages) + result['launch_s'] + 1e-15
    return {s['name']: s for s in stages}


@pytest.mark.parametrize('window', [None, 1, 5, 8, 13, 80])
def test_masked_panel_geometry(window):
    for n in range(1, 47):
        for tile in (1, 4, 7, 16):
            intervals = [
                (min(tile, n - q), min(q + tile, n) - max(0, q - (window or n) + 1))
                for q in range(0, n, tile)
            ]
            assert _panels(n, tile, window) == (
                len(intervals),
                sum(k for _, k in intervals),
                sum(q * k for q, k in intervals),
            )
            assert _merges(n, tile, window) == sum(min(i, (window or n) - 1) // tile for i in range(n))


@pytest.mark.parametrize('level', range(5))
def test_attention_reconstructs_scores_without_spill(level):
    e = estimator(level, flash={'query_tile': 32, 'key_tile': 16, 'kv_reuse': 2})
    g = Flash(lengths=[129, 63], heads=8, kv_heads=2, qk_dim=64, v_dim=48, window=41, partitions=2)
    fw = e.evaluate(g)
    bw = e.evaluate(g.model_copy(update={'phase': 'backward'}))
    verify(fw, e)
    stages = verify(bw, e)
    assert bw['flops'] == 2 * fw['flops']
    assert bw['score_hbm_bytes'] == 0
    assert bw['recompute_flops'] == 2 * bw['executed_pairs_per_rank'] * g.qk_dim
    assert stages['qk_recompute']['flops'] == 0
    assert stages['row_dot']['vector_ops'] == sum(g.lengths) * g.heads * (2 * g.v_dim - 1) / 2
    assert stages['dk']['hbm_write_bytes'] - stages['dk']['hbm_read_bytes'] == 192 * 2 * 64 * 2 / 2
    assert stages['dv']['hbm_write_bytes'] - stages['dv']['hbm_read_bytes'] == 192 * 2 * 48 * 2 / 2
    assert (bw['dkv_partial_hbm_bytes'] > 0) == (level >= 2)
    assert (bw['masked_pairs_per_rank'] > 0) == (level >= 2)
    simple = estimator(level, fused_policy='aggregate', flash=e.options.flash.model_dump()).evaluate(
        g.model_copy(update={'phase': 'backward'})
    )
    assert bw['hbm_bytes'] == simple['hbm_bytes'] + bw['dkv_partial_hbm_bytes']
    assert 'stages' not in simple


def test_flash_l2_updates_and_hbm_reuse_have_different_granularity():
    g = Flash(lengths=[512], heads=4, kv_heads=1, qk_dim=128, v_dim=64, phase='backward')
    a = estimator(flash={'kv_reuse': 1}).evaluate(g)
    b = estimator(flash={'kv_reuse': 4}).evaluate(g)
    assert a['flops'] == b['flops'] and a['executed_flops'] == b['executed_flops']
    assert a['hbm_bytes'] > b['hbm_bytes'] and a['l2_bytes'] == b['l2_bytes']
    assert b['dkv_partial_hbm_bytes'] == 0


@pytest.mark.parametrize('level', range(5))
@pytest.mark.parametrize('cache', ['save', 'checkpoint', 'recompute'])
def test_expert_phases_cache_gradient_and_spill(level, cache):
    opts = dict(gate_cache=cache, weight_reuse=2, spill_bytes_per_element=2, launch_us=2.5)
    e = estimator(level, moe=opts)
    g = MegaMoE(rows=[0, 1, 259], hidden=256, intermediate=128)
    fw = e.evaluate(g)
    re = e.evaluate(g.model_copy(update={'phase': 'recompute'}))
    bw = e.evaluate(g.model_copy(update={'phase': 'backward'}))
    for result in (fw, re, bw):
        verify(result, e)
        assert result['launch_s'] == pytest.approx(2.5e-6 if level else 0)
        assert result['active_experts'] == 2
        assert result['padded_rows'] == (512 if level >= 2 else 260)
    assert bw['flops'] == 2 * fw['flops'] == 2 * re['flops']
    saved = 4 * sum(g.rows) * g.intermediate
    assert fw['gate_cache_bytes'] == (saved if cache == 'save' else 0)
    assert re['gate_cache_bytes'] == bw['gate_cache_bytes'] == (saved if cache != 'recompute' else 0)
    assert fw['spill_bytes'] == saved and bw['spill_bytes'] == 2 * saved
    stages = {s['name']: s for s in bw['stages']}
    assert stages['down_wgrad']['hbm_write_bytes'] == 4 * 2 * 256 * 128
    assert stages['gate_up_wgrad']['hbm_write_bytes'] == 4 * 2 * 2 * 256 * 128
    assert bw['recompute_flops'] == (4 * bw['padded_rows'] * 256 * 128 if cache == 'recompute' else 0)
    old = estimator(level, fused_policy='aggregate', moe=opts).evaluate(g)
    assert old['flops'] == fw['flops']
    assert fw['hbm_bytes'] == old['hbm_bytes'] + fw['gate_cache_bytes']


def test_opt_in_full_step_preserves_training_and_payload():
    a = config()
    a['operator_model']['moe']['gate_cache'] = 'checkpoint'
    new = run_training_fidelity(a)['cases']
    del a['operator_model']['fused_policy']
    del a['operator_model']['moe']['gate_cache']
    old = run_training_fidelity(a)['cases']
    for after, before in zip(new, old, strict=True):
        assert after['status'] == 'feasible'
        for k in ('training_flops_per_step', 'su_sent_bytes', 'so_sent_bytes'):
            assert after[k] == before[k]
        for row in after['kernel_details']:
            assert ('stages' in row) == (row['kind'] in ('flash', 'megamoe'))
        assert after['step_time_s'] >= new[0]['step_time_s']
        assert sum(after['operator_trace']['activity']['totals_s'].values()) == pytest.approx(
            after['step_time_s']
        )


@pytest.mark.parametrize('level', range(5))
@pytest.mark.parametrize('cache', ['save', 'recompute'])
def test_phased_wgrad_mixed_precision_and_split_reduction(level, cache):
    g = MegaMoE(rows=[0, 1, 259], hidden=256, intermediate=128, phase='backward')
    original = estimator(level, moe=dict(gate_cache=cache)).evaluate(g)
    cfg = dict(wgrad_dtype='bf16', split_k=8, accumulate=True)
    est = estimator(level, moe=dict(gate_cache=cache, backward=cfg))
    detailed = est.evaluate(g)
    stages = verify(detailed, est)
    assert detailed['flops'] == original['flops']
    assert detailed['recompute_flops'] == original['recompute_flops']
    assert detailed['promoted_bf16_flops'] == 6 * detailed['padded_rows'] * 256 * 128
    assert detailed['cube_s'] > original['cube_s']
    assert stages['down_wgrad']['cube_s'] == pytest.approx(2 * stages['down_dgrad']['cube_s'])
    one = 4 * 3 * 256 * 128
    assert detailed['partial_gradient_bytes'] == (3 * one if level >= 2 else 0)
    assert detailed['accumulated_gradient_bytes'] == 2 * one
    # One read+write per partial, one read of the previous accumulator.
    assert detailed['hbm_bytes'] - original['hbm_bytes'] == 2 * detailed['partial_gradient_bytes'] + 2 * one
    if level >= 2:
        assert stages['down_wgrad_reduce']['hbm_write_bytes'] == 4 * 256 * 128
    if level:
        assert detailed['service_s'] == pytest.approx(sum(s['solo_s'] for s in stages.values()))
    else:
        assert 'serial_stages' not in detailed


def test_phased_experts_charged_by_matrix_precision_in_native_energy():
    from supernode_sim.fidelity_energy import EnergySpec, project_energy

    doc = config()
    doc['operator_model']['moe']['backward'] = dict(wgrad_dtype='bf16')
    case, = run_training_fidelity(doc, ['L4'])['cases']
    spec = EnergySpec(source=dict(status='assumed', description='arithmetic only'),
                      fp8_pj_per_flop=1, bf16_pj_per_flop=2, adam_pj_per_flop=0,
                      hbm_pj_per_byte=0, fabric_pj_per_byte_hop=0, static_board_w=0)
    components = project_energy(spec, case)['components_j_per_card']
    promoted = sum(x.get('promoted_bf16_flops', 0) * x['calls'] for x in case['kernel_details'])
    assert promoted > 0
    assert components['bf16'] == pytest.approx(2e-12 * promoted)
    assert components['fp8'] == pytest.approx(1e-12 * (sum(
        x['executed_flops'] * x['calls'] for x in case['kernel_details'] if 'executed_flops' in x
    ) - promoted))


def test_phased_experts_have_real_repeated_dag_resource_intervals():
    from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms

    raw = read_data(Path(__file__).resolve().parents[1] / 'examples/training_dag_synthetic.yaml')
    raw['nodes'] = [dict(id=0, op='dw', phase='B', recipe='expert_grad', stream='d')]
    raw['recipes']['expert_grad']['parts'][0].update(repeat=2, fraction=.25)
    doc = config()
    doc['operator_model']['auxiliary_per_layer'] = []
    doc['operator_model']['moe']['backward'] = dict(wgrad_dtype='bf16')
    c = Compiler(load_fidelity_study(doc), Graph.model_validate(raw), 4, Mechanisms.detailed())
    summary, (event,) = c.run()
    result = c.detail['expert_grad'][0]['result']
    legs = event['legs']
    assert [x['step'] for x in legs] == [x['name'] for x in result['stages']] * 2
    assert all(x['end_s'] == y['start_s'] for x, y in zip(legs, legs[1:]))
    assert summary['work']['HBM'] == .5 * result['hbm_bytes']
    assert summary['step_s'] == pytest.approx(.5 * result['service_s'])


def test_stage_export_reconciles_parent_rows_and_preserves_json(tmp_path):
    report = run_training_fidelity(config(), ['L0', 'L4'])
    write_fidelity_report(report, tmp_path)
    assert json.loads((tmp_path / 'result.json').read_text(encoding='utf-8'))['cases'] == report['cases']
    with (tmp_path / 'kernel_breakdown.csv').open(encoding='utf-8-sig') as f:
        parents = {x['kernel_id']: x for x in csv.DictReader(f) if x['kernel_id']}
    with (tmp_path / 'kernel_stages.csv').open(encoding='utf-8-sig') as f:
        stages = list(csv.DictReader(f))
    assert len(parents) == 12  # two levels, two fused kernels, three phases
    assert set(parents) == {x['kernel_id'] for x in stages}
    for key, parent in parents.items():
        group = [s for s in stages if s['kernel_id'] == key]
        assert 'stages' not in parent
        assert [int(s['stage_index']) for s in group] == list(range(int(parent['stage_count'])))
        for field in ('model', 'cards', 'level', 'role', 'kind', 'family', 'phase', 'calls', 'dtype'):
            assert all(s[field] == parent[field] for s in group)
        for field in ('executed_flops', 'flops', 'hbm_bytes', 'recompute_flops'):
            assert sum(float(s[field]) for s in group) == pytest.approx(float(parent[field]))
    assert 'kernel_stages.csv' in (tmp_path / 'report.md').read_text(encoding='utf-8')
