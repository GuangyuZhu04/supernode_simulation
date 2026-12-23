"""Local arithmetic, dataflow, fusion, calibration scope and whole-step invariants."""

from copy import deepcopy
from pathlib import Path
import csv
import importlib.util
import json

import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_compute import ComputeSpec, compute_probe
from supernode_sim.fidelity_kernels import (
    Auxiliary,
    Flash,
    Gemm,
    KernelEstimator,
    MegaMoE,
    MatrixObservation,
    OperatorModel,
    _key_visits,
)
from supernode_sim.training_fidelity import load_fidelity_study, run_training_fidelity, write_fidelity_report


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
STUDY = EXAMPLES / 'training_fidelity_operators.yaml'


def model(level=4, **changes):
    doc = read_data(STUDY)
    doc['operator_model'].update(changes)
    return KernelEstimator(load_fidelity_study(doc), level)


def gemm(**changes):
    return Gemm(**dict(dict(m=512, n=512, k=256, dtype='bf16', implementation='q_up'), **changes))


def test_rate_match_is_exact_and_scoped_to_study_phase_precision_and_output():
    x = model()
    g = gemm()
    report = x.evaluate(g)
    assert report['matched'] and report['efficiency'] == 0.86
    assert report['effective_flops'] <= x.peak['bf16']
    for change in (
        dict(m=513),
        dict(n=32),
        dict(k=252),
        dict(dtype='fp8'),
        dict(phase='dgrad'),
        dict(implementation='different'),
        dict(output='fp32'),
    ):
        r = x.evaluate(gemm(**change))
        assert not r['matched'] and r['efficiency'] == 0.5
    assert not model(rules=[]).evaluate(g)['matched']
    rule = dict(g.model_dump(exclude={'kind'}), efficiency=0.9)
    with pytest.raises(ValueError, match='Duplicate'):
        OperatorModel(source={}, rules=[rule, rule])
    with pytest.raises(ValueError):
        model(rules=[dict(rule, efficiency=1.2)])


@pytest.mark.parametrize('level', [2, 3, 4])
def test_typed_panel_bytes_and_compute_are_independent(level):
    x = model(level, reuse=None)
    fp = x.evaluate(gemm(dtype='fp8', output='fp8'))
    bf = x.evaluate(gemm(dtype='bf16', output='bf16'))
    grad = x.evaluate(gemm(dtype='bf16', output='fp32'))
    assert bf['flops'] == fp['flops'] == 2 * 512**2 * 256
    assert bf['l2_bytes'] == 2 * fp['l2_bytes']
    assert bf['hbm_bytes'] == 2 * fp['hbm_bytes']
    assert grad['hbm_bytes'] == bf['hbm_bytes'] + 512**2 * 2
    for a in [fp, bf, grad]:
        assert a['service_s'] >= a['executed_flops'] / a['effective_flops']
        assert a['service_s'] >= a['hbm_bytes'] / x.bandwidth
        assert a['hbm_bytes'] >= a['compulsory_bytes']
    with pytest.raises(ValueError, match='l0a_bytes'):
        compute_probe(
            x.compute.model_copy(update=dict(l0a_bytes=16384)),
            level=level,
            m=64,
            n=128,
            k=65,
            peak_flops=100e12,
            hbm_Bps=1e12,
            ascend=x.ascend,
            input_bytes=2,
        )


def test_reuse_geometry_changes_only_fills_and_preserves_capacity_floor():
    group = model(reuse=[4, 4]).evaluate(gemm())
    none = model(reuse=[1, 1]).evaluate(gemm())
    assert group['hbm_bytes'] == group['compulsory_bytes'] < none['hbm_bytes']
    assert group['l2_bytes'] == none['l2_bytes'] and group['flops'] == none['flops']
    assert model(reuse=[1, 4]).evaluate(gemm())['hbm_bytes'] == (512 * 256 * 5 + 512 * 512) * 2
    with pytest.raises(ValueError, match='group'):
        model(reuse=[8, 8]).evaluate(gemm(m=1024, n=1024))
    with pytest.raises(ValueError, match='cache accesses'):
        compute_probe(
            ComputeSpec(sample_k_slices=32, sample_tiles=16),
            level=4,
            m=4096,
            n=4096,
            k=4096,
            input_bytes=2,
            peak_flops=100e12,
            hbm_Bps=1e12,
        )


@pytest.mark.parametrize(
    'n,tile,window', [(127, 128, 1), (128, 32, 33), (37, 4, 8), (17, 6, 5), (100, 16, None)]
)
def test_flash_panel_visits_match_enumeration(n, tile, window):
    visits = sum(min(i + tile, n) - max(0, i - (window or n) + 1) for i in range(0, n, tile))
    assert _key_visits(n, tile, window) == visits


def test_flash_uses_packing_window_gqa_and_never_spills_scores():
    est = model()
    g = Flash(lengths=[60, 40], heads=8, kv_heads=2, qk_dim=64, v_dim=32, window=20, partitions=2)
    fw = est.evaluate(g)
    pairs = sum(sum(min(i + 1, 20) for i in range(n)) for n in [60, 40])
    assert fw['pairs'] == pairs and fw['flops'] == 2 * pairs * 8 * (64 + 32) // 2
    assert fw['score_hbm_bytes'] == 0
    assert est.evaluate(g.model_copy(update={'phase': 'backward'}))['flops'] == 2 * fw['flops']
    assert est.evaluate(g.model_copy(update={'lengths': [100]}))['pairs'] > pairs
    assert est.evaluate(g.model_copy(update={'kv_heads': 8}))['hbm_bytes'] > fw['hbm_bytes']
    with pytest.raises(ValueError, match='L1'):
        model(flash={'query_tile': 512, 'key_tile': 1024}).evaluate(g)


def test_grouped_rows_padding_and_weight_reuse_do_not_change_logical_flops():
    a = MegaMoE(hidden=256, intermediate=128, rows=[256, 256, 0])
    b = a.model_copy(update={'rows': [255, 257, 0]})
    x = model()
    r1, r2 = x.evaluate(a), x.evaluate(b)
    assert r1['active_experts'] == 2 and r1['rows'] == 512
    assert r1['flops'] == r2['flops'] == 512 * 6 * 256 * 128
    assert r1['executed_flops'] < r2['executed_flops']
    assert r1['hbm_bytes'] < model(moe={'weight_reuse': 1}).evaluate(a)['hbm_bytes']
    assert r1['spill_bytes'] == 0
    assert x.evaluate(a.model_copy(update={'phase': 'backward'}))['flops'] == r1['flops'] * 2
    with pytest.raises(ValueError, match='active expert'):
        x.evaluate(a.model_copy(update={'rows': [0]}))


def test_vector_stores_and_scatter_follow_output_size():
    x = model()
    a = x.evaluate(gemm(output='fp32'))
    v = x.probes[gemm(output='fp32').identity()]['vector']
    assert v['ub_write_bytes'] == v['ub_read_bytes'] == 4 * 128 * 128
    assert a['hbm_bytes'] >= a['compulsory_bytes']
    y = model()
    y.ascend.vector.access = 'scatter'
    y.ascend.vector.indexed_stride_bytes = 1
    with pytest.raises(ValueError, match='stride'):
        y.evaluate(gemm())


def test_auxiliary_traffic_and_sync():
    x = model()
    for kind, count in [('quantize', 101), ('transpose', 132), ('scatter', 264), ('router', 132)]:
        d = x.evaluate(Auxiliary(kind=kind, elements=33))
        assert d['hbm_bytes'] == count
        assert d['service_s'] >= count / x.bandwidth
    assert x.evaluate(Auxiliary(kind='barrier', launch_us=5))['service_s'] == pytest.approx(5e-6)
    with pytest.raises(ValueError):
        Auxiliary(kind='barrier', launch_us=1, bytes_moved=5)


def test_all_levels_hold_inventory_and_endpoint_work_fixed(tmp_path):
    doc = read_data(STUDY)
    legacy = deepcopy(doc)
    del legacy['operator_model']
    a = run_training_fidelity(legacy)
    b = run_training_fidelity(doc)
    for base, c in zip(a['cases'], b['cases'], strict=True):
        assert c['status'] == 'feasible' and c['kernel_details']
        for key in ('training_flops_per_step', 'su_sent_bytes', 'so_sent_bytes', 'hbm_peak_bytes'):
            assert c[key] == base[key]
        assert c['step_time_s'] >= b['cases'][0]['step_time_s']
        assert sum(c['operator_trace']['activity']['totals_s'].values()) == pytest.approx(c['step_time_s'])
        assert sum(x['share_pct'] for x in c['operator_trace']['operators']) == pytest.approx(100)
        if c['level'] != 'L0':
            assert (
                c['operator_service_s']['dense_and_shared']
                >= sum(
                    r['calls'] * r['service_s']
                    for r in c['kernel_details']
                    if r['family'] == 'dense_and_shared'
                )
                - 1e-9
            )
    write_fidelity_report(b, tmp_path)
    assert json.loads((tmp_path / 'result.json').read_text(encoding='utf8'))['cases'] == b['cases']
    assert list(csv.DictReader((tmp_path / 'kernel_breakdown.csv').open(encoding='utf-8-sig')))
    assert 'kernel_service' in (tmp_path / 'timeline.json').read_text(encoding='utf8')


def test_expert_shape_is_decoupled_from_dispatch_and_adam_has_local_override():
    doc = read_data(STUDY)

    def run():
        return run_training_fidelity(doc, ['L3'])['cases'][0]

    a = run()
    doc['schedule']['moe_chunks'] = 2
    doc['operator_model']['adam_effective_Bps'] = 1e11
    b = run()
    for name in ('dense_and_shared', 'routed_experts', 'causal_attention'):
        assert a['operator_service_s'][name] == b['operator_service_s'][name]
    assert b['operator_service_s']['adam'] > a['operator_service_s']['adam']
    assert (
        a['comm_by_collective']['ep_dispatch_combine']['calls']
        == 2 * b['comm_by_collective']['ep_dispatch_combine']['calls']
    )
    doc['operator_model']['moe']['rows'] = [1, 2, 3]
    with pytest.raises(ValueError, match='routed rows'):
        run()


def test_fit_excludes_validation_rejects_impossible_tiles_and_reports_bounds():
    estimator = model()
    shape = gemm().model_dump(exclude={'kind'})
    sample = MatrixObservation(**shape, run='fit', duration_us=0.01)
    val = MatrixObservation(**shape, run='check', duration_us=30.0)

    def fit(validation):
        return estimator.fitted_rules(
            [sample, validation], fit_run='fit', candidates=[(8192, 8192, 512), (128, 128, 64)]
        )

    (result,) = fit(val)
    assert result == fit(val.model_copy(update={'duration_us': 1000.0}))[0]
    assert result['exceeds_peak'] and result['memory_floor_exceeds_observation']
    assert result['pipeline_floor_exceeds_observation']
    assert result['rule']['efficiency'] == 1 and result['predicted_us'] > sample.duration_us
    assert 'error' in result['candidates'][0]
    assert estimator.gemm(gemm())['efficiency'] == 0.86


def test_fitted_profile_roundtrip_and_hardware_guard(tmp_path):
    script = EXAMPLES.parent / 'skills/supernode-modeling/scripts/fit_training_kernels.py'
    spec = importlib.util.spec_from_file_location('training_fit', script)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    study = EXAMPLES / 'training_fidelity_multirank.yaml'
    tool.main([str(study), str(EXAMPLES / 'training_kernel_samples.yaml'), '-o', str(tmp_path)])
    scores = json.loads((tmp_path / 'scores.json').read_text(encoding='utf-8'))
    path = tmp_path / 'operators.json'
    assert scores['coverage'] == pytest.approx(2 / 3)
    assert scores['after_mae_us'] < scores['before_mae_us']
    result = run_training_fidelity(study, ['L4'], operator_profile=path)
    assert sum(r.get('matched', False) for r in result['cases'][0]['kernel_details']) == 2
    with pytest.raises(ValueError, match='inline'):
        run_training_fidelity(STUDY, ['L4'], operator_profile=path)
    changed = read_data(study)
    changed['assumptions']['hbm_efficiency'] = 0.35
    with pytest.raises(ValueError, match='hardware'):
        run_training_fidelity(changed, ['L4'], operator_profile=path)


def test_grouped_and_flash_tile_guards():
    g = MegaMoE(hidden=256, intermediate=128, rows=[65536, 2])
    with pytest.raises(ValueError, match='working tile'):
        model(moe={'rows_per_tile': 4096}).evaluate(g)
    with pytest.raises(ValueError, match='participating cores'):
        model(moe={'weight_reuse': 64}).evaluate(g)
    with pytest.raises(ValueError, match='participating cores'):
        model(flash={'kv_reuse': 64}).evaluate(Flash(lengths=[256], heads=4, kv_heads=4, qk_dim=32, v_dim=32))


def test_generic_typed_profile_and_large_homogeneous_inputs():
    cfg = read_data(EXAMPLES / 'training_fidelity.yaml')
    cfg.update(operator_model=dict(source={'status': 'assumed'}, reuse=[4, 4]))
    result = run_training_fidelity(cfg, ['L0', 'L4'])
    for case in result['cases']:
        assert case['status'] == 'feasible'
        assert case['expansion']['rank_templates'] == 1 and len(case['kernel_details']) < 64
        if case['level'] == 'L4':
            assert case['energy']['cluster_energy_j_per_step'] > 0
            assert case['step_time_s'] >= max(
                c['step_time_s']
                for c in result['cases']
                if c['level'] == 'L0' and c['cards'] == case['cards'] and c['model'] == case['model']
            )


def test_weight_and_gradient_widths_reconcile_capacity_traffic_and_mfu():
    doc = read_data(STUDY)
    old = run_training_fidelity(doc, ['L4'])['cases'][0]
    doc['operator_model'].update(weight_dtype='bf16', gradient_dtype='fp32')
    levels = run_training_fidelity(doc, ['L0', 'L4'])['cases']
    current = levels[-1]
    a, b = old['comm_by_collective'], current['comm_by_collective']
    for suffix in ('dense', 'expert'):
        for op, factor in [('ag', 2 / (1 + 1 / 32)), ('rs', 2)]:
            key = 'fsdp_' + op + '_' + suffix
            for domain in ('su_bytes', 'so_bytes'):
                assert b[key][domain] == pytest.approx(a[key][domain] * factor)
    assert b['ep_dispatch_combine'] == a['ep_dispatch_combine']
    owned = current['inventory']['total_params'] / 8
    assert current['hbm_components_bytes']['bf16_weights'] == 2 * owned
    assert current['hbm_components_bytes']['fp32_gradients'] == 4 * owned
    assert current['hbm_components_bytes']['fp8_block_scales'] == 0
    assert current['mfu'] == pytest.approx(
        current['useful_flops_per_rank'] / current['mfu_peaks']['bf16'] / current['step_time_s']
    )
    assert levels[0]['hbm_peak_bytes'] == current['hbm_peak_bytes']
    assert levels[0]['step_time_s'] <= current['step_time_s']
    assert all(not k['matched'] for k in current['kernel_details'] if k['kind'] == 'gemm')
    doc['energy'] = read_data(EXAMPLES / 'training_fidelity.yaml')['energy']
    with pytest.raises(ValueError, match='bf16_pj_per_flop'):
        run_training_fidelity(doc, ['L4'])
    doc['energy'].update(bf16_pj_per_flop=1, vector_pj_per_op=1)
    parts = run_training_fidelity(doc, ['L4'])['cases'][0]['energy']['components_j_per_card']
    assert parts['bf16'] > 0 and parts['fp8'] == 0 and parts['vector'] > 0
