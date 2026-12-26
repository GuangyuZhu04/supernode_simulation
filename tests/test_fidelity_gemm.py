"""Physical invariants for the optional GEMM dataflow model. No measured inputs."""

from pathlib import Path

import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_kernels import Gemm, KernelEstimator, OperatorModel
from supernode_sim.training_fidelity import (
    load_fidelity_study,
    run_training_fidelity,
    write_fidelity_report,
)

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


def study(**options):
    doc = read_data(EXAMPLES / 'training_fidelity_operators.yaml')
    doc['operator_model'].update(rules=[], gemm_policy='dataflow', reuse=[4, 8])
    doc['operator_model'].update(options)
    return doc


def matrix(m=1024, n=2048, k=512, dtype='bf16', output='bf16'):
    return Gemm(implementation='projection', m=m, n=n, k=k, dtype=dtype, output=output)


def test_dataflow_rejects_shape_fits_and_preserves_legacy_default():
    original = read_data(EXAMPLES / 'training_fidelity_operators.yaml')
    default = KernelEstimator(load_fidelity_study(original)).gemm(matrix())
    explicit = KernelEstimator(load_fidelity_study(study(gemm_policy='fixed', reuse=[2, 4])))
    assert default == explicit.gemm(matrix())
    with pytest.raises(ValueError, match='fp32'):
        explicit.gemm(matrix(dtype='fp32'))
    with pytest.raises(ValueError, match='fitted rules'):
        load_fidelity_study(study(rules=original['operator_model']['rules']))
    with pytest.raises(ValueError, match='calibration_scope'):
        OperatorModel(source={}, gemm_policy='dataflow', calibration_scope={})
    with pytest.raises(ValueError, match='calibration'):
        KernelEstimator(load_fidelity_study(study())).fitted_rules([], fit_run='x', candidates=[])
    for role in ('attention.q', 'flash', 'megamoe'):
        with pytest.raises(ValueError, match='router'):
            load_fidelity_study(study(role_dtype={role: 'fp32'}))


@pytest.mark.parametrize('dtype,width', [('fp8', 1), ('bf16', 2), ('fp32', 4)])
@pytest.mark.parametrize('level', range(5))
def test_typed_floors_memory_and_capacity(dtype, width, level):
    g = matrix(257, 131, 1031, dtype, 'fp32')
    study_input = load_fidelity_study(study())
    est = KernelEstimator(study_input, level)
    row = est.gemm(g)
    s = est.compute
    assert row['flops'] == 2 * g.m * g.n * g.k
    assert row['hbm_bytes'] >= row['compulsory_bytes'] == (g.m + g.n) * g.k * width + g.m * g.n * 4
    assert row['effective_flops'] == est.peak[dtype]
    assert row['service_s'] >= row['executed_flops'] / est.peak[dtype]
    assert row['service_s'] >= row['hbm_bytes'] / est.bandwidth
    assert 0 < row['modeled_utilization'] <= 1 + 1e-12
    assert not row['matched'] and row['requested_floor_s'] == 0
    if level < 2:
        assert row['executed_flops'] == row['flops'] and not est.probes
        return
    probe = est.probes[g.identity()]
    assert probe['service_s'] == max(probe['resource_bounds_s'].values())
    assert row['hbm_a_bytes'] + row['hbm_b_bytes'] + row['output_bytes'] == row['hbm_bytes']
    assert row['l2_a_bytes'] + row['l2_b_bytes'] + row['output_bytes'] == row['l2_bytes']
    assert row['service_s'] >= row['l2_bytes'] / s.l2_Bps
    assert row['cold_waves'] + row['warm_waves'] == row['waves']
    assert row['tile_plans'] <= 25 * 6 * 3
    for key in ('l1', 'l0a', 'l0b', 'l0c'):
        assert row[key + '_required_bytes'] <= getattr(s, key + '_bytes')
    assert (probe['controller'] is not None) == (level == 4)
    assert (probe['cache'] is not None) == (level >= 3)
    if level >= 3:
        assert probe['cache']['projected_read_bytes'] + g.m * g.n * 4 == row['hbm_bytes']


def test_l1_residency_reuses_one_operand_only_for_full_groups():
    cfg = study(tile=[128, 128, 64])
    g = matrix()
    a = KernelEstimator(load_fidelity_study(cfg)).gemm(g)
    assert a['resident_operand'] == 'B' and a['cold_waves'] == a['warm_waves'] == 2
    assert a['l2_b_bytes'] == g.n * g.k * 2 * 4
    assert a['hbm_b_bytes'] == g.n * g.k * 2
    assert a['l1_required_bytes'] == 128 * 512 * 2 + 128 * 64 * 2 * 2
    cfg['compute']['l1_bytes'] = a['l1_required_bytes'] - 1
    b = KernelEstimator(load_fidelity_study(cfg)).gemm(g)
    assert b['resident_operand'] == 'none' and b['warm_waves'] == 0
    assert b['l2_b_bytes'] == 2 * a['l2_b_bytes']
    assert b['hbm_b_bytes'] == 2 * a['hbm_b_bytes']
    assert a['executed_flops'] == b['executed_flops']
    c = KernelEstimator(load_fidelity_study(study(tile=[128, 128, 64])), 2).gemm(g)
    assert c['hbm_bytes'] == c['l2_bytes'] and c['warm_waves'] == 0


def test_fp32_issue_ceiling_and_occupancy_follow_cores_and_clock():
    cfg = study()
    g = matrix(4096, 256, 3584, dtype='fp32', output='fp32')
    x = KernelEstimator(load_fidelity_study(cfg))
    assert x.gemm(g)['effective_flops'] == 26e12
    cfg['compute']['active_cores'] = 16
    cfg['operator_model']['reuse'] = None
    y = KernelEstimator(load_fidelity_study(cfg))
    assert y.gemm(g)['effective_flops'] == min(26e12, 16 * y.compute.clock_hz * 512)
    assert y.gemm(g)['service_s'] > x.gemm(g)['service_s']
    small = y.gemm(matrix(m=15, n=14, k=8192))
    assert small['cube_occupancy'] == 1 / 16
    assert small['service_s'] >= small['arithmetic_s'] * 16


def test_accumulator_overlap_preserves_shared_traffic_and_rejects_overflow():
    cfg = study(tile=[128, 128, 64])
    g = matrix()
    a = KernelEstimator(load_fidelity_study(cfg)).gemm(g)
    cfg['compute']['l0c_bytes'] = 128 * 128 * 4
    b = KernelEstimator(load_fidelity_study(cfg)).gemm(g)
    assert a['accumulator_slots'] == 2 and b['accumulator_slots'] == 1
    assert a['hbm_bytes'] == b['hbm_bytes']
    assert a['service_s'] <= b['service_s']
    assert a['pipeline_cycles'] < b['pipeline_cycles']
    cfg['compute']['l0c_bytes'] -= 1
    with pytest.raises(ValueError, match='capacity'):
        KernelEstimator(load_fidelity_study(cfg)).gemm(g)


def test_ping_pong_equals_bounded_strip_replay_with_exposed_last_drain():
    cfg = study(tile=[128, 128, 64])
    cfg['compute']['fixpipe_bytes_per_cycle'] = 8
    est = KernelEstimator(load_fidelity_study(cfg))
    row = est.gemm(matrix())
    assert row['warm_waves'] and row['cold_waves'] and row['accumulator_slots'] == 2
    cold = row['first_wave_body_cycles']
    warm = row['last_wave_body_cycles']
    drain = row['wave_output_cycles']
    assert cold > warm
    cube_end = output_end = 0
    for cycles in [cold, warm] * 2:
        cube_end, output_end = max(cube_end, output_end - drain) + cycles, output_end
        output_end = max(cube_end, output_end) + drain
    assert output_end == row['pipeline_cycles']


def test_router_does_not_change_wire_or_shard_precision_and_energy_uses_correct_units(tmp_path):
    cfg = study()
    baseline = run_training_fidelity(cfg, ['L4'])['cases'][0]
    cfg['operator_model']['role_dtype'] = {'moe.router': 'fp32'}
    report = run_training_fidelity(cfg)
    write_fidelity_report(report, tmp_path)
    assert 'modeled_utilization' in (tmp_path / 'kernel_breakdown.csv').read_text(encoding='utf-8-sig')
    for case in report['cases']:
        for name in ('training_flops_per_step', 'su_sent_bytes', 'so_sent_bytes', 'hbm_peak_bytes'):
            assert case[name] == baseline[name]
        assert case['mfu_peaks']['fp32'] == 26e12
        assert case['step_time_s'] >= report['cases'][0]['step_time_s']
        routers = [r for r in case['kernel_details'] if r['role'] == 'moe.router']
        assert len(routers) == 4 and all(r['dtype'] == r['output'] == 'fp32' for r in routers)
        assert all(r['service_s'] >= r['executed_flops'] / 26e12 for r in routers)
    cfg['energy'] = read_data(EXAMPLES / 'training_fidelity.yaml')['energy']
    with pytest.raises(ValueError, match='fp32_pj_per_flop'):
        run_training_fidelity(cfg, ['L4'])
    cfg['energy']['fp32_pj_per_flop'] = 2.0
    case = run_training_fidelity(cfg, ['L4'])['cases'][0]
    cost = case['energy']['components_j_per_card']['fp32']
    assert cost == pytest.approx(sum(r['executed_flops'] * r['calls'] for r in routers) * 2e-12)
