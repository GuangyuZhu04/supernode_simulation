"""Timing, tail traffic and capacity invariants for opt-in wave search."""

from math import ceil
from pathlib import Path

import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_compute import ComputeSpec
from supernode_sim.fidelity_gemm import _plans, _strips, dataflow_probe
from supernode_sim.fidelity_kernels import Gemm, KernelEstimator, OperatorModel
from supernode_sim.training_fidelity import load_fidelity_study


def estimator(mode, level=4, **opts):
    doc = read_data(Path(__file__).resolve().parents[1] / 'examples/training_fidelity_operators.yaml')
    doc['operator_model'].update(rules=[], gemm_policy='dataflow', reuse=[4, 8])
    doc['operator_model'].update(opts)
    if mode is not None:
        doc['operator_model']['gemm_schedule'] = mode
    return KernelEstimator(load_fidelity_study(doc), level)


def probe(m=128, n=128, k=32, **settings):
    params = dict(
        active_cores=4,
        tile_m=32,
        tile_n=32,
        tile_k=32,
        clock_hz=1e9,
        mte2_bytes_per_cycle=128,
        mte1_bytes_per_cycle=256,
        fixpipe_bytes_per_cycle=64,
        l2_Bps=1e15,
    )
    s = ComputeSpec(**(params | settings))
    return dataflow_probe(
        s,
        level=2,
        m=m,
        n=n,
        k=k,
        peak_flops=s.active_cores * 4096e9,
        hbm_Bps=1e15,
        ascend=None,
        input_bytes=2,
        output_bytes=2,
        reuse=None,
        fixed_tile=True,
        schedule='search',
    )


def test_cold_fill_next_panel_prefetch_and_last_drain():
    # Per wave: 32 cycles to load, 16 to copy, 16 on Cube, 32 to drain.
    # Input ping-pong hides 16 preparation cycles per transition. Output
    # ping-pong overlaps all but the final 32-cycle drain.
    r = probe()
    assert r['waves'] == 4
    assert r['pipeline_cycles'] == 64 + 3 * (64 - 16) + 32
    assert r['dataflow']['prefetch_hidden_cycles'] == 3 * 16
    assert r['dataflow']['output_hidden_cycles'] == 3 * 32
    one_input = probe(input_buffers=1)
    assert one_input['pipeline_cycles'] == 4 * 64 + 32
    assert one_input['dataflow']['prefetch_hidden_cycles'] == 0
    one_output = probe(l0c_bytes=4096)
    assert one_output['dataflow']['accumulator_slots'] == 1
    assert one_output['pipeline_cycles'] == 64 + 3 * (64 - 16) + 4 * 32
    assert one_output['dataflow']['output_hidden_cycles'] == 0
    # Slow FixPipe delays the next output even though its Cube has finished.
    blocked = probe(fixpipe_bytes_per_cycle=1)
    assert blocked['pipeline_cycles'] == 64 + 4 * 2048


def test_final_wave_outputs_only_valid_elements():
    # [32+13] by [32+7]. Last wave is a single 13x7 tile.
    r = probe(m=45, n=39, k=29, active_cores=3)
    detail = r['dataflow']
    assert r['waves'] == 2 and detail['final_wave_cores'] == 1
    assert detail['wave_output_cycles'] == ceil(13 * 7 * 2 / 64)
    assert detail['last_wave_body_cycles'] == ceil((13 + 7) * 29 * 2 / 128) + 16 + 16
    assert detail['output_bytes'] == 45 * 39 * 2
    assert r['executed_flops'] == 2 * 64 * 64 * 32
    assert detail['cube_occupancy'] == 4 / 6


@pytest.mark.parametrize('shape', [(511, 1023, 67), (473, 257, 131), (17, 19, 11), (2048, 4096, 128)])
def test_strip_compression_conserves_active_tiles_output_and_retention(shape):
    m, n, k = shape
    c = ComputeSpec(active_cores=4, tile_m=64, tile_n=64, tile_k=32)
    plans = list(_plans(c, m, n, k, 2, 2, 3, (2, 2), True, True))
    assert plans
    if shape == (511, 1023, 67):
        assert {p['resident'] for p in plans} == {'none', 'A', 'B'}
    for p in plans:
        cold = waves = tiles = elements = 0
        for strips, run in _strips(p, m, n, c.active_cores):
            for count, group, warm in run:
                waves += strips * count
                if not warm:
                    cold += strips * count
                assert 0 < sum(x for x, _, _ in group) <= c.active_cores
                tiles += strips * count * sum(x for x, _, _ in group)
                elements += strips * count * sum(x * a * b for x, a, b in group)
        assert tiles == p['rows'] * p['cols']
        assert elements == m * n and waves == ceil(tiles / c.active_cores)
        assert (
            cold
            == {'none': waves, 'A': p['rows'] // p['group'][0], 'B': p['cols'] // p['group'][1]}[
                p['resident']
            ]
        )


@pytest.mark.parametrize('mode', ['replay', 'search'])
@pytest.mark.parametrize('level', [2, 3, 4])
def test_forward_input_gradient_weight_gradient_and_reduction_tail(level, mode):
    est = estimator(mode, level)
    t, n, k = 1031, 576, 512
    for phase, dims in [('forward', (t, n, k)), ('dgrad', (t, k, n)), ('wgrad', (k, n, t))]:
        output = 'fp32' if phase == 'wgrad' else 'bf16'
        g = Gemm(
            implementation='projection',
            phase=phase,
            dtype='bf16',
            output=output,
            m=dims[0],
            n=dims[1],
            k=dims[2],
        )
        r = est.gemm(g)
        q = est.probes[g.identity()]
        tm, tn, tk = r['tile']
        assert r['flops'] == 2 * t * n * k
        assert r['executed_flops'] == 2 * tm * tn * tk * ceil(g.m / tm) * ceil(g.n / tn) * ceil(g.k / tk)
        assert r['output_bytes'] == g.m * g.n * (4 if phase == 'wgrad' else 2)
        assert r['hbm_bytes'] >= r['compulsory_bytes']
        assert r['service_s'] == max(q['resource_bounds_s'].values())
        assert r['service_s'] >= r['hbm_bytes'] / est.bandwidth
        assert r['service_s'] >= r['executed_flops'] / est.peak[g.dtype]
        assert 1 <= r['wave_templates'] <= 6
        assert 1 <= r['replayed_plans'] <= r['tile_plans']
        assert r['sampled_accesses'] <= 65536
        if phase == 'wgrad':
            assert g.k % tk != 0


def test_short_k_output_floor_and_fixed_tile_cannot_be_optimized_away():
    est = estimator('search', tile=[128, 64, 64])
    g = Gemm(implementation='gate', dtype='bf16', output='bf16', phase='dgrad', m=4096, n=3584, k=64)
    row = est.gemm(g)
    assert row['tile'] == [128, 64, 64] and row['reuse'] == [4, 8]
    assert row['service_s'] >= g.m * g.n * 2 / est.bandwidth
    assert row['service_s'] >= row['l2_bytes'] / min(est.compute.noc_Bps, est.compute.l2_Bps)
    assert row['output_path'] == 'fixpipe'
    assert row['cold_waves'] + row['warm_waves'] == row['waves']
    assert row['warm_waves'] > 0


def test_large_and_tiny_geometries_are_bounded_and_not_fit_by_name():
    est = estimator('search', reuse=None)
    for m, n, k in [(1, 9, 17), (10**8 + 13, 10**8, 10**7 + 1)]:
        g = Gemm(implementation='left', dtype='fp8', m=m, n=n, k=k)
        r = est.gemm(g)
        other = est.gemm(g.model_copy(update={'implementation': 'right'}))
        assert r['service_s'] == other['service_s']
        assert r['tile'] == other['tile']
        assert 0 < r['tile_plans'] <= 16 * 16 * 4 * 6 * 3
        assert r['sampled_accesses'] <= 65536
        assert r['wave_templates'] <= 6
        assert r['requested_floor_s'] == 0 and not r['matched']
        assert r['service_s'] >= r['compulsory_bytes'] / est.bandwidth
        if m == 1:
            assert r['cube_occupancy'] == 1 / est.compute.active_cores


def test_schedule_is_opt_in():
    g = Gemm(implementation='projection', dtype='bf16', m=1024, n=2048, k=512)
    assert estimator(None).gemm(g) == estimator('estimate').gemm(g)
    with pytest.raises(ValueError, match='dataflow'):
        OperatorModel(source={}, gemm_schedule='search')
    with pytest.raises(ValueError, match='gemm_schedule'):
        OperatorModel(source={}, gemm_policy='dataflow', gemm_schedule='inferred')
