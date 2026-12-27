"""Closed-form scaling, physical work and bounded micromodel checks."""
import json

import pytest

from supernode_sim.fidelity_compute import ComputeSpec, compute_probe
from supernode_sim.tile_pipeline import simulate_tile_pipeline


def probe(level, m=256, n=512, k=256, **settings):
    return compute_probe(ComputeSpec(**settings), level=level, m=m, n=n, k=k,
                         peak_flops=6.5e14, hbm_Bps=3.2e12)


@pytest.mark.parametrize('buffers', [1, 2])
@pytest.mark.parametrize('load_rate', [8, 256])
def test_compressed_k_replay_matches_uniform_waves_including_final_partial_k(buffers, load_rate):
    spec = ComputeSpec(input_buffers=buffers, active_cores=4, mte2_bytes_per_cycle=load_rate)
    shape = dict(m=256, n=512, k=1103)
    hardware = spec.model_dump(include={
        'clock_hz', 'active_cores', 'mte2_bytes_per_cycle', 'mte1_bytes_per_cycle',
        'fixpipe_bytes_per_cycle', 'l1_bytes', 'l0a_bytes', 'l0b_bytes', 'l0c_bytes', 'l2_Bps'})
    hardware.update(hbm_Bps=3.2e12, cube_ops_per_cycle=6.5e14 / spec.clock_hz / spec.active_cores)
    exact = simulate_tile_pipeline(dict(
        matmul=shape, tile=dict(m=128, n=128, k=64), hardware_name='test',
        hardware=hardware, source='test', dtype='fp8', input_buffers=buffers))
    replay = compute_probe(spec, level=2, **shape, peak_flops=6.5e14, hbm_Bps=3.2e12)
    assert replay['waves'] == 2
    assert replay['pipeline_k_slices'] == 2
    assert replay['wave_cycles'] * 2 == exact['pipeline_cycles']
    assert replay['hbm_bytes'] == exact['accounting']['hbm_bytes']


def test_l2_preserves_padding_and_capacity_guard():
    result = probe(2, 129, 33, 65)
    assert result['logical_flops'] == 2 * 129 * 33 * 65
    assert result['executed_flops'] == 2 * 2 * 2 * 128 * 128 * 64
    assert result['hbm_bytes'] == (129 + 2 * 33) * 65 + 129 * 33
    with pytest.raises(ValueError, match='l0c_bytes'):
        probe(2, l0c_bytes=100)
    with pytest.raises(ValueError, match='positive integers'):
        probe(2, True)
    with pytest.raises(ValueError, match='finite'):
        compute_probe(ComputeSpec(), level=2, m=1, n=1, k=1, peak_flops=float('nan'), hbm_Bps=10)


@pytest.mark.parametrize('level', [2, 3, 4])
def test_work_bounds_do_not_grow_with_any_shape_axis(level):
    base = probe(level, 4096, 2048, 2048)
    large = probe(level, 2 ** 28, 2 ** 27, 2 ** 26)
    for key in ('sampled_accesses', 'sampled_tiles', 'pipeline_k_slices', 'sampled_instructions'):
        assert large[key] == base[key]
    assert large['service_s'] >= large['executed_flops'] / 6.5e14
    assert large['service_s'] >= large['hbm_bytes'] / 3.2e12
    assert json.loads(json.dumps(large, allow_nan=False)) == large


def test_cache_reuses_adjacent_panels_and_evicts_under_set_pressure():
    # The whole 2x4 block and all 4 K slices fit in the sample.
    warm = probe(3)
    thrash = probe(3, l2_sets=1, l2_ways=1)
    assert warm['cache']['hit_fraction'] == 1 - (2 + 4) / (2 * 4 * 2)
    assert warm['hbm_bytes'] == (256 + 512) * 256 + 256 * 512
    assert thrash['cache']['hit_fraction'] == 0
    assert thrash['hbm_bytes'] == warm['l2_bytes'] == thrash['l2_bytes']
    tail = probe(3, 1, 1, 1)
    assert tail['hbm_bytes'] == 2 * 128 + 1
    assert tail['l2_bytes'] == 3


def test_same_work_different_ub_strides_and_port_counts():
    aligned = probe(3)
    conflict = probe(3, ub_stride_bytes=512)
    ports = probe(3, ub_stride_bytes=512, ub_read_ports=2)
    assert conflict['vector']['bank_conflict_cycles'] == 128 * 15
    assert ports['vector']['bank_conflict_cycles'] == 128 * 7
    assert aligned['vector']['bank_conflict_cycles'] == 0
    assert aligned['hbm_bytes'] == conflict['hbm_bytes']
    assert aligned['service_s'] < ports['service_s'] < conflict['service_s']
    with pytest.raises(ValueError, match='cache accesses'):
        ComputeSpec(sample_tiles=64, sample_k_slices=32)
    with pytest.raises(ValueError, match='ub_stride_bytes'):
        ComputeSpec(ub_stride_bytes=3)


def test_l4_issue_register_and_outstanding_constraints():
    ref = probe(4)['vector']
    assert ref['instructions'] == 128 * 3
    assert ref['cycles'] == ref['instructions']
    limited = probe(4, max_outstanding=1)['vector']
    assert limited['outstanding_wait_cycles'] == 128 * 3
    assert limited['cycles'] == ref['cycles'] + limited['outstanding_wait_cycles']
    for setting in (dict(register_bytes=512), dict(vector_latency_cycles=18),
                    dict(vector_ii_cycles=10), dict(issue_interval_cycles=3)):
        variant = probe(4, **setting)['vector']
        assert variant['instructions'] == ref['instructions']
        assert variant['cycles'] > ref['cycles']


def test_l4_controller_counts_only_misses_and_bounds_drain():
    ref = probe(4)
    controller = ref['controller']
    assert controller['row_hits'] + controller['row_opens'] == ref['cache']['sampled_misses']
    assert 0 < controller['effective_read_Bps'] <= 3.2e12
    slow = probe(4, row_open_cycles=400)
    assert slow['controller']['effective_read_Bps'] < controller['effective_read_Bps']
    assert slow['service_s'] > ref['service_s']
    noc = probe(4, noc_Bps=1e9)
    assert noc['service_s'] >= noc['l2_bytes'] / 1e9


@pytest.mark.parametrize('level', [3, 4])
@pytest.mark.parametrize('shape,sets,channels,dies', [
    ((256, 512, 256), 16384, 16, 2),
    ((192, 320, 160), 32, 12, 3),  # groups straddle die boundaries
    ((128, 256, 64), 2, 16, 4),    # fewer lanes than dies
    ((129, 255, 65), 13, 12, 3),   # unaligned tail, scalar fallback
])
def test_grouped_lru_and_bank_histories_match_per_line_replay(monkeypatch, level, shape, sets, channels, dies):
    from supernode_sim import fidelity_compute

    settings = dict(l2_sets=sets, l2_ways=2, hbm_channels=channels, dies=dies,
                    active_cores=24, inter_die_Bps=2e12)
    grouped = probe(level, *shape, **settings)
    monkeypatch.setattr(fidelity_compute, '_line_group', lambda *args: 1)
    assert grouped == probe(level, *shape, **settings)
