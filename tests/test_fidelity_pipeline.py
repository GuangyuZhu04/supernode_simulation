"""Cross-check compressed wave multiplicities, bounded work and L4 dispatch."""
import json

import pytest

from supernode_sim.fidelity_compute import ComputeSpec
from supernode_sim.fidelity_pipeline import ascend_pipeline
from supernode_sim.tile_pipeline import simulate_tile_pipeline


def device(**changes):
    values = dict(tile_m=8, tile_n=8, tile_k=4, active_cores=2,
                  mte2_bytes_per_cycle=4, mte1_bytes_per_cycle=8, fixpipe_bytes_per_cycle=4)
    return ComputeSpec(**{**values, **changes})


def probe(spec, **kwargs):
    params = dict(m=8, n=32, k=4, cube_ops_per_cycle=4, read_Bps=8e9, write_Bps=8e9,
                  epilogue_cycles=0, level=2, sync_cycles=0, issue_cycles=0, tail_fraction=0)
    return ascend_pipeline(spec, **{**params, **kwargs})


@pytest.mark.parametrize('slots', [1, 2])
@pytest.mark.parametrize('m,n,k,cores', [
    (1, 1, 1, 32), (8, 32, 4, 2), (9, 19, 7, 4), (63, 9, 12, 7),
    (43, 113, 31, 4), (7, 211, 12, 3), (11, 17, 35, 12), (32, 63, 413, 3),
])
def test_aggregated_waves_match_individual_tiles(m, n, k, cores, slots):
    spec = device(input_buffers=slots, active_cores=cores)
    hardware = spec.model_dump(include={
        'clock_hz', 'active_cores', 'mte2_bytes_per_cycle', 'mte1_bytes_per_cycle',
        'fixpipe_bytes_per_cycle', 'l1_bytes', 'l0a_bytes', 'l0b_bytes', 'l0c_bytes', 'l2_Bps'})
    hardware.update(hbm_Bps=8e9, cube_ops_per_cycle=4)
    exact = simulate_tile_pipeline(dict(
        matmul=dict(m=m, n=n, k=k), tile=dict(m=8, n=8, k=4), hardware_name='test',
        hardware=hardware, source='test', dtype='fp8', input_buffers=slots))
    projected = probe(spec, m=m, n=n, k=k)
    assert projected['waves'] == exact['accounting']['waves']
    assert projected['pipeline_cycles'] == exact['pipeline_cycles']
    assert projected['stage_diagnostics'] == exact['stage_diagnostics']
    assert projected['required_buffer_bytes'] == exact['accounting']['required_buffer_bytes']


def test_effective_read_write_limits_and_fp32_capacity():
    # 128 input and 128 output bytes per two-core wave, 8 copy and 128 Cube cycles.
    spec = device(l2_Bps=1)
    timed = probe(spec, read_Bps=1e9, write_Bps=2e9)
    assert timed['pipeline_cycles'] == 2 * (128 + 8 + 128 + 64)
    with pytest.raises(ValueError, match='l0c_bytes'):
        probe(device(l0c_bytes=255))


def test_only_l4_extends_the_last_wave_and_spaces_dispatches():
    spec = device()
    options = dict(issue_cycles=40, sync_cycles=3, tail_fraction=.5)
    for level in (2, 3):
        assert probe(spec, level=level, **options) == probe(spec, level=level)
    result = probe(spec, level=4, **options)
    # The output issues at 120, waits for Cube until 208 and finishes at 224.
    assert result['pipeline_cycles'] == 2 * (224 + 3) + 112
    assert result['issue_wait_cycles'] == 2 * (24 + 32)
    assert result['sync_cycles'] == 6
    assert result['tail_cycles'] == 112
    pipes = result['stage_diagnostics']['pipe_utilization']['pipeline_util_summary']
    assert 'AIC_FIXP' not in pipes
    assert pipes['MODELED_MTE3_OUT']['mean'] == pytest.approx(2 * 16 / result['pipeline_cycles'])
    # If the last issue has not cleared, the next wave has to wait.
    assert probe(spec, level=4, issue_cycles=256)['pipeline_cycles'] == 1024 + 768 + 16


def test_l4_buffer_reuse_waits_without_serializing_independent_engines():
    single, double = (probe(device(input_buffers=b), k=32, level=4, issue_cycles=1) for b in (1, 2))
    assert single['slot_wait_cycles'] > double['slot_wait_cycles']
    assert single['pipeline_cycles'] > double['pipeline_cycles']
    assert double['stage_diagnostics']['pipeline_overlap']['AIC_MTE1_vs_AIC_CUBE'] > 0
    ideal = probe(device(), k=32, level=4, issue_cycles=0)
    assert double['pipeline_cycles'] == ideal['pipeline_cycles']
    assert double['stage_diagnostics'] == ideal['stage_diagnostics']
    # Both slots can be populated before the first Cube has started.
    assert probe(device(), k=8, level=4, issue_cycles=1)['issue_wait_cycles'] == 0
    slow = probe(device(), k=32, level=4, issue_cycles=128)
    assert slow['pipeline_cycles'] > double['pipeline_cycles']
    assert slow['issue_wait_cycles'] > 0


def test_long_k_projection_preserves_alternating_issue_pattern_and_final_slice(monkeypatch):
    spec = device(input_buffers=1, mte2_bytes_per_cycle=64 / 125.5, mte1_bytes_per_cycle=1)
    options = dict(level=4, issue_cycles=63, k=70 * 4 + 1, cube_ops_per_cycle=512 / 133.5)
    compressed = probe(spec, **options)
    monkeypatch.setattr('supernode_sim.fidelity_pipeline._K_WARMUP', 100)
    full = probe(spec, **options)
    assert compressed['expanded_k_slices'] < full['expanded_k_slices'] == 71
    assert compressed['pipeline_cycles'] == full['pipeline_cycles']
    assert compressed['stage_diagnostics'] == full['stage_diagnostics']


def test_large_irregular_shape_keeps_actual_work_bounded():
    result = probe(device(active_cores=10**7), m=10**15 + 1, n=10**12 + 7, k=10**10 + 1,
                   level=4, issue_cycles=3, sync_cycles=40, tail_fraction=.07)
    assert result['sampled_tiles'] <= 5
    assert result['pipeline_k_slices'] == 2
    assert result['expanded_k_slices'] <= 16 * result['sampled_tiles']
    assert result['projected_k_slices_per_wave'] >= 10**10 // 4 - 15
    assert result['sampled_instructions'] == 3 * result['expanded_k_slices'] + result['sampled_tiles']
    assert result['sync_cycles'] == result['waves'] * 40
    assert json.loads(json.dumps(result, allow_nan=False)) == result
