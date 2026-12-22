"""Cycle, physical work and scoped operator invariants for the GEMM replay."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from supernode_sim.analysis import compile_graph
from supernode_sim.config import Config, KernelTrace, deep_merge, load_config
from supernode_sim.engine import simulate
from supernode_sim.tile_pipeline import operator_document, simulate_tile_pipeline


ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / 'skills/supernode-modeling'
ASSET = SKILL / 'assets/tile-pipeline.synthetic.json'


def workload():
    return json.loads(ASSET.read_text(encoding='utf-8'))


def test_npusim_bf16_reference_shifts_from_shared_to_local_read_limit():
    data = json.loads((SKILL / 'assets/npusim-v100-bf16.tile.json').read_text(encoding='utf-8'))
    double = simulate_tile_pipeline(data)
    single = simulate_tile_pipeline({**data, 'input_buffers': 1})
    # One full wave and one three-core tail. Each K slice loads 32 KiB per AIC.
    starts = [row for row in double['timeline'] if row['stage'] == 'mte2' and row['k_slice'] == 0]
    assert [(s['cores'], s['end_cycle'] - s['start_cycle']) for s in starts] == [(32, 1056), (3, 256)]
    assert double['pipeline_cycles'] == 23072
    assert single['pipeline_cycles'] - double['pipeline_cycles'] == 2 * 15 * 128
    assert double['accounting']['hbm_bytes'] == single['accounting']['hbm_bytes'] == 19496960
    assert double['accounting']['useful_ops'] == 2 * 896 * 640 * 1024
    assert all(d['evidence_kind'] == 'assumed' for d in double['resource_demands'])


def test_overlap_respects_slot_release_and_wave_drain():
    data = workload()
    double = simulate_tile_pipeline(data)
    single = simulate_tile_pipeline({**data, 'input_buffers': 1})
    assert double['pipeline_cycles'] == 2 * (32 + 16 + 4 * 128 + 32)
    assert single['pipeline_cycles'] == 2 * (32 + 4 * (16 + 128) + 32)
    assert double['stage_busy_cycles'] == single['stage_busy_cycles']
    assert double['dependency_floor_s'] == pytest.approx(1184 / 125e6)
    assert double['timeline_truncated'] is False
    for replay, slots in [(single, 1), (double, 2)]:
        stages = {(s['wave'], s['k_slice'], s['stage']): s for s in replay['timeline']}
        for k in range(slots, 4):
            assert stages[0, k, 'mte2']['start_cycle'] >= stages[0, k - slots, 'mte1']['end_cycle']
            assert stages[0, k, 'mte1']['start_cycle'] >= stages[0, k - slots, 'cube']['end_cycle']
        assert stages[1, 0, 'mte2']['start_cycle'] == stages[0, None, 'fixpipe']['end_cycle']


@pytest.mark.parametrize('buffers', [1, 2])
@pytest.mark.parametrize('cores,k,cube_rate', [(10, 3, 4), (4, 23, 4), (4, 99, 64)])
def test_stage_diagnostics_match_per_core_cycle_sets(monkeypatch, buffers, cores, k, cube_rate):
    data = workload()
    data.update(matmul={'m': 9, 'n': 17, 'k': k}, input_buffers=buffers, epilogue_cycles_per_tile=11)
    data['hardware'].update(active_cores=cores, cube_ops_per_cycle=cube_rate)
    result = simulate_tile_pipeline(data)
    diag = result['stage_diagnostics']
    assert diag['basis'] == 'lockstep_wave_estimate'
    assert diag['modeled_aic_count'] == min(6, cores)
    assert result['timeline_truncated'] == (k == 99)

    # Brute force every (core, cycle) pair from an uncapped trace.
    monkeypatch.setattr('supernode_sim.tile_pipeline._TIMELINE_LIMIT', 1000)
    full = simulate_tile_pipeline(data)
    assert not full['timeline_truncated']
    assert full['stage_diagnostics'] == diag
    names = {'mte2': 'AIC_MTE2', 'mte1': 'AIC_MTE1', 'cube': 'AIC_CUBE', 'fixpipe': 'AIC_FIXP'}
    occupied = {stage: set() for stage in names}
    for row in full['timeline']:
        if row['stage'] in occupied:
            occupied[row['stage']].update(
                (core, cycle) for core in range(row['cores'])
                for cycle in range(row['start_cycle'], row['end_cycle'])
            )
    capacity = min(6, cores) * full['pipeline_cycles']
    util = diag['pipe_utilization']['pipeline_util_summary']
    cube = occupied['cube']
    for stage, pipe in names.items():
        busy = occupied[stage]
        assert util[pipe]['mean'] == pytest.approx(len(busy) / capacity)
        if stage != 'cube':
            expected = len(busy & cube) / len(busy | cube)
            assert diag['pipeline_overlap'][f'{pipe}_vs_AIC_CUBE'] == pytest.approx(expected)


def test_tail_padding_and_partial_wave_do_not_inflate_hbm_or_logical_work():
    data = workload()
    data.update(matmul={'m': 9, 'n': 17, 'k': 5}, epilogue_cycles_per_tile=11)
    data['hardware']['active_cores'] = 4
    result = simulate_tile_pipeline(data)
    accounting = result['accounting']
    assert accounting['executed_ops'] == 6 * 2 * (2 * 8 * 8 * 4)
    assert accounting['hbm_read_bytes'] == 2 * (9 * 5 * 3 + 17 * 5 * 2)
    assert accounting['hbm_write_bytes'] == 2 * 9 * 17
    assert accounting['mte1_bytes'] == 6 * 2 * (8 + 8) * 4 * 2
    assert result['timeline'][-1]['cores'] == 2
    assert result['stage_busy_cycles']['epilogue'] == 2 * 11
    op = operator_document(result, kernel='gemm', trace_id='tail')['operations'][0]
    assert op['memory_bytes'] == accounting['hbm_read_bytes'] + accounting['hbm_write_bytes']
    assert op['flops'] == 2 * 9 * 17 * 5
    assert op['implementation']['tile_pipeline'] == data
    assert all(d['service_s'] <= op['dependency_floor_s'] for d in op['resource_demands'])


@pytest.mark.parametrize('limit', ['hbm_Bps', 'l2_Bps'])
def test_shared_memory_bandwidth_limits_all_cores_and_keeps_total_bytes(limit):
    data = workload()
    data['hardware'][limit] = data['hardware']['clock_hz']  # one byte/cycle for the chip
    for cores in (1, 2, 4):
        data['hardware']['active_cores'] = cores
        replay = simulate_tile_pipeline(data)
        assert replay['stage_busy_cycles']['mte2'] == 2048
        assert replay['stage_busy_cycles']['fixpipe'] == 512
        assert replay['dependency_floor_s'] >= 2560 / data['hardware'][limit]


@pytest.mark.parametrize('field', ['l1_bytes', 'l0a_bytes', 'l0b_bytes', 'l0c_bytes'])
def test_rejects_infeasible_on_chip_allocations(field):
    data = workload()
    data['hardware'][field] = simulate_tile_pipeline(data)['accounting']['required_buffer_bytes'][field] - 1
    with pytest.raises(ValueError, match=field):
        simulate_tile_pipeline(data)


@pytest.mark.parametrize('field,bad', [('clock_hz', float('inf')), ('hbm_Bps', 0),
                                        ('active_cores', True), ('cube_ops_per_cycle', -1)])
def test_rejects_invalid_hardware(field, bad):
    data = workload()
    data['hardware'][field] = bad
    with pytest.raises(ValueError, match=field):
        simulate_tile_pipeline(data)


def test_summary_is_complete_even_if_timeline_is_capped():
    data = workload()
    data['matmul']['n'] *= 10
    result = simulate_tile_pipeline(data)
    assert result['timeline_truncated']
    assert result['pipeline_cycles'] == 11840
    data['matmul']['n'] = 10**10
    with pytest.raises(ValueError, match='exceeds'):
        simulate_tile_pipeline(data)


def test_cli_output_binds_with_correct_scope_and_affects_real_training_trace(tmp_path):
    ops = tmp_path / 'operators.json'
    script = SKILL / 'scripts/build_tile_pipeline.py'
    scenario = ROOT / 'examples/features/synthetic-training.yaml'
    report = subprocess.run([
        sys.executable, str(script), str(ASSET), '--operators-output', str(ops),
        '--kernel', 'output.gemm', '--trace-id', 'synthetic-output',
    ], check=True, capture_output=True, text=True)
    built = subprocess.run([
        sys.executable, str(SKILL / 'scripts/build_operator_trace.py'), str(scenario),
        '--event-id', 'train.s0.p0.forward.m0.l0.npu0.Output', '--operators', str(ops),
    ], check=True, capture_output=True, text=True)
    overlay = json.loads(built.stdout)
    assert overlay['source']['status'] == 'assumed'
    trace = overlay['hardware']['kernel_traces']['output'][0]
    for change in ({'dtype': 'fp32'}, {'hardware_name': 'different'}):
        with pytest.raises(ValueError, match='tile_pipeline'):
            KernelTrace.model_validate({**trace, **change})
    base = load_config(scenario)
    graph = compile_graph(Config.model_validate(deep_merge(base.model_dump(), {'hardware': overlay['hardware']})))
    original = simulate(compile_graph(base))
    result = simulate(graph)
    assert result['status'] == 'feasible'
    assert graph.metadata['operator_trace']['matched_events'] == 1
    assert result['resource_work']['npu0.hbm'] == original['resource_work']['npu0.hbm'] + 512
    assert result['resource_work']['npu0.compute'] == original['resource_work']['npu0.compute']
    row = next(row for row in result['trace'] if row['metadata'].get('kernel') == 'output.gemm')
    assert row['end_s'] - row['start_s'] == pytest.approx(json.loads(report.stdout)['dependency_floor_s'])
