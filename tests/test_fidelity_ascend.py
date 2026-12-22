"""Chip-to-cluster accounting, evidence boundaries and opt-in behavior."""
import csv
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from supernode_sim.cli import main
from supernode_sim.config import read_data
from supernode_sim.training_fidelity import (
    FidelityStudy, list_npusim_targets, load_fidelity_study, run_case, run_training_fidelity,
)


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'examples/training_fidelity.yaml'
CHIP = BASE.parent / 'npu_sim/ascend-v100.yaml'
CA = CHIP.with_name('ascend-ca.synthetic.yaml')


def scenario():
    data = read_data(BASE)
    data['cards'] = [100000]
    data['models'].pop('20T')
    return data


def cases(data, profile=CHIP):
    return {c['level']: c for c in run_training_fidelity(data, ascend_profile=profile)['cases']}


def test_chip_profile_is_opt_in_and_preserves_traffic_and_capacity():
    data = scenario()
    base, chip = cases(data, None), cases(data)
    assert 'ascend' not in data and 'ascend' not in base['L0']
    assert chip['L0']['resource_bounds_s']['compute'] > base['L0']['resource_bounds_s']['compute']
    assert chip['L0']['resource_bounds_s']['hbm'] > base['L0']['resource_bounds_s']['hbm']
    assert chip['L0']['operator_trace']['limiting_resource'] == 'so'
    for level, c in chip.items():
        metadata = c['ascend']
        assert metadata['active_aic'] == 32 and metadata['clock_hz'] == 1.65e9
        assert metadata['effective_fp8_flops'] == pytest.approx(864e12*.65)
        assert metadata['effective_hbm_Bps'] == pytest.approx(1.6384e12*.8)
        assert c['mfu'] == pytest.approx(c['training_flops_per_step']/c['cards']/864e12/c['step_time_s'])
        for key in ('su_sent_bytes', 'so_sent_bytes', 'hbm_peak_bytes', 'training_flops_per_step'):
            assert c[key] == base[level][key]
        if level != 'L0':
            assert c['comm_by_collective'] == base[level]['comm_by_collective']
            assert c['comm_service_s'] == base[level]['comm_service_s']
            assert c['phase_graph']['adam']['end_s'] == pytest.approx(c['step_time_s'])
            assert c['step_time_s'] == pytest.approx(c['compute_service_s'] + c['comm_exposed_s'])
            assert c['compute_service_s'] != base[level]['compute_service_s']
        if level >= 'L2':
            for probe in c['compute_probes'].values():
                assert probe['stage_diagnostics']['modeled_aic_count'] <= 32
                assert probe['expanded_k_slices'] <= 80
                assert probe['pipeline_cycles']/1.65e9 <= probe['service_s']
                assert probe['required_buffer_bytes']['l0c_bytes'] <= 262144
    data['compute']['active_cores'] = 4
    few = cases(data)
    assert few['L0']['operator_trace']['limiting_resource'] == 'compute'
    assert few['L0']['ascend']['mfu_peak_flops'] == 864e12
    assert all(few[level]['step_time_s'] > chip[level]['step_time_s'] for level in chip)


@pytest.mark.parametrize('changes,threshold', [
    ({'input_buffers': 1}, 'L2'), ({'mte2_bytes_per_cycle': 16}, 'L2'),
    ({'ub_stride_bytes': 512}, 'L3'), ({'l2_sets': 1, 'l2_ways': 1}, 'L3'),
    ({'max_outstanding': 1}, 'L4'), ({'inter_die_Bps': 1e9}, 'L4'),
])
def test_local_constraints_change_only_applicable_levels(changes, threshold):
    data = scenario()
    base = cases(data)
    data['compute'].update(changes)
    changed = cases(data)
    for level, c in changed.items():
        assert c['step_time_s'] > base[level]['step_time_s'] if level >= threshold else (
            c['step_time_s'] == base[level]['step_time_s'])
        assert c['so_sent_bytes'] == base[level]['so_sent_bytes']


def test_sync_tail_and_vector_ports_feed_l4_without_double_counting():
    data = scenario()
    data['ascend'] = read_data(CHIP)
    c = cases(data, None)
    data['ascend'].update(sync_cycles_per_wave=0, tail_fraction=0)
    no_wait = cases(data, None)
    delta = 0.
    for key, p in c['L4']['compute_probes'].items():
        w = no_wait['L4']['compute_probes'][key]
        assert p['sync_cycles'] == 40*p['waves']
        assert p['pipeline_cycles'] - w['pipeline_cycles'] == p['sync_cycles'] + p['tail_cycles']
        delta += (p['sync_cycles'] + p['tail_cycles']) / 1.65e9 * p['equivalent_calls']
    assert c['L4']['compute_service_s'] - no_wait['L4']['compute_service_s'] == pytest.approx(delta)
    assert c['L3']['step_time_s'] == no_wait['L3']['step_time_s']
    data['ascend'].update(matrix_issue_interval_cycles=512, vector={'path': 'simt', 'aiv_per_core': 1})
    slow = cases(data, None)
    assert slow['L4']['sample_metrics']['issue_wait_cycles'] > 0
    assert slow['L4']['step_time_s'] > c['L4']['step_time_s']
    assert slow['L3']['step_time_s'] > c['L3']['step_time_s']


def test_capture_affects_declared_calls_before_overlap_across_multiple_su():
    before = run_training_fidelity(BASE, ascend_profile=CHIP)
    result = run_training_fidelity(BASE, ascend_profile=CA)
    assert len(result['npusim_captures']) == 1
    for orig, c in zip(before['cases'], result['cases']):
        assert c['su_count'] in (100, 200)
        if c['level'] == 'L0' or c['model'] == '20T':
            assert orig == c
            continue
        row, = c['ascend']['comparisons']
        assert row['phase'] == 'forward' and row['evidence_kind'] == 'synthetic'
        assert row['work_fraction'] == pytest.approx(61*210453397504/c['operator_work_per_rank']['dense_and_shared']['flops'])
        assert row['ca_s_per_call'] == .0015
        delta = (.0015 - row['family_proxy_s_per_call']) * 61
        assert c['compute_service_s'] - orig['compute_service_s'] == pytest.approx(delta)
        assert c['step_time_s'] > orig['step_time_s']
        assert c['comm_service_s'] == orig['comm_service_s']
        assert c['operator_work_per_rank'] == orig['operator_work_per_rank']
        assert sum(c['operator_trace']['activity']['totals_s'].values()) == pytest.approx(c['step_time_s'])
        if c['level'] == 'L4':
            assert c['comm_exposed_s'] < orig['comm_exposed_s']
            assert c['energy']['cluster_energy_j_per_step'] > orig['energy']['cluster_energy_j_per_step']
            assert 'AIC_CUBE' in row['pipeline_mean_delta']
            assert 'AIC_MTE2_vs_AIC_CUBE' in row['pipeline_overlap_delta']


def capture_input():
    data = scenario()
    data['ascend'] = read_data(CA)
    k = data['ascend']['kernels'][0]
    k['capture'] = {key: str(CA.parent / name) for key, name in k['capture'].items()}
    return data, k


def test_validation_never_changes_the_schedule_and_transpose_uses_own_probe(tmp_path):
    base = cases(scenario())
    data, kernel = capture_input()
    kernel['policy'] = 'validate'
    kernel['phase'] = 'wgrad'
    implementation = kernel['implementation']
    implementation['inputs'][0]['shape'] = [7168, 2048]
    implementation['inputs'][1]['shape'] = [2048, 7168]
    implementation['outputs'][0]['shape'] = [7168, 7168]
    capture = kernel['capture']
    manifest = read_data(capture['manifest'])
    manifest['target'], = list_npusim_targets(data)
    capture['manifest'] = str(tmp_path/'wgrad.json')
    Path(capture['manifest']).write_text(json.dumps(manifest))
    checked = cases(data, None)
    for level in checked:
        assert checked[level]['step_time_s'] == base[level]['step_time_s']
    row, = checked['L4']['ascend']['comparisons']
    assert row['matmul'] == {'m': 7168, 'n': 7168, 'k': 2048}
    assert row['projected_s_per_call'] != row['family_proxy_s_per_call']
    assert checked['L4']['expansion']['sampled_instructions'] == (
        base['L4']['expansion']['sampled_instructions'] + row['diagnostic_expansion']['sampled_instructions'])


def test_ca_rejects_stale_or_mismatched_impl_and_oversubscription():
    data, kernel = capture_input()
    with pytest.raises(ValueError, match='load_fidelity_study'):
        run_case(FidelityStudy.model_validate(data), '10T', 100000, 'L4')
    loaded = load_fidelity_study(data)
    loaded.ascend.kernels[0].implementation['tiling_key'] = 'changed'
    with pytest.raises(ValueError, match='scope changed'):
        run_case(loaded, '10T', 100000, 'L1')
    kernel['calls_per_rank'] = 2000
    with pytest.raises(ValueError, match='FLOP budget'):
        cases(data, None)
    kernel['calls_per_rank'] = 61
    kernel['phase'] = 'recompute'
    with pytest.raises(ValueError, match='target differs'):
        load_fidelity_study(data)
    kernel['phase'] = 'forward'
    data['ascend']['vector'] = {'path': 'simt'}
    with pytest.raises(ValueError, match='target differs'):
        load_fidelity_study(data)
    kernel['implementation']['op_type'] = 'Add'
    with pytest.raises(ValueError, match='MatMul'):
        load_fidelity_study(data)


def test_biprof_db_recovers_clock_and_rejects_insufficient_aics(tmp_path):
    data, kernel = capture_input()
    capture = kernel['capture']
    report, manifest = read_data(capture['summary']), read_data(capture['manifest'])
    del report['kernel_info']['frequency_ghz']
    path = tmp_path/'kernel.db'
    db = sqlite3.connect(path)
    db.execute('CREATE TABLE KernelInfo(KernelInfoAttr TEXT, KernelInfoVal)')
    db.execute('CREATE TABLE ExecutedInstructions(ExecInstrCoreId, CoreTypeId, ExecInstrTickStart, ExecInstrTickEnd)')
    db.executemany('INSERT INTO KernelInfo VALUES (?, ?)', dict(
        arch='v100', contract_version=7, name='synthetic_q_projection', launch_id=12,
        frequency_ghz=1.65, ai_core_active=32, exec_time_ticks=2475000, instrs_exec_num=320000).items())
    db.executemany('INSERT INTO ExecutedInstructions VALUES (?, ?, 0, 2475000)', [(i, 1) for i in range(32)])
    db.commit()
    db.close()
    capture.update(summary=str(tmp_path/'summary.json'), manifest=str(tmp_path/'manifest.json'), kernel_db=str(path))
    Path(capture['summary']).write_text(json.dumps(report))
    manifest['summary_sha256'] = hashlib.sha256(Path(capture['summary']).read_bytes()).hexdigest()
    manifest['kernel_db'] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), launch_id=12,
                                 expected_core_ids=list(range(32)))
    Path(capture['manifest']).write_text(json.dumps(manifest))
    result = run_training_fidelity(data, ['L1'])
    assert result['npusim_captures'][0]['frequency_source'] == 'kernel_db.KernelInfo.frequency_ghz'
    db = sqlite3.connect(path)
    db.execute('UPDATE ExecutedInstructions SET CoreTypeId=2 WHERE ExecInstrCoreId>0')
    db.commit()
    db.close()
    manifest['kernel_db']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    Path(capture['manifest']).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='physical FP8'):
        load_fidelity_study(data)


def test_cli_export_from_unrelated_cwd_and_target_discovery(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    args = ['training-fidelity', str(BASE), '--ascend-profile', str(CA)]
    assert main([*args, '--list-npusim-targets']) == 0
    assert json.loads(capsys.readouterr().out) == [read_data(CA.with_name('fidelity.manifest.synthetic.json'))['target']]
    assert main([*args, '--levels', 'L4', '-o', str(tmp_path)]) == 0
    with (tmp_path/'ascend_pipelines.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12 and all(float(r['cube_util']) > 0 for r in rows)
    trace = read_data(tmp_path/'timeline.json')['traceEvents']
    assert any(e['args'].get('ca_evidence') == 'synthetic' for e in trace)
    assert any(e['args'].get('tail_cycles', 0) > 0 for e in trace)
