"""The retained trace is a sample, the recovery work totals cover the full window."""
import json
from pathlib import Path

from supernode_sim.analysis import run
from supernode_sim.config import load_config
from supernode_sim.recovery_report import write_recovery_events
from supernode_sim.report import markdown_report, write_report
from tests.test_report_export import artifact_directory, csv_rows


def recovery_result():
    example = Path(__file__).resolve().parents[1] / 'examples' / 'training_reliability_atlas950.yaml'
    result = run(load_config(example))
    case = result['training_reliability']['cases'][0]
    work = dict(npu_flops=0, hbm_bytes=512, host_dram_bytes=512, network_payload_bytes=0,
                network_physical_bytes=0, h2d_bytes=512, d2h_bytes=0)
    event = dict(trial=0, incident=0, attempt=1, step=2, phase='restore', event='load,card',
                 start_s=0.1, end_s=0.10002, duration_s=2e-5, progress=0.5, interrupted=True,
                 src='cpu0', dst='npu0', path=['cpu0>npu0:H2D'], **work)
    case['operator_recovery'] = dict(events=[event], truncated=True, event_count=2)
    phases = {'restore': dict(work, duration_s=2e-5),
              'discarded': dict(work, duration_s=1e-6, npu_flops=1234567, h2d_bytes=0, host_dram_bytes=0)}
    case['trials'][0].update(completed=False, operator_recovery={
        'by_phase': phases, 'extra_work': dict(work, npu_flops=1234567, hbm_bytes=1024)})
    return result


def test_recovery_latency_uses_elapsed_times_and_separates_partial_missing_and_zero_values():
    result = recovery_result()
    case, = result['training_reliability']['cases']
    case['trials'][0]['global_stall_s'] = 0
    case['first_trial_incidents'] = [
        dict(fault='card|loss', at_s=2, control_plane_s=5e-6, data_plane_s=15e-6,
             recovery_overlap_s=2e-6, recovery_total_s=18e-6,
             training_runnable_at_s=2, first_commit_at_s=2.00006),
        dict(fault='redo', at_s=3, control_plane_s=0, data_plane_s=None,
             recovery_overlap_s=None, recovery_total_s=None, training_runnable_at_s=None, first_commit_at_s=None),
        dict(fault='slow', at_s=4, training_runnable_at_s=4, first_commit_at_s=4.5)]
    operator = markdown_report(result)
    assert r'| 1 | card\|loss | 2 | 5 | 15 | 2 | 18 | 0 | 60 |' in operator
    assert '| 2 | redo | 3 | 0 | 未观测 | 未观测 | 未观测 | 未观测 | 未观测 |' in operator
    assert '| 3 | slow | 4 | — | — | — | — | 0 | 500,000 |' in operator
    assert '作业全停时间按停顿区间并集统计，共 0 μs' in operator
    del case['operator_recovery']
    step = markdown_report(result)
    assert '| 3 | slow | 4 | — | — | — | — | 0 | 0.5 |' in step
    assert '控制面与数据面恢复时延' in step and '算子级故障恢复' not in step


def test_control_detail_uses_original_indices_and_planned_durations_even_when_recovery_is_censored():
    result = recovery_result()
    case, = result['training_reliability']['cases']
    events = case['first_trial_incidents'] = [dict(at_s=i, fault='fault') for i in range(11)]
    events[10]['control_detail'] = dict(participants=4096)
    assert '控制面阶段明细' not in markdown_report(result)
    events[1].update(control_plane_s=None, recovery_total_s=None, control_detail=dict(
        detection_s=0.001, queue_s=0, dispatch_s=2e-6, membership_s=1.25e-6, launch_s=None,
        rebuild_s=5e-6, participants=2048, launch_waves=0, group_count=3))
    md = markdown_report(result)
    assert '控制面阶段明细（计划耗时 / μs）' in md
    assert '| 2 | 1,000 | 0 | 2 | — | 1.25 | — | 5 | 2,048 | 0 | 3 |' in md
    assert '| 2 | fault | 1 | 未观测 | — | — | 未观测 |' in md
    assert '| 11 |' not in md
    del case['operator_recovery']
    md = markdown_report(result)
    assert '控制面阶段明细（计划耗时 / s）' in md
    assert '| 2 | 0.001 | 0 | 2e-06 | — | 1.25e-06 | — | 5e-06 | 2,048 | 0 | 3 |' in md


def test_hccl_report_separates_plans_from_observed_stage_completions():
    result = recovery_result()
    case, = result['training_reliability']['cases']
    events = case['first_trial_incidents'] = [dict(at_s=i, fault='loss') for i in range(11)]
    plan = dict(path='rank_table_snapshot', world_size=2048, recovering_ranks=2048, subcomm_count=3,
                transport_pairs=4096, max_subcomms=2, max_peers=4, transport_batches=8, stages=[
        dict(name='snapshot_parse', duration_s=2e-6, completed_at_s=1.000006),
        dict(name='wait_ready', duration_s=3e-6, completed_at_s=None)])
    events[10]['control_detail'] = dict(hccl=plan)
    assert 'HCCL 通信域重建' not in markdown_report(result)
    events[1]['control_detail'] = dict(hccl=plan, rebuild_s=5e-6)
    events[2]['control_detail'] = dict(hccl=dict(path='subcomm', world_size=0, subcomm_count=1, transport_pairs=1,
        stages=[dict(name='subcomm_init', duration_s=0, completed_at_s=2)]), rebuild_s=0)
    md = markdown_report(result)
    assert '| 2 | 从快照恢复 | 2,048 | 2,048 | 3 | 4,096 | 2 | 4 | 8 |' in md
    assert '| 2 | 解析快照 | 2 | 6 |' in md
    assert '| 2 | 等待通信域就绪 | 3 | 未观测 |' in md
    assert '| 3 | 复用全局域切分子域 | 0 | — | 1 | 1 | — | — |' in md
    assert '| 3 | 重建子域 | 0 | 0 |' in md
    assert '| 11 |' not in md
    del case['operator_recovery']
    assert '| 2 | 解析快照 | 2e-06 | 6e-06 |' in markdown_report(result)


def test_first_trial_phase_counts_survive_event_limit_and_end_of_window():
    result = recovery_result()
    md = markdown_report(result)
    assert '硬故障额外工作量** | — | 1,234,567 | 1,024 | 512' in md
    assert '状态读回 | 20 | 0 | 512' in md
    assert '成功重放 |' not in md
    assert '明细已截断，仅保留前 1 条' in md
    assert '观测窗口内未完成训练' in md
    assert '(training_recovery_events.csv)' in md


def test_recovery_event_csv_round_trip_and_stale_artifact_cleanup():
    result = recovery_result()
    study = result['training_reliability']
    case = study['cases'][0]
    trace = case['operator_recovery']
    with artifact_directory() as directory:
        path = directory / 'training_recovery_events.csv'
        write_recovery_events(study, directory)
        row, = csv_rows(path)
        assert 'route_stage' not in row and 'bucket_stage' not in row and 'replica_stage' not in row
        assert json.loads(row['path']) == trace['events'][0]['path'] == ['cpu0>npu0:H2D']
        assert row['event'] == 'load,card' and row['interrupted'] == 'True'
        assert float(row['progress']) == 0.5 and float(row['duration_s']) == 2e-5
        trace['events'] = []
        write_recovery_events(study, directory)
        assert csv_rows(path) == [] and path.read_text(encoding='utf-8-sig').startswith('trial,incident,')
        del case['operator_recovery']
        write_recovery_events(study, directory)
        assert not path.exists()
        path.write_text('old trace', encoding='utf-8')
        del result['training_reliability']
        write_report(result, directory)
        assert not path.exists()


def test_reroute_export_preserves_ack_offsets_and_signed_link_delta_when_trace_is_truncated():
    result = recovery_result()
    case = result['training_reliability']['cases'][0]
    recovery = case['trials'][0]['operator_recovery']
    delta = dict.fromkeys(recovery['extra_work'], 0)
    delta.update(hbm_bytes=128, network_payload_bytes=64, network_physical_bytes=-512)
    links = {f'normal-{i}': i for i in range(10)}
    links['backup|relay'] = 2048
    recovery['network_recovery'] = dict(interrupted_flows=1, rerouted_flows=2, rerouted_payload_bytes=1536,
                                        retransmitted_bytes=64, retained_work_delta=delta, link_bytes=links)
    trace = case['operator_recovery']
    event = trace['events'][0]
    trace['events'].append(dict(event, phase='disrupted', event='send', path=['backup|relay'],
                                route_stage='retry', route_fault='link_loss', payload_offset_bytes=1024,
                                acknowledged_bytes=1024, retransmitted_bytes=64, reroute_wait_s=2e-6))
    trace['event_count'] = 100
    with artifact_directory() as directory:
        write_report(result, directory)
        first, retry = csv_rows(directory / 'training_recovery_events.csv')
        assert first['route_stage'] == ''
        assert retry['route_stage'] == 'retry' and retry['route_fault'] == 'link_loss'
        assert retry['acknowledged_bytes'] == retry['payload_offset_bytes'] == '1024'
        assert retry['retransmitted_bytes'] == '64' and float(retry['reroute_wait_s']) == 2e-6
        md = (directory / 'report.md').read_text(encoding='utf-8')
        assert '保留步改道净增量** | — | 0 | 128 | 0 | 64 | -512 | 0 | 0 |' in md
        assert '| 1 | 2 | 1,536 | 64 |' in md
        assert md.index(r'| backup\|relay | 2,048 |') < md.index('| normal-9 | 9 |')
        assert '| normal-0 |' not in md and '明细已截断' in md


def test_bucket_report_distinguishes_protection_from_retained_retry_and_observed_milestones():
    result = recovery_result()
    case = result['training_reliability']['cases'][0]
    stats = case['trials'][0]['operator_recovery']
    delta = dict.fromkeys(stats['extra_work'], 0)
    delta.update(hbm_bytes=2048, network_payload_bytes=512, network_physical_bytes=1024)
    stats['by_phase']['bucket_retry'] = dict(delta, duration_s=55e-6, npu_flops=8000)
    stats['bucket_recovery'] = dict(unprotected_step_s=45e-6, protected_step_s=45.1e-6,
        snapshot_bytes_per_step=1116672, peak_snapshot_bytes_per_rank=139648,
        retry_count=2, committed_retries=1, fallback_count=1, overlap_compute_s=3.5e-6,
        snapshot_bytes=2233344, restore_bytes=512, aborted_payload_bytes=512, retry_payload_bytes=4096,
        retained_work_delta=delta)
    case['first_trial_incidents'] = [dict(fault='slow', at_s=0),
        dict(fault='glitch', at_s=1e-6, gradient_bucket='l1|g1', bucket_restored_at_s=3e-6,
             bucket_commit_at_s=7e-6),
        dict(fault='glitch', at_s=8e-6, gradient_bucket='l0', bucket_commit_at_s=None),
        dict(fault='glitch', at_s=9e-6, fallback_reason='no_active_bucket')]
    rows = case['operator_recovery']['events']
    rows.append(dict(rows[0], phase='bucket_retry', gradient_bucket='l1|g1', bucket_stage='retry',
                     bucket_generation=1, bucket_bytes=139648, layer=1, rank='npu0', route_stage='alternate'))
    md = markdown_report(result)
    assert '| 完成局部重试的整步 | 55 | 8,000 |' in md
    assert '保留步梯度桶净增量** | — | 0 | 2,048 | 0 | 512 | 1,024 | 0 | 0 |' in md
    assert '| 45 | 45.1 | 0.1 | 1,116,672 | 139,648 |' in md
    assert '| 2 | 1 | 1 | 3.5 |' in md and '| 2,233,344 | 512 | 512 | 4,096 |' in md
    assert r'| 2 | l1\|g1 | 2 | 6 | — |' in md
    assert '| 3 | l0 | 未观测 | 未观测 | — |' in md and 'no_active_bucket' in md
    with artifact_directory() as directory:
        write_recovery_events(result['training_reliability'], directory)
        path = directory / 'training_recovery_events.csv'
        normal, retry = csv_rows(path)
        assert 'route_stage' not in normal and normal['gradient_bucket'] == normal['bucket_stage'] == ''
        assert [retry[k] for k in ('gradient_bucket', 'bucket_stage', 'bucket_generation', 'bucket_bytes',
                                    'layer', 'rank')] == ['l1|g1', 'retry', '1', '139648', '1', 'npu0']
        stats['network_recovery'] = {}
        write_recovery_events(result['training_reliability'], directory)
        _, combined = csv_rows(path)
        assert combined['bucket_stage'] == 'retry' and combined['route_stage'] == 'alternate'


def test_replica_report_preserves_different_sources_and_separates_protection_and_local_work():
    result = recovery_result()
    case = result['training_reliability']['cases'][0]
    stats = case['trials'][0]['operator_recovery']
    delta = dict.fromkeys(stats['extra_work'], 0)
    delta.update(npu_flops=4000, network_payload_bytes=9000)
    stats['by_phase']['replica_restore'] = dict(delta, duration_s=6e-6, npu_flops=0)
    stats['by_phase']['expert_replay'] = dict(delta, duration_s=80e-6, npu_flops=12000)
    replica = stats['replica_recovery'] = dict(unprotected_step_s=55e-6, protected_step_s=60e-6,
        mirror_bytes_per_step=8192, peak_mirror_bytes_per_rank=2048,
        peer_restarts=1, host_fallbacks=1, expert_replays=1, mirror_bytes=16384,
        dense_state_bytes=12000, expert_state_bytes=20000, weight_bytes=4000, optimizer_bytes=28000,
        context_return_bytes=1024, aborted_flops=4000, replayed_flops=6000, retained_work_delta=delta)
    case['first_trial_incidents'] = [
        dict(fault='slow', effect='bandwidth_degraded', at_s=0),
        dict(fault='loss', effect='replica_restart', at_s=1e-6, target=0,
             donors={'dense': 5, 'expert': 4}, state_loaded_at_s=7e-6),
        dict(fault='moe', effect='expert_replay', at_s=2e-6, target=1, donors={'dense': 0, 'expert': 3},
             state_loaded_at_s=8e-6, expert_done_at_s=5e-6, rejoined_at_s=None),
        dict(fault='lost_copy', effect='process_restart', at_s=9e-6, target=2, fallback_reason='no|peer')]
    md = markdown_report(result)
    assert '| 独立副本迁移 | 6 | 0 |' in md and '| 含专家补算的整步 | 80 | 12,000 |' in md
    assert '保留步专家恢复净增量** | — | 4,000 | 0 | 0 | 9,000 |' in md
    assert '| 12,000 | 20,000 | 4,000 | 28,000 |' in md
    assert '| 55 | 60 | 5 | 8,192 | 2,048 |' in md
    assert '| 16,384 | 1,024 | 4,000 | 6,000 |' in md
    assert '| 2 | 0 | 副本迁移 | 5 | 4 | 6 | — | — | — |' in md
    assert '| 3 | 1 | 专家补算 | 0 | 3 | 6 | 3 | 未观测 | — |' in md
    assert r'| 4 | 2 | Host 读回 | — | — | 未观测 | — | — | no\|peer |' in md
    replica.update(mirror_bytes_per_step=0, expert_replays=0)
    md = markdown_report(result)
    assert '无镜像步时' not in md and '保留步专家恢复净增量' not in md


def test_replica_event_csv_handles_shared_bucket_columns_and_optional_source():
    result = recovery_result()
    study = result['training_reliability']
    case, = study['cases']
    stats = case['trials'][0]['operator_recovery']
    stats.update(replica_recovery={}, bucket_recovery={}, network_recovery={})
    events = case['operator_recovery']['events']
    events.append(dict(events[0], replica_stage='state_copy', rank='npu0', src='npu4', state_family='expert',
                       weight_bytes=1024, optimizer_bytes=6144))
    events.append(dict(events[0], replica_stage='expert_recompute', rank='npu0', donor='npu4', layer=0,
                       expert_input_bytes=8192))
    with artifact_directory() as directory:
        write_recovery_events(study, directory)
        path = directory / 'training_recovery_events.csv'
        columns = path.read_text(encoding='utf-8-sig').splitlines()[0].split(',')
        assert len(columns) == len(set(columns))
        normal, state, compute = csv_rows(path)
        assert normal['replica_stage'] == normal['bucket_stage'] == normal['route_stage'] == ''
        assert state['state_family'] == 'expert' and state['donor'] == 'npu4'
        assert state['weight_bytes'] == '1024' and state['optimizer_bytes'] == '6144'
        assert compute['rank'] == 'npu0' and compute['layer'] == '0' and compute['donor'] == 'npu4'
        assert compute['expert_input_bytes'] == '8192'
