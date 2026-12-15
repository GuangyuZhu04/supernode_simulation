"""Behavior of protected DP gradient buckets through the native training entry point."""
from pathlib import Path

import pytest

from supernode_sim.analysis import run
from supernode_sim.config import read_data


EXAMPLE = Path(__file__).resolve().parents[1] / 'examples' / 'training_reliability_buckets.yaml'
TOKENS = 16_384
L1, L0 = 139_648, 139_520  # unsharded FP16 gradients per rank
SNAPSHOT = 4 * (L1 + L0)
FAULT = 32.3e-6
RECOVER = 2e-6  # 0.5 us detection + 1 us repair + 0.5 us rebuild
PROTECTED = 45.206915028e-6
UNPROTECTED = 45.10852778666665e-6
# Three completed ReduceScatter rounds, then four concurrent AllGather sends
# at 100 GB/s each after a 1 us startup on four different directed links.
PARTIAL = (FAULT - 31.11371874e-6 - 1e-6) * 100e9
ABORTED = 3 * L1 + 4 * PARTIAL


def scenario(*, at=FAULT, whole_step=False, horizon=.01, limit=20000, interrupt=None, again=None, steps=1):
    data = read_data(EXAMPLE)
    pretrain = data['workload']['training']['pretrain']
    pretrain['dataset_tokens'] = steps * TOKENS
    campaign = pretrain['reliability']
    campaign['horizon_s'] = horizon
    campaign['operator_recovery']['max_trace_events'] = limit
    campaign['trace'] = [] if at is None else [dict(fault='glitch', at_s=at, target=0)]
    actions = campaign['policy']['actions']
    if whole_step:
        actions['glitch'] = dict(kind='step_retry', rollback_s=.5e-6)
    if interrupt is not None:
        campaign['faults']['interrupt'] = dict(scope='card', repair_s=0)
        actions['interrupt'] = dict(kind='step_retry')
        campaign['trace'].append(dict(fault='interrupt', at_s=interrupt, target=3))
    if again is not None:
        campaign['trace'].append(dict(fault='glitch', at_s=again, target=1))
    case, = run(data)['training_reliability']['cases']
    trial, = case['trials']
    return trial, case['first_trial_incidents'], case['operator_recovery']


def stage(trace, name):
    return [r for r in trace['events'] if r.get('bucket_stage') == name]


def check_trace(trial, trace):
    """Every training step in these one-step cases is listed, even if retried."""
    assert not trace['truncated'] and trace['event_count'] == len(trace['events'])
    for key, actual in trial['operator_recovery']['observed_work'].items():
        assert sum(r[key] for r in trace['events']) == pytest.approx(actual), key


def test_snapshot_cost_is_in_the_healthy_baseline_and_releases_between_layers():
    trial, incidents, _ = scenario(at=None)
    plain, _, _ = scenario(at=None, whole_step=True)
    ledger = trial['operator_recovery']
    buckets = ledger['bucket_recovery']
    assert incidents == []
    assert trial['wall_s'] == pytest.approx(PROTECTED)
    assert plain['wall_s'] == pytest.approx(UNPROTECTED)
    assert buckets['unprotected_step_s'] == pytest.approx(plain['wall_s'])
    assert buckets['protected_step_s'] == pytest.approx(PROTECTED)
    assert ledger['baseline_wall_s'] == pytest.approx(PROTECTED)
    assert ledger['extra_wall_s'] == 0
    assert buckets['snapshot_bytes_per_step'] == buckets['snapshot_bytes'] == SNAPSHOT
    assert buckets['peak_snapshot_bytes_per_rank'] == L1
    assert buckets['retry_count'] == buckets['fallback_count'] == buckets['restore_bytes'] == 0
    assert not any(buckets['retained_work_delta'].values())
    for key, baseline in plain['operator_recovery']['observed_work'].items():
        delta = 2 * SNAPSHOT if key == 'hbm_bytes' else 0
        assert ledger['observed_work'][key] == pytest.approx(baseline + delta)


def test_only_the_interrupted_ring_restarts_and_backward_continues():
    trial, (incident,), trace = scenario()
    ledger = trial['operator_recovery']
    buckets = ledger['bucket_recovery']
    assert trial['completed'] and trial['net_tokens'] == TOKENS
    assert trial['global_stall_s'] == trial['rollback_tokens'] == 0
    assert incident['effect'] == 'gradient_bucket_retry'
    assert incident['first_commit_at_s'] == pytest.approx(trial['wall_s'])
    assert incident['bucket_restored_at_s'] >= FAULT + RECOVER
    assert incident['bucket_restored_at_s'] < incident['bucket_commit_at_s'] < trial['wall_s']
    assert buckets['retry_count'] == buckets['committed_retries'] == 1
    assert buckets['fallback_count'] == 0
    assert buckets['snapshot_bytes'] == SNAPSHOT
    assert buckets['restore_bytes'] == 4 * L1
    assert buckets['aborted_payload_bytes'] == pytest.approx(ABORTED)
    assert buckets['retry_payload_bytes'] == 6 * L1
    assert buckets['overlap_compute_s'] > 0
    assert ledger['by_phase']['bucket_retry']['duration_s'] == pytest.approx(trial['wall_s'])
    snapshot = stage(trace, 'snapshot')
    aborted, restore, retry = (stage(trace, s) for s in ('aborted', 'restore', 'retry'))
    assert len(snapshot) == 8 and sum(r['hbm_bytes'] for r in snapshot) == 2 * SNAPSHOT
    assert len(restore) == 4 and len({r['rank'] for r in restore}) == 4
    assert len(retry) == 24 and len(stage(trace, 'reduce')) == 24
    assert {r['layer'] for r in stage(trace, 'reduce')} == {0}
    assert {r['layer'] for r in aborted + restore + retry} == {1}
    assert len({r['gradient_bucket'] for r in aborted + restore + retry}) == 1
    assert {r['bucket_generation'] for r in aborted} == {0}
    assert {r['bucket_generation'] for r in retry} == {1}
    assert max(r['end_s'] for r in restore) == pytest.approx(incident['bucket_restored_at_s'])
    assert min(r['start_s'] for r in retry) >= max(r['end_s'] for r in restore)
    assert max(r['end_s'] for r in retry) == pytest.approx(incident['bucket_commit_at_s'])
    assert sorted(r['layer'] for r in stage(trace, 'commit')) == [0, 1]
    assert len(aborted) == 16
    partial = [r for r in aborted if r['interrupted']]
    assert len(partial) == 4
    for row in partial:
        assert row['end_s'] == pytest.approx(FAULT)
        assert row['network_payload_bytes'] == pytest.approx(PARTIAL)
        assert row['progress'] == pytest.approx(PARTIAL / (L1 / 4))
    # Each rank's next-layer attention kernel crosses the failure uninterrupted.
    kernels = [r for r in trace['events'] if r['npu_flops'] and r['start_s'] < FAULT < r['end_s']]
    assert len(kernels) == 4
    assert all(not r['interrupted'] and 'GQA' in r['event'] for r in kernels)
    check_trace(trial, trace)


def test_net_work_excludes_the_useful_reduction_and_the_routine_snapshot():
    trial, _, _ = scenario()
    baseline, _, _ = scenario(at=None)
    full, _, _ = scenario(whole_step=True)
    ledger = trial['operator_recovery']
    delta = ledger['bucket_recovery']['retained_work_delta']
    assert delta == pytest.approx(dict(
        npu_flops=0, hbm_bytes=2 * (ABORTED + 4 * L1), host_dram_bytes=0,
        network_payload_bytes=ABORTED, network_physical_bytes=ABORTED, h2d_bytes=0, d2h_bytes=0))
    assert not any(ledger['extra_work'].values())
    for key, work in baseline['operator_recovery']['observed_work'].items():
        assert ledger['observed_work'][key] == pytest.approx(work + delta[key])
    assert full['wall_s'] == pytest.approx(FAULT + RECOVER + UNPROTECTED)
    assert full['operator_recovery']['extra_work']['npu_flops'] > 0
    assert PROTECTED < trial['wall_s'] < full['wall_s']


def test_failure_before_any_bucket_has_a_snapshot_falls_back_to_full_step():
    trial, (incident,), _ = scenario(at=1e-6)
    buckets = trial['operator_recovery']['bucket_recovery']
    assert incident['effect'] == 'step_retry' and incident['fallback_reason']
    assert buckets['retry_count'] == 0 and buckets['fallback_count'] == 1
    assert buckets['restore_bytes'] == buckets['retry_payload_bytes'] == 0
    assert trial['operator_recovery']['extra_work']['npu_flops'] > 0
    assert trial['global_stall_s'] > 0 and trial['net_tokens'] == TOKENS


@pytest.mark.parametrize('limit', [0, 3])
def test_bucket_counters_are_independent_of_trace_budget(limit):
    trial, incidents, trace = scenario()
    short, short_incidents, clipped = scenario(limit=limit)
    assert short == trial and short_incidents == incidents
    assert clipped['truncated'] and clipped['event_count'] == trace['event_count']
    assert clipped['events'] == trace['events'][:limit]


def test_horizon_in_control_wait_does_not_charge_future_restore_or_retry():
    horizon = FAULT + .7e-6
    trial, (incident,), trace = scenario(horizon=horizon)
    buckets = trial['operator_recovery']['bucket_recovery']
    assert not trial['completed'] and trial['net_tokens'] == 0
    assert trial['wall_s'] == pytest.approx(horizon)
    assert incident['bucket_restored_at_s'] is None and incident['bucket_commit_at_s'] is None
    assert incident['first_commit_at_s'] is None and buckets['committed_retries'] == 0
    assert buckets['aborted_payload_bytes'] == pytest.approx(ABORTED)
    assert buckets['snapshot_bytes'] == 4 * L1 and buckets['restore_bytes'] == 0
    assert buckets['retry_payload_bytes'] == 0
    assert not any(buckets['retained_work_delta'].values())
    assert not stage(trace, 'restore') and not stage(trace, 'retry')
    assert max(r['end_s'] for r in trace['events']) == pytest.approx(horizon)
    check_trace(trial, trace)


def test_full_step_interruption_during_bucket_retry_charges_lost_attempt_only_once():
    trial, (first, second), trace = scenario(interrupt=35.6e-6)
    ledger = trial['operator_recovery']
    buckets = ledger['bucket_recovery']
    assert first['bucket_restored_at_s'] is not None and first['bucket_commit_at_s'] is None
    assert first['first_commit_at_s'] == second['first_commit_at_s'] == pytest.approx(trial['wall_s'])
    assert trial['net_tokens'] == TOKENS
    assert 0 < buckets['retry_payload_bytes'] < 6 * L1
    assert buckets['committed_retries'] == 0
    assert not any(buckets['retained_work_delta'].values())
    assert all(r['phase'] == 'discarded' for r in stage(trace, 'retry'))
    for key, work in ledger['extra_work'].items():
        assert work == pytest.approx(ledger['by_phase']['discarded'][key])
    check_trace(trial, trace)


def test_second_collective_failure_reuses_the_same_snapshot_and_commits_generation_two_once():
    trial, (first, second), trace = scenario(again=35.6e-6)
    ledger = trial['operator_recovery']
    buckets = ledger['bucket_recovery']
    assert first['effect'] == second['effect'] == 'gradient_bucket_retry'
    assert first['first_commit_at_s'] == second['first_commit_at_s'] == pytest.approx(trial['wall_s'])
    assert buckets['retry_count'] == 2 and buckets['fallback_count'] == 0
    assert buckets['snapshot_bytes'] == SNAPSHOT
    assert buckets['restore_bytes'] == 2 * 4 * L1
    assert {row['bucket_generation'] for row in stage(trace, 'aborted')} == {0, 1}
    assert {row['bucket_generation'] for row in stage(trace, 'retry')} == {2}
    committed, = [row for row in stage(trace, 'commit') if row['layer'] == 1]
    assert committed['bucket_generation'] == 2
    assert buckets['aborted_payload_bytes'] > ABORTED
    assert buckets['retained_work_delta']['network_payload_bytes'] == pytest.approx(buckets['aborted_payload_bytes'])
    assert not any(ledger['extra_work'].values())
    check_trace(trial, trace)


@pytest.mark.parametrize('again', [33e-6, 34.34e-6])
def test_second_fault_during_wait_or_restore_falls_back_to_whole_step(again):
    trial, (first, second), trace = scenario(again=again)
    buckets = trial['operator_recovery']['bucket_recovery']
    assert first['effect'] == 'gradient_bucket_retry'
    assert second['effect'] == 'step_retry' and second['fallback_reason']
    assert buckets['fallback_count'] == 1 and buckets['committed_retries'] == 0
    assert not any(buckets['retained_work_delta'].values())
    assert trial['global_stall_s'] > 0 and trial['net_tokens'] == TOKENS
    check_trace(trial, trace)


def test_long_healthy_intervals_include_permanent_protection_cost():
    steps = 100_003
    trial, _, _ = scenario(at=None, limit=0, horizon=10, steps=steps)
    ledger = trial['operator_recovery']
    assert trial['net_tokens'] == steps * TOKENS
    assert trial['wall_s'] == pytest.approx(steps * PROTECTED)
    assert ledger['bucket_recovery']['snapshot_bytes'] == SNAPSHOT * steps
    assert ledger['extra_wall_s'] == 0


@pytest.mark.parametrize('prior_steps', [0, 3, 1000, 1000000])
def test_bucket_edges_do_not_move_when_an_absolute_timestamp_is_translated(prior_steps):
    duration = scenario(at=None)[0]['wall_s']
    for cut in (27.066358740000002e-6, 35.16190681466666e-6):
        _, (fault,), _ = scenario(at=prior_steps * duration + cut, steps=prior_steps + 1,
                                  limit=0, horizon=100)
        assert fault['effect'] == 'step_retry' and fault['fallback_reason'] == 'no_active_bucket'


def test_disjoint_layers_keep_their_own_fault_ids_and_do_not_repeat_snapshot_copies():
    trial, incidents, trace = scenario(again=45e-6)
    assert [r['layer'] for r in incidents] == [1, 0]
    for stage_name in ('aborted', 'wait', 'restore', 'retry', 'commit'):
        assert {(r['layer'], r['incident']) for r in stage(trace, stage_name)} == {(1, 1), (0, 2)}
    assert {r['incident'] for r in stage(trace, 'snapshot')} == {None}
    costs = trial['operator_recovery']['bucket_recovery']
    assert costs['committed_retries'] == 2
    assert costs['snapshot_bytes'] == costs['restore_bytes'] == SNAPSHOT
    check_trace(trial, trace)


def test_physical_rank_selects_only_its_dp_group_during_a_gap_between_ring_rounds():
    config = read_data(EXAMPLE)
    config['execution'].update(dp=2, tp=2, rank_order=[0, 2, 1, 3])
    pretrain = config['workload']['training']['pretrain']
    pretrain.update(dataset_tokens=8192)
    pretrain['reliability']['trace'][0].update(at_s=66e-6)
    case, = run(config)['training_reliability']['cases']
    trace = case['operator_recovery']
    incident, = case['first_trial_incidents']
    assert incident['communicator'] == ['npu0', 'npu1']
    assert {r['rank'] for r in stage(trace, 'retry')} == {'npu0', 'npu1'}
    assert {r['rank'] for r in stage(trace, 'reduce') if r['layer'] == 1} == {'npu2', 'npu3'}
    wait, = stage(trace, 'wait')
    assert wait['start_s'] == pytest.approx(66e-6)
    assert wait['duration_s'] == pytest.approx(RECOVER)
    assert len(stage(trace, 'commit')) == 4
    check_trace(case['trials'][0], trace)


def test_local_retry_requires_a_native_operator_graph_and_a_transient_card_event():
    config = read_data(EXAMPLE)
    campaign = config['workload']['training']['pretrain']['reliability']
    campaign['faults']['glitch']['scope'] = 'host'
    with pytest.raises(ValueError, match='gradient_bucket_retry'):
        run(config)
    campaign['faults']['glitch']['scope'] = 'card'
    del campaign['operator_recovery']
    with pytest.raises(ValueError, match='gradient_bucket_retry'):
        run(config)


@pytest.mark.parametrize('at', [31e-6, 35.5e-6])
def test_transport_retry_in_either_bucket_generation_is_never_billed_twice(at):
    cfg = read_data(EXAMPLE)
    links = [dict(id=f'm{i}', src=f'npu{i}', dst=f'npu{(i + 1) % 4}', domain='SU',
                  bandwidth_Bps=1e11, latency_s=1e-6) for i in range(4)]
    links.extend([dict(id='r0', src='npu0', dst='relay', domain='SU', bandwidth_Bps=1e11, latency_s=.5e-6),
                  dict(id='r1', src='relay', dst='npu1', domain='SU', bandwidth_Bps=1e11, latency_s=.5e-6)])
    cfg['hardware'].update(topology='explicit', explicit_links=links)
    campaign = cfg['workload']['training']['pretrain']['reliability']
    campaign['faults']['link'] = dict(scope='link', resources=['link:m0'], bandwidth_fraction=0.,
                                    repair_s=100e-6, reroute=dict(routes={'npu0->npu1': ['r0', 'r1']},
                                    chunk_bytes=1024, switch_s=.2e-6))
    campaign['trace'].append(dict(fault='link', at_s=at))
    case, = run(cfg)['training_reliability']['cases']
    trial, = case['trials']
    check_trace(trial, case['operator_recovery'])
    ledger = trial['operator_recovery']
    net, bucket = ledger['network_recovery'], ledger['bucket_recovery']
    assert net['interrupted_flows'] == bucket['committed_retries'] == 1
    assert net['retransmitted_bytes'] > 0
    healthy = scenario(at=None)[0]['operator_recovery']['observed_work']
    for key, work in ledger['observed_work'].items():
        assert work == pytest.approx(healthy[key] + bucket['retained_work_delta'][key]
                                     + net['retained_work_delta'][key])
    retained_retransmit = net['retransmitted_bytes'] if at > FAULT else 0.
    assert net['retained_work_delta']['network_payload_bytes'] == pytest.approx(retained_retransmit, abs=1e-6)
