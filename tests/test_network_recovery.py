"""End-to-end checks for in-flight collective failover on a four-card dual path."""
from collections import Counter
from pathlib import Path

import pytest

from supernode_sim.analysis import run
from supernode_sim.config import read_data


EXAMPLE = Path(__file__).resolve().parents[1] / 'examples' / 'training_reliability_reroute.yaml'
FIRST_END = 8.594487466666667e-5
# Two concurrent sends share 100 MB/s after 4 us startup on this 4 KiB ring transfer.
FIRST_SENT = (30e-6 - 2.4874666666666667e-8 - 4e-6) * 50e6
DIRECT = 8 * 4096 + 4 * 128  # healthy bytes sent from physical card 0 to 2 in one step


def reroute_case(*, at=30e-6, limit=20000, horizon=.1, loss=None, steps=1, drop=None, reroute=True):
    config = read_data(EXAMPLE)
    pretrain = config['workload']['training']['pretrain']
    pretrain['dataset_tokens'] = steps * 128
    campaign = pretrain['reliability']
    campaign['operator_recovery']['max_trace_events'] = limit
    campaign.update(horizon_s=horizon, trace=[dict(fault='primary_loss', at_s=at)])
    fault = campaign['faults']['primary_loss']
    fault.update(loss or {})
    if not reroute:
        del fault['reroute']
    if drop is not None:
        # A transient card fault abandons the current step and replays from resident state.
        campaign['faults']['drop'] = dict(scope='card', repair_s=0)
        campaign['policy'] = dict(mode='tiered', actions={'drop': dict(kind='step_retry')})
        campaign['trace'].append(dict(fault='drop', target=2, at_s=drop))
    case, = run(config)['training_reliability']['cases']
    return case


def scenario(**kwargs):
    case = reroute_case(**kwargs)
    trial, = case['trials']
    return trial, case['operator_recovery']


def segments(trace, stage):
    return [row for row in trace['events'] if row.get('route_stage') == stage]


def assert_link_accounting(trace, ledger):
    assert not trace['truncated']
    by_link = Counter()
    for row in trace['events']:
        for edge in row['path']:
            by_link[edge] += row['network_payload_bytes']
    actual = ledger['network_recovery']['link_bytes']
    for edge in by_link.keys() | actual.keys():
        assert actual.get(edge, 0) == pytest.approx(by_link[edge])
    assert sum(actual.values()) == pytest.approx(ledger['observed_work']['network_physical_bytes'])


def test_partial_chunk_retry_and_new_sends_conserve_useful_payload():
    trial, trace = scenario()
    slow, _ = scenario(reroute=False)
    assert trial['completed'] and trial['net_tokens'] == 128
    assert trial['global_stall_s'] == trial['rollback_tokens'] == 0
    assert trial['wall_s'] < slow['wall_s']
    primary, = segments(trace, 'primary')
    retry, = segments(trace, 'retry')
    alternates = segments(trace, 'alternate')
    assert len(alternates) == 11
    assert primary['path'] == ['p02'] and primary['end_s'] == pytest.approx(30e-6)
    assert primary['network_payload_bytes'] == pytest.approx(FIRST_SENT)
    assert primary['acknowledged_bytes'] == 1024
    duplicate = FIRST_SENT - 1024
    assert retry['payload_offset_bytes'] == 1024
    assert retry['network_payload_bytes'] == pytest.approx(4096 - 1024)
    assert retry['retransmitted_bytes'] == pytest.approx(duplicate)
    assert retry['reroute_wait_s'] == pytest.approx(2e-6)
    for row in [retry, *alternates]:
        assert row['path'] == ['r0', 'r2'] and row['route_fault'] == 'primary_loss'
        assert (row['src'], row['dst']) == ('npu0', 'npu2')
        assert row['network_physical_bytes'] == pytest.approx(2 * row['network_payload_bytes'])
    assert min(r['start_s'] for r in alternates) >= retry['end_s']
    assert all(r['payload_offset_bytes'] == r['retransmitted_bytes'] == 0 for r in alternates)
    ledger = trial['operator_recovery']
    net = ledger['network_recovery']
    assert net['interrupted_flows'] == 1 and net['rerouted_flows'] == 12
    assert net['rerouted_payload_bytes'] == pytest.approx(DIRECT - 1024)
    assert net['retransmitted_bytes'] == pytest.approx(duplicate)
    assert net['link_bytes']['p02'] == pytest.approx(FIRST_SENT)
    for edge in ('r0', 'r2'):
        assert net['link_bytes'][edge] == pytest.approx(DIRECT - 1024)
    for edge in ('p20', 'p13', 'p31'):
        assert net['link_bytes'][edge] == pytest.approx(DIRECT)
    expected = dict(npu_flops=0, hbm_bytes=2 * duplicate, host_dram_bytes=0, h2d_bytes=0, d2h_bytes=0,
                    network_payload_bytes=duplicate, network_physical_bytes=DIRECT - 1024 + duplicate)
    assert net['retained_work_delta'] == pytest.approx(expected)
    for key, delta in expected.items():
        assert ledger['observed_work'][key] == pytest.approx(slow['operator_recovery']['observed_work'][key] + delta)
    assert_link_accounting(trace, ledger)


@pytest.mark.parametrize(('cut', 'ack'), [
    (2e-6, 0),  # still in launch
    (44.98487466666666e-6, 2048),  # binary floating point gives 2047.9999999999998 B
])
def test_startup_and_aligned_boundaries_never_duplicate_a_complete_chunk(cut, ack):
    trial, trace = scenario(at=cut)
    primary, = segments(trace, 'primary')
    retry, = segments(trace, 'retry')
    assert primary['network_payload_bytes'] == pytest.approx(ack)
    assert primary['acknowledged_bytes'] == retry['payload_offset_bytes'] == ack
    assert retry['network_payload_bytes'] == pytest.approx(4096 - ack)
    net = trial['operator_recovery']['network_recovery']
    assert net['retransmitted_bytes'] == pytest.approx(0)
    assert net['rerouted_payload_bytes'] == pytest.approx(DIRECT - ack)


@pytest.mark.parametrize(('cut', 'sent'), [(0, 0), (FIRST_END, 4096)])
def test_new_flows_only_when_no_active_flow_at_cut(cut, sent):
    case = reroute_case(at=cut)
    trial, trace = case['trials'][0], case['operator_recovery']
    event, = case['first_trial_incidents']
    assert event['interrupted_flows'] == 0
    assert event['retry_complete_at_s'] == event['route_ready_at_s'] == pytest.approx(cut + 2e-6)
    assert not segments(trace, 'retry') and not segments(trace, 'primary')
    net = trial['operator_recovery']['network_recovery']
    assert net['interrupted_flows'] == 0 and net['retransmitted_bytes'] == 0
    assert net['link_bytes'].get('p02', 0) == pytest.approx(sent)
    assert net['rerouted_payload_bytes'] == pytest.approx(DIRECT - sent)
    assert_link_accounting(trace, trial['operator_recovery'])


@pytest.mark.parametrize(('fraction', 'service', 'cut'), [(0., 0, 30e-6), (.05, 5 * 100 * 10 / 110, 35e-6)])
def test_detection_window_services_a_slow_link_but_not_a_broken_one(fraction, service, cut):
    # For five microseconds the two senders' solo rates are 10 and 100 MB/s.
    # Normalized max-min sharing of the 100 MB/s NIC scales both by 100/110.
    trial, trace = scenario(loss=dict(bandwidth_fraction=fraction, detect_s=5e-6))
    primary, = segments(trace, 'primary')
    retry, = segments(trace, 'retry')
    assert primary['end_s'] == pytest.approx(cut)
    assert primary['network_payload_bytes'] == pytest.approx(FIRST_SENT + service)
    assert retry['reroute_wait_s'] == pytest.approx(37e-6 - cut)
    assert trial['operator_recovery']['network_recovery']['retransmitted_bytes'] == pytest.approx(
        FIRST_SENT + service - 1024)


def test_repair_preserves_inflight_backup_but_subsequent_transfers_revert():
    trial, trace = scenario(loss=dict(repair_s=20e-6))
    retry, = segments(trace, 'retry')
    assert retry['end_s'] > 50e-6 and retry['network_payload_bytes'] == pytest.approx(3072)
    assert not segments(trace, 'alternate')
    net = trial['operator_recovery']['network_recovery']
    assert net['rerouted_flows'] == 1
    assert net['link_bytes']['p02'] == pytest.approx(DIRECT - 4096 + FIRST_SENT)
    assert net['link_bytes']['r0'] == net['link_bytes']['r2'] == 3072
    assert_link_accounting(trace, trial['operator_recovery'])


def test_observation_stops_during_retransmission():
    # 2 us of backup service after switch (2 us) and new link startup (4 us).
    trial, trace = scenario(horizon=38e-6)
    assert not trial['completed'] and trial['net_tokens'] == 0
    retry, = segments(trace, 'retry')
    assert retry['end_s'] == pytest.approx(38e-6)
    assert retry['interrupted']
    assert retry['network_payload_bytes'] == pytest.approx(100)
    assert retry['retransmitted_bytes'] == pytest.approx(100)
    net = trial['operator_recovery']['network_recovery']
    assert net['retransmitted_bytes'] == pytest.approx(100)
    assert net['rerouted_payload_bytes'] == pytest.approx(100)
    assert all(v == 0 for v in net['retained_work_delta'].values())
    assert_link_accounting(trace, trial['operator_recovery'])


def test_interrupted_retry_is_charged_only_in_discarded_attempt():
    trial, trace = scenario(drop=38e-6)
    ledger = trial['operator_recovery']
    retry, = segments(trace, 'retry')
    assert retry['phase'] == 'discarded' and retry['retransmitted_bytes'] == pytest.approx(100)
    net = ledger['network_recovery']
    assert net['retransmitted_bytes'] == pytest.approx(100)
    assert net['rerouted_payload_bytes'] == pytest.approx(100 + DIRECT)
    assert net['retained_work_delta']['network_payload_bytes'] == pytest.approx(0)
    assert net['retained_work_delta']['network_physical_bytes'] == pytest.approx(DIRECT)
    for key, value in ledger['observed_work'].items():
        assert value == pytest.approx(sum(row[key] for row in trace['events']))
    assert_link_accounting(trace, ledger)


def test_zero_trace_limit_retains_link_counters_including_later_healthy_steps():
    full, trace = scenario(steps=3)
    short, clipped = scenario(steps=3, limit=0)
    assert clipped['truncated'] and not clipped['events']
    assert clipped['event_count'] == trace['event_count'] > 0
    assert short == full
    net = short['operator_recovery']['network_recovery']
    assert net['link_bytes']['p20'] == 3 * DIRECT
    assert net['link_bytes']['p02'] + net['link_bytes']['r0'] - net['retransmitted_bytes'] == pytest.approx(
        3 * DIRECT)


def test_primary_repair_does_not_shortcut_a_pending_backup_switch():
    trial, trace = scenario(loss={'repair_s': 1e-7})
    retry, = segments(trace, 'retry')
    assert retry['reroute_wait_s'] == pytest.approx(2e-6)
    assert not segments(trace, 'alternate')
    assert trial['operator_recovery']['network_recovery']['rerouted_flows'] == 1


def test_second_alarm_can_start_switch_earlier_without_restarting_the_retry():
    config = read_data(EXAMPLE)
    campaign = config['workload']['training']['pretrain']['reliability']
    campaign['faults']['primary_loss']['bandwidth_fraction'] = 0
    campaign['trace'] = [dict(at_s=30e-6, fault='primary_loss', detect_s=100e-6),
                         dict(at_s=40e-6, fault='primary_loss', detect_s=0),
                         dict(at_s=150e-6, fault='primary_loss', detect_s=0)]
    case, = run(config)['training_reliability']['cases']
    retry, = segments(case['operator_recovery'], 'retry')
    assert retry['reroute_wait_s'] == pytest.approx(12e-6)
    assert retry['network_payload_bytes'] == 3072
    first, second, later = case['first_trial_incidents']
    assert first['route_ready_at_s'] == second['route_ready_at_s'] == pytest.approx(42e-6)
    assert first['retry_complete_at_s'] == second['retry_complete_at_s'] == retry['end_s']
    assert later['route_ready_at_s'] == later['retry_complete_at_s'] == later['at_s']


@pytest.mark.parametrize(('kwargs', 'interrupted', 'ready'), [
    (dict(horizon=32e-6, loss=dict(detect_s=5e-6)), None, None),  # not yet cut
    (dict(horizon=31e-6), 1, None),                             # switching
    (dict(horizon=38e-6), 1, 32e-6),                          # in flight
    (dict(drop=38e-6), 1, 32e-6),                             # attempt discarded
])
def test_unfinished_retries_have_no_observed_completion(kwargs, interrupted, ready):
    event = reroute_case(limit=0, **kwargs)['first_trial_incidents'][0]
    assert event['interrupted_flows'] == interrupted
    assert event['route_ready_at_s'] == pytest.approx(ready)
    assert event['retry_complete_at_s'] is None


def test_retry_milestones_distinguish_disjoint_cuts_despite_early_primary_repair():
    config = read_data(EXAMPLE)
    campaign = config['workload']['training']['pretrain']['reliability']
    campaign['trace'] = [dict(at_s=at, fault='primary_loss', repair_s=10e-6) for at in (30e-6, 125e-6)]
    case, = run(config)['training_reliability']['cases']
    retries = segments(case['operator_recovery'], 'retry')
    assert len(retries) == 2
    for row, retry in zip(case['first_trial_incidents'], retries, strict=True):
        assert row['interrupted_flows'] == 1
        assert row['route_ready_at_s'] == pytest.approx(row['at_s'] + 2e-6)
        assert row['retry_complete_at_s'] == retry['end_s'] > row['physical_repaired_at_s']


def test_last_interrupted_flow_sets_recovery_even_without_a_saved_trace():
    config = read_data(EXAMPLE)
    campaign = config['workload']['training']['pretrain']['reliability']
    fault = campaign['faults']['primary_loss']
    fault['resources'].append('link:p13')
    fault['reroute']['routes']['npu1->npu3'] = ['r1', 'r3']
    config['hardware']['explicit_links'].extend([
        dict(id='r1', src='npu1', dst='relay', domain='SO', bandwidth_Bps=200000000, latency_s=2e-6),
        dict(id='r3', src='relay', dst='npu3', domain='SO', bandwidth_Bps=200000000, latency_s=6e-6)])
    full, = run(config)['training_reliability']['cases']
    fast, slow = sorted(r['end_s'] for r in segments(full['operator_recovery'], 'retry'))
    assert fast < slow < max(r['end_s'] for r in segments(full['operator_recovery'], 'alternate'))
    campaign['operator_recovery']['max_trace_events'] = 0
    clipped, = run(config)['training_reliability']['cases']
    event, = clipped['first_trial_incidents']
    assert not clipped['operator_recovery']['events']
    assert event['interrupted_flows'] == 2 and event['retry_complete_at_s'] == slow
    campaign['horizon_s'] = (fast + slow) / 2
    partial, = run(config)['training_reliability']['cases']
    assert partial['first_trial_incidents'][0]['retry_complete_at_s'] is None


def test_last_unconfirmed_chunk_is_still_due_just_before_completion_on_hard_failure():
    _, trace = scenario(at=FIRST_END - 1e-16, loss={'bandwidth_fraction': 0})
    retry, = segments(trace, 'retry')
    assert retry['payload_offset_bytes'] == 3072 and retry['network_payload_bytes'] == 1024
    _, trace = scenario(at=FIRST_END, loss={'bandwidth_fraction': 0})
    assert not segments(trace, 'retry')


@pytest.mark.parametrize('index', [3, 1000, 1000000])
def test_chunk_and_completion_boundaries_after_bulk_advancement(index):
    duration = scenario()[0]['operator_recovery']['baseline_wall_s']
    for local, expected in ((44.98487466666666e-6, [2048]), (FIRST_END, [])):
        trial, trace = scenario(at=index * duration + local, steps=index + 1, horizon=1000)
        assert [r['acknowledged_bytes'] for r in segments(trace, 'primary')] == expected
        assert trial['operator_recovery']['network_recovery']['retransmitted_bytes'] == 0


def test_zero_capacity_and_reroute_require_the_operator_model():
    with pytest.raises(ValueError, match='reroute'):
        scenario(loss={'bandwidth_fraction': 0}, reroute=False)
    config = read_data(EXAMPLE)
    del config['workload']['training']['pretrain']['reliability']['operator_recovery']
    with pytest.raises(ValueError, match='operator_recovery'):
        run(config)


@pytest.mark.parametrize('index', [0, 2, 1000])
def test_new_send_at_primary_repair_uses_the_primary_even_after_many_steps(index):
    trial, trace = scenario()
    step = trial['operator_recovery']['baseline_wall_s']
    first_backup_end = segments(trace, 'retry')[0]['end_s']
    _, result = scenario(at=index * step + 30e-6, steps=index + 1, horizon=2,
                         loss={'repair_s': first_backup_end - 30e-6})
    assert not segments(result, 'alternate')
