"""Clock, queue, membership and setup must gate the same operation as the exported milestones."""
from pathlib import Path

import pytest

from supernode_sim.analysis import run
from supernode_sim.config import (CommunicatorSetup, FaultCampaign, MembershipProtocol, TrainingRecovery,
                                  read_data)
from supernode_sim.control_plane import communicator_cost, membership_cost
from supernode_sim.reliability import Placement, fault_trace, simulate_trial
from supernode_sim.training_reliability import run_study


EXAMPLES = Path(__file__).parents[1] / 'examples'
LAYOUT = Placement(8, 8, 4, 0, (0, 0, 0, 0, 1, 1, 1, 1), (4, 4))
HOST = dict(weight_shard_bytes=1, d2h_Bps=10, h2d_Bps=10)
SCHEDULER = dict(workers=1, base_s=2)
MEMBERSHIP = dict(fanout=2, rounds=1, latency_s=.1, message_bytes=10, bandwidth_Bps=100)
SETUP = dict(parallel_groups=2, setup_s=1., round_trip_s=.1, metadata_bytes_per_rank=10, bandwidth_Bps=100)


def simulate(policy, trace, *, layout=LAYOUT, fault=None, horizon=100, **options):
    campaign = FaultCampaign(horizon_s=horizon, faults={'loss': fault or dict(scope='card', repair_s=0)},
                             trace=[dict(fault='loss', **event) for event in trace], **options)
    events = fault_trace(campaign, layout, 0)
    return simulate_trial(campaign, TrainingRecovery(**policy), layout, 10000, lambda _: 10, events)


def native(name):
    spec = read_data(EXAMPLES / f'training_reliability_{name}.yaml')
    return spec, spec['workload']['training']['pretrain']['reliability']


def test_tree_accounts_for_partial_levels_and_shared_control_capacity():
    # Five ranks reduce 5->3->2->1. The first level is aggregate limited.
    proto = MembershipProtocol(**MEMBERSHIP, aggregate_Bps=100)
    cost = membership_cost(proto, 5)
    assert cost['membership_levels'] == 3
    assert cost['membership_bytes'] == 80
    assert cost['membership_s'] == pytest.approx(2 * (.3 + .2 + .2))
    assert membership_cost(proto, 1)['membership_s'] == 0
    assert membership_cost(proto.model_copy(update={'rounds': 2}), 5)['membership_s'] == 2 * cost['membership_s']


def test_parallel_setup_fills_spare_slots_in_the_last_wave():
    # [8,4], [4,2], [2]. One 8-way setup takes 1+.3+.7 s.
    cost = communicator_cost(CommunicatorSetup(**SETUP), {2: 2, 8: 1, 4: 2})
    assert cost['rebuild_waves'] == 3
    assert cost['rebuild_s'] == pytest.approx(2 + 1.5 + 1.2)
    assert cost['rebuild_bytes'] == (8 * 7 + 2 * 4 * 3 + 2 * 2) * 10


def test_queue_uses_detection_order_trace_zero_overrides_heartbeat_and_repairs_overlap():
    policy = dict(mode='replica_isolation', control_plane=dict(scheduler=SCHEDULER))
    _, (late, early) = simulate(policy, [dict(at_s=1), dict(at_s=2, target=1, detect_s=0)],
                               fault=dict(scope='card', heartbeat=dict(interval_s=3, missed=1), repair_s=8))
    assert late['control_detail']['probe_wait_s'] == 2
    assert early['control_detail']['detection_source'] == 'trace_override'
    assert (early['dispatched_at_s'], late['dispatched_at_s']) == (4, 6)
    assert late['control_detail']['queue_s'] == 1
    assert late['physical_repaired_at_s'] == late['communication_ready_at_s'] == 11
    assert late['control_plane_s'] == 10


def test_staggered_probes_apply_to_poisson_events_and_keep_the_same_physical_calendar():
    fault = dict(scope='card', repair_s=1, rate_per_unit_hour=1000)
    spec = FaultCampaign(horizon_s=50, faults={'loss': fault})
    armed = FaultCampaign(horizon_s=50, faults={'loss': dict(fault, heartbeat=dict(
        interval_s=8, missed=2, stagger=True, timeout_s=.1))})
    baseline, timed = (fault_trace(c, LAYOUT, 5) for c in (spec, armed))
    assert timed and [(e.at_s, e.target) for e in timed] == [(e.at_s, e.target) for e in baseline]
    for e in timed:
        assert e.detect_s == pytest.approx((e.target - e.at_s) % 8 + 8.1)


def test_alarms_on_one_tick_stay_in_trace_order_despite_clock_roundoff():
    policy = dict(control_plane=dict(scheduler=SCHEDULER))
    _, (first, second) = simulate(policy, [dict(at_s=.01), dict(at_s=.012, target=4)],
                                  fault=dict(scope='card', heartbeat=dict(interval_s=2, missed=3, timeout_s=.5),
                                             repair_s=0))
    assert first['control_detail']['queue_s'] == 0
    assert second['control_detail']['queue_s'] == pytest.approx(2)


def test_shared_migration_keeps_distinct_alarm_times_and_one_launch_plan():
    spec, campaign = native('hsdp_peer')
    campaign['faults']['loss'] = dict(scope='card', heartbeat=dict(interval_s=1e-6, missed=2), repair_s=0)
    campaign['policy']['control_plane'] = dict(launch_parallelism=1, scheduler=dict(workers=1, base_s=2e-6))
    campaign['trace'].append(dict(at_s=campaign['trace'][0]['at_s'], target=1, fault='loss', detect_s=2e-6))
    case, = run(spec)['training_reliability']['cases']
    first, second = case['first_trial_incidents']
    assert first['control_detail']['detection_source'] == 'heartbeat'
    assert second['control_detail']['detection_source'] == 'trace_override'
    assert 'probe_wait_s' not in second['control_detail']
    assert first['control_detail']['launch_waves'] == second['control_detail']['launch_waves'] == 2
    assert first['decision_started_at_s'] == second['dispatched_at_s']
    assert first['rejoined_at_s'] == second['rejoined_at_s'] > second['dispatched_at_s']


def test_multi_rank_hot_spares_compete_against_all_remaining_launch_waves():
    layout = Placement(8, 8, 4, 4, (0, 0, 0, 0), (8,))
    for parallelism, swaps, latency in [(1, 4, 1.2), (4, 0, 1.1)]:
        policy = dict(mode='tiered', spares_per_su=4, swap_s=1.2,
                      actions=dict(loss=dict(kind='process_restart', replacement='hot_standby',
                                             restart_s=1, rebuild_s=0)),
                      control_plane=dict(launch_parallelism=parallelism))
        trial, (event,) = simulate(policy, [dict(at_s=0)], layout=layout,
                                   fault=dict(scope='host', repair_s=.1), host_checkpoint=HOST)
        assert trial['spare_swaps'] == swaps
        assert event['control_plane_s'] == pytest.approx(latency)


def test_isolation_can_overlap_setup_while_dispatch_and_membership_delay_the_healthy_domain():
    policy = dict(mode='replica_isolation', isolate_s=3, restore_s=2,
                  control_plane=dict(scheduler=SCHEDULER, membership=MEMBERSHIP, communicator=SETUP))
    trial, (event,) = simulate(policy, [dict(at_s=0)])
    assert event['membership_ready_at_s'] == pytest.approx(3.2)
    assert event['communication_ready_at_s'] == pytest.approx(4)
    assert event['state_loaded_at_s'] == pytest.approx(6)
    assert event['recovery_overlap_s'] == pytest.approx(2)
    assert trial['global_stall_s'] == pytest.approx(6.2)


def test_native_queue_gates_the_real_host_load_and_preserves_the_data_clock():
    spec, campaign = native('control')
    result = run(spec)
    case, = result['training_reliability']['cases']
    first, second = case['first_trial_incidents']
    assert first['detected_at_s'] == second['detected_at_s'] == pytest.approx(40e-6)
    assert second['control_detail']['queue_s'] == pytest.approx(4e-6)
    assert second['decision_started_at_s'] == first['state_loaded_at_s']
    assert second['control_detail']['barrier_wait_s'] == pytest.approx(first['state_loaded_at_s'] - 48e-6)
    for incident in (first, second):
        detail = incident['control_detail']
        assert detail['participants'] == 3 and detail['group_sizes'] == {'2': 2}
        assert detail['membership_s'] == pytest.approx(8e-6)
        assert detail['rebuild_s'] == pytest.approx(10e-6)
    assert first['control_plane_s'] == pytest.approx(57e-6)
    loads = [row for row in case['operator_recovery']['events'] if row['phase'] == 'restore']
    assert [r['start_s'] for r in loads] == [e['communication_ready_at_s'] for e in (first, second)]
    assert result['metrics']['training_task']['budget_projection']['recovery_incidents'][1]['control_detail'] == detail
    campaign['policy']['control_plane']['scheduler']['workers'] = 2
    paired, = run(spec)['training_reliability']['cases']
    assert paired['first_trial_incidents'][1]['control_detail']['queue_s'] == 0
    assert paired['trials'][0]['trace_sha256'] == case['trials'][0]['trace_sha256']
    assert paired['trials'][0]['wall_s'] == case['trials'][0]['wall_s']


def test_unfinished_control_stages_retain_the_plan_but_do_not_enter_observed_statistics():
    spec, campaign = native('control')
    campaign['horizon_s'] = 45e-6
    case, = run(spec)['training_reliability']['cases']
    first, second = case['first_trial_incidents']
    assert first['dispatched_at_s'] is not None and second['dispatched_at_s'] is None
    assert first['membership_ready_at_s'] is first['control_plane_s'] is None
    assert case['recovery_latency_by_fault']['loss']['control_dispatch_s']['observed'] == 1
    assert case['summary']['control_membership_s_p95'] is None
    assert case['summary']['control_queue_s_p95'] == pytest.approx(4e-6)


def test_reroute_calendar_uses_dispatch_even_when_a_faster_alarm_wins():
    spec, campaign = native('reroute')
    campaign['faults']['primary_loss']['bandwidth_fraction'] = 0
    campaign['policy'] = dict(mode='global_restart', control_plane=dict(scheduler=dict(workers=1, base_s=1e-6)))
    campaign['trace'] = [dict(at_s=30e-6, fault='primary_loss', detect_s=.01),
                         dict(at_s=40e-6, fault='primary_loss', detect_s=0)]
    case, = run(spec)['training_reliability']['cases']
    first, second = case['first_trial_incidents']
    assert first['detected_at_s'] is None and case['summary']['control_detection_s_p95'] == 0
    assert first['route_ready_at_s'] == second['route_ready_at_s'] == pytest.approx(43e-6)
    retry, = [row for row in case['operator_recovery']['events'] if row.get('route_stage') == 'retry']
    assert retry['reroute_wait_s'] == pytest.approx(13e-6)


@pytest.mark.parametrize(('name', 'group_count'), [('buckets', 1), ('hsdp_peer', 4), ('experts', 2)])
def test_local_operations_rebuild_only_affected_communicators(name, group_count):
    spec, campaign = native(name)
    action, = campaign['policy']['actions'].values()
    action['rebuild_s'] = 0
    campaign['policy']['control_plane'] = dict(
        scheduler=dict(workers=1, base_s=3e-6),
        communicator=dict(parallel_groups=1, round_trip_s=1e-6, metadata_bytes_per_rank=1, bandwidth_Bps=1e9))
    case, = run(spec)['training_reliability']['cases']
    event, = case['first_trial_incidents']
    detail = event['control_detail']
    assert detail['group_count'] == group_count
    assert event['communication_ready_at_s'] == pytest.approx(
        event['dispatched_at_s'] + action.get('restart_s', 0) + detail['rebuild_s'])
    if name == 'buckets':
        assert detail['group_source'] == 'gradient_bucket'
        assert event['bucket_restored_at_s'] > event['communication_ready_at_s']
    if name == 'experts':
        assert event['expert_started_at_s'] >= event['dispatched_at_s']


def test_scale_comparison_changes_group_and_launch_counts_on_a_common_trace():
    cases = run_study(EXAMPLES / 'training_reliability_control_scaling.yaml')['cases']
    assert len(cases) == 12
    assert len({c['trials'][0]['trace_sha256'] for c in cases}) == 1
    for c in cases:
        event, = c['first_trial_incidents']
        detail = event['control_detail']
        assert event['data_plane_s'] == pytest.approx(.4)
        assert detail['detection_s'] == 6.25
        local = c['policy_name'] == 'restart_one'
        n = c['active_cards']
        assert detail['group_count'] == (3 if local else n // 8 + n // 1024 + n // 8192)
        assert detail['participants'] == (8192 if local else n)
        assert event['control_plane_s'] == pytest.approx(sum(detail[k] for k in
            ('detection_s', 'dispatch_s', 'membership_s', 'launch_s', 'rebuild_s')))


def test_fixed_and_synthesized_rebuild_cannot_be_charged_together():
    with pytest.raises(ValueError, match='rebuild_s'):
        TrainingRecovery(rebuild_s=1, control_plane=dict(communicator=SETUP))
