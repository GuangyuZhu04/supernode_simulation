"""Recovery semantics, native routed steps and the published FT-HSDP accounting window."""
from pathlib import Path

import pytest

from supernode_sim.analysis import run
from supernode_sim.config import Config, FaultCampaign, PretrainReliability, TrainingRecovery, load_config
from supernode_sim.reliability import Placement, fault_trace, simulate_trial, summarize
from supernode_sim.training_reliability import run_study


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


def replay(events, *, layout=None, faults=None, policy=None, target=4000, horizon=100, **checkpoint):
    layout = layout or Placement(4, 4, 2, 0, (0, 0, 1, 1), (2, 2))
    spec = FaultCampaign(horizon_s=horizon, trace=events, faults=faults or {
        'card': {'scope': 'card', 'repair_s': 5}}, **checkpoint)
    strategy = TrainingRecovery(**(policy or {}))
    return simulate_trial(spec, strategy, layout, target, lambda _: 10, fault_trace(spec, layout, 0))


@pytest.mark.parametrize(('failure_at', 'lost_tokens', 'finish'), [(23, 8, 72), (24, 0, 49)])
def test_checkpoint_is_durable_only_after_write(failure_at, lost_tokens, finish):
    row, events = replay([{'at_s': failure_at, 'fault': 'card'}], target=16,
                         checkpoint_interval_steps=2, checkpoint_write_s=4)
    assert row['completed'] and row['net_tokens'] == 16
    assert row['rollback_tokens'] == lost_tokens
    assert row['wall_s'] == finish
    assert events[0]['first_commit_at_s'] == failure_at + 15
    assert events[0]['full_capacity_at_s'] == failure_at + 5


def test_billion_steps_skip_complete_checkpoint_cycles_and_round_final_batch():
    target = 4_000_000_003
    row, _ = replay([], target=target, horizon=20e9, checkpoint_interval_steps=100, checkpoint_write_s=2)
    assert row['wall_s'] == 10_000_000_010 + 20_000_000
    assert row['net_tokens'] == target
    assert row['durable_tokens'] == 4_000_000_000


def test_su_spares_stay_local_and_repaired_device_returns_to_pool():
    layout = Placement(8, 4, 2, 1, (0, 0, 0, 1, 1, 1), (3, 3))
    row, events = replay([{'at_s': t, 'fault': 'card', 'target': card}
                          for t, card in [(1, 0), (2, 1), (22, 2)]],
                         faults={'card': {'scope': 'card', 'repair_s': 20}},
                         layout=layout, policy={'mode': 'local_spare', 'spares_per_su': 1, 'swap_s': 2})
    assert row['spare_swaps'] == 2 and row['spare_misses'] == 1
    assert [r['workers_available_due_s'] for r in events] == [3, 22, 24]
    assert events[0]['physical_repaired_at_s'] == 21
    # The second failure prolongs the first interruption.
    assert events[0]['first_commit_at_s'] == 34
    assert row['global_stall_s'] == 23


def test_shared_fault_and_overlapping_replica_loss_roll_back_when_last_state_is_lost():
    policy = {'mode': 'replica_isolation', 'isolate_s': 2}
    # Host 0 contains ranks from both replicas. One root cause, two unavailable units.
    layout = Placement(4, 4, 2, 0, (0, 1, 0, 1), (2, 2))
    row, events = replay([{'at_s': 20, 'fault': 'host'}], layout=layout, policy=policy,
                         faults={'host': {'scope': 'host', 'repair_s': 5}})
    assert row['effects'] == {'global_restart': 1} and row['rollback_tokens'] == 8
    assert events[0]['affected_units'] == [0, 1]
    row, events = replay([{'at_s': 20, 'fault': 'card'}, {'at_s': 32, 'fault': 'card', 'target': 2}],
                         policy=policy, faults={'card': {'scope': 'card', 'repair_s': 30}})
    assert row['effects'] == {'replica_offline': 1, 'global_restart': 1}
    assert row['rollback_tokens'] == 10
    assert events[0]['first_commit_at_s'] == 32
    assert events[1]['full_capacity_at_s'] == 62


def test_simultaneous_fault_on_spare_and_step_boundary_for_rejoin():
    layout = Placement(4, 4, 2, 1, (0, 0, 0), (3,))
    row, incidents = replay([{'at_s': 1, 'fault': 'card', 'target': p} for p in (0, 3)],
                            layout=layout, policy={'mode': 'local_spare', 'spares_per_su': 1})
    assert row['spare_swaps'] == 0 and row['spare_misses'] == 1
    assert incidents[1]['effect'] == 'standby_only'
    # A replica becomes available five seconds into a surviving replica's step.
    row, (event,) = replay([{'at_s': 0, 'fault': 'card'}], policy={'mode': 'replica_isolation'})
    assert event['full_capacity_at_s'] == 5 and event['full_throughput_at_s'] == 10
    assert event['first_commit_at_s'] == 10 and row['net_tokens'] == 38


def test_fixed_batch_isolation_retains_state_and_waits_for_complete_replicas():
    event = [{'at_s': 25, 'fault': 'card'}]
    kwargs = dict(faults={'card': {'scope':'card','repair_s':15}}, horizon=80)
    fixed, (after,) = replay(event, policy={'mode':'replica_isolation','wait_for_full_batch':True}, **kwargs)
    elastic, (early,) = replay(event, policy={'mode':'replica_isolation'}, **kwargs)
    assert fixed['rollback_tokens'] == 0 and fixed['global_stall_s'] == 15
    assert fixed['observed_tokens_per_committed_step'] == [4]
    assert after['first_commit_at_s'] == 50 and after['first_commit_tokens'] == 4
    assert elastic['observed_tokens_per_committed_step'] == [2,4]
    assert early['first_commit_at_s'] == 35 and early['first_commit_tokens'] == 2


@pytest.mark.parametrize(('batch_policy', 'first', 'full_start', 'net', 'degraded_work'), [
    ('wait_for_all', 33, 23, 192, None),
    ('fixed_reshuffle', 11.25, 33.75, 384, (96, 9, 3, 33.75)),
    ('shrink', 10, 30, 456, (88, 8, 3, 30)),
])
def test_hsdp_batch_policies_rejoin_only_at_a_step_boundary(batch_policy, first, full_start, net, degraded_work):
    layout = Placement(12, 4, 2, 0, tuple(range(12)), (8,) * 12)
    row, (event,) = replay([{'at_s': 0, 'fault': 'card', 'repair_s': 23}], layout=layout, horizon=52,
                           policy=dict(mode='replica_isolation', batch_policy=batch_policy, microbatches_per_replica_step=8))
    assert event['full_capacity_at_s'] == 23 and event['full_throughput_at_s'] == full_start
    assert event['training_runnable_at_s'] == event['interruption_stall_s'] == (23 if batch_policy == 'wait_for_all' else 0)
    assert event['first_commit_at_s'] == first and event['first_commit_tokens'] == (88 if batch_policy == 'shrink' else 96)
    profiles = {p['active_replicas']: p for p in row['replica_step_profiles']}
    assert sum(p['retained_tokens'] for p in profiles.values()) == row['net_tokens'] == net
    assert row['net_tokens_s'] == net / 52
    assert sum(p['execution_s'] for p in profiles.values()) + row['global_stall_s'] == 52
    if degraded_work:
        degraded = profiles[11]
        assert (degraded['global_microbatches_per_step'], degraded['max_microbatches_per_replica_step'],
                degraded['committed_steps'], degraded['execution_s']) == degraded_work
    else:
        assert set(profiles) == {12}


def test_fixed_reshuffle_charges_only_redistributable_work_and_per_step_overhead():
    layout = Placement(12, 4, 2, 0, tuple(range(12)), (8,) * 12)
    campaign = FaultCampaign(horizon_s=26, faults={
        'card': dict(scope='card', repair_s=50),
        'link': dict(scope='link', repair_s=50, resources=['nic'], bandwidth_fraction=0.5)},
        trace=[dict(at_s=0, fault='card'), dict(at_s=0, fault='link')])
    policy = TrainingRecovery(mode='replica_isolation', batch_policy='fixed_reshuffle', microbatches_per_replica_step=8,
                              redistributable_step_fraction=0.4, reshuffle_overhead_s=0.7)
    row, incidents = simulate_trial(campaign, policy, layout, 4000, lambda links: 20 if links else 10,
                                    fault_trace(campaign, layout, 0))
    assert all(e['first_commit_at_s'] == pytest.approx(21.2) for e in incidents)
    assert row['net_tokens'] == 96 and row['replica_step_profiles'][0]['execution_s'] == 26


@pytest.mark.parametrize(('second_target', 'first_commit', 'partial_lost'), [(0, 11.25, False), (1, 18.25, True)])
def test_fault_during_rejoin_interrupts_only_participating_replicas(second_target, first_commit, partial_lost):
    layout = Placement(12, 4, 2, 0, tuple(range(12)), (8,) * 12)
    policy = dict(mode='replica_isolation', batch_policy='fixed_reshuffle', microbatches_per_replica_step=8)
    row, incidents = replay([dict(at_s=0, fault='card'), dict(at_s=7, fault='card', target=second_target, repair_s=20)],
                            layout=layout, horizon=40, policy=policy)
    assert all(e['first_commit_at_s'] == first_commit for e in incidents)
    assert (row['discarded_partial_token_equivalent'] > 0) == partial_lost


def test_reshuffle_profiles_track_rollback_checkpoint_time_and_partial_final_budget():
    layout = Placement(2, 2, 1, 0, (0, 1), (8, 8))
    row, events = replay([dict(at_s=25, fault='card', repair_s=50), dict(at_s=65, fault='card', target=1)],
                         layout=layout, policy=dict(mode='replica_isolation', batch_policy='fixed_reshuffle',
                                                    microbatches_per_replica_step=8),
                         checkpoint_interval_steps=2, checkpoint_write_s=2, target=75, horizon=110)
    assert events[1]['effect'] == 'global_restart' and row['wall_s'] == 107
    assert row['rollback_tokens'] == 32 and row['net_tokens'] == 75
    degraded, healthy = row['replica_step_profiles']
    assert (degraded['committed_steps'], degraded['retained_tokens'], degraded['execution_s']) == (2, 0, 40)
    assert (healthy['committed_steps'], healthy['retained_tokens'], healthy['execution_s']) == (5, 75, 53)
    assert 40 + 53 + row['global_stall_s'] + row['checkpoint_write_s'] == 107


@pytest.mark.parametrize('options', [
    dict(mode='replica_isolation', batch_policy='fixed_reshuffle'),
    dict(mode='replica_isolation', batch_policy='fixed_reshuffle', microbatches_per_replica_step=0),
    dict(mode='replica_isolation', batch_policy='shrink', wait_for_full_batch=True),
    dict(mode='global_restart', batch_policy='shrink'),
    dict(mode='replica_isolation', batch_policy='shrink', reshuffle_overhead_s=1),
])
def test_invalid_replica_batch_policy_rejected(options):
    with pytest.raises(ValueError):
        TrainingRecovery(**options)


def test_overlapping_degraded_links_keep_each_limit_until_its_own_repair():
    layout = Placement(4, 4, 2, 0, (0, 0, 1, 1), (2, 2))
    spec = FaultCampaign(horizon_s=65, faults={
        name: {'scope': 'link', 'repair_s': 20, 'resources': [name], 'bandwidth_fraction': 0.5}
        for name in ('a', 'b')}, trace=[{'at_s': 0, 'fault': 'a'}, {'at_s': 10, 'fault': 'b'}])
    step_times = {(): 10, ('a',): 20, ('b',): 20, ('a', 'b'): 40}
    row, (a, b) = simulate_trial(spec, TrainingRecovery(), layout, 1000, step_times.__getitem__,
                                 fault_trace(spec, layout, 0))
    assert a['full_capacity_at_s'] == b['full_capacity_at_s'] == 30
    assert a['first_commit_at_s'] == b['first_commit_at_s'] == 25
    assert a['interruption_stall_s'] == b['interruption_stall_s'] == 0
    assert a['full_throughput_at_s'] == 37.5
    assert row['global_stall_s'] == 0 and row['degraded_window_s'] == 30


def test_rates_use_installed_physical_units_and_censoring_keeps_denominator():
    layout = Placement(8, 4, 2, 0, (0, 0, 0, 0, 1, 1, 1, 1), (4, 4))
    reserved = Placement(8, 4, 2, 1, (0, 0, 0, 1, 1, 1), (3, 3))
    spec = FaultCampaign(horizon_s=3600, seed=17, faults={'card': {'scope': 'card', 'rate_per_unit_hour': 4,
                                                                    'repair_s': 60}})
    trace = fault_trace(spec, layout, 0)
    assert trace and trace == fault_trace(spec, reserved, 0) and trace != fault_trace(spec, layout, 1)
    assert set(fault_trace(spec, layout, 0, 0.5)) < set(trace) < set(fault_trace(spec, layout, 0, 1.5))
    assert all(0 <= event.target < 8 for event in trace)
    completed, _ = replay([], target=12, horizon=40)
    incomplete, _ = replay([], target=24, horizon=40)
    summary = summarize([completed, incomplete])
    assert summary['wall_s_p50'] == 30 and summary['wall_s_p95'] is None
    assert summary['censored'] == 1


def test_trace_durations_override_the_cause_and_unobserved_milestones_stay_missing():
    _, (event,) = replay([{'at_s': 2, 'fault': 'card', 'detect_s': 7, 'repair_s': 40}], horizon=20)
    assert event['origin'] == 'trace' and event['detected_at_s'] == 9
    assert event['physical_repair_due_s'] == 49 and event['physical_repaired_at_s'] is None
    assert event['first_commit_at_s'] is None
    assert event['training_runnable_at_s'] is None and event['interruption_stall_s'] is None


def test_ft_hsdp_fixed_window():
    sync, local = run_study(EXAMPLES / 'training_reliability_ft_hsdp.yaml')['cases']
    assert sync['installed_cards'] == 98_304 and local['recovery_units'] == 12
    assert sync['trials'][0]['trace_sha256'] == local['trials'][0]['trace_sha256']
    assert sync['trials'][0]['global_stall_s'] == 600 and local['trials'][0]['global_stall_s'] == 180
    assert local['trials'][0]['degraded_window_s'] == 420
    assert local['summary']['degraded_replica_committed_steps_total'] == 21
    assert local['summary']['degraded_replica_execution_s_total'] == 420
    assert local['summary']['degraded_replica_net_tokens_per_execution_s'] == pytest.approx(11 / 20)
    assert sync['summary']['degraded_replica_net_tokens_per_execution_s'] is None
    assert local['recovery_latency_by_fault']['unavailable']['training_runnable_at_s']['observed_p95_s'] == 180
    assert sync['summary']['effective_training_fraction_p50'] == pytest.approx(8 / 18)
    assert local['summary']['effective_training_fraction_p50'] == pytest.approx((8 + 7 * 11 / 12) / 18)
    assert local['summary']['wall_s_p50'] is None
    assert local['first_trial_incidents'][0]['first_commit_at_s'] == 200


def test_native_link_profile_matches_actual_resource_schedule_and_net_budget():
    example = load_config(EXAMPLES / 'training_reliability_atlas950.yaml')
    result = run(example)
    case = result['training_reliability']['cases'][0]
    profile, = case['degraded_step_profiles']
    assert profile['step_time_s'] > case['healthy_step_s']
    data = example.model_dump()
    budget = data['workload']['training']['pretrain']
    del budget['reliability']
    data['hardware']['bandwidth_schedules'] = {
        key: [(0, result['requirements']['per_resource'][key]['capacity'] * factor)]
        for key, factor in profile['resource_capacity_fractions'].items()}
    assert run(data)['metrics']['step_time_s'] == pytest.approx(profile['step_time_s'])
    # With writes and faults disabled the original rounded pretraining projection is recovered.
    data['hardware'].pop('bandwidth_schedules')
    budget.update(dataset_tokens=130, reliability={'horizon_s': 10})
    healthy = run(data)['metrics']['training_task']['budget_projection']
    assert healthy['reliability']['wall_s_p50'] == pytest.approx(healthy['duration_s'])
    assert healthy['reliability']['net_tokens_s_p50'] == pytest.approx(130 / healthy['duration_s'])


def test_native_rank_placement_and_shared_fsdp_state():
    data = load_config(EXAMPLES / 'training_reliability_atlas950.yaml').model_dump()
    campaign = data['workload']['training']['pretrain']['reliability']
    campaign.update(policy={'mode': 'replica_isolation'}, trace=[{'at_s': 0, 'fault': 'card_loss', 'target': 1}])
    case = run(data)['training_reliability']['cases'][0]
    assert case['first_trial_incidents'][0]['affected_units'] == [1]
    assert case['first_trial_incidents'][0]['effect'] == 'replica_offline'
    data['execution']['fsdp'] = 2
    case = run(Config.model_validate(data))['training_reliability']['cases'][0]
    assert case['recovery_units'] == 1 and case['first_trial_incidents'][0]['effect'] == 'global_restart'


def test_native_compute_slowdown_preserves_progress_and_requires_flop_resources():
    data = load_config(EXAMPLES / 'training_reliability_atlas950.yaml').model_dump()
    campaign = data['workload']['training']['pretrain']['reliability']
    slow = dict(scope='compute', capacity_fraction=0.01, resources=['npu0.compute'], repair_s=0.1)
    campaign.update(faults={'slow': slow}, trace=[dict(at_s=0, fault='slow')],
                    policy={'mode': 'tiered', 'actions': {}})
    case = run(data)['training_reliability']['cases'][0]
    profile, = case['degraded_step_profiles']
    event, = case['first_trial_incidents']
    assert profile['resource_capacity_fractions'] == {'npu0.compute': 0.01}
    assert profile['step_time_s'] > case['healthy_step_s']
    assert event['effect'] == 'compute_degraded'
    assert event['first_commit_at_s'] < event['physical_repaired_at_s']
    assert case['trials'][0]['global_stall_s'] == case['trials'][0]['rollback_tokens'] == 0
    slow['resources'] = ['cpu0.nic.tx']
    with pytest.raises(ValueError, match='FLOP/s'):
        run(data)


# Four 10-byte rank shards, 2 s for a complete save, 1 s per rank for a shared-bus restore.
HOST = dict(weight_shard_bytes=8, other_state_shard_bytes=2, d2h_Bps=10, h2d_Bps=10,
            aggregate_d2h_Bps=20, aggregate_h2d_Bps=10)


@pytest.mark.parametrize(('at', 'interrupted', 'wall'), [(10, None, 36), (15, 2, 41)])
def test_step_retry_rewinds_only_the_in_flight_step(at, interrupted, wall):
    row, (event,) = replay([{'at_s': at, 'fault': 'ecc'}], target=12,
                           faults={'ecc': dict(scope='card', detect_s=1, repair_s=2)},
                           policy=dict(mode='tiered', actions={'ecc': dict(kind='step_retry', rollback_s=3)}))
    assert event['interrupted_step'] == interrupted and event['resume_step'] == 1
    assert event['rollback_tokens'] == event['restarted_ranks'] == event['host_restore_bytes'] == 0
    assert event['first_commit_at_s'] == at + 6 + 10
    assert row['global_stall_s'] == 6 and row['wall_s'] == wall
    assert row['discarded_partial_token_equivalent'] == (2 if interrupted else 0)


@pytest.mark.parametrize(('at', 'resume', 'readers'), [(11, 0, 4), (12, 1, 1)])
def test_step_retry_from_host_selects_only_a_complete_generation(at, resume, readers):
    row, (event,) = replay([{'at_s': at, 'fault': 'bad_state'}], target=12,
                           faults={'bad_state': dict(scope='card', repair_s=0)},
                           policy=dict(mode='tiered', actions={'bad_state': dict(kind='step_retry', state_source='host_memory')}),
                           checkpoint_interval_steps=1, host_checkpoint=HOST)
    assert event['resume_step'] == resume and event['restarted_ranks'] == 0
    assert event['host_restore_bytes'] == readers * 10
    assert event['phase_durations_s']['host_load'] == readers
    assert event['first_commit_at_s'] == at + readers + 10
    assert row['rollback_tokens'] == 4 * (1 - resume)


def test_paired_tiered_study_accounts_for_replacement_standby_and_global_restart():
    replace, standby = run_study(EXAMPLES / 'training_reliability_tiered.yaml')['cases']
    assert replace['trials'][0]['trace_sha256'] == standby['trials'][0]['trace_sha256']
    for case, started, reconnect in ((replace, 1, 51), (standby, 0, 7)):
        assert case['summary']['completed'] == 1
        storage = case['checkpoint_profile']
        assert storage['storage'] == 'host_memory' and storage['shards'] == 8192
        assert storage['full_write_s'] == 1 and storage['full_load_s'] == 2
        step, rank, job = case['first_trial_incidents']
        assert step['first_commit_at_s'] - step['at_s'] == 27
        assert rank['swapped_ranks'] == rank['host_restore_ranks'] == 1
        assert rank['restarted_ranks'] == started and rank['phase_durations_s']['rebuild'] == reconnect
        assert rank['first_commit_at_s'] < rank['physical_repaired_at_s']
        assert job['restarted_ranks'] == job['host_restore_ranks'] == storage['shards']
        assert job['host_restore_bytes'] == storage['snapshot_bytes']
        assert job['first_commit_at_s'] - job['at_s'] == pytest.approx(288 + 121.2 + 108 + 65.4 + 2 + 20)
        for event in (step, rank, job):
            assert sum(event['phase_durations_s'].values()) == pytest.approx(event['state_loaded_at_s'] - event['at_s'])
    assert replace['trials'][0]['global_stall_s'] - standby['trials'][0]['global_stall_s'] == pytest.approx(110)


def test_standby_common_mode_outage_falls_back_to_a_fresh_process():
    layout = Placement(4, 4, 2, 1, (0, 0, 0), (3,))
    row, (event,) = replay([{'at_s': 5, 'fault': 'host', 'target': 1}], layout=layout,
                           faults={'host': dict(scope='host', repair_s=20)},
                           policy=dict(mode='tiered', spares_per_su=1, swap_s=1, actions={
                               'host': dict(kind='process_restart', replacement='hot_standby',
                                            restart_s=4, rebuild_s=9, standby_rebuild_s=2)}), host_checkpoint=HOST)
    assert row['spare_misses'] == 1 and row['spare_swaps'] == 0
    assert event['workers_available_at_s'] == 25 and event['process_ready_at_s'] == 29
    assert event['communication_ready_at_s'] == 38 and event['first_commit_at_s'] == 49


def test_returned_standby_finishes_background_setup_before_reuse():
    layout = Placement(4, 4, 2, 1, (0, 0, 0), (3,))
    row, events = replay([{'at_s': t, 'fault': 'card', 'target': card, 'repair_s': repair}
                          for t, card, repair in [(1, 0, 2), (10, 1, 20), (45, 3, 20)]],
                         layout=layout, host_checkpoint=HOST,
                         policy=dict(mode='tiered', spares_per_su=1, swap_s=1, actions={
                             'card': dict(kind='process_restart', replacement='hot_standby',
                                          restart_s=5, rebuild_s=8, standby_rebuild_s=2)}))
    # Card 0 is physically back at 3 s. Launch plus advance link setup run until 14 s.
    assert [e['swapped_ranks'] for e in events] == [1, 0, 1]
    assert [e['restarted_ranks'] for e in events] == [0, 1, 0]
    assert row['spare_misses'] == 1


@pytest.mark.parametrize(('fixed_batch', 'write_total', 'first_commit'), [(False, 2, 22), (True, 3, 48)])
def test_interrupted_host_save_retries_with_ranks_available_on_resume(fixed_batch, write_total, first_commit):
    row, (event,) = replay([{'at_s': 11, 'fault': 'card', 'repair_s': 25}], target=6,
                           policy=dict(mode='replica_isolation', wait_for_full_batch=fixed_batch),
                           host_checkpoint=HOST, checkpoint_interval_steps=1)
    assert row['checkpoint_write_s'] == write_total and row['rollback_tokens'] == 0
    assert event['first_commit_at_s'] == first_commit


def test_checkpoint_loss_is_terminal_and_cancels_pending_recovery_milestones():
    row, (crash, power, later) = replay(
        [{'at_s': 25, 'fault': 'crash'}, {'at_s': 26, 'fault': 'power'}, {'at_s': 70, 'fault': 'crash'}],
        faults={'crash': dict(scope='card', repair_s=5), 'power': dict(scope='job', repair_s=30, destroys_host_checkpoint=True)},
        policy=dict(mode='tiered', actions={'crash': dict(kind='process_restart', restart_s=10, rebuild_s=3),
                                           'power': dict(kind='global_maintenance', maintenance_s=1, restart_s=1, rebuild_s=1)}),
        checkpoint_interval_steps=2, host_checkpoint=HOST)
    assert row['durable_checkpoints'] == 1 and row['durable_tokens'] == row['net_tokens'] == 0
    assert power['effect'] == 'host_checkpoint_lost' and power['rollback_tokens'] == 8
    assert crash['physical_repaired_at_s'] == 30 and crash['process_ready_at_s'] is None
    assert later['effect'] == 'job_unrecoverable' and later['first_commit_at_s'] is None
    assert row['wall_s'] == 100 and row['global_stall_s'] == 75
    summary = summarize([row])
    assert summary['unrecoverable'] == 1 and summary['censored'] == 0 and summary['wall_s_p50'] is None


def test_native_tiered_restart_uses_routed_steps_and_serializes_overlapping_recovery():
    data = load_config(EXAMPLES / 'training_reliability_atlas950.yaml').model_dump()
    campaign = data['workload']['training']['pretrain']['reliability']
    campaign.pop('checkpoint_write_s')
    campaign.update(host_checkpoint=HOST, policy=dict(mode='tiered', actions={
        'card_loss': dict(kind='process_restart', restart_s=3, rebuild_s=2)}),
        trace=[{'at_s': 0, 'fault': 'protected_port', 'repair_s': 20}, {'at_s': 0, 'fault': 'card_loss'},
               {'at_s': 1, 'fault': 'card_loss', 'target': 2}])
    case = run(Config.model_validate(data))['training_reliability']['cases'][0]
    first, second = [e for e in case['first_trial_incidents'] if e['effect'] == 'process_restart']
    assert case['degraded_step_profiles'] and first['state_loaded_at_s'] == 6.5
    assert second['phase_durations_s']['control_wait'] == pytest.approx(6.5 - 1.1)
    assert second['state_loaded_at_s'] == 12.5
    assert first['first_commit_at_s'] == pytest.approx(12.5 + case['degraded_step_profiles'][0]['step_time_s'])
    assert case['checkpoint_profile']['full_load_s'] == 4


@pytest.mark.parametrize('update', [
    {'host_checkpoint': None}, {'checkpoint_write_s': 1},
    {'policy': dict(mode='tiered', actions={'typo': dict(kind='step_retry')})},
    {'policy': dict(mode='tiered', actions={'f': dict(kind='step_retry', state_source='host_memory')})},
    {'policy': dict(mode='tiered', actions={'f': dict(kind='process_restart', replacement='hot_standby', restart_s=1, rebuild_s=2)})},
    {'faults': {'f': dict(scope='job', repair_s=0)}},
])
def test_invalid_tiered_policies_fail_at_config_validation(update):
    config = dict(horizon_s=100, faults={'f': dict(scope='card', repair_s=0)},
                  checkpoint_interval_steps=2, host_checkpoint=HOST,
                  policy=dict(mode='tiered', actions={'f': dict(kind='process_restart', restart_s=1, rebuild_s=2)}))
    with pytest.raises(ValueError):
        PretrainReliability.model_validate({**config, **update})
