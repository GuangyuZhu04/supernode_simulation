"""Verify that the modeled communicator is ready before dependent operations run."""
from pathlib import Path

import pytest

from supernode_sim.analysis import run
from supernode_sim.config import FaultCampaign, TrainingRecovery, read_data
from supernode_sim.control_groups import CommunicationGroups
from supernode_sim.reliability import Placement, fault_trace, simulate_trial


def native(name='hccl950'):
    cfg = read_data(Path(__file__).parents[1] / 'examples' / f'training_reliability_{name}.yaml')
    return cfg, cfg['workload']['training']['pretrain']['reliability']


def setup():
    return native()[1]['policy']['control_plane']['communicator']


def case_for(cfg):
    case, = run(cfg)['training_reliability']['cases']
    return case


def test_snapshot_and_cold_init_on_the_same_physical_trace():
    cfg, campaign = native()
    snapshot = case_for(cfg)
    baseline = case_for(native('control')[0])
    del campaign['policy']['control_plane']['communicator']['snapshot']
    cold = case_for(cfg)
    cases = (snapshot, cold, baseline)
    assert len({c['trials'][0]['trace_sha256'] for c in cases}) == 1
    assert all(c['trials'][0]['net_tokens'] == 256 for c in cases)
    assert 'hccl' not in baseline['first_trial_incidents'][0]['control_detail']
    for case, path, rebuild in [(snapshot, 'rank_table_snapshot', 10.5e-6), (cold, 'rank_table_init', 19e-6)]:
        first, second = case['first_trial_incidents']
        plan = first['control_detail']['hccl']
        assert plan['path'] == path
        assert plan['world_size'] == 4 and plan['recovering_ranks'] == 1
        assert plan['subcomm_count'] == plan['transport_pairs'] == 2
        assert first['control_detail']['participants'] == 3
        assert first['control_detail']['rebuild_s'] == pytest.approx(rebuild)
        assert first['phase_durations_s']['rebuild'] == pytest.approx(rebuild)
        assert first['process_ready_at_s'] == pytest.approx(72e-6)
        cursor = first['process_ready_at_s']
        for stage in plan['stages']:
            cursor += stage['duration_s']
            assert stage['completed_at_s'] == pytest.approx(cursor)
        assert plan['stages'][-1]['completed_at_s'] == first['communication_ready_at_s']
        assert cursor == pytest.approx(72e-6 + rebuild)
        loads = [e for e in case['operator_recovery']['events'] if e['phase'] == 'restore']
        assert [e['start_s'] for e in loads] == [e['communication_ready_at_s'] for e in (first, second)]
        assert second['decision_started_at_s'] == first['state_loaded_at_s']
        assert first['data_plane_s'] == baseline['first_trial_incidents'][0]['data_plane_s']
    assert cold['trials'][0]['wall_s'] - snapshot['trials'][0]['wall_s'] == pytest.approx(17e-6)
    assert 'control_hccl_snapshot_parse_s_p95' not in cold['summary']
    assert 'control_hccl_rank_table_load_s_p95' not in snapshot['summary']


def test_partial_rebuild_observes_only_finished_stages_and_does_not_read_state():
    cfg, campaign = native()
    campaign['horizon_s'] = 78e-6
    case = case_for(cfg)
    first, second = case['first_trial_incidents']
    stages = first['control_detail']['hccl']['stages']
    assert [s['name'] for s in stages if s['completed_at_s'] is not None] == [
        'snapshot_parse', 'rank_table_update', 'world_init']
    assert all(s['completed_at_s'] is None for s in second['control_detail']['hccl']['stages'])
    assert first['communication_ready_at_s'] is first['control_plane_s'] is None
    assert not any(e['phase'] == 'restore' for e in case['operator_recovery']['events'])
    stats = case['recovery_latency_by_fault']['loss']
    assert stats['control_hccl_world_init_s']['observed'] == 1
    assert stats['control_hccl_subcomm_init_s']['pending_at_end'] == 2
    assert case['summary']['control_hccl_transport_s_p95'] is None
    assert case['summary']['control_hccl_world_init_s_p95'] == pytest.approx(2e-6)


def test_exact_intermediate_horizon_includes_the_stage_finishing_on_that_tick():
    cfg, campaign = native()
    campaign['horizon_s'] = 74e-6
    first = case_for(cfg)['first_trial_incidents'][0]
    parse, update, *_ = first['control_detail']['hccl']['stages']
    assert parse['completed_at_s'] == pytest.approx(74e-6)
    assert update['completed_at_s'] is first['communication_ready_at_s'] is None


@pytest.mark.parametrize('name', ['buckets', 'hsdp_peer', 'experts'])
def test_rebuild_gates_local_operations_and_preserves_healthy_work(name):
    cfg, campaign = native(name)
    action, = campaign['policy']['actions'].values()
    action['rebuild_s'] = 0
    campaign['policy']['control_plane'] = dict(communicator=setup())
    case = case_for(cfg)
    event, = case['first_trial_incidents']
    plan = event['control_detail']['hccl']
    linked = event['communication_ready_at_s']
    assert plan['stages'][-1]['completed_at_s'] == linked
    if name == 'buckets':
        assert event['effect'] == 'gradient_bucket_retry' and plan['path'] == 'subcomm'
        assert [s['name'] for s in plan['stages']] == ['subcomm_init', 'transport', 'wait_ready']
        assert plan['world_size'] == 0 and plan['transport_pairs'] == 4
        assert linked == pytest.approx(event['physical_repaired_at_s'] + 4e-6)
        assert linked < event['bucket_restored_at_s'] < event['bucket_commit_at_s']
    elif name == 'hsdp_peer':
        assert plan['transport_pairs'] == 6 and plan['transport_batches'] == 3
        copies = [e for e in case['operator_recovery']['events'] if e['phase'] == 'replica_restore']
        assert min(e['start_s'] for e in copies) == linked
    else:
        assert event['effect'] == 'expert_replay'
        assert event['expert_started_at_s'] < linked < event['rejoined_at_s']
        assert event['recovery_overlap_s'] > 0


def test_shared_recovery_has_one_plan_and_step_retry_has_none():
    cfg, campaign = native('hsdp_peer')
    campaign['policy']['actions']['loss']['rebuild_s'] = 0
    campaign['policy']['control_plane'] = dict(communicator=setup())
    campaign['trace'].append(dict(campaign['trace'][0], target=1))
    first, second = case_for(cfg)['first_trial_incidents']
    plan = first['control_detail']['hccl']
    assert plan['recovering_ranks'] == 2
    assert second['shared_recovery_with'] == 1 and second['control_detail']['hccl'] == plan
    assert plan['stages'][-1]['completed_at_s'] == second['communication_ready_at_s']
    campaign['policy']['actions']['loss'] = dict(kind='step_retry', rollback_s=1e-6)
    assert all('hccl' not in e['control_detail'] for e in case_for(cfg)['first_trial_incidents'])


def test_parallel_ranks_and_control_sensitivity_do_not_multiply_volume():
    layout = Placement(8, 8, 4, 0, (0,) * 8, (8,))
    campaign = FaultCampaign(horizon_s=10, faults={'loss': dict(scope='card', repair_s=1)},
                             trace=[dict(at_s=0, fault='loss')])
    policy = TrainingRecovery(control_plane=dict(communicator=setup()), restore_s=.5)
    groups = CommunicationGroups.from_sizes([2, 4, 8], 8)
    _, (event,) = simulate_trial(campaign, policy, layout, 80, lambda _: 2, fault_trace(campaign, layout, 0),
                                 groups=groups, control_plane_factor=3)
    detail = event['control_detail']
    plan = detail['hccl']
    assert (plan['world_size'], plan['subcomm_count'], plan['max_subcomms']) == (8, 6, 2)
    assert (plan['transport_pairs'], plan['max_peers'], plan['transport_batches']) == (20, 5, 3)
    assert detail['rebuild_s'] == pytest.approx(sum(s['duration_s'] for s in plan['stages']))
    assert detail['rebuild_s'] == pytest.approx(3 * (2 + 1 + 3 + 2 + 6 + .5 + 1) * 1e-6)
    assert event['communication_ready_at_s'] == pytest.approx(1 + detail['rebuild_s'])
    assert event['data_plane_s'] == pytest.approx(.5)


def test_shared_transport_limit_applies_to_distinct_pairs_across_all_recovering_ranks():
    cfg, campaign = native()
    comm = campaign['policy']['control_plane']['communicator']
    comm['aggregate_parallel_pairs'] = 2
    single = case_for(cfg)['first_trial_incidents'][0]['control_detail']
    campaign['policy']['actions']['loss'] = dict(kind='global_maintenance', restart_s=0, maintenance_s=0, rebuild_s=0)
    full = case_for(cfg)['first_trial_incidents'][0]['control_detail']
    assert single['hccl']['max_peers'] == full['hccl']['max_peers'] == 2
    assert single['hccl']['transport_batches'] == 1 and full['hccl']['transport_batches'] == 2
    assert full['rebuild_s'] - single['rebuild_s'] == pytest.approx(comm['transport_batch_s'])


@pytest.mark.parametrize('verified,override', [(False, None), (True, None), (False, .002)])
def test_spare_rechecks_snapshot_eligibility_and_standby_replaces_entire_plan(verified, override):
    layout = Placement(5, 5, 1, 1, (0,) * 4, (4,))
    campaign = FaultCampaign(horizon_s=10, faults={'loss': dict(scope='card', repair_s=1)},
                             trace=[dict(at_s=0, fault='loss')],
                             host_checkpoint=dict(weight_shard_bytes=10, d2h_Bps=100, h2d_Bps=100))
    comm = setup()
    comm['snapshot']['verified_spare_mapping'] = verified
    action = dict(kind='process_restart', replacement='hot_standby', restart_s=.1, rebuild_s=0,
                  standby_rebuild_s=override)
    policy = TrainingRecovery(mode='tiered', spares_per_su=1, actions={'loss': action},
                              control_plane=dict(communicator=comm))
    _, (event,) = simulate_trial(campaign, policy, layout, 40, lambda _: 2, fault_trace(campaign, layout, 0))
    assert event['swapped_ranks'] == 1
    detail = event['control_detail']
    if override is not None:
        assert 'hccl' not in detail and detail['standby_override']
        assert event['communication_ready_at_s'] == override
    elif verified:
        assert detail['hccl']['path'] == 'rank_table_snapshot'
    else:
        assert detail['hccl']['fallback_reason'] == 'unverified_spare_mapping'
        assert detail['hccl']['path'] == 'rank_table_init'
        assert event['communication_ready_at_s'] == pytest.approx(17e-6)


@pytest.mark.parametrize('replacement', ['local_spare', 'hot_replace', 'hot_standby'])
def test_wait_for_repair_if_swapping_would_force_a_slower_cold_init(replacement):
    layout = Placement(5, 5, 1, 1, (0,) * 4, (4,))
    campaign = FaultCampaign(horizon_s=20, faults={'loss': dict(scope='card', repair_s=1)},
                             trace=[dict(at_s=0, fault='loss')],
                             host_checkpoint=dict(weight_shard_bytes=10, d2h_Bps=100, h2d_Bps=100))
    comm = dict(setup(), rank_table_load_s=10)
    options = dict(spares_per_su=1, control_plane=dict(communicator=comm))
    if replacement == 'local_spare':
        policy = TrainingRecovery(mode='local_spare', **options)
    else:
        action = dict(kind='process_restart', replacement=replacement, restart_s=0, rebuild_s=0)
        policy = TrainingRecovery(mode='tiered', actions={'loss': action}, **options)
    trial, (event,) = simulate_trial(campaign, policy, layout, 40, lambda _: 2, fault_trace(campaign, layout, 0))
    assert trial['spare_swaps'] == 0
    assert event['control_detail']['hccl']['path'] == 'rank_table_snapshot'
    assert event['communication_ready_at_s'] == pytest.approx(1 + 8.5e-6)


def test_multi_spare_replacement_requires_cold_init_even_with_verified_single_spare():
    layout = Placement(6, 6, 2, 2, (0,) * 4, (4,))
    campaign = FaultCampaign(horizon_s=10, faults={'loss': dict(scope='host', repair_s=1)},
                             trace=[dict(at_s=0, fault='loss')])
    comm = setup()
    comm['snapshot']['verified_spare_mapping'] = True
    policy = TrainingRecovery(mode='local_spare', spares_per_su=2, control_plane=dict(communicator=comm))
    trial, (event,) = simulate_trial(campaign, policy, layout, 40, lambda _: 2, fault_trace(campaign, layout, 0))
    assert trial['spare_swaps'] == 2
    assert event['control_detail']['hccl']['fallback_reason'] == 'multiple_spare_swaps'
    assert event['communication_ready_at_s'] == pytest.approx(17e-6)


def test_hccl_is_an_alternative_to_fixed_or_recursive_doubling_setup():
    with pytest.raises(ValueError, match='rebuild_s'):
        TrainingRecovery(rebuild_s=1, control_plane=dict(communicator=setup()))
    for invalid in (dict(parallel_peers=0), dict(aggregate_parallel_pairs=0), dict(round_trip_s=1), dict(wait_ready_s=-1)):
        with pytest.raises(ValueError):
            TrainingRecovery(control_plane=dict(communicator=dict(setup(), **invalid)))
