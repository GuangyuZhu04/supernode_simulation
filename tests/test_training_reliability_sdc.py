"""Trusted recovery after a traced first corruption, with a delayed detection."""

import json
from pathlib import Path

import pytest

from supernode_sim.analysis import run
from supernode_sim.config import Config, PretrainReliability, load_config
from supernode_sim.training_reliability import run_study


def campaign(trace, horizon=30):
    return dict(horizon_s=horizon, checkpoint_interval_steps=2,
                host_checkpoint=dict(weight_shard_bytes=1, d2h_Bps=1, h2d_Bps=1),
                faults={'sdc': dict(scope='card', behavior='silent_corruption', repair_s=1)},
                trace=[dict(fault='sdc', **event) for event in trace],
                policy=dict(mode='tiered', actions={'sdc': dict(kind='trusted_rollback', rebuild_s=0.5)}))


def study(tmp_path, config, target):
    spec = dict(config, target_tokens=target, clusters={'tiny': dict(
        installed_cards=2, su_size=2, cards_per_host=1, cards_per_replica=1, tokens_per_replica_step=5,
        step_time_s=1, source=dict(status='assumed', description='One second synthetic step'))})
    spec['policies'] = {'recover': spec.pop('policy')}
    path = tmp_path / 'sdc.json'
    path.write_text(json.dumps(spec), encoding='utf-8')
    case, = run_study(path)['cases']
    return case['trials'][0], case['first_trial_incidents']


def test_delayed_detection_rewinds_past_completed_contaminated_checkpoints(tmp_path):
    result, (event,) = study(tmp_path, campaign([dict(at_s=3.5, detect_s=3.5)]), 60)
    assert event['trusted_checkpoint_step'] == 2 and event['resume_tokens'] == 20
    assert event['latest_written_checkpoint_at_quarantine'] == 4
    assert event['quarantined_at_s'] == 7 and event['rollback_tokens'] == 30
    assert sum(event['phase_durations_s'].values()) == event['state_loaded_at_s'] - event['at_s']
    assert event['affected_ranks'] == 1 and event['host_restore_ranks'] == 2
    assert event['training_runnable_at_s'] == 9.5 and event['interruption_stall_s'] == 2.5
    assert event['first_commit_at_s'] == 10.5 and event['full_throughput_at_s'] == 9.5
    assert result['completed'] and result['wall_s'] == 14.5 and result['global_stall_s'] == 2.5


@pytest.mark.parametrize(('at_s', 'delay', 'anchor', 'lost'), [
    (2.5, 0, 0, 20), (2.5, 1.5, 0, 30), (3, 0, 20, 0)])
def test_snapshot_must_have_committed_before_contamination(tmp_path, at_s, delay, anchor, lost):
    result, (event,) = study(tmp_path, campaign([dict(at_s=at_s, detect_s=delay)]), 60)
    assert event['trusted_checkpoint_tokens'] == anchor
    assert result['rollback_tokens'] == lost and result['completed']


@pytest.mark.parametrize(('horizon', 'rollback', 'wait'), [(8, 0, 3), (9.5, 20, 4.5)])
def test_apparent_completion_remains_unverified_at_horizon(tmp_path, horizon, rollback, wait):
    # Nominal target reached at 5 s. First SDC alarm is at 9.5 s.
    case, (event,) = study(tmp_path, campaign([dict(at_s=3.5, detect_s=6)], horizon), 40)
    assert not case['completed'] and case['wall_s'] == horizon and case['net_tokens'] == 20
    assert case['durable_tokens'] == 20 and case['rollback_tokens'] == rollback
    assert case['pending_rollback_tokens'] == 20 - rollback and case['verification_wait_s'] == wait
    assert event['first_commit_at_s'] is None and event['full_throughput_at_s'] is None
    assert event['training_runnable_at_s'] is None and event['interruption_stall_s'] is None


def test_overlapping_corruptions_share_the_earliest_trusted_checkpoint(tmp_path):
    # The second source (on the other host) raises the first alarm at 7 s.
    result, (first, second) = study(tmp_path, campaign([
        dict(at_s=3.5, detect_s=6), dict(at_s=6.5, detect_s=0.5, target=1)]), 60)
    assert first['trusted_checkpoint_step'] == second['trusted_checkpoint_step'] == 2
    assert first['quarantined_at_s'] == second['quarantined_at_s'] == 7
    assert first['host_restore_ranks'] == 2 and second['host_restore_ranks'] == 0
    assert result['rollback_tokens'] == 30 and second['rollback_tokens'] == 0
    assert first['first_commit_at_s'] == second['first_commit_at_s'] == 13


def test_terminal_power_loss_during_sdc_detection_invalidates_trusted_copy(tmp_path):
    config = campaign([dict(at_s=3.5, detect_s=6)])
    config['faults']['power'] = dict(scope='job', repair_s=0, destroys_host_checkpoint=True)
    config['policy']['actions']['power'] = dict(kind='global_maintenance', maintenance_s=0, restart_s=0, rebuild_s=0)
    config['trace'].append(dict(at_s=6.5, fault='power'))
    result, (sdc, _) = study(tmp_path, config, 60)
    assert result['unrecoverable'] and result['durable_tokens'] == result['net_tokens'] == 0
    assert sdc['first_commit_at_s'] is None


def test_native_job_wide_numerical_corruption_recovers_all_shards():
    data = load_config(Path(__file__).parents[1] / 'examples/training_reliability_atlas950.yaml').model_dump()
    config = campaign([dict(at_s=0, detect_s=0)])
    config['faults']['sdc']['scope'] = 'job'
    data['workload']['training']['pretrain']['reliability'] = config
    case, = run(Config.model_validate(data))['training_reliability']['cases']
    event, = case['first_trial_incidents']
    assert event['affected_ranks'] == event['host_restore_ranks'] == 4
    assert event['resume_tokens'] == 0 and event['first_commit_at_s'] > event['state_loaded_at_s']


def test_sdc_configuration_requires_a_trusted_recovery_source_and_explicit_onsets():
    spec = campaign([dict(at_s=0)])
    for bad in (dict(spec, host_checkpoint=None), dict(spec, policy=dict(mode='global_restart')),
                dict(spec, faults={'sdc': dict(scope='card', repair_s=0)}),
                dict(spec, faults={'sdc': dict(spec['faults']['sdc'], rate_per_unit_hour=1)})):
        with pytest.raises(ValueError):
            PretrainReliability.model_validate(bad)
