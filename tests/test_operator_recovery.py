"""Native fault windows on the four-card example, observed through run()."""
from pathlib import Path

import pytest

from supernode_sim.analysis import run
from supernode_sim.config import load_config


EXAMPLE = Path(__file__).resolve().parents[1] / 'examples' / 'training_reliability_atlas950.yaml'
SHARD = 719_488
HOST_BPS = 54.4e9
LOAD_S = 2e-6 + SHARD / HOST_BPS
STEP_S = 716.514432836601e-6
STEP = dict(npu_flops=61_462_016, hbm_bytes=10_449_408, host_dram_bytes=0,
            network_payload_bytes=544_256, network_physical_bytes=943_616, h2d_bytes=0, d2h_bytes=0)


def scenario(*, tokens=128, **campaign):
    config = load_config(EXAMPLE).model_dump()
    config['workload']['training_steps'] = 1
    reliability = {
        'operator_recovery': {'max_trace_events': 20_000},
        'horizon_s': 1,
        'policy': {'mode': 'tiered', 'actions': {
            'loss': {'kind': 'process_restart', 'restart_s': 0, 'rebuild_s': 0}}},
        'faults': {'loss': {'scope': 'card', 'repair_s': 0}},
        'trace': [{'at_s': 87e-6, 'fault': 'loss'}],
        **campaign,
    }
    config['workload']['training']['pretrain'].update(dataset_tokens=tokens, reliability=reliability)
    return run(config)['training_reliability']['cases'][0]


def work(row):
    return {key: row[key] for key in STEP}


def test_native_interruption_accounts_for_completed_transfers_and_replay_once():
    case = scenario()
    trial, = case['trials']
    incident, = case['first_trial_incidents']
    trace = case['operator_recovery']
    phases = trial['operator_recovery']['by_phase']
    # The four 4 KiB GQA ReduceScatter sends finished. AllGather is still in startup.
    assert work(phases['discarded']) == pytest.approx(dict(
        npu_flops=4_300_800, hbm_bytes=331_264, host_dram_bytes=0, network_payload_bytes=16_384,
        network_physical_bytes=65_536, h2d_bytes=0, d2h_bytes=0))
    assert work(phases['restore']) == pytest.approx(dict(
        npu_flops=0, hbm_bytes=SHARD, host_dram_bytes=SHARD, network_payload_bytes=0,
        network_physical_bytes=0, h2d_bytes=SHARD, d2h_bytes=0))
    assert work(phases['replay']) == pytest.approx(STEP)
    assert phases['discarded']['duration_s'] == pytest.approx(87e-6)
    assert phases['restore']['duration_s'] == pytest.approx(LOAD_S)
    assert phases['replay']['duration_s'] == pytest.approx(STEP_S)
    assert trial['net_tokens'] == 128 and trial['rollback_tokens'] == 0
    assert trial['wall_s'] == pytest.approx(87e-6 + LOAD_S + STEP_S)
    assert trial['global_stall_s'] == pytest.approx(LOAD_S)
    assert incident['training_runnable_at_s'] == pytest.approx(87e-6 + LOAD_S)
    assert incident['first_commit_at_s'] == pytest.approx(trial['wall_s'])
    assert trace['event_count'] == len(trace['events']) and not trace['truncated']
    for key, baseline in STEP.items():
        actual = sum(row[key] for row in trace['events'])
        assert trial['operator_recovery']['extra_work'][key] == pytest.approx(actual - baseline)
        assert actual == pytest.approx(baseline + phases['discarded'][key] + phases['restore'][key])


@pytest.mark.parametrize('target,cut,operation,progress,flops,hbm,payload', [
    (0, 10_240 / 3e12, 'WordEmbedding', .5, 4_096, 40_960, 0),
    (1, 2e-6, 'reduce_scatter', 0, 4_300_800, 298_496, 0),
    # Two 100 MB/s host injection ports share four concurrent SO transfers.
    (2, 30e-6, 'reduce_scatter', .3170791666666667, 4_300_800, 308_886.0501333333, 5_195.0250666667),
    (3, 87e-6, 'all_gather', 0, 4_300_800, 331_264, 16_384),
])
def test_fault_cuts_compute_startup_or_data_in_flight(target, cut, operation, progress, flops, hbm, payload):
    case = scenario(trace=[dict(at_s=cut, fault='loss', target=target)])
    events = case['operator_recovery']['events']
    partial = [e for e in events if e['phase'] == 'discarded' and e['interrupted']]
    assert len(partial) == 4
    for row in partial:
        assert operation in row['event']
        assert row['progress'] == pytest.approx(progress)
        assert row['end_s'] == pytest.approx(cut)
    restore, = [e for e in events if e['phase'] == 'restore']
    assert restore['dst'] == f'npu{target}'
    assert restore['src'] == f'cpu{target // 2}'
    discarded = case['trials'][0]['operator_recovery']['by_phase']['discarded']
    assert discarded['npu_flops'] == pytest.approx(flops)
    assert discarded['hbm_bytes'] == pytest.approx(hbm)
    assert discarded['network_payload_bytes'] == pytest.approx(payload)
    assert discarded['network_physical_bytes'] == pytest.approx(4 * payload)


def test_event_limit_preserves_totals_and_original_event_count():
    full = scenario()
    short = scenario(operator_recovery={'max_trace_events': 3})
    trace = short['operator_recovery']
    assert trace['truncated']
    assert trace['event_count'] == len(full['operator_recovery']['events']) > 3
    assert trace['events'] == full['operator_recovery']['events'][:3]
    assert short['trials'] == full['trials']


def test_second_loss_interrupts_replay_and_both_wait_for_same_commit():
    second = 87e-6 + LOAD_S + 2e-6
    case = scenario(trace=[dict(at_s=87e-6, fault='loss'), dict(at_s=second, fault='loss', target=3)])
    trial, = case['trials']
    assert trial['wall_s'] == pytest.approx(second + LOAD_S + STEP_S)
    assert len(case['first_trial_incidents']) == 2
    for incident in case['first_trial_incidents']:
        assert incident['first_commit_at_s'] == pytest.approx(trial['wall_s'])
    phases = trial['operator_recovery']['by_phase']
    assert phases['discarded']['duration_s'] == pytest.approx(89e-6)
    assert phases['restore']['h2d_bytes'] == pytest.approx(2 * SHARD)
    assert work(phases['replay']) == pytest.approx(STEP)
    assert trial['operator_recovery']['extra_work']['npu_flops'] == pytest.approx(2 * 4_300_800)


def test_horizon_cuts_restore_without_charging_future_work():
    case = scenario(horizon_s=94e-6)
    trial, = case['trials']
    incident, = case['first_trial_incidents']
    assert not trial['completed'] and trial['net_tokens'] == 0
    assert incident['training_runnable_at_s'] is None and incident['first_commit_at_s'] is None
    assert trial['global_stall_s'] == pytest.approx(7e-6)
    events = case['operator_recovery']['events']
    assert not any(e['phase'] == 'replay' for e in events)
    restore, = [e for e in events if e['phase'] == 'restore']
    transferred = 5e-6 * HOST_BPS  # 7 us in view, of which 2 us are startup.
    assert restore['interrupted'] and restore['end_s'] == pytest.approx(94e-6)
    assert restore['progress'] == pytest.approx(transferred / SHARD)
    for key in ('h2d_bytes', 'hbm_bytes', 'host_dram_bytes'):
        assert restore[key] == pytest.approx(transferred)
    assert trial['operator_recovery']['extra_work']['h2d_bytes'] == pytest.approx(transferred)


def test_stale_checkpoint_reloads_all_ranks_and_accounts_for_rolled_back_step():
    case = scenario(tokens=256, trace=[dict(at_s=STEP_S + 87e-6, fault='loss')])
    trial, = case['trials']
    phases = trial['operator_recovery']['by_phase']
    assert trial['rollback_tokens'] == 128 and trial['net_tokens'] == 256
    assert work(phases['rolled_back']) == pytest.approx(STEP)
    assert phases['restore']['h2d_bytes'] == pytest.approx(4 * SHARD)
    assert phases['restore']['duration_s'] == pytest.approx(2e-6 + 2 * SHARD / HOST_BPS)
    for key in STEP:
        extra = sum(phases[phase][key] for phase in ('rolled_back', 'restore', 'discarded'))
        assert trial['operator_recovery']['extra_work'][key] == pytest.approx(extra)


@pytest.mark.parametrize('start,delay', [(1e-6, 0), (30e-6, 1e-6)])
def test_short_slowdown_only_costs_time_during_active_transfer(start, delay):
    case = scenario(policy={'mode': 'global_restart'}, trace=[dict(at_s=start, fault='slow')],
                    faults={'slow': dict(scope='link', resources=['cpu0.nic.tx', 'cpu0.nic.rx'],
                                         bandwidth_fraction=.5, repair_s=2e-6)})
    trial, = case['trials']
    counters = trial['operator_recovery']
    assert trial['global_stall_s'] == 0
    assert trial['wall_s'] == pytest.approx(STEP_S + delay)
    assert work(counters['by_phase']['disrupted']) == pytest.approx(STEP)
    assert work(counters['extra_work']) == dict.fromkeys(STEP, 0)


def test_aborted_checkpoint_charges_only_transferred_prefix_as_extra_work():
    case = scenario(tokens=256, checkpoint_interval_steps=1, trace=[dict(at_s=STEP_S + 7e-6, fault='loss')])
    trial, = case['trials']
    incident, = case['first_trial_incidents']
    assert incident['resume_step'] == 0 and incident['host_restore_ranks'] == 4
    assert trial['rollback_tokens'] == 128 and trial['durable_checkpoints'] == 1
    counters = trial['operator_recovery']
    phases = counters['by_phase']
    aborted = phases['aborted_checkpoint']
    # Two hosts, each sharing one port between two writers after 2 us of startup.
    written = 2 * HOST_BPS * 5e-6
    assert aborted['duration_s'] == pytest.approx(7e-6)
    for key in ('d2h_bytes', 'hbm_bytes', 'host_dram_bytes'):
        assert aborted[key] == pytest.approx(written)
        assert phases['checkpoint'][key] == pytest.approx(4 * SHARD)
    assert trial['checkpoint_write_s'] == pytest.approx(7e-6 + case['checkpoint_profile']['full_write_s'])
    extra = counters['extra_work']
    assert extra['d2h_bytes'] == pytest.approx(written)
    assert extra['host_dram_bytes'] == pytest.approx(written + 4 * SHARD)
    assert extra['hbm_bytes'] == pytest.approx(written + 4 * SHARD + STEP['hbm_bytes'])
    partial = [row for row in case['operator_recovery']['events'] if row['phase'] == 'aborted_checkpoint']
    assert len(partial) == 4 and all(row['interrupted'] for row in partial)
    assert sum(row['d2h_bytes'] for row in partial) == pytest.approx(written)


def test_replay_later_rolled_back_has_one_phase_and_one_copy_in_trace():
    first_commit = 87e-6 + LOAD_S + STEP_S
    case = scenario(tokens=256, trace=[dict(at_s=87e-6, fault='loss'),
                                       dict(at_s=first_commit + 87e-6, fault='loss')])
    trial, = case['trials']
    assert trial['rollback_tokens'] == 128 and trial['net_tokens'] == 256
    counters = trial['operator_recovery']
    phases = counters['by_phase']
    assert work(phases['rolled_back']) == pytest.approx(STEP)
    assert work(phases['replay']) == pytest.approx({key: 2 * value for key, value in STEP.items()})
    assert phases['restore']['h2d_bytes'] == pytest.approx(5 * SHARD)
    rows = case['operator_recovery']['events']
    assert len(rows) == case['operator_recovery']['event_count']
    assert [row['start_s'] for row in rows] == sorted(row['start_s'] for row in rows)
    training = [(row['attempt'], row['event']) for row in rows if row['phase'] != 'restore']
    assert len(training) == len(set(training))
    for key, baseline in STEP.items():
        assert sum(row[key] for row in rows) == pytest.approx(2 * baseline + counters['extra_work'][key])
    assert max(r['end_s'] for r in rows if r['phase'] == 'rolled_back') == pytest.approx(first_commit)
    assert min(r['start_s'] for r in rows if r['phase'] == 'replay') > first_commit


def test_card_loss_at_end_of_hundredth_degraded_cycle_keeps_last_checkpoint():
    faults = {'slow': dict(scope='link', resources=['cpu0.nic.tx'], bandwidth_fraction=.5, repair_s=1),
              'loss': dict(scope='card', repair_s=0)}
    slow = dict(at_s=0, fault='slow')
    reference = scenario(faults=faults, trace=[slow], checkpoint_interval_steps=1)
    step = reference['degraded_step_profiles'][0]['step_time_s']
    save = reference['checkpoint_profile']['full_write_s']
    cut = 100 * (step + save)
    case = scenario(tokens=101 * 128, checkpoint_interval_steps=1, faults=faults,
                    trace=[slow, dict(at_s=cut, fault='loss')], operator_recovery={'max_trace_events': 4})
    trial, = case['trials']
    loss = case['first_trial_incidents'][1]
    assert loss['resume_step'] == 100 and loss['host_restore_ranks'] == 1
    assert trial['rollback_tokens'] == 0 and trial['durable_checkpoints'] == 100
    assert trial['checkpoint_write_s'] == pytest.approx(100 * save)
    assert trial['operator_recovery']['extra_work']['d2h_bytes'] == 0
    assert trial['wall_s'] == pytest.approx(cut + LOAD_S + step)


@pytest.mark.parametrize('degraded', [False, True])
def test_bulk_checkpoint_cycles_keep_only_first_trial_event_prefix(degraded):
    steps, interval = 100_003, 3
    saves = (steps - 1) // interval
    horizon = 1000
    faults = {'slow': dict(scope='link', resources=['cpu0.nic.tx'], bandwidth_fraction=.5, repair_s=horizon)}
    case = scenario(tokens=steps * 128, horizon_s=horizon, trials=2, checkpoint_interval_steps=interval,
                    faults=faults, trace=[dict(at_s=0, fault='slow')] if degraded else [],
                    policy={'mode': 'global_restart'}, operator_recovery={'max_trace_events': 5})
    step = case['degraded_step_profiles'][0]['step_time_s'] if degraded else case['healthy_step_s']
    save = case['checkpoint_profile']['full_write_s']
    trace = case['operator_recovery']
    assert trace['truncated'] and len(trace['events']) == 5
    assert all(row['trial'] == 0 for row in trace['events'])
    assert trace['event_count'] == 4 * saves + (191 * steps if degraded else 0)
    assert len(case['trials']) == 2
    for trial in case['trials']:
        assert trial['net_tokens'] == steps * 128 and trial['durable_checkpoints'] == saves
        assert trial['wall_s'] == pytest.approx(steps * step + saves * save)
        phases = trial['operator_recovery']['by_phase']
        assert phases['checkpoint']['d2h_bytes'] == pytest.approx(saves * 4 * SHARD)
        if degraded:
            assert phases['disrupted']['npu_flops'] == pytest.approx(steps * STEP['npu_flops'])
        assert work(trial['operator_recovery']['extra_work']) == dict.fromkeys(STEP, 0)


@pytest.mark.parametrize('campaign', [
    dict(policy={'mode': 'global_restart', 'restore_s': .1}),
    dict(checkpoint_interval_steps=1, checkpoint_write_s=.1),
    dict(policy={'mode': 'replica_isolation'}),
    dict(policy={'mode': 'local_spare', 'spares_per_su': 1}),
    dict(faults={'loss': dict(scope='card', repair_s=0, behavior='silent_corruption')},
         policy={'mode': 'tiered', 'actions': {'loss': {'kind': 'trusted_rollback'}}}),
    dict(operator_recovery={'max_trace_events': -1}),
])
def test_operator_recovery_rejects_incompatible_settings(campaign):
    with pytest.raises(ValueError, match='operator_recovery'):
        scenario(**campaign)


def test_operator_example_wall_clock_and_total_work_compare_with_same_save_policy():
    config = load_config(EXAMPLE.with_name('training_reliability_operators.yaml')).model_dump()
    config['workload']['training_steps'] = 2  # reliability still uses a single optimizer step
    result = run(config)
    projection = result['metrics']['training_task']['budget_projection']['operator_recovery']
    case, = result['training_reliability']['cases']
    trial, = case['trials']
    loss, slow = case['first_trial_incidents']
    assert projection['event_count'] == 405
    assert case['healthy_step_s'] == pytest.approx(STEP_S)
    assert loss['training_runnable_at_s'] == pytest.approx(130e-6 + LOAD_S)
    assert loss['first_commit_at_s'] == pytest.approx(130e-6 + LOAD_S + STEP_S)
    assert slow['interruption_stall_s'] == 0
    assert projection['by_phase']['disrupted']['duration_s'] == pytest.approx(STEP_S + 10e-6)
    config['workload']['training']['pretrain']['reliability']['trace'] = []
    baseline = run(config)['training_reliability']['cases'][0]['trials'][0]
    assert projection['baseline_wall_s'] == pytest.approx(baseline['wall_s'])
    assert projection['extra_wall_s'] == pytest.approx(trial['wall_s'] - baseline['wall_s'])
    assert projection['extra_wall_s'] == pytest.approx(140e-6 + LOAD_S)
    for key in STEP:
        delta = projection['observed_work'][key] - baseline['operator_recovery']['observed_work'][key]
        assert delta == pytest.approx(projection['extra_work'][key])


def test_global_restart_and_resident_step_retry_choose_different_state_sources():
    global_case = scenario(policy={'mode': 'global_restart', 'rebuild_s': 12e-6})
    attempt = global_case['trials'][0]
    assert attempt['global_stall_s'] == pytest.approx(12e-6 + global_case['checkpoint_profile']['full_load_s'])
    assert attempt['operator_recovery']['extra_work']['h2d_bytes'] == 4 * SHARD
    local = scenario(policy={'mode': 'tiered', 'actions': {'loss': {'kind': 'step_retry', 'rollback_s': 2e-6}}})
    assert local['trials'][0]['global_stall_s'] == pytest.approx(2e-6)
    assert local['trials'][0]['operator_recovery']['extra_work']['h2d_bytes'] == 0


def test_short_host_link_fault_slows_the_actual_restore_and_replay_keeps_its_cause():
    case = scenario(faults={
        'loss': dict(scope='card', repair_s=0),
        'slow': dict(scope='link', resources=['cpu0.host.tx'], bandwidth_fraction=.5, repair_s=4e-6),
        'fabric': dict(scope='link', resources=['cpu0.nic.tx'], bandwidth_fraction=.5, repair_s=2e-6),
    }, trace=[dict(at_s=87e-6, fault='loss'), dict(at_s=90e-6, fault='slow'),
              dict(at_s=200e-6, fault='fabric')])
    first = case['first_trial_incidents'][0]
    assert first['phase_durations_s']['host_load'] == pytest.approx(LOAD_S + 2e-6)
    assert first['state_loaded_at_s'] == pytest.approx(87e-6 + LOAD_S + 2e-6)
    assert {r['incident'] for r in case['operator_recovery']['events'] if r['phase'] == 'replay'} == {1}


def test_partial_compute_during_overlapping_impairments_uses_minimum_live_cap():
    # Embedding is normally HBM-bound. Restrict the HBM port to 50%, then 25%,
    # then back to 50% before interrupting at t=4 ns.
    faults = {'loss': dict(scope='card', repair_s=0)}
    for name, fraction, duration in [('half', .5, 5e-9), ('quarter', .25, 2e-9)]:
        faults[name] = dict(scope='link', resources=['npu0.hbm'], bandwidth_fraction=fraction, repair_s=duration)
    case = scenario(faults=faults, trace=[dict(at_s=0, fault='half'), dict(at_s=1e-9, fault='quarter'),
                                        dict(at_s=4e-9, fault='loss')])
    embedding, = [r for r in case['operator_recovery']['events']
                  if r['phase'] == 'discarded' and 'npu0.WordEmbedding' in r['event']]
    assert embedding['hbm_bytes'] == pytest.approx(3e12 * 1.5e-9)
    assert embedding['progress'] == pytest.approx(4500 / 20480)


def test_incomplete_replay_is_observed_but_not_charged_as_an_extra_whole_step():
    trial, = scenario(horizon_s=87e-6 + LOAD_S + 2e-6)['trials']
    ledger = trial['operator_recovery']
    assert not trial['completed'] and ledger['extra_wall_s'] is None
    assert 'replay' not in ledger['by_phase']
    assert ledger['by_phase']['incomplete']['duration_s'] == pytest.approx(2e-6)
    assert ledger['observed_work']['npu_flops'] == 2 * 4_300_800
    assert ledger['extra_work']['npu_flops'] == 4_300_800
