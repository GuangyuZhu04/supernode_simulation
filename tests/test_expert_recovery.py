"""A lost expert rank uses the right model state and the failed rank's own mirrored input."""
from pathlib import Path

import pytest

from supernode_sim.analysis import run
from supernode_sim.config import read_data


EXAMPLE = Path(__file__).resolve().parents[1] / 'examples' / 'training_reliability_experts.yaml'
FAULT = 28.55e-6
PROTECTED = 141.11302826666656e-6
EXPERT_FLOP = 100_663_296
LOST_FLOP = EXPERT_FLOP * 1_058_192 / 2_195_456
MIRROR_BYTES = 4 * (1_064_960 + 2_785_280)


def scenario(*, at=FAULT, steps=1, horizon=.01, limit=20000, replay=True):
    config = read_data(EXAMPLE)
    pretrain = config['workload']['training']['pretrain']
    pretrain['dataset_tokens'] *= steps
    campaign = pretrain['reliability']
    campaign['horizon_s'] = horizon
    campaign['operator_recovery']['max_trace_events'] = limit
    campaign['policy']['actions']['loss']['expert_replay'] = replay
    campaign['trace'] = [] if at is None else [dict(fault='loss', target=0, at_s=at)]
    case, = run(config)['training_reliability']['cases']
    trial, = case['trials']
    return trial, case['first_trial_incidents'], case['operator_recovery']


def stage(trace, stage):
    return [row for row in trace['events'] if row.get('replica_stage') == stage]


def check_single_step(trial, trace):
    assert not trace['truncated'] and len(trace['events']) == trace['event_count']
    for key, value in trial['operator_recovery']['observed_work'].items():
        assert value == pytest.approx(sum(r[key] for r in trace['events']))


def test_protection_cost_is_paid_on_every_healthy_step():
    steps = 10_003
    plain, _, _ = scenario(at=None, replay=False)
    trial, _, _ = scenario(at=None, steps=steps, horizon=5., limit=0)
    ledger = trial['operator_recovery']
    replica = ledger['replica_recovery']
    assert replica['unprotected_step_s'] == pytest.approx(plain['wall_s'])
    assert replica['protected_step_s'] == pytest.approx(PROTECTED)
    assert trial['wall_s'] == pytest.approx(PROTECTED * steps)
    assert ledger['extra_wall_s'] == 0
    assert replica['mirror_bytes_per_step'] == MIRROR_BYTES
    assert replica['mirror_bytes'] == steps * MIRROR_BYTES
    assert replica['peak_mirror_bytes_per_rank'] == 2_785_280
    assert not any(replica['retained_work_delta'].values())
    # Each mirror runs between SUs and charges HBM once per endpoint.
    overhead = dict(network_payload_bytes=MIRROR_BYTES, network_physical_bytes=4 * MIRROR_BYTES,
                    hbm_bytes=2 * MIRROR_BYTES)
    for key, baseline in plain['operator_recovery']['observed_work'].items():
        assert ledger['observed_work'][key] == pytest.approx(steps * (baseline + overhead.get(key, 0)))


def test_only_the_interrupted_expert_partition_recomputes():
    trial, (incident,), trace = scenario()
    assert incident['effect'] == 'expert_replay'
    assert incident['donors'] == {'dense': 1, 'expert': 2}
    assert trial['completed'] and trial['net_tokens'] == 4096
    assert trial['global_stall_s'] == trial['rollback_tokens'] == 0
    assert trial['wall_s'] == pytest.approx(181.8318602667e-6)
    assert incident['first_commit_at_s'] == pytest.approx(trial['wall_s'])
    ledger = trial['operator_recovery']
    replica = ledger['replica_recovery']
    assert replica['peer_restarts'] == replica['host_fallbacks'] == 0
    assert replica['expert_replays'] == 1
    assert replica['aborted_flops'] == pytest.approx(LOST_FLOP)
    assert replica['replayed_flops'] == EXPERT_FLOP
    aborted, = stage(trace, 'expert_aborted')
    assert aborted['interrupted'] and aborted['end_s'] == pytest.approx(FAULT)
    assert aborted['rank'] == 'npu0' and aborted['hbm_bytes'] == pytest.approx(1_058_192)
    healthy = [r for r in stage(trace, 'expert_kernel') if r['layer'] == 0]
    assert sorted(r['rank'] for r in healthy) == ['npu1', 'npu2', 'npu3']
    donor, = [r for r in healthy if r['rank'] == 'npu2']
    retry, = stage(trace, 'expert_recompute')
    assert retry['donor'] == 'npu2' and retry['expert_input_bytes'] == 262_144
    assert retry['start_s'] == pytest.approx(donor['end_s'])
    assert retry['end_s'] == incident['expert_done_at_s'] == pytest.approx(29.6609066667e-6)
    assert retry['end_s'] < incident['communication_ready_at_s']
    # No new dispatch or combine on the surviving replica.
    assert len([e for e in trace['events'] if '.forward.m0.l0.' in e['event'] and '.dispatch0.' in e['event']]) == 4
    combine = [e for e in trace['events'] if '.forward.m0.l0.' in e['event'] and '.combine0.' in e['event']]
    assert len(combine) == 4 and min(e['start_s'] for e in combine) == incident['rejoined_at_s']
    check_single_step(trial, trace)


def test_shared_so_path_and_activation_return_are_charged_once():
    baseline, _, _ = scenario(at=None)
    trial, (incident,), trace = scenario()
    ledger = trial['operator_recovery']
    replica = ledger['replica_recovery']
    assert replica['dense_state_bytes'] == 1_273_216
    assert replica['expert_state_bytes'] == 1_376_256
    assert replica['weight_bytes'] == 378_496 and replica['optimizer_bytes'] == 2_270_976
    assert replica['context_return_bytes'] == 1_064_960 + 1_048_576
    by_family = {r['state_family']: r for r in stage(trace, 'state_copy')}
    context, = stage(trace, 'expert_return')
    expert = by_family['expert']
    assert by_family['dense']['src'] == 'npu1'
    assert expert['src'] == context['src'] == 'npu2'
    assert expert['dst'] == context['dst'] == 'npu0'
    assert expert['path'] == context['path'] and len(context['path']) == 4
    assert expert['start_s'] == context['start_s'] == pytest.approx(30.75e-6)
    # Two flows share a 100 GB/s NIC after four 1 us hops until the smaller one completes.
    assert incident['state_loaded_at_s'] == pytest.approx(34.75e-6 + 2 * 1_376_256 / 1e11)
    assert incident['rejoined_at_s'] == pytest.approx(34.75e-6 + (1_376_256 + 2_113_536) / 1e11)
    assert not any(ledger['extra_work'].values())
    assert replica['retained_work_delta'] == pytest.approx(dict(npu_flops=LOST_FLOP, hbm_bytes=10_584_208,
        network_payload_bytes=4_763_008, network_physical_bytes=15_232_384, host_dram_bytes=0, h2d_bytes=0, d2h_bytes=0))
    for key, work in baseline['operator_recovery']['observed_work'].items():
        assert ledger['observed_work'][key] == pytest.approx(work + replica['retained_work_delta'][key])


@pytest.mark.parametrize('horizon', [29.2e-6, 40e-6, 65e-6, 70e-6])
def test_only_observed_milestones_and_partial_work_count_at_horizon(horizon):
    trial, (incident,), trace = scenario(horizon=horizon)
    ledger = trial['operator_recovery']
    replica = ledger['replica_recovery']
    assert not trial['completed'] and trial['net_tokens'] == 0 and ledger['extra_wall_s'] is None
    assert incident['first_commit_at_s'] is None and not any(replica['retained_work_delta'].values())
    for key, time in [('expert_done_at_s', 29.6609066667e-6), ('state_loaded_at_s', 62.27512e-6),
                      ('rejoined_at_s', 69.64792e-6)]:
        assert incident[key] == (pytest.approx(time) if horizon >= time else None)
    if horizon == 40e-6:
        assert replica['dense_state_bytes'] == pytest.approx(825_000)
        assert replica['expert_state_bytes'] == pytest.approx(262_500)
        assert replica['context_return_bytes'] == pytest.approx(262_500)
    assert max(row['end_s'] for row in trace['events']) == pytest.approx(horizon)
    check_single_step(trial, trace)


def test_replay_in_second_step_keeps_current_committed_generation_and_trace_totals():
    trial, (incident,), trace = scenario(at=PROTECTED + FAULT, steps=2)
    assert incident['effect'] == 'expert_replay'
    assert incident['resume_step'] == 1 and incident['resume_tokens'] == 4096
    assert trial['net_tokens'] == 8192 and trial['rollback_tokens'] == 0
    assert trial['operator_recovery']['replica_recovery']['mirror_bytes'] == 2 * MIRROR_BYTES
    short, incidents, clipped = scenario(at=PROTECTED + FAULT, steps=2, limit=3)
    assert short == trial and incidents == [incident]
    assert clipped['truncated'] and clipped['events'] == trace['events'][:3]


def test_failure_during_mirroring_does_not_use_an_incomplete_copy():
    trial, (incident,), trace = scenario(at=10e-6)
    assert incident['effect'] == 'replica_restart'
    assert incident['fallback_reason'] == 'no_active_mirrored_expert'
    assert not stage(trace, 'expert_recompute')
    assert trial['operator_recovery']['replica_recovery']['expert_replays'] == 0
    check_single_step(trial, trace)


def test_protect_only_selected_layers_and_identify_the_actual_executing_replica():
    data = read_data(EXAMPLE)
    spec = data['workload']['training']['pretrain']['reliability']
    spec['policy']['actions']['loss']['expert_layers'] = [0]
    case, = run(data)['training_reliability']['cases']
    trace = case['operator_recovery']
    trial, = case['trials']
    assert {e['layer'] for e in stage(trace, 'expert_mirror')} == {0}
    assert trial['operator_recovery']['replica_recovery']['mirror_bytes_per_step'] == 4 * 1_064_960
    retry, = stage(trace, 'expert_recompute')
    assert retry['rank'] == 'npu0' and retry['execution_rank'] == 'npu2'
    assert retry['expert_partition'] == 0 and retry['expert_count'] == 2
    assert trial['wall_s'] < PROTECTED
    check_single_step(trial, trace)


def test_replaying_a_slow_rank_does_not_apply_the_preexisting_limit_twice():
    data = read_data(EXAMPLE)
    spec = data['workload']['training']['pretrain']['reliability']
    spec['faults']['slow'] = dict(scope='link', resources=['npu0.hbm'], bandwidth_fraction=.7, repair_s=1)
    spec['trace'].append(dict(at_s=0, fault='slow'))
    case, = run(data)['training_reliability']['cases']
    trace = case['operator_recovery']
    partial, = stage(trace, 'expert_aborted')
    assert partial['start_s'] == pytest.approx(28.44899047619e-6)
    assert partial['end_s'] == pytest.approx(FAULT)
    assert partial['progress'] == pytest.approx(.09661774137)
    check_single_step(case['trials'][0], trace)


@pytest.mark.parametrize('layers', [[], [0, 0], [-1], [99]])
def test_invalid_layer_selection_is_not_silently_ignored(layers):
    data = read_data(EXAMPLE)
    spec = data['workload']['training']['pretrain']['reliability']
    spec['policy']['actions']['loss']['expert_layers'] = layers
    with pytest.raises(ValueError, match='expert_layers'):
        run(data)
