"""Black-box timing, rank identity and work conservation for native HSDP peer recovery."""
from pathlib import Path

import pytest

from supernode_sim.analysis import run
from supernode_sim.config import read_data


EXAMPLE = Path(__file__).resolve().parents[1] / 'examples' / 'training_reliability_hsdp_peer.yaml'
STEP = 250.50738639842803e-6
CUT = 260e-6
READY = CUT + (0.2 + 1 + 0.5 + 0.5) * 1e-6
STARTUP = 4 * 5e-6
LINK = 50e9 * .85
DENSE, EXPERT = 10136, 21504
COPY = STARTUP + (DENSE + EXPERT) / LINK


def campaign(config):
    return config['workload']['training']['pretrain']['reliability']


def simulate(config):
    case, = run(config)['training_reliability']['cases']
    trial, = case['trials']
    return trial, case['first_trial_incidents'], case['operator_recovery']


def test_two_donors_preserve_the_last_committed_step_and_share_egress():
    config = read_data(EXAMPLE)
    trial, (loss,), trace = simulate(config)
    ledger = trial['operator_recovery']
    migration = ledger['by_phase']['replica_restore']
    counters = ledger['replica_recovery']
    assert trial['completed'] and trial['net_tokens'] == 128
    assert trial['durable_tokens'] == 0
    assert trial['rollback_tokens'] == loss['rollback_tokens'] == 0
    assert loss['resume_step'] == 1
    assert loss['effect'] == 'replica_restart' and loss['host_restore_bytes'] == 0
    assert loss['donors'] == {'dense': 5, 'expert': 4}
    assert loss['state_loaded_at_s'] == pytest.approx(READY + COPY)
    assert loss['rejoined_at_s'] == pytest.approx(READY + COPY)
    assert loss['first_commit_at_s'] == pytest.approx(READY + COPY + STEP)
    assert trial['wall_s'] == pytest.approx(READY + COPY + STEP)
    assert trial['global_stall_s'] == pytest.approx(READY - CUT + COPY)
    assert migration['duration_s'] == pytest.approx(COPY)
    assert counters['peer_restarts'] == 1 and counters['host_fallbacks'] == 0
    assert counters['dense_state_bytes'] == pytest.approx(DENSE)
    assert counters['expert_state_bytes'] == pytest.approx(EXPERT)
    assert counters['weight_bytes'] == pytest.approx(4520)
    assert counters['optimizer_bytes'] == pytest.approx(27120)
    assert migration['h2d_bytes'] == migration['d2h_bytes'] == migration['host_dram_bytes'] == 0
    assert migration['npu_flops'] == 0
    assert migration['network_payload_bytes'] == pytest.approx(DENSE + EXPERT)
    assert migration['network_physical_bytes'] == pytest.approx(4 * (DENSE + EXPERT))
    assert migration['hbm_bytes'] == pytest.approx(2 * (DENSE + EXPERT))
    copies = [row for row in trace['events'] if row.get('replica_stage') == 'state_copy']
    assert len(copies) == 2
    for row in copies:
        family = row['state_family']
        assert row['src'] == f"npu{loss['donors'][family]}" and row['dst'] == 'npu0'
        assert row['progress'] == 1 and not row['interrupted']
        assert row['weight_bytes'] == {'dense': 1448, 'expert': 3072}[family]
        assert row['optimizer_bytes'] == 6 * row['weight_bytes']
        assert row['start_s'] == pytest.approx(READY)
        # The smaller shard shares a common NIC until it completes, then the
        # remaining flow receives the entire link. Neither is a serial H2D.
        expected = 2 * DENSE if family == 'dense' else DENSE + EXPERT
        assert row['end_s'] == pytest.approx(READY + STARTUP + expected / LINK)

    campaign(config)['trace'] = []
    healthy, _, _ = simulate(config)
    for key, extra in ledger['extra_work'].items():
        assert extra == pytest.approx(ledger['by_phase']['discarded'][key] + migration[key])
        assert ledger['observed_work'][key] == pytest.approx(
            healthy['operator_recovery']['observed_work'][key] + extra)


def test_replica_migration_during_short_nic_degradation_keeps_all_bytes():
    config = read_data(EXAMPLE)
    spec = campaign(config)
    spec['faults']['slow'] = dict(scope='link', resources=['cpu1.nic.tx'],
                                bandwidth_fraction=.5, repair_s=.2e-6)
    spec['trace'].append(dict(at_s=READY + STARTUP + .1e-6, fault='slow'))
    trial, (loss, _), _ = simulate(config)
    migration = trial['operator_recovery']['by_phase']['replica_restore']
    assert loss['state_loaded_at_s'] == pytest.approx(READY + COPY + .1e-6)
    assert migration['duration_s'] == pytest.approx(COPY + .1e-6)
    assert migration['network_payload_bytes'] == pytest.approx(DENSE + EXPERT)


def test_window_cuts_second_shard_in_flight_and_counts_only_observed_bytes():
    config = read_data(EXAMPLE)
    campaign(config)['horizon_s'] = READY + STARTUP + .5e-6
    trial, (loss,), trace = simulate(config)
    assert not trial['completed'] and trial['net_tokens'] == 64 and trial['rollback_tokens'] == 0
    assert loss['state_loaded_at_s'] is None and loss['rejoined_at_s'] is None
    assert loss['first_commit_at_s'] is None and loss['training_runnable_at_s'] is None
    ledger = trial['operator_recovery']
    counters = ledger['replica_recovery']
    assert ledger['extra_wall_s'] is None and 'replay' not in ledger['by_phase']
    sent = .5e-6 * LINK
    assert counters['dense_state_bytes'] == pytest.approx(DENSE)
    assert counters['expert_state_bytes'] == pytest.approx(sent - DENSE)
    assert counters['weight_bytes'] + counters['optimizer_bytes'] == pytest.approx(sent)
    migration = ledger['by_phase']['replica_restore']
    assert migration['network_payload_bytes'] == pytest.approx(sent)
    assert migration['hbm_bytes'] == pytest.approx(2 * sent)
    assert migration['network_physical_bytes'] == pytest.approx(4 * sent)
    expert, = [r for r in trace['events'] if r.get('state_family') == 'expert']
    assert expert['interrupted'] and expert['progress'] == pytest.approx((sent - DENSE) / EXPERT)
    assert expert['weight_bytes'] + expert['optimizer_bytes'] == pytest.approx(sent - DENSE)


def test_event_limit_never_changes_peer_selection_or_work():
    config = read_data(EXAMPLE)
    trial, records, complete = simulate(config)
    campaign(config)['operator_recovery']['max_trace_events'] = 0
    short, clipped_records, trace = simulate(config)
    assert short == trial and clipped_records == records
    assert trace['truncated'] and not trace['events']
    assert trace['event_count'] == len(complete['events'])


def test_missing_expert_replica_means_one_global_host_restore_and_no_partial_peer_copy():
    config = read_data(EXAMPLE)
    # npu0 and npu4 now hold complementary halves of one expert shard. A
    # dense replica survives, but there is no replica of npu0's expert slice.
    config['execution']['fsdp_domain']['expert_degree'] = 2
    campaign(config)['trace'][0]['at_s'] = 380e-6
    trial, (loss,), trace = simulate(config)
    ledger = trial['operator_recovery']
    assert loss['effect'] == 'process_restart' and loss['fallback_reason']
    assert loss['resume_step'] == 0 and loss['rollback_tokens'] == trial['rollback_tokens'] == 64
    assert loss['host_restore_bytes'] == 8 * 20888
    assert ledger['by_phase']['restore']['h2d_bytes'] == pytest.approx(8 * 20888)
    assert ledger['replica_recovery']['host_fallbacks'] == 1
    assert ledger['replica_recovery']['peer_restarts'] == 0
    assert 'replica_restore' not in ledger['by_phase']
    assert not any(r.get('replica_stage') == 'state_copy' for r in trace['events'])
    assert trial['completed'] and trial['net_tokens'] == 128


@pytest.mark.parametrize('bad', ['wrong_scope', 'missing_operators', 'offload'])
def test_replica_restart_rejects_unsupported_inputs(bad):
    config = read_data(EXAMPLE)
    if bad == 'wrong_scope':
        campaign(config)['faults']['loss']['scope'] = 'host'
    elif bad == 'missing_operators':
        del campaign(config)['operator_recovery']
    else:
        config['execution']['features'] = dict(optimizer_offload=True)
    with pytest.raises(ValueError, match='replica_restart'):
        run(config)


def test_simultaneous_losses_share_one_migration_with_only_surviving_sources():
    config = read_data(EXAMPLE)
    campaign(config)['trace'].append(dict(at_s=CUT, fault='loss', target=1))
    trial, (first, second), trace = simulate(config)
    assert first['donors'] == {'dense': 5, 'expert': 4}
    assert second['donors'] == {'dense': 4, 'expert': 5} and second['shared_recovery_with'] == 1
    assert second['state_loaded_at_s'] == first['state_loaded_at_s'] == pytest.approx(
        READY + STARTUP + 2 * (DENSE + EXPERT) / LINK)
    assert trial['rollback_tokens'] == 0
    copies = [r for r in trace['events'] if r.get('replica_stage') == 'state_copy']
    assert len(copies) == 4 and {r['start_s'] for r in copies} == {first['communication_ready_at_s']}
    assert sum(r['network_payload_bytes'] for r in copies) == 2 * (DENSE + EXPERT)


def test_simultaneous_loss_of_the_expert_donor_loads_one_consistent_host_version():
    config = read_data(EXAMPLE)
    campaign(config)['trace'].append(dict(at_s=CUT, fault='loss', target=4, repair_s=5e-6))
    trial, incidents, trace = simulate(config)
    assert {e['effect'] for e in incidents} == {'process_restart'}
    assert sum(e['host_restore_ranks'] for e in incidents) == 8
    assert sum(e['rollback_tokens'] for e in incidents) == trial['rollback_tokens'] == 64
    assert trial['operator_recovery']['extra_work']['h2d_bytes'] == 8 * (DENSE + EXPERT)
    assert not any(e.get('replica_stage') == 'state_copy' for e in trace['events'])
    assert min(e['start_s'] for e in trace['events'] if e['phase'] == 'restore') == pytest.approx(CUT + 6.2e-6)


def test_failure_at_previous_rejoin_cannot_lose_a_committed_step():
    config = read_data(EXAMPLE)
    campaign(config)['trace'].append(dict(at_s=READY + COPY, fault='loss', target=1))
    trial, (first, second), _ = simulate(config)
    assert first['rejoined_at_s'] == pytest.approx(READY + COPY)
    assert second['effect'] == 'replica_restart' and not trial['rollback_tokens']


def test_interrupted_transfer_does_not_bill_future_service_and_falls_back_to_host():
    config = read_data(EXAMPLE)
    campaign(config)['trace'].append(dict(at_s=READY + STARTUP + .5e-6, fault='loss', target=4))
    trial, (first, second), _ = simulate(config)
    assert first['rejoined_at_s'] is None
    assert second['fallback_reason'] == 'overlapping_recovery' and second['host_restore_ranks'] == 8
    costs = trial['operator_recovery']
    assert costs['by_phase']['replica_restore']['network_payload_bytes'] == pytest.approx(LINK * .5e-6)
    assert costs['extra_work']['h2d_bytes'] == 8 * (DENSE + EXPERT)


def test_optimizer_writes_in_flight_require_a_full_restore_even_before_first_commit():
    config = read_data(EXAMPLE)
    campaign(config)['trace'][0]['at_s'] = .0002504803663984279
    trial, (loss,), _ = simulate(config)
    assert loss['fallback_reason'] == 'optimizer_update_in_progress' and loss['host_restore_ranks'] == 8
    assert trial['rollback_tokens'] == 0
