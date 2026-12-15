"""Recovery of the affected operation, global stalls and commits use different clocks."""
import csv
from pathlib import Path

import pytest

from supernode_sim.analysis import run
from supernode_sim.config import read_data
from supernode_sim.recovery_latency import PLANE_DURATIONS
from supernode_sim.training_reliability import Sensitivity, run_study, write_reliability_report
from tests.test_report_export import artifact_directory


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


def example(name):
    return EXAMPLES / f'training_reliability_{name}.yaml'


def check_latency(row, control, data, overlap=0.):
    assert row['control_plane_s'] == pytest.approx(control)
    assert row['data_plane_s'] == pytest.approx(data)
    assert row['recovery_overlap_s'] == pytest.approx(overlap)
    assert row['data_plane_exposed_s'] == pytest.approx(data - overlap)
    assert row['recovery_total_s'] == pytest.approx(control + data - overlap)
    assert row['control_ready_at_s'] - row['at_s'] == pytest.approx(control)
    assert row['recovery_ready_at_s'] - row['at_s'] == pytest.approx(row['recovery_total_s'])


def test_paired_sensitivities_change_the_schedule_and_preserve_the_trace_and_save_cost():
    study = run_study(example('planes'))
    cases = {(c['policy_name'], c['variant']): c for c in study['cases']}
    assert len({c['trials'][0]['trace_sha256'] for c in cases.values()}) == 1
    for variant, control, data in [('baseline', 8, 6), ('faster_control', 5, 6),
                                   ('faster_data', 8, 3), ('both', 5, 3)]:
        case = cases['restart', variant]
        event, = case['first_trial_incidents']
        check_latency(event, control, data)
        assert event['physical_repaired_at_s'] - event['detected_at_s'] == 2
        assert event['first_commit_at_s'] == event['at_s'] + control + data + 10
        assert case['checkpoint_profile']['full_load_s'] == data
        assert case['trials'][0]['checkpoint_write_s'] == 7
        assert case['trials'][0]['wall_s'] == 89 + control + data
    isolated = cases['isolate', 'baseline']
    event, = isolated['first_trial_incidents']
    check_latency(event, 12, 6, 4)
    assert isolated['trials'][0]['global_stall_s'] == 12
    assert event['communication_ready_at_s'] < event['training_runnable_at_s'] < event['recovery_ready_at_s']
    hidden, = cases['isolate', 'faster_data']['first_trial_incidents']
    check_latency(hidden, 12, 3, 3)
    with artifact_directory() as directory:
        write_reliability_report(study, directory)
        with (directory / 'training_reliability.csv').open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
    for row in rows:
        case = cases[row['policy_name'], row['variant']]
        assert row['recovery_observed'] == '1' and row['recovery_pending'] == '0'
        for key in PLANE_DURATIONS:
            value = case['first_trial_incidents'][0][key]
            assert float(row[key + '_p50']) == float(row[key + '_p95']) == value
            assert case['recovery_latency_by_fault']['lost_card'][key]['observed_p50_s'] == value


@pytest.mark.parametrize('field', ['control_plane_factor', 'data_plane_factor'])
def test_plane_scales_are_nonnegative(field):
    with pytest.raises(ValueError):
        Sensitivity(**{field: -1})


def test_resident_rollback_standby_and_sdc():
    replacement, standby = run_study(example('tiered'))['cases']
    for case, control in ((replacement, 129), (standby, 19)):
        resident, loss, maintenance = case['first_trial_incidents']
        check_latency(resident, 7, 0)
        check_latency(loss, control, case['checkpoint_profile']['one_rank_load_s'])
        check_latency(maintenance, 582.6, 2)
        assert loss['recovery_ready_at_s'] < loss['physical_repaired_at_s']
    case, = run_study(example('sdc'))['cases']
    event, = case['first_trial_incidents']
    check_latency(event, 53, 1)
    assert event['interruption_stall_s'] == 6


@pytest.mark.parametrize(('name', 'control_us', 'endpoint'), [
    ('operators', 100, 'state_loaded_at_s'),
    ('reroute', 2, 'retry_complete_at_s'),
    ('buckets', 2, 'bucket_commit_at_s'),
    ('hsdp_peer', 2.2, 'rejoined_at_s'),
    ('experts', 2.2, 'rejoined_at_s'),
])
def test_local_completion_and_overlap_come_from_the_schedule_even_without_csv_rows(name, control_us, endpoint):
    spec = read_data(example(name))
    campaign = spec['workload']['training']['pretrain']['reliability']
    campaign['operator_recovery']['max_trace_events'] = 0
    result = run(spec)
    case, = result['training_reliability']['cases']
    event = case['first_trial_incidents'][0]
    overlap = 0
    if name == 'experts':
        assert event['expert_started_at_s'] > event['detected_at_s']
        assert event['expert_done_at_s'] < event['communication_ready_at_s']
        overlap = event['expert_done_at_s'] - event['expert_started_at_s']
    if name in ('experts', 'buckets', 'reroute'):
        assert event['interruption_stall_s'] == 0
    if name == 'operators':
        assert 'control_plane_s' not in case['first_trial_incidents'][1]  # pure slowdown
        assert case['summary']['recovery_observed'] == 1
    check_latency(event, control_us * 1e-6, event[endpoint] - event['control_ready_at_s'] + overlap, overlap)
    assert event['recovery_ready_at_s'] == event[endpoint] < event['first_commit_at_s']
    projection = result['metrics']['training_task']['budget_projection']['recovery_incidents'][0]
    assert projection['recovery_total_s'] == event['recovery_total_s']


@pytest.mark.parametrize(('name', 'horizon_us', 'control_us'), [
    ('operators', 100, None), ('operators', 135, 100), ('reroute', 38, 2),
    ('experts', 65, 2.2), ('buckets', 37, 2),
])
def test_partial_observations_are_never_counted_as_zero_or_planned_durations(name, horizon_us, control_us):
    spec = read_data(example(name))
    campaign = spec['workload']['training']['pretrain']['reliability']
    campaign.update(horizon_s=horizon_us * 1e-6, trace=campaign['trace'][:1], trials=2)
    case, = run(spec)['training_reliability']['cases']
    event, = case['first_trial_incidents']
    assert event['control_plane_s'] == (None if control_us is None else pytest.approx(control_us * 1e-6))
    assert event['data_plane_s'] is event['recovery_total_s'] is event['recovery_ready_at_s'] is None
    summary = case['summary']
    assert summary['recovery_observed'] == 0 and summary['recovery_pending'] == 2
    assert summary['recovery_total_s_p50'] is None
    stats = case['recovery_latency_by_fault'][event['fault']]
    assert stats['control_plane_s']['observed'] == (0 if control_us is None else 2)
    assert stats['data_plane_s']['pending_at_end'] == 2
    assert stats['recovery_total_s']['observed_p95_s'] is None
