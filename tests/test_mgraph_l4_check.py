"""Independent re-simulation catches limits hidden by a duration-only edit."""

import json
from pathlib import Path

import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_replay import run_l4_replay
from supernode_sim.fidelity_replay_export import write_replay_report
from supernode_sim.mgraph import Edit, Execution, Experiment, Replay
from supernode_sim.mgraph_import import from_l4
from supernode_sim.mgraph_l4 import check_l4
from supernode_sim.training_fidelity import load_fidelity_study, run_case


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
STUDY = EXAMPLES / 'training_fidelity_operators.yaml'
WINDOW = EXAMPLES / 'l4_replay_operators.yaml'


@pytest.fixture(scope='module')
def reference(tmp_path_factory):
    directory = tmp_path_factory.mktemp('l4_check')
    study = load_fidelity_study(STUDY)
    cases = [run_case(study, 'example', 8, 'L4')]
    write_replay_report(run_l4_replay(study, cases, WINDOW), directory)
    return Replay(Execution.model_validate(from_l4(directory / 'operations.csv', WINDOW)))


def test_l4_rechecks_partial_edits_and_hbm_floor_independently(reference):
    experiment = Experiment(candidates={
        'one_slow': [Edit(ids=['experts@4'], duration_scale=2)],
        'all_fast': [Edit(op='experts', duration_scale=.8)],
        'earlier': [Edit(op='projection', ranks=[0, 2], duration_scale=.5)],
    })
    check = check_l4(STUDY, WINDOW, reference, experiment)
    baseline, results = check['baseline'], check['candidates']
    assert baseline['max_timestamp_error_us'] == 0
    assert baseline['step_us'] == pytest.approx(reference.baseline.summary['step_us'])
    assert 0 < baseline['pre_rendezvous_messages'] < baseline['messages']
    for row in results.values():
        assert row['payload_bytes'] == baseline['payload_bytes'] > 0
        assert row['wire_byte_hops'] == baseline['wire_byte_hops'] > 0
    # Slowing one expert delays every downstream observer of the window end.
    slow = results['one_slow']
    assert [r['rank'] for r in slow['compute_changes']] == [4]
    assert slow['saved_us'] == pytest.approx(-1.1)
    assert slow['reduction_pct'] == pytest.approx(-110 / baseline['step_us'])
    # Changing the full span would save .22 us. Reducing only core service
    # leaves the same 1.1 us HBM lower bound on each participant.
    fast = results['all_fast']
    model = reference.candidate(experiment.candidates['all_fast'])
    assert model.summary['saved_us'] == pytest.approx(.22)
    assert fast['saved_us'] == pytest.approx(0)
    assert len(fast['compute_changes']) == 4
    for change in fast['compute_changes']:
        assert change['scaled_us'] == pytest.approx(.88)
        assert change['original_us'] == pytest.approx(1.1)
        assert change['hbm_floor_us'] == pytest.approx(change['original_us'])
    # The fixed rank-4 arrival hides the earlier projection. Packet queues
    # still change, showing that L4 reran contention rather than shifting rows.
    earlier = results['earlier']
    assert [r['rank'] for r in earlier['compute_changes']] == [0, 2]
    assert earlier['saved_us'] == pytest.approx(0)
    assert earlier['max_queue_us'] != pytest.approx(baseline['max_queue_us'])


def test_l4_check_rejects_wrong_window_even_when_step_end_matches(reference, tmp_path):
    raw = read_data(WINDOW)
    # A 1 us later projection remains hidden by rank 4's 28 us release.
    raw['operations'][0]['ready_us'] = {0: 1}
    path = tmp_path / 'wrong.json'
    path.write_text(json.dumps(raw), encoding='utf-8')
    with pytest.raises(ValueError, match='timestamp mismatch'):
        check_l4(STUDY, path, reference, Experiment())
    raw['cards'] = 16
    path.write_text(json.dumps(raw), encoding='utf-8')
    with pytest.raises(ValueError, match='matching study case'):
        check_l4(STUDY, path, reference, Experiment())


@pytest.mark.parametrize('edits', [
    [dict(op='experts', duration_scale='mean')],
    [dict(op='experts', duration_scale=0)],
    [dict(op='experts', gap_scale=1)],
    [dict(ids=['experts@0'], duration_scale=.5, deps=[])],
    [dict(op='expert_ag', duration_scale=.5)],
    [dict(op='experts', duration_scale=.5), dict(ids=['experts@4'], duration_scale=.5)],
])
def test_l4_check_rejects_unsupported_edit(reference, edits):
    with pytest.raises(ValueError, match='L4'):
        check_l4(STUDY, WINDOW, reference, Experiment(candidates={'bad': edits}))


def test_only_local_core_demands_change_on_the_fresh_l4_instance():
    study = load_fidelity_study(STUDY)
    cases = [run_case(study, 'example', 8, 'L4')]
    spec = dict(source={}, operations=[dict(name='task', kind='compute', stream='core',
                                            ranks=[0, 1], duration_us=4)])
    edited = run_l4_replay(study, cases, spec, compute_scales={('task', 0): .5})
    assert [n['end_s'] for n in edited['operations']] == pytest.approx([2e-6, 4e-6])
    baseline = run_l4_replay(study, cases, spec)
    assert [n['end_s'] for n in baseline['operations']] == pytest.approx([4e-6, 4e-6])
    assert 'compute_changes' not in baseline
    for invalid in ({('task', 0): 0}, {('task', 0): float('inf')}, {('task', 3): .5}, {('task', True): .5}):
        with pytest.raises(ValueError):
            run_l4_replay(study, cases, spec, compute_scales=invalid)
