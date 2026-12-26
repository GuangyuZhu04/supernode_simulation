"""Timing identities, graph edits, fidelity boundaries and CLI artifacts."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

from supernode_sim.config import read_data
from supernode_sim.mgraph import Edit, Execution, Replay


ROOT = Path(__file__).resolve().parents[1]
WINDOW = ROOT / 'examples/mgraph_window.yaml'
CLI = ROOT / 'skills/supernode-modeling/scripts/run_mgraph.py'


def _op(key, start, end, **options):
    return dict(id=key, op=key, rank=0, stream=key, kind='compute',
                start_us=start, end_us=end) | options


def _replay(*nodes):
    return Replay(Execution.model_validate(dict(source={}, nodes=nodes)))


def test_symmetric_rendezvous_and_critical_handoff():
    trace = Execution.model_validate(read_data(WINDOW))
    snapshot = trace.model_dump()
    replay = Replay(trace)
    base = replay.baseline
    early = replay.candidate([Edit(op='Expert', ranks=[1], duration_scale=0.5)])
    late = replay.candidate([Edit(ids=['expert0@0'], duration_scale=0.5)])
    balanced = replay.candidate([Edit(op='Expert', duration_scale='mean')])
    assert trace.model_dump() == snapshot
    assert [x.summary['step_us'] for x in (base, early, late, balanced)] == [30, 30, 22, 26]
    assert base.summary['rendezvous_wait_us'] == 8
    assert early.summary['rendezvous_wait_us'] == 14
    assert late.summary['rendezvous_wait_us'] == 2
    assert balanced.summary['rendezvous_wait_us'] == 0
    assert late.summary['reduction_pct'] == pytest.approx(100 * 8 / 30)
    assert late.critical_path[0]['rank'] == 1
    assert late.critical_path[1]['arrival_id'] == 'combine@1'
    assert late.events['combine@0']['gap_us'] == 1
    assert late.summary['activity_by_rank'][1]['exposed_body_us'] == 1
    # Shared work overlapped a wait in the baseline, not the actual body.
    assert base.summary['activity_by_rank'][1]['exposed_body_us'] == 5
    for result in (base, early, late, balanced):
        s = result.summary
        assert s['raw_comm_us'] == s['rendezvous_wait_us'] + s['body_us'] + s['unsplit_comm_us']
        assert s['body_us'] == 10 and s['critical_comm_us'] == 5
        assert sum(x['delay_us'] + x['service_us'] for x in result.critical_path) == s['step_us']
    assert replay.candidate([Edit(op='Combine', duration_scale=0.5)]).summary['step_us'] == 27.5
    assert replay.candidate([Edit(op='Combine', gap_scale=0)]).summary['step_us'] == 29
    assert replay.candidate([]).events == base.events


def test_release_replaces_gap_and_can_switch_the_critical_predecessor():
    replay = _replay(
        _op('host', 1, 7, rank=1), _op('device', 0, 5),
        _op('consumer', 9, 10, deps=['device'], release=dict(signal='host', offset_us=2)),
    )
    assert replay.baseline.critical_path[0]['id'] == 'host'
    assert replay.baseline.critical_path[-1]['delay_us'] == 2
    candidate = replay.candidate([Edit(ids=['host'], duration_scale=0.25)])
    assert candidate.critical_path[0]['id'] == 'device'
    assert candidate.events['consumer']['start_us'] == 5
    fixed = _replay(_op('d', 0, 4), _op('x', 5, 8, deps=['d'], release=dict(offset_us=5)))
    assert fixed.candidate([Edit(ids=['d'], duration_scale=0.5)]).summary['step_us'] == 8
    assert fixed.candidate([Edit(ids=['d'], duration_scale=2)]).summary['step_us'] == 11


def test_edit_cross_stream_predecessor_keeps_original_gap_and_stream_edge():
    replay = _replay(_op('other', 0, 10, rank=1), _op('local', 0, 4),
                     _op('copy', 11, 19, stream='local', deps=['other']))
    result = replay.candidate([Edit(ids=['copy'], deps=[])])
    assert result.events['copy']['deps'] == ('local',)
    assert result.events['copy']['start_us'] == 5
    assert result.summary['step_us'] == 13
    assert replay.baseline.summary['step_us'] == 19
    with pytest.raises(ValueError, match='cycle'):
        replay.candidate([Edit(ids=['local'], deps=['copy'])])


def test_union_over_concurrent_communication_and_compute_streams():
    replay = _replay(
        _op('a', 1, 5), _op('b', 3, 6),
        _op('x', 0, 4, kind='communication'), _op('y', 2, 8, kind='communication'),
    )
    s = replay.baseline.summary
    assert s['raw_comm_us'] == s['unsplit_comm_us'] == 10
    assert s['activity_by_rank'][0]['unsplit_comm_us'] == 8
    assert s['activity_by_rank'][0]['compute_us'] == 5
    assert s['activity_by_rank'][0]['exposed_comm_us'] == 3
    assert s['critical_delay_us'] == 2
    assert s['critical_comm_us'] == 6


def test_clock_residual_and_identity_guard():
    replay = _replay(_op('a', 0, 100), _op('b', 99.95, 110, deps=['a']))
    assert replay.baseline.summary['clipped_gaps'] == 1
    assert replay.baseline.summary['error_us'] == pytest.approx(0.05)
    with pytest.raises(ValueError, match='Negative gap'):
        _replay(_op('a', 0, 10), _op('b', 8, 11, deps=['a']))
    # A broken release on a short branch must fail even if step end is exact.
    with pytest.raises(ValueError, match='0.1%'):
        _replay(_op('a', 0, 10), _op('b', 3, 4, release=dict(offset_us=2)))


@pytest.mark.parametrize('invalid', ['missing', 'duplicate', 'async', 'cycle', 'undeclared', 'nonfinite'])
def test_reject_invalid_graph(invalid):
    raw = read_data(WINDOW)
    nodes = raw['nodes']
    if invalid == 'missing':
        raw['collectives']['combine.0'].append(2)
    elif invalid == 'duplicate':
        nodes.append(nodes[0])
    elif invalid == 'async':
        nodes[4]['end_us'] = 14
    elif invalid == 'cycle':
        nodes[1]['deps'] = ['combine@0']
    elif invalid == 'undeclared':
        raw['collectives'] = {}
    else:
        nodes[0]['start_us'] = float('nan')
    with pytest.raises(ValueError):
        Replay(Execution.model_validate(raw))


@pytest.mark.parametrize('edit', [
    dict(ids=['unknown'], duration_scale=1),
    dict(op='Expert', ranks=[0, 3], gap_scale=1),
    dict(op='Expert', gap_scale=0),
    dict(op='Combine', duration_scale='mean'),
    dict(op='Expert', duration_scale=-1),
    dict(ids=['expert0@0'], deps=['typo']),
    dict(op='Expert', ids=['expert0@0'], duration_scale=1),
    dict(op='Expert', duration_scale=True),
])
def test_reject_invalid_candidate(edit):
    replay = Replay(Execution.model_validate(read_data(WINDOW)))
    with pytest.raises(ValueError):
        replay.candidate([Edit(**edit)])


def test_cli_from_other_directory(tmp_path):
    output = tmp_path / 'report'
    cmd = [sys.executable, '-X', 'utf8', CLI, '--trace', WINDOW, '-o', output]
    run = subprocess.run(cmd + ['--edits', ROOT / 'examples/mgraph_edits.yaml'], cwd=tmp_path,
                         capture_output=True, check=True, encoding='utf-8')
    assert json.loads(run.stdout)['step_us'] == {'baseline': 30, 'early_half': 30, 'late_half': 22}
    summary = json.loads((output / 'summary.json').read_text(encoding='utf8'))
    assert summary['baseline']['max_timestamp_error_us'] == 0
    assert (output / 'report.md').is_file()
    events = json.loads((output / 'timeline.trace.json').read_text(encoding='utf8'))['traceEvents']
    assert sorted(e['dur'] for e in events if e.get('cat') == 'mgraph.rendezvous') == [2, 8, 14]
    for name, count in [('replay_events', 21), ('critical_path', 9)]:
        with (output / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
            assert len(list(csv.DictReader(f))) == count
    run = subprocess.run(cmd + ['--rank', '0'], cwd=tmp_path, capture_output=True)
    assert run.returncode == 2
