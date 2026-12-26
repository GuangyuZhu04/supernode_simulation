"""The last rank's wall clock includes gaps and excludes covered rendezvous time."""
import csv
import json
from math import fsum
from xml.etree import ElementTree as ET

import pytest

from supernode_sim.fidelity_trace import COMMUNICATION, COMPUTE, finish_activity, step_trace
from supernode_sim.fidelity_trace_export import export_traces


def _case():
    def event(key, op, start, body, end):
        return dict(id=key, op=op, kind='communication' if op == 'fsdp_ag_dense' else 'compute',
                    start_s=start*1e-6, service_start_s=body*1e-6, end_s=end*1e-6)

    # Four of the six microseconds before the gather starts are covered by computation.
    events = [
        event('gather@0', 'fsdp_ag_dense', 0, 6, 12),
        event('gemm@0', 'dense_and_shared', 1, 1, 5),
        event('gemm@1', 'dense_and_shared', 7, 7, 9),
        event('gemm@2', 'dense_and_shared', 9, 9, 11),
        event('adam', 'adam', 13, 13, 14),
    ]
    case = dict(level='L2', model='synthetic', cards=8, status='feasible', workload={'effective_tokens': 8},
                mfu=0.5, step_time_s=14e-6, compute_service_s=9e-6, comm_service_s=6e-6,
                operator_service_s=dict.fromkeys(COMPUTE, 0.) | dict(dense_and_shared=8e-6, adam=1e-6),
                comm_service_by_collective_s=dict.fromkeys(COMMUNICATION, 0.) | dict(fsdp_ag_dense=6e-6),
                comm_exposed_s=2e-6,
                overlap_s=dict(fsdp=4e-6), idle_s=3e-6,
                mgraph=dict(mode='global', finish_rank=0, finish_events=events))
    case['operator_trace'] = step_trace(case)
    return case


def test_service_exposure_and_gaps_on_finishing_rank():
    trace = _case()['operator_trace']
    assert trace['finish_rank'] == 0
    assert trace['activity']['windows'] == pytest.approx(dict(
        communication_s=12e-6, exposed_s=4e-6, overlap_s=8e-6, idle_s=1e-6,
        exposed_rendezvous_s=2e-6, covered_rendezvous_s=4e-6))
    assert trace['activity']['totals_s'] == pytest.approx(
        dict(compute_only=5e-6, communication_only=2e-6, overlap=4e-6, idle=3e-6))
    rows = {row['operator']: row for row in trace['operators']}
    assert rows['idle']['attributed_s'] == pytest.approx(3e-6)
    assert rows['idle']['service_s'] == 0
    assert rows['fsdp_ag_dense']['attributed_s'] == pytest.approx(2e-6)
    assert fsum(row['share_pct'] for row in rows.values()) == pytest.approx(100)
    cursor = 0
    for segment in trace['segments']:
        if segment['attributed']:
            assert segment['start_s'] == cursor
            cursor = segment['end_s']
    assert cursor == trace['step_time_s']
    pairs = [s for s in trace['activity']['intervals'] if s['state'] == 'overlap']
    assert [s['compute_stage'] for s in pairs] == ['gemm@1', 'gemm@2']
    assert all(s['communication_stage'] == 'gather@0' for s in pairs)


def test_finished_rank_artifacts_share_one_clock(tmp_path):
    case = _case()
    path, = export_traces(dict(cases=[case]), tmp_path)
    events = json.loads((tmp_path/path).read_text(encoding='utf8'))['traceEvents']
    spans = [e for e in events if e['ph'] == 'X']
    assert all(e['dur'] > 0 for e in spans)
    # Perfetto rounds each exported (binary-grid) timestamp and duration to ns.
    for category in ('training.activity', 'training.attribution'):
        track = [e for e in spans if e['cat'] == category]
        assert sum(round(e['dur']*1000) for e in track) == 14_000
        idle = [e for e in track if e['args'].get('state', e['args'].get('operator')) == 'idle']
        assert sum(round(e['dur']*1000) for e in idle) == 3000
    assert sum(round(e['dur']*1000) for e in spans if e['cat'] == 'training.communication') == 6000
    assert sum(round(e['dur']*1000) for e in spans if e['cat'] == 'training.overlap') == 4000
    with (tmp_path/'step_activity.csv').open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    assert {r['finish_rank'] for r in rows} == {'0'}
    assert fsum(float(r['duration_s']) for r in rows if r['state'] == 'idle') == pytest.approx(3e-6)
    with (tmp_path/'operator_breakdown.csv').open(encoding='utf-8-sig', newline='') as file:
        groups = list(csv.DictReader(file))
    assert fsum(float(r['share_pct']) for r in groups) == pytest.approx(100)
    html = (tmp_path/'operator_trace.html').read_text(encoding='utf8')
    data = json.loads(html.split('id="data">', 1)[1].split('</script>', 1)[0])
    assert data['cases'][0]['events'] == events
    assert data['cases'][0]['trace']['finish_rank'] == 0
    for path in ('operator_breakdown.svg', 'step_activity.svg'):
        assert data['activityLabels']['idle'] in ''.join(ET.parse(tmp_path/path).getroot().itertext())


def test_reject_simultaneous_calls_on_serial_compute_lane():
    events = _case()['mgraph']['finish_events']
    events[-1].update(start_s=10e-6, service_start_s=10e-6)
    with pytest.raises(ValueError, match='compute lane'):
        finish_activity(events, 14e-6)
