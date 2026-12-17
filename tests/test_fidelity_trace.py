"""An exported training step has exactly one additive wall-time partition."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from math import fsum
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from supernode_sim.cli import main
from supernode_sim.config import read_data
from supernode_sim.fidelity_trace import COMPUTE, COMMUNICATION
from supernode_sim.fidelity_trace_export import chrome_events
from supernode_sim.training_fidelity import LEVELS, run_training_fidelity, write_fidelity_report


SOURCE = Path(__file__).resolve().parents[1] / 'examples/training_fidelity.yaml'


@pytest.fixture(scope='module')
def matrix():
    return run_training_fidelity(SOURCE)


def one_case():
    data = read_data(SOURCE)
    data['cards'] = [100000]
    data['models'].pop('20T')
    return data


def assert_coverage(parts, expected):
    """Each pair represents consecutive half-open intervals, in seconds."""
    cursor = 0.
    for start, end in parts:
        assert start == pytest.approx(cursor, abs=1e-9)
        assert end >= start
        cursor = end
    assert cursor == pytest.approx(expected, abs=1e-9)


def test_all_operators_and_exposed_communication_reconcile(matrix):
    assert len(matrix['cases']) == 4*len(LEVELS)
    for case in matrix['cases']:
        trace = case['operator_trace']
        rows = {r['operator']: r for r in trace['operators']}
        assert rows.keys() == COMPUTE.keys() | COMMUNICATION.keys()
        assert trace['available'] and trace['step_time_s'] == case['step_time_s']
        assert fsum(r['share_pct'] for r in rows.values()) == pytest.approx(100)
        assert fsum(r['attributed_s'] for r in rows.values()) == pytest.approx(case['step_time_s'])
        assert_coverage([(s['start_s'], s['end_s']) for s in trace['segments'] if s['attributed']],
                        case['step_time_s'])
        for name, row in rows.items():
            parts = row['parts']
            if parts:
                for k in ('share_pct', 'attributed_s', 'service_s'):
                    assert fsum(p[k] for p in parts) == pytest.approx(row[k])
            if case['level'] == 'L0':
                assert row['overlap_s'] is None
                assert row['attributed_s'] == row['resource_s'][trace['limiting_resource']]
                continue
            expected = dict(case['operator_service_s'], **case['comm_service_by_collective_s'])
            assert row['service_s'] == expected[name]
            assert row['attributed_s'] + row['overlap_s'] == pytest.approx(expected[name])
            assert fsum(s['end_s']-s['start_s'] for s in trace['segments']
                        if s['operator'] == name) == pytest.approx(expected[name])
        if case['level'] != 'L0':
            assert fsum(rows[k]['attributed_s'] for k in COMMUNICATION) == pytest.approx(case['comm_exposed_s'])
            assert fsum(rows[k]['overlap_s'] for k in COMMUNICATION) == pytest.approx(sum(case['overlap_s'].values()))
            for part in ('dense', 'expert'):
                key = 'fsdp_ag_'+part
                total = sum(rows['fsdp_ag_'+k]['service_s'] for k in ('dense', 'expert'))
                assert rows[key]['overlap_s'] == pytest.approx(
                    case['overlap_s']['fsdp']*rows[key]['service_s']/total)


def test_activity_partitions_each_step_and_pairs_have_both_producers(matrix):
    for case in matrix['cases']:
        trace = case['operator_trace']
        activity = trace['activity']
        totals, spans = activity['totals_s'], activity['intervals']
        assert set(totals) == {'compute_only', 'communication_only', 'overlap'}
        assert_coverage([(s['start_s'], s['end_s']) for s in spans], case['step_time_s'])
        assert fsum(totals.values()) == pytest.approx(case['step_time_s'])
        assert fsum(activity['share_pct'].values()) == pytest.approx(100)
        assert totals['compute_only'] + totals['overlap'] == pytest.approx(activity['compute_total_s'])
        assert totals['communication_only'] + totals['overlap'] == pytest.approx(activity['communication_total_s'])
        if case['level'] == 'L0':
            assert activity['basis'] == 'ideal_full_overlap'
            assert totals['overlap'] == min(activity['compute_total_s'], activity['communication_total_s'])
            assert all(s['compute_operator'] is None and s['communication_operator'] is None for s in spans)
            continue
        assert activity['basis'] == 'schedule_intersection'
        assert activity['compute_total_s'] == case['compute_service_s']
        assert activity['communication_total_s'] == case['comm_service_s']
        assert totals['communication_only'] == pytest.approx(case['comm_exposed_s'])
        assert totals['overlap'] == pytest.approx(fsum(case['overlap_s'].values()))
        # Independently intersect the two service lanes. No pre-labelled
        # overlap flags or cost attribution are used in this oracle.
        lanes = trace['segments']
        expected = {}
        for comp in (s for s in lanes if s['lane'] == 'compute'):
            for comm in (s for s in lanes if s['lane'] == 'communication'):
                start, end = max(comp['start_s'], comm['start_s']), min(comp['end_s'], comm['end_s'])
                if end - start > 1e-12:
                    expected[comp['operator'], comm['operator']] = end - start
        actual = {(s['compute_operator'], s['communication_operator']): s['end_s']-s['start_s']
                  for s in spans if s['state'] == 'overlap'}
        assert actual == pytest.approx(expected)
        assert fsum(expected.values()) == pytest.approx(totals['overlap'])


def test_serial_training_has_no_false_overlap_at_touching_boundaries():
    data = one_case()
    data['schedule']['overlap_efficiency'] = 0
    for c in run_training_fidelity(data, ['L1', 'L2', 'L3', 'L4'])['cases']:
        a = c['operator_trace']['activity']
        assert a['totals_s']['overlap'] == a['share_pct']['overlap'] == 0
        assert a['totals_s']['compute_only'] == pytest.approx(c['compute_service_s'])
        assert a['totals_s']['communication_only'] == pytest.approx(c['comm_service_s'])
        assert not any(e.get('cat') == 'training.overlap' for e in chrome_events(c, 1))


def test_original_operator_tracks_and_three_states_share_one_clock(matrix):
    for pid, case in enumerate(matrix['cases'], 1):
        events = chrome_events(case, pid)
        assert {e['pid'] for e in events} == {pid}
        headers = {e['tid']: e['args']['name'] for e in events if e['name'] == 'thread_name'}
        title, = (e['args']['name'] for e in events if e['name'] == 'process_name')
        step, = (e for e in events if e.get('cat') == 'training.step')
        assert step['name'] == title
        tracks = defaultdict(list)
        for e in events:
            if e['ph'] == 'X' and 'track' in e['args']:
                tracks[e['args']['track']].append(e)
        if case['level'] != 'L0':
            # Keep the original operator-first layout used in saved views.
            assert list(headers.values())[:4] == [
                '00 · 代表训练步', '01 · 步时归因 · 100%', '02 · 计算', '03 · 通信 · 含重叠']
            assert max(e['tid'] for e in tracks['communication_detail']) < tracks['activity'][0]['tid']

        def signature(event):
            args = event['args']
            return (event['ts'], event['dur'], args['state'], args.get('compute_operator'),
                    args.get('communication_operator'))

        split = [e for lane in ('compute_only', 'communication_only', 'overlap') for e in tracks[lane]]
        assert [signature(e) for e in tracks['activity']] == sorted(signature(e) for e in split)
        for e in split:
            assert e['args']['track'] == e['args']['state']
            if case['level'] == 'L0':
                assert 'compute_operator' not in e['args'] and 'communication_operator' not in e['args']
                continue
            # Each atomic state is entirely contained by its original operator(s).
            for lane in ('compute', 'communication'):
                actor = e['args'].get(lane+'_operator')
                owners = [s['args']['operator'] for s in tracks[lane]
                          if s['ts'] <= e['ts'] and s['ts']+s['dur'] >= e['ts']+e['dur']]
                assert owners == ([actor] if actor else [])


def test_concurrency_is_visible_from_both_operators_but_counted_only_once(matrix):
    for i, case in enumerate(matrix['cases'], 1):
        if case['level'] == 'L0':
            continue
        trace = case['operator_trace']
        totals = trace['activity']['totals_s']
        rows = {row['operator']: row for row in trace['operators']}
        for kind in ('compute', 'communication'):
            group = [row for row in rows.values() if row['kind'] == kind]
            assert fsum(r['exclusive_s'] for r in group) == pytest.approx(totals[kind+'_only'])
            assert fsum(r['concurrent_s'] for r in group) == pytest.approx(totals['overlap'])
            for row in group:
                assert row['service_s'] == pytest.approx(row['exclusive_s']+row['concurrent_s'])
                assert row['concurrent_s'] == pytest.approx(fsum(row['overlap_partners_s'].values()))
                for partner, duration in row['overlap_partners_s'].items():
                    assert rows[partner]['overlap_partners_s'][row['operator']] == duration
        for event in chrome_events(case, i):
            if event.get('cat') not in ('training.attribution', 'training.compute', 'training.communication'):
                continue
            args = event['args']
            row = rows[args['operator']]
            assert args['operator_overlap_ms'] == pytest.approx(row['concurrent_s']*1000)
            assert args['slice_exclusive_ms']+args['slice_overlap_ms'] == pytest.approx(event['dur']/1000, abs=2e-6)
            assert args['operator_hidden_comm_ms'] == pytest.approx(row['overlap_s']*1000)
            assert bool(args['overlap_partners']) == bool(row['concurrent_s'])


@pytest.mark.parametrize('resource,field', [
    ('compute', 'fp8_flops'), ('hbm', 'hbm_Bps'), ('su', 'su_Bps'), ('so', 'so_Bps')])
def test_l0_is_a_resource_budget_not_a_serial_schedule(resource, field):
    data = one_case()
    data['hardware'][field] = 1e8
    c = run_training_fidelity(data, ['L0'])['cases'][0]
    t = c['operator_trace']
    assert t['basis'] == 'resource_lower_bound'
    assert t['limiting_resource'] == resource
    times = t['activity']['totals_s']
    assert times['communication_only' if resource in ('compute', 'hbm') else 'compute_only'] == 0.
    assert 'phase_graph' not in c
    for lane, amounts in c['resource_service_by_operator_s'].items():
        assert fsum(amounts.values()) == pytest.approx(c['resource_bounds_s'][lane])
        assert_coverage([(s['start_s'], s['end_s']) for s in t['segments'] if s['lane'] == lane],
                        c['resource_bounds_s'][lane])
    assert not any(e.get('cat') == 'training.attribution' for e in chrome_events(c, 1))


def test_trace_import_schema_combined_and_individual_outputs(matrix, tmp_path):
    report = write_fidelity_report(matrix, tmp_path)
    assert report.exists()
    assert ET.parse(tmp_path/'operator_breakdown.svg').getroot().tag.endswith('svg')
    assert ET.parse(tmp_path/'step_activity.svg').getroot().tag.endswith('svg')
    combined = json.loads((tmp_path/'timeline.json').read_text(encoding='utf8'))
    assert combined['displayTimeUnit'] == 'ms'
    by_pid, threads = defaultdict(list), defaultdict(list)
    for e in combined['traceEvents']:
        assert type(e['pid']) is int and type(e['tid']) is int
        by_pid[e['pid']].append(e)
        if e['ph'] == 'X':
            assert e['ts'] >= 0 and e['dur'] > 0
            threads[e['tid']].append(e)
        else:
            assert e['ph'] == 'M'
    assert len(by_pid) == 20
    for items in threads.values():
        assert len({e['pid'] for e in items}) == 1
        for a, b in zip(items, items[1:]):
            assert a['ts'] + a['dur'] <= b['ts']
            # Chromium converts both values to milliseconds before adding.
            assert a['ts']/1000 + a['dur']/1000 <= b['ts']/1000
            # Perfetto rounds timestamp and duration separately to ns.
            assert round(a['ts']*1000) + round(a['dur']*1000) <= round(b['ts']*1000)
    with (tmp_path/'cases.csv').open(encoding='utf-8-sig', newline='') as file:
        cases = list(csv.DictReader(file))
    for i, (row, c) in enumerate(zip(cases, matrix['cases'], strict=True), 1):
        events = json.loads((tmp_path/row['trace_file']).read_text(encoding='utf8'))['traceEvents']
        assert events == by_pid[i]
        assert row['trace_file'] in report.read_text(encoding='utf8')
        title, = [e['args']['name'] for e in events if e['name'] == 'process_name']
        assert c['level'] in title and c['model'] in title and f"{c['cards']:,}" in title
        ids = {e['tid'] for e in events if e['name'] == 'thread_name'}
        spans = [e for e in events if e['ph'] == 'X']
        assert {e['tid'] for e in spans} == ids
        step, = [e for e in spans if e['cat'] == 'training.step']
        assert step['ts'] == 0
        assert step['dur'] == pytest.approx(c['step_time_s']*1e6, abs=.001)
        assert max(e['ts']+e['dur'] for e in spans) == step['dur']
        state_slices = [e for e in spans if e['cat'] == 'training.activity']
        overlap = [e for e in spans if e['cat'] == 'training.overlap']
        assert_coverage([(e['ts']/1e6, (e['ts']+e['dur'])/1e6) for e in state_slices], c['step_time_s'])
        assert sum(round(e['dur']*1000) for e in state_slices) == round(step['dur']*1000)
        assert sum(round(e['dur']*1000) for e in overlap) == sum(
            round(e['dur']*1000) for e in state_slices if e['args']['state'] == 'overlap')
        for key in ('compute_only', 'communication_only', 'overlap'):
            seconds = fsum(e['dur'] for e in state_slices if e['args']['state'] == key)/1e6
            assert seconds == pytest.approx(float(row[key+'_s']), abs=1e-8)
            assert step['args'][key+'_pct'] == pytest.approx(float(row[key+'_pct']))
        if c['level'] != 'L0':
            assert all(e['args']['compute_operator'] in COMPUTE and
                       e['args']['communication_operator'] in COMMUNICATION for e in overlap)
        assert {e['args']['operator'] for e in spans if e['cat'] == 'training.estimate'} >= {
            'attention.q', 'attention.k', 'attention.v', 'moe.routed.down', 'ep.dispatch', 'ep.combine'}
        if c['level'] != 'L0':
            owners = [e for e in spans if e['cat'] == 'training.attribution']
            assert_coverage([(e['ts']/1e6, (e['ts']+e['dur'])/1e6) for e in owners], c['step_time_s'])
            assert fsum(e['args']['operator_share_pct'] for e in owners) == pytest.approx(100)
            assert any(e['args'].get('overlapped') for e in spans)
    with (tmp_path/'operator_breakdown.csv').open(encoding='utf-8-sig', newline='') as file:
        totals = defaultdict(float)
        for r in csv.DictReader(file):
            if r['granularity'] == 'group':
                totals[r['case_id']] += float(r['share_pct'])
    assert len(totals) == 20
    assert all(value == pytest.approx(100) for value in totals.values())
    with (tmp_path/'step_activity.csv').open(encoding='utf-8-sig', newline='') as file:
        activity = defaultdict(float)
        for row in csv.DictReader(file):
            activity[row['case_id']] += float(row['share_pct'])
    assert dict(activity) == pytest.approx(dict(totals))


def test_single_rank_no_network_and_huge_shapes_keep_bounded_trace():
    data = one_case()
    data.update(cards=[1], su_size=1, fsdp=1, ep=1, sequence_length=data['local_sequence_length'])
    data['hardware'].update(hbm_bytes=1e26, su_rtt_us={1: 1.0})
    for c in run_training_fidelity(data)['cases']:
        assert c['status'] == 'feasible'
        assert not any(s['lane'] in ('su', 'so', 'communication') for s in c['operator_trace']['segments'])
        assert c['operator_trace']['activity']['share_pct'] == pytest.approx(
            dict(compute_only=100., communication_only=0., overlap=0.))
    huge = one_case()
    huge['models']['10T']['layers'] = 10**8
    huge['hardware']['hbm_bytes'] = 1e26
    huge['cards'] = [10**12]
    for c in run_training_fidelity(huge)['cases']:
        assert c['status'] == 'feasible'
        assert len(c['operator_trace']['segments']) < 32
        assert 1 <= len(chrome_events(c, 1)) <= 160


def test_non_feasible_scope_and_safe_export(tmp_path):
    data = one_case()
    name = '../../x</script><script>throw "unsafe"</script>'
    data['models'] = {name: data['models']['10T']}
    feasible = run_training_fidelity(data, ['L2'])
    write_fidelity_report(feasible, tmp_path)
    exported, = (tmp_path/'traces').glob('*.trace.json')
    assert exported.parent == tmp_path/'traces'
    page = (tmp_path/'operator_trace.html').read_text(encoding='utf8')
    assert name not in page
    assert json.loads(page.split('id="data">', 1)[1].split('</script>', 1)[0])['cases'][0]['model'] == name
    data['hardware']['hbm_bytes'] = 1
    bad = run_training_fidelity(data, ['L1','L4'])
    target = tmp_path/'failed'
    write_fidelity_report(bad, target)
    assert all(not c['operator_trace']['available'] and c['operator_trace']['reason'] == 'HBM capacity'
               for c in bad['cases'])
    assert json.loads((target/'timeline.json').read_text(encoding='utf8'))['traceEvents'] == []
    with (target/'step_activity.csv').open(encoding='utf-8-sig', newline='') as file:
        assert not list(csv.DictReader(file))
    assert not list((target/'traces').glob('*.json'))


def test_cli_subset_builds_requested_traces_only(tmp_path, capsys):
    assert main(['training-fidelity', str(SOURCE), '--levels', 'L1', 'L4', '-o', str(tmp_path)]) == 0
    response = json.loads(capsys.readouterr().out)
    assert Path(response['operator_trace']).is_file()
    assert len(list((tmp_path/'traces').glob('*.trace.json'))) == 8
    events = json.loads(Path(response['timeline']).read_text(encoding='utf8'))['traceEvents']
    assert {e['args']['level'] for e in events if e['ph']=='X' and e['cat']=='training.step'} == {'L1','L4'}


def test_very_long_projected_step_keeps_adjacent_chrome_endpoints_exact():
    data = one_case()
    data.update(cards=[256], su_size=8, fsdp=2, ep=1)
    data['hardware'].update(hbm_bytes=1e26, su_rtt_us={8: 1.0})
    data['models']['10T'].update(layers=100000, experts=256)
    data['schedule'].update(prefetch_layers=0, attention_tiles=1, overlap_efficiency=1.)
    case, = run_training_fidelity(data, ['L4'])['cases']
    assert case['step_time_s'] > 86400
    events = chrome_events(case, 1)
    owners = [e for e in events if e.get('cat') == 'training.attribution']
    assert len(owners) > 1
    for a, b in zip(owners, owners[1:]):
        assert a['ts'] + a['dur'] == b['ts']
        assert a['ts']/1000 + a['dur']/1000 == b['ts']/1000
