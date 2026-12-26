"""The timing engine, service models, and physical rank layout can vary independently."""
import csv
import json
from math import fsum
from pathlib import Path

import pytest

from supernode_sim.cli import main
from supernode_sim.config import read_data
from supernode_sim.training_fidelity import phase_graph, run_training_fidelity


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
STUDY = EXAMPLES / 'training_fidelity_operators.yaml'
PROFILE = EXAMPLES / 'mgraph_training.yaml'


def _events(info):
    return {e['id']: e for rows in [info['finish_events'], *info['traces']] for e in rows}


def _check_path(case):
    info = case['mgraph']
    assert info['engine'] == 'mgraph' and info['service_level'] == case['level']
    assert case['step_time_s'] == info['step_s'] == info['critical_path'][-1]['end_s']
    assert sum(info[f'critical_{k}_s'] for k in ('compute', 'comm', 'delay')) == pytest.approx(info['step_s'])
    last = None
    for item in info['critical_path']:
        assert item['blocker_id'] == last
        last = item['id']


def test_schedule_drives_all_levels_and_preserves_the_work():
    compact = run_training_fidelity(STUDY)['cases']
    global_cases = run_training_fidelity(STUDY, mgraph={})['cases']
    assert compact[0] == global_cases[0] and 'mgraph' not in compact[0]
    ids = None
    for old, new in zip(compact[1:], global_cases[1:], strict=True):
        _check_path(old)
        _check_path(new)
        assert old['mgraph']['mode'] == 'bounded'
        assert old['step_time_s'] == old['phase_graph']['adam']['end_s']
        assert phase_graph(old) == old['phase_graph']
        assert new['mgraph']['mode'] == 'global'
        assert 'phase_graph' not in new
        assert new['step_time_s'] != pytest.approx(old['step_time_s'])
        for key in ('operator_service_s', 'comm_service_by_collective_s'):
            assert new[key] == pytest.approx(old[key])
        for key in ('training_flops_per_step', 'hbm_peak_bytes', 'hbm_access_bytes', 'comm_by_collective'):
            assert new[key] == old[key]
        assert new['step_time_s'] * new['mfu'] == pytest.approx(old['step_time_s'] * old['mfu'])
        events = _events(new['mgraph'])
        assert ids is None or ids == events.keys()
        ids = set(events)
        assert events['adam@0']['end_s'] == new['step_time_s']
        for name, transfer in new['comm_by_collective'].items():
            calls = [e for e in events.values() if e['op'] == name]
            assert len(calls) == (transfer['calls'] if transfer['group'] > 1 else 0)
            assert fsum(e['service_s'] for e in calls) == pytest.approx(new['comm_service_by_collective_s'][name])


@pytest.mark.parametrize('mapping', ['contiguous_ep', 'striped_ep'])
def test_equivalent_states_match_independent_ranks_and_physical_handoffs(mapping):
    data = dict(read_data(STUDY), mapping=mapping, cards=[16])
    profile = dict(trace_ranks=list(range(16)), adjustments=[
        dict(ranks=[4], op='routed_experts', phase='forward', layer=0, chunk=3, gap_us=28),
        dict(ranks=[4], op='dispatch', phase='recompute', layer=1, chunk=0, service_scale=2.5),
    ])
    compressed, expanded = [run_training_fidelity(
        data, ['L1'], mgraph=dict(profile, reuse_rank_states=reuse))['cases'][0] for reuse in (True, False)]
    _check_path(compressed)
    info, other = compressed['mgraph'], expanded['mgraph']
    assert info['edited_nodes'] == 2
    assert info['step_s'] == other['step_s']
    assert info['materialized_nodes'] < info['logical_nodes'] == other['materialized_nodes']
    assert sum(s['multiplicity'] for s in info['rank_states']) == 16
    events, expected = _events(info), _events(other)
    assert len(events) == info['logical_nodes']
    assert any(e['rank'] != e['arrival_rank'] and e['wait_s'] > 0 for e in events.values())
    for key, e in events.items():
        for k in ('ready_s', 'start_s', 'service_start_s', 'wait_s', 'service_s', 'end_s', 'deps'):
            assert e[k] == expected[key][k]
        assert e['ready_s'] == max((events[d]['end_s'] for d in e['deps']), default=0.)
        assert e['service_start_s'] == events[key.split('@')[0] + '@' + str(e['arrival_rank'])]['start_s']
        if e['kind'] == 'communication':
            group = compressed['comm_by_collective'][e['op']]
            stride, size = group['stride'], group['group']
            assert e['rank'] % stride == e['arrival_rank'] % stride
            assert e['rank'] // (stride*size) == e['arrival_rank'] // (stride*size)
    for p in info['critical_path']:
        assert p['end_s'] == events[p['id']]['end_s']
        assert p['blocker_id'] == events[p['arrival_id']]['blocker_id']
    for s in info['rank_states']:
        assert s['body_s'] + s['rendezvous_wait_s'] == pytest.approx(s['raw_comm_s'])


def test_gap_propagation_and_critical_handoff_do_not_double_count_wait():
    base, slow = [run_training_fidelity(STUDY, ['L1'], mgraph=p)['cases'][0] for p in ({}, PROFILE)]
    info = slow['mgraph']
    _check_path(slow)
    diff = info['comparison']
    assert diff['baseline_step_s'] == base['step_time_s']
    assert diff['baseline_mfu'] == pytest.approx(base['mfu'])
    assert diff['delta_s'] == pytest.approx(slow['step_time_s'] - base['step_time_s'])
    assert 0 < diff['delta_s'] < 28e-6
    assert info['critical_delay_s'] == pytest.approx(28e-6)
    assert any(p['id'] == 'forward.0.routed_experts.3@4' for p in info['critical_path'])
    peer = _events(info)['forward.0.combine.3@5']
    assert peer['arrival_rank'] == 4
    assert peer['wait_s'] == pytest.approx(diff['delta_s'])
    assert slow['compute_service_s'] + slow['comm_exposed_s'] + slow['idle_s'] == pytest.approx(slow['step_time_s'])
    assert slow['operator_trace']['activity']['totals_s']['idle'] == pytest.approx(slow['idle_s'])
    assert slow['tokens_per_s'] == pytest.approx(slow['workload']['effective_tokens']/slow['step_time_s'])


def test_directional_notify_and_full_windows_share_the_global_clock():
    profile = dict(compute_to_comm_cycles=128, comm_to_compute_cycles=256)
    a = run_training_fidelity(STUDY, mgraph={})['cases']
    b = run_training_fidelity(STUDY, mgraph=profile)['cases']
    assert a[0] == b[0]
    for original, changed in zip(a[1:], b[1:]):
        _check_path(changed)
        assert original['operator_service_s'] == changed['operator_service_s']
        assert changed['step_time_s'] > original['step_time_s']
        info = changed['mgraph']
        assert info['notify_s']['compute'] == 2 * info['notify_s']['communication']
        windows = info['finish_windows']
        assert windows['exposed_s'] + changed['compute_service_s'] + windows['idle_s'] == pytest.approx(
            changed['step_time_s'])


def test_overlap_is_driven_by_the_global_schedule_and_absolute_release():
    data = read_data(STUDY)
    profile = dict(adjustments=[dict(op='adam', ranks=[5], release_us=1000)])
    a = run_training_fidelity(data, ['L1'], mgraph=profile)['cases'][0]
    data['schedule']['overlap_efficiency'] = 0
    b = run_training_fidelity(data, ['L1'], mgraph=profile)['cases'][0]
    assert a == b
    events = _events(b['mgraph'])
    assert b['mgraph']['finish_rank'] == 5
    assert events['adam@5']['start_s'] == .001
    assert b['step_time_s'] == .001 + b['operator_service_s']['adam']
    assert b['mgraph']['critical_path'][0]['delay_s'] == .001
    assert sum(b['overlap_s'].values()) > 0
    data['schedule']['prefetch_layers'] = 0
    serial = run_training_fidelity(data, ['L1'], mgraph={})['cases'][0]
    assert serial['overlap_s']['fsdp'] == 0
    assert serial['mgraph']['step_s'] > a['mgraph']['comparison']['baseline_step_s']


def test_large_balanced_layout_reuses_a_single_rank_program():
    data = read_data(EXAMPLES / 'training_fidelity.yaml')
    data['models'] = {'10T': data['models']['10T']}
    small, large = run_training_fidelity(data, ['L1'], mgraph={})['cases']
    for case in (small, large):
        m = case['mgraph']
        assert m['rank_states'][0]['multiplicity'] == case['cards']
        assert m['logical_nodes'] == m['template_nodes'] * case['cards']
        assert m['materialized_nodes'] == m['template_nodes']
    assert large['mgraph']['logical_nodes'] == 2 * small['mgraph']['logical_nodes']


def test_local_l4_sample_does_not_inherit_finish_rank_slowdown():
    window = dict(source={}, model='example', cards=8, operations=[
        dict(name='update', kind='compute', ranks=[0, 1], stream='core', family='adam', fraction=.5)])
    kwargs = dict(mgraph=dict(adjustments=[dict(op='adam', ranks=[0], service_scale=2.)]))
    base = run_training_fidelity(STUDY, ['L4'], mgraph={}, l4_replay=window)
    slow = run_training_fidelity(STUDY, ['L4'], l4_replay=window, **kwargs)
    assert slow['cases'][0]['step_time_s'] > base['cases'][0]['step_time_s']
    assert slow['l4_replay']['operations'] == base['l4_replay']['operations']


@pytest.mark.parametrize('bad', [
    dict(trace_ranks=[8]), dict(trace_ranks=[True]), dict(max_events=10),
    dict(adjustments=[dict(op='adam', gap_us=-1)]),
    dict(adjustments=[dict(op='adam', layer=0, gap_us=1)]),
    dict(adjustments=[dict(op='adam', gap_us=1), dict(op='adam', ranks=[4], gap_us=2)]),
    dict(adjustments=[dict(op='combine', ranks=[8], service_scale=.5)]),
    dict(adjustments=[dict(op='unknown', service_scale=.5)]),
])
def test_incompatible_adjustments_fail_loudly(bad):
    with pytest.raises(ValueError):
        run_training_fidelity(STUDY, ['L1'], mgraph=bad)


def test_cli_global_feedback_reruns_the_schedule(tmp_path, capsys):
    args = ['training-fidelity', str(STUDY), '--levels', 'L1', 'L4', '--mgraph', str(PROFILE),
            '--l4-replay', str(EXAMPLES / 'l4_replay_operators.yaml'), '-o', str(tmp_path)]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)['status'] == 'complete'
    result = json.loads((tmp_path / 'result.json').read_text('utf8'))
    ref, replaced = result['l4_reference'], result['cases'][1]
    _check_path(replaced)
    assert replaced['mgraph']['logical_nodes'] == ref['mgraph']['logical_nodes']
    assert replaced['step_time_s'] != ref['step_time_s']
    assert replaced['replay_feedback']['adjusted_step_s'] == replaced['step_time_s']
    for name in ('cases', 'mgraph_rank_states', 'mgraph_events', 'mgraph_critical_path'):
        with (tmp_path / (name + '.csv')).open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        assert {r['level'] for r in rows} == {'L1', 'L4'}
        if name == 'cases':
            assert int(rows[-1]['rank_states']) == len(replaced['mgraph']['rank_states'])
            assert float(rows[-1]['idle_s']) > 0
