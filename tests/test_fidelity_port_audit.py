"""Independent small-graph checks of exposure, port occupancy and byte integrals."""

import csv
from copy import deepcopy
import json

import pytest

from supernode_sim.fidelity_contention import replay
from supernode_sim.fidelity_port_audit import PortAudit, write_port_audit


TX, RX, UP = 'port:npu0:tx', 'port:npu0:rx', 'port:L1:L2:up'


def leg(size, *ports, rail='SU', wire=None, hbm=0):
    work = dict.fromkeys(ports, size if wire is None else wire)
    if hbm:
        work['HBM'] = hbm
    return dict(size=size, duration_s=0.01, lane=rail, work=work)


def job(i, family, *legs, label=None, startup=0):
    return dict(
        id=i,
        family=family,
        port_class=label or family,
        op=family,
        stream=f's{i}',
        deps=[],
        startup_s=startup,
        legs=list(legs),
    )


def perform(jobs, caps, keep=True):
    frozen = deepcopy(jobs)
    audit = PortAudit(jobs, caps, keep_intervals=keep)
    result = audit.finish(replay(jobs, caps, on_interval=audit.interval))
    assert jobs == frozen
    assert result['summary']['integrated_payload_bytes'] == pytest.approx(
        sum(x['size'] for e in jobs if e['family'] != 'compute' for x in e['legs'])
    )
    return result, audit


def select(rows, **labels):
    (row,) = (x for x in rows if all(x[k] == v for k, v in labels.items()))
    return row


def test_startup_intersects_operation_but_consumes_no_port():
    # AG gets 10 B/s for one second, 5 for two seconds, then 10 for two more.
    jobs = [
        job(5, 'ag', leg(40, TX), label='expert_ag'),
        job(9, 'dispatch', leg(10, TX), label='dispatch_bwd', startup=1),
    ]
    result, audit = perform(jobs, {TX: 10})
    s = result['summary']
    assert s['step_s'] == pytest.approx(5.0)
    for key, expected in [
        ('window_overlap_s', 3),
        ('tx_overlap_s', 2),
        ('shared_port_s', 2),
        ('saturated_port_s', 2),
    ]:
        assert s[key] == s['weight_activation_' + key] == pytest.approx(expected)
        assert s['weight_weight_' + key] == 0
    pair = select(result['pairs'], family_a='ag', family_b='dispatch')
    sub = select(result['class_pairs'], class_a='expert_ag', class_b='dispatch_bwd')
    for row in [pair, sub]:
        assert row['shared_a_bytes'] == row['shared_b_bytes'] == pytest.approx(10)
        assert row['mean_a_Bps'] == row['mean_b_Bps'] == pytest.approx(5)
    ag = select(result['operations'], id=5)
    assert ag['duration_s'] == 5 and ag['solo_s'] == 4 and ag['contention_s'] == 1
    assert ag['peak_Bps'] == 10 and ag['mean_Bps'] == 8
    port = select(result['ports'], port=TX)
    assert port['saturated_s'] == 5 and port['saturated_port_s'] == 2
    assert [x.operation for x in audit.intervals] == [{5: 10}, {5: 5, 9: 5}, {5: 10}]


def test_opposite_directions_and_hbm_limited_sharing():
    a = job(1, 'rs', leg(10, TX, hbm=10))
    b = job(2, 'alltoallv', leg(10, RX, hbm=10))
    caps = {TX: 10, RX: 10, 'HBM': 8}
    r, _ = perform([a, b], caps)
    pair = select(r['pairs'], family_a='rs', family_b='alltoallv')
    assert pair['window_overlap_s'] == pair['tx_overlap_s'] == 2.5
    assert pair['shared_port_s'] == pair['saturated_port_s'] == 0
    assert pair['mean_a_Bps'] is None
    b = job(2, 'alltoallv', leg(10, TX, hbm=10))
    r, _ = perform([a, b], caps)
    pair = select(r['pairs'], family_a='rs', family_b='alltoallv')
    assert pair['shared_port_s'] == 2.5 and pair['saturated_port_s'] == 0
    assert pair['mean_a_Bps'] == pair['mean_b_Bps'] == 4
    assert select(r['ports'], port=TX)['peak_Bps'] == 8
    assert select(r['ports'], port=RX)['busy_s'] == 0


def test_multiway_multiport_counts_time_once_and_wire_work_per_hop():
    jobs = [
        job(3, 'ag', leg(8, TX, UP, wire=10), label='dense_ag'),
        job(4, 'ag', leg(8, TX, UP, wire=10), label='expert_ag'),
        job(5, 'combine', leg(8, TX, UP, wire=10)),
        job(6, 'ar', leg(8, TX, UP, wire=10)),
    ]
    r, _ = perform(jobs, {TX: 20, UP: 40})
    s = r['summary']
    assert s['step_s'] == s['shared_port_s'] == s['saturated_port_s'] == 2
    assert s['weight_activation_shared_port_s'] == s['weight_weight_shared_port_s'] == 2
    assert s['max_operations'] == 4 and s['payload_bytes'] == 32
    assert select(r['ports'], port=UP)['saturated_port_s'] == 0
    assert all(p['bytes'] == 40 for p in r['ports'])
    ag = select(r['families'], family='ag')
    assert ag['tx_s'] == ag['window_s'] == ag['shared_port_s'] == 2
    assert ag['payload_bytes'] == 16 and ag['total_duration_s'] == 4
    same = select(r['pairs'], family_a='ag', family_b='ag')
    assert same['shared_a_bytes'] == 16 and same['shared_b_bytes'] is None
    sub = select(r['class_pairs'], class_a='dense_ag', class_b='expert_ag')
    assert sub['shared_a_bytes'] == sub['shared_b_bytes'] == 8
    combined = select(r['pairs'], family_a='ag', family_b='combine')
    assert combined['shared_port_s'] == 2 and combined['saturated_port_s'] == 2
    assert combined['shared_a_bytes'] == 16 and combined['shared_b_bytes'] == 8
    for port in [TX, UP]:
        wire = select(r['pair_ports'], port=port, family_a='ag', family_b='combine')
        assert wire['shared_a_bytes'] == 20 and wire['shared_b_bytes'] == 10
        assert wire['mean_a_Bps'] == 10 and wire['mean_b_Bps'] == 5


def test_dual_rail_and_floor_do_not_duplicate_shared_bytes():
    first = job(
        7, 'rs', leg(10, TX), leg(40, UP, rail='SO'), dict(size=0, duration_s=8, work={}, lane='window')
    )
    second = job(12, 'dispatch', leg(10, TX))
    r, _ = perform([first, second], {TX: 10, UP: 10})
    rs = select(r['operations'], id=7)
    assert rs['tx_s'] == 4 and rs['duration_s'] == 8
    assert rs['payload_bytes'] == 50
    pair = select(r['pairs'], family_a='rs', family_b='dispatch')
    assert pair['shared_a_bytes'] == 10 and pair['shared_b_bytes'] == 10
    assert rs['shared_port_s'] == 2
    alone, _ = perform([job(1, 'ar', leg(10, TX), leg(10, TX, rail='SO'))], {TX: 10})
    assert alone['summary']['max_operations'] == 1
    assert alone['summary']['shared_port_s'] == 0
    assert alone['ports'][0]['saturated_s'] == 2
    assert alone['ports'][0]['saturated_port_s'] == 0


def test_sequential_rounds_and_propagation_gaps_are_not_transfers():
    jobs = [job(1, 'ar', leg(5, TX), leg(5, RX, rail='SO')), job(2, 'dispatch', leg(10, TX))]
    audit = PortAudit(jobs, {TX: 5, RX: 5})
    audit.interval(0, 1, {(1, 0): 1})
    audit.interval(1, 2, {(2, 0): 0.5})
    audit.interval(2, 3, {(2, 0): 0.5, (1, 1): 1})
    events = [dict(x, ready_s=0, start_s=0, end_s=3, solo_s=3) for x in jobs]
    result = audit.finish(events)
    pair = select(result['pairs'], family_a='ar', family_b='dispatch')
    assert pair['window_overlap_s'] == 3 and pair['tx_overlap_s'] == 1
    assert pair['shared_port_s'] == pair['saturated_port_s'] == 0
    assert result['summary']['payload_bytes'] == 20
    assert select(result['operations'], id=1)['tx_s'] == 2


def test_phased_allreduce_is_a_single_operation_and_has_a_gap():
    ar = job(1, 'ar', dict(leg(5, TX), stage=0), dict(leg(10, RX), stage=1))
    ar['phase_delays_s'] = [1.0]
    other = job(2, 'combine', leg(5, RX), startup=1.0)
    result, audit = perform([ar, other], {TX: 5.0, RX: 5.0})
    a = select(result['operations'], id=1)
    assert a['duration_s'] == a['solo_s'] == 4.0
    assert a['phase_delay_s'] == 1.0 and a['tx_s'] == 3.0
    assert a['payload_bytes'] == 15.0
    assert result['summary']['weight_activation_window_overlap_s'] == 2.0
    assert result['summary']['weight_activation_tx_overlap_s'] == 0.0
    assert [row.operation for row in audit.intervals] == [{1: 5.0}, {2: 5.0}, {1: 5.0}]


def test_integral_with_correct_bytes_during_startup_is_rejected():
    jobs = [job(1, 'ag', leg(10, TX), startup=1)]
    audit = PortAudit(jobs, {TX: 10.0})
    audit.interval(0.0, 1.0, {(1, 0): 1.0})
    audit.interval(1.0, 2.0, {})
    with pytest.raises(ArithmeticError, match='Out-of-window'):
        audit.finish(replay(jobs, {TX: 10.0}))


def test_shared_port_change_without_shared_time_on_another_pair():
    # A and B share a bottleneck. A and C also share a port but it stays slack.
    jobs = [job(1, 'rs', leg(10, TX, UP)), job(2, 'ag', leg(10, TX)), job(3, 'combine', leg(10, UP))]
    jobs[2]['legs'][0]['duration_s'] = 0.5  # combine capped at 20 B/s by another stage
    r, _ = perform(jobs, {TX: 10, UP: 100})
    s = r['summary']
    assert s['weight_weight_saturated_port_s'] > 0
    assert s['weight_activation_shared_port_s'] > 0
    assert s['weight_activation_saturated_port_s'] == 0
    assert select(r['pairs'], family_a='ag', family_b='combine')['shared_port_s'] == 0


def test_pure_startup_and_compute_never_occupy_ports():
    a = job(1, 'rs', leg(10, TX))
    b = job(2, 'ag', leg(10, TX), startup=1)
    w = job(3, 'other', startup=2)
    c = job(4, 'compute', dict(size=0, lane='Compute', duration_s=5, work={'HBM': 5}))
    r, _ = perform([a, b, w, c], {TX: 10, 'HBM': 1})
    s = r['summary']
    assert s['step_s'] == 5 and s['tx_s'] == 2 and s['operations'] == 3
    assert s['window_overlap_s'] == 2 and s['tx_overlap_s'] == 0
    assert s['weight_weight_window_overlap_s'] == 1
    assert select(r['operations'], id=3)['tx_s'] == 0


def test_export_and_counter_integrals(tmp_path):
    jobs = [
        job(1, 'rs', leg(10, TX, UP)),
        job(2, 'ag', leg(10, TX), startup=1),
        job(3, 'compute', dict(size=0, duration_s=4, work={})),
    ]
    caps = {TX: 10, UP: 20}
    result, audit = perform(jobs, caps)
    out = tmp_path / 'ports'
    assert write_port_audit(out, audit) == result
    assert json.loads((out / 'port_audit.json').read_text(encoding='utf8')) == result
    with (out / 'bandwidth.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == result['summary']['bandwidth_intervals']
    assert sum((float(x['end_s']) - float(x['start_s'])) * float(x['payload_Bps']) for x in rows) == 20
    assert [json.loads(x['operation_Bps']) for x in rows] == [{'1': 10}, {'2': 10}, {}]
    trace = json.loads((out / 'port_counters.trace.json').read_text(encoding='utf8'))['traceEvents']
    for p in result['ports']:
        ticks = [(x['ts'] / 1e6, x['args']['Bps']) for x in trace if x['name'] == p['port']]
        assert ticks[-1][-1] == 0
        assert sum((b - a) * val for (a, val), (b, _) in zip(ticks, ticks[1:])) == p['bytes']
    compact, small = perform(jobs, caps, False)
    assert small.intervals is None and compact['ports'] == result['ports']
    write_port_audit(tmp_path / 'small', small)
    assert not (tmp_path / 'small' / 'bandwidth.csv').exists()


def test_equal_adjacent_allocations_coalesce_without_losing_progress():
    jobs = [job(2**56 + 1, 'ag', leg(10, TX)), job(3, 'compute', dict(size=0, work={}, duration_s=0.5))]
    result, audit = perform(jobs, {TX: 10})
    assert result['summary']['intervals'] == 2
    (slice_,) = list(audit.intervals)
    assert slice_.start_s == 0 and slice_.end_s == 1 and slice_.operation == {2**56 + 1: 10}


@pytest.mark.parametrize('mode', ['missing', 'bad_rate', 'incomplete', 'clock', 'capacity'])
def test_reject_invalid_callback_data(mode):
    jobs = [job(1, 'ag', leg(10, TX))]
    audit = PortAudit(jobs, {TX: 10})
    final = replay(jobs, {TX: 10})
    with pytest.raises((ValueError, ArithmeticError)):
        if mode == 'clock':
            audit.interval(0.1, 1, {(1, 0): 1})
        else:
            rate = {'missing': 0, 'bad_rate': float('nan'), 'incomplete': 0.3, 'capacity': 1.1}[mode]
            audit.interval(0, 1, {(1, 0): rate} if rate else {})
        audit.finish(final)
