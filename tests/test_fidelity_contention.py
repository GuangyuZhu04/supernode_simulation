"""Conservation, critical dependencies and arbitration for fluid replay."""
from collections import defaultdict
from copy import deepcopy

import pytest

from supernode_sim.fidelity_contention import replay


def leg(seconds, **work):
    return dict(duration_s=seconds, work=work)


def event(eid, stream, *legs, startup=0, deps=()):
    return dict(id=eid, stream=stream, legs=list(legs), deps=list(deps),
                startup_s=startup, label=f"op{eid}")


def test_private_floor_and_shared_capacity_are_concurrent():
    a, b, c = replay([event(50, 'c', leg(3, hbm=12), startup=2),
                      event(3, 'net', leg(1, su=4), startup=1),
                      event(4, 'wait', startup=1)], dict(hbm=4, su=2))
    assert a['solo_s'] == a['end_s'] == 5
    assert b['legs'][0]['solo_s'] == 2
    assert b['solo_s'] == b['end_s'] == 3
    assert c['active_s'] == c['end_s'] == c['solo_s'] == 1


def test_arrival_fair_share_and_integral():
    # First unit runs alone until the second stream has finished starting.
    events = [event(2, 'rs', leg(4, su=40)), event(7, 'ag', leg(1, su=10), startup=1)]
    original = deepcopy(events)
    timeline = []
    a, b = replay(events, dict(su=10), on_interval=lambda *row: timeline.append(row))
    assert a['end_s'] == pytest.approx(5)
    assert b['end_s'] == pytest.approx(3)
    assert timeline[0] == (0, 1, {(2, 0): .25})
    assert timeline[1] == (1, 3, {(2, 0): .125, (7, 0): .5})
    assert timeline[2] == (3, 5, {(2, 0): .25})
    assert events == original


def test_stream_waits_for_slowest_leg_and_ready_order():
    intervals = []
    jobs = [event(40, 's47', leg(2)), event(20, 's47', leg(1), deps=[10]),
            event(5, 's47', leg(1, su=10), leg(3, so=15), startup=1),
            event(10, 'other', startup=4)]
    x, y, a, w = replay(jobs, dict(su=10, so=5),
                        on_interval=lambda *row: intervals.append(row))
    assert intervals[0] == (0, 1, {})
    assert [v['end_s'] for v in a['legs']] == [2, 4]
    assert a['solo_s'] == a['end_s'] == 4
    assert w['end_s'] == y['ready_s'] == y['start_s'] == 4
    assert x['ready_s'] == 0 and x['start_s'] == y['end_s'] == 5
    assert x['label'] == 'op40'


def test_multiresource_capacity_conservation_and_reallocation():
    caps = dict(hbm=12., su=4., so=6., injection=8.)
    jobs = [event(20, 'rs', leg(2, su=8, hbm=16, injection=8), leg(3, so=18, hbm=36, injection=18)),
            event(80, 'cp', leg(1, su=4, hbm=8, injection=4), startup=.5),
            event(70, 'compute', leg(6, hbm=50), startup=.1),
            event(5, 'compute', leg(1), deps=[20, 80])]
    intervals = []
    rows = {v['id']: v for v in replay(jobs, caps, on_interval=lambda *row: intervals.append(row))}
    progress = defaultdict(float)
    for start, end, rates in intervals:
        loads = defaultdict(float)
        for (eid, j), rate in rates.items():
            v = rows[eid]['legs'][j]
            assert rows[eid]['active_s'] <= start < end <= v['end_s']
            assert rate * v['solo_s'] <= 1 + 1e-10
            progress[eid, j] += (end-start) * rate
            for name, amount in v['work'].items():
                loads[name] += rate * amount
        for k, v in loads.items():
            assert v <= caps[k] * (1 + 1e-10)
    assert len(progress) == 5
    assert all(v == pytest.approx(1) for v in progress.values())
    assert rows[70]['end_s'] > 6.1
    assert rows[5]['start_s'] == max(rows[i]['end_s'] for i in (20, 70, 80))


def test_sub_ulp_leg_tail_and_successor_release_at_late_timestamp():
    # At t=7 the first two tails differ by under one representable clock
    # step, while the third is still resolvable and must finish later.
    times = []
    a, b = replay([event(4, 's47', leg(1e-7), leg(1e-7 + 3e-16), leg(1e-7 + 4e-15), startup=7),
                   event(7, 's45', leg(.5), deps=[4])], {},
                  on_interval=lambda *row: times.append(row))
    l, m, r = a['legs']
    assert l['end_s'] == m['end_s'] < r['end_s']
    assert r['end_s'] == b['ready_s'] == b['start_s']
    assert all(end > start for start, end, _ in times)


@pytest.mark.parametrize('events, caps', [
    ([event(0, 'x', leg(1), deps=[2])], {}),
    ([event(0, 'x', leg(1), deps=[0])], {}),
    ([event(1, 'x', leg(1)), event(1, 'y', leg(2))], {}),
    ([event(0, 'x', leg(1, su=1))], {}),
    ([event(0, 'x', leg(1, su=-1))], dict(su=1)),
    ([event(0, 'x', leg(1))], dict(su=0)),
    ([event(0, 'x', leg(0))], {}),
    ([event(0, 'x', leg(1), startup=float('nan'))], {}),
    ([event(0, 'x')], {}),
])
def test_invalid_input(events, caps):
    with pytest.raises(ValueError):
        replay(events, caps)
