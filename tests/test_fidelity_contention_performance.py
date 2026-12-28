"""Check reuse through water-filling work counts and exact clocks, not machine speed."""

from copy import deepcopy
from random import Random

import pytest

from supernode_sim import fidelity_contention as contention


def job(i, lane, work, floor=1.0, **kwargs):
    return dict(id=i, stream=lane, deps=[], startup_s=0, legs=[dict(duration_s=floor, work=work)], **kwargs)


def simulate(events, capacities, **kwargs):
    intervals = []

    def trace(start, end, rates):
        intervals.append((start, end, tuple(rates.items())))
        rates.clear()  # An optional collector must never own the solver's cached map.

    return contention.replay(events, capacities, on_interval=trace, **kwargs), intervals


def test_equal_rounds_reprice_once_but_keep_distinct_floors_and_event_ids(monkeypatch):
    seen = []
    solve = contention._max_min_rates

    def count(services, capacities):
        seen.append(len(services))
        return solve(services, capacities)

    monkeypatch.setattr(contention, '_max_min_rates', count)
    events = [job(i, 'left' if i % 2 == 0 else 'right', {'hbm': 1.0}, 2.0) for i in range(40)]
    result, spans = simulate(events, {'hbm': 10.0})
    assert seen == [2]
    assert spans == [(i, i + 2, (((i, 0), 0.5), ((i + 1, 0), 0.5))) for i in range(0, 40, 2)]
    assert result[-1]['end_s'] == 40
    # Same demands on a device with lower capacity must solve again.
    assert simulate(events, {'hbm': 0.5})[0][-1]['end_s'] == 80
    assert seen == [2, 2]


def test_live_service_is_reused_across_startup_only_intervals(monkeypatch):
    solves = []
    solve = contention._max_min_rates

    def count(*args):
        solves.append(1)
        return solve(*args)

    monkeypatch.setattr(contention, '_max_min_rates', count)
    events = [job(0, 'matrix', {'a': 8}, 8)]
    events += [dict(id=i, stream='wait', deps=[], startup_s=1, legs=[]) for i in range(1, 5)]
    jobs, spans = simulate(events, {'a': 1.0})
    assert len(spans) == 5 and len(solves) == 1
    assert all(rates == (((0, 0), 0.125),) for _, _, rates in spans)
    assert jobs[0]['end_s'] == 8


@pytest.mark.parametrize('seed', range(5))
@pytest.mark.parametrize('small_cache', [True, False])
def test_multi_stream_progress_matches_uncached_solves_exactly(monkeypatch, seed, small_cache):
    rng = Random(seed)
    caps = {'port:physical.host.h0.tx': 1.0, 'HBM': 2.0, 'other': 0.75}
    events = []
    for i in range(64):
        # Include equal signatures, distinct QoS priorities and changing private floors.
        e = job(i, str(i % 4), {}, signals=[(i - 4, 'end', 0.0)] if i >= 4 else [])
        e['phase_delays_s'] = [rng.choice([0, 0.125])]
        e['legs'] = []
        for stage in range(2):
            work = {'HBM': 0.5, 'port:physical.host.h0.tx': 1.0}
            if rng.randrange(3) == 0:
                work['other'] = rng.choice([0, 0.25, 1.0])
            e['legs'].append(
                dict(work=work, duration_s=rng.choice([0.25, 1.25]), stage=stage, weight=rng.choice([1, 3]))
            )
        events.append(e)
    if small_cache:
        # Evict profiles even when a leg using one of them is still running.
        for name in ('_PROFILES', '_MAX_RESOURCES', '_LIMIT', '_MAX_FLOWS'):
            monkeypatch.setattr(contention._ActiveRates, name, 2)
    actual = simulate(events, caps)

    def uncached(active):
        return contention._rates(active.work, active.caps, active.weights)

    monkeypatch.setattr(contention._ActiveRates, 'solve', uncached)
    assert actual == simulate(events, caps)


def test_ownership_is_explicit_and_does_not_mutate_shared_work():
    first = job(0, 'a', {'hbm': 4})
    second = job(1, 'b', first['legs'][0]['work'])
    jobs = [first, second]
    before = deepcopy(jobs)
    work = first['legs'][0]['work']
    leg = first['legs'][0]
    expected = simulate(jobs, {'hbm': 4})
    assert before == jobs
    assert expected[0][0] is not first and expected[0][0]['legs'][0] is not leg
    actual = simulate(jobs, {'hbm': 4}, _take_ownership=True)
    assert actual == expected
    assert actual[0][0] is first and actual[0][0]['legs'][0] is leg
    assert 'solo_s' in leg and 'end_s' in first
    assert type(work['hbm']) is int and type(leg['work']['hbm']) is float


def test_total_cached_vector_width_is_bounded(monkeypatch):
    monkeypatch.setattr(contention._ActiveRates, '_CACHE_FLOWS', 5)
    active = contention._ActiveRates({'HBM': 1.0})
    for n in (1, 2, 3, 2, 7, 5, 4, 1):
        for i in range(n):
            active.activate(i, dict(duration_s=1.0, work={'HBM': 1.0}))
        assert active.solve() == dict.fromkeys(range(n), 1.0 / n)
        assert active.cached_flows == sum(map(len, active.cache.values())) <= 5
        for i in range(n):
            active.finish(i)
    assert active.caps == {'HBM': 1.0}


def test_single_stream_keeps_normalized_rounding_and_rechecks_changed_work(monkeypatch):
    capacities = {'hbm': 0.7, 'link': 4.1}
    events = [
        job(i, 'one', {'hbm': v, 'link': 0.1}, floor)
        for i, (v, floor) in enumerate([(0.3, 0.1), (0.3, 0.1), (0.3, 1.5), (7, 1.5), (7, 1.5)])
    ]
    events.insert(2, dict(id=12, stream='one', deps=[], startup_s=0.07, legs=[]))
    actual = simulate(events, capacities)
    monkeypatch.setattr(contention, '_SerialRates', contention._ActiveRates)
    assert actual == simulate(events, capacities)


def test_parallel_legs_of_one_job_still_share_bandwidth():
    event = job(0, 'one', {'hbm': 4.0})
    event['legs'].append(dict(duration_s=1.0, work={'hbm': 2.0}))
    (result,), intervals = simulate([event], {'hbm': 1.0})
    assert result['end_s'] == 6.0
    assert len(intervals[0][2]) == 2


def test_distinct_loads_bypass_vector_cache_until_profile_repeats(monkeypatch):
    monkeypatch.setattr(contention._ActiveRates, '_MISS_LIMIT', 3)
    active = contention._ActiveRates({'HBM': 1.0})
    for n in (1, 2, 3, 4, 5, 5):
        active.activate(n, dict(duration_s=0.1, work={'HBM': n}))
        assert active.solve()[n] == pytest.approx(1 / n)
        active.finish(n)
    assert active.profile_misses == 0
    assert len(active.cache) == 3
