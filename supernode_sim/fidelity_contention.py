"""Opt-in fluid replay of a representative-rank DAG with concurrent fabric paths."""
from __future__ import annotations

from collections import defaultdict
from heapq import heappop, heappush
from math import inf, isfinite, ulp

from .engine import max_min_rates


def _number(value, name, *, positive=False):
    if type(value) not in (int, float):
        raise ValueError(f"Invalid {name}: {value!r}")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds the floating-point range") from exc
    if not isfinite(value) or value < 0 or (positive and not value):
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


def replay(events: list[dict], capacities: dict[str, float], *, on_interval=None) -> list[dict]:
    """Schedule logical operations in dependency order; return copies in input order.

    Each operation holds its stream from admission to completion of its last
    leg. All legs start after the same fixed startup. A leg has a private
    duration_s floor concurrent with its shared work, so adding bandwidth
    constraints cannot charge its standalone service twice. A positive startup
    with no legs is a wait. Ready operations on the same stream prefer lower ids.

    The optional callback receives (start_s, end_s, rates) on each positive
    half-open interval. Rates are fractions of *whole* legs per second keyed
    by (operation id, leg index). Queuing and startup consume no bandwidth.
    ready_s, start_s, active_s and end_s are timestamps. solo_s is a duration.
    A startup that rounds to the current clock releases its work immediately.
    """
    caps = {name: _number(v, "capacity", positive=True) for name, v in capacities.items()}
    jobs, successors, indegree = {}, defaultdict(list), {}
    # A private resource with capacity one limits a leg to 1/duration_s.
    # Object keys cannot alias any resource in the supplied capacity map.
    demands, private = {}, {}
    for event in events:
        eid = event['id']
        if type(eid) is not int or eid in jobs:
            raise ValueError(f"Invalid or duplicate event id: {eid!r}")
        if not isinstance(event['stream'], str) or not event['stream']:
            raise ValueError("Expected a nonempty stream name")
        startup = _number(event['startup_s'], "startup_s")
        if not event['legs'] and not startup:
            raise ValueError("An empty event needs a positive startup_s")
        legs = []
        for index, leg in enumerate(event['legs']):
            key = eid, index
            floor = _number(leg['duration_s'], "duration_s", positive=True)
            work = {k: _number(v, "work") for k, v in leg['work'].items()}
            if work.keys() - caps.keys():
                raise ValueError(f"Event {eid} references an unknown resource")
            solo = max(floor, max((v / caps[k] for k, v in work.items()), default=0.0))
            if not isfinite(startup + solo) or not isfinite(1.0 / solo):
                raise ValueError(f"Unrepresentable solo service for event {eid}, leg {index}")
            legs.append(dict(leg, work=work, solo_s=solo))
            private[key] = object()
            demands[key] = {**work, private[key]: floor}
        deps = list(event['deps'])
        if any(type(dep) is not int for dep in deps):
            raise ValueError(f"Invalid dependency for event {eid}")
        jobs[eid] = dict(event, deps=deps, legs=legs,
                         solo_s=startup + max((leg['solo_s'] for leg in legs), default=0.0))
        indegree[eid] = len(set(deps))
        for dep in set(deps):
            successors[dep].append(eid)
    if successors.keys() - jobs.keys():
        raise ValueError("Missing dependency")

    now = 0.0
    queues = defaultdict(list)
    available = set()
    held = set()
    starting = []
    remaining, outstanding = {}, {}

    def ready(eid):
        job = jobs[eid]
        job['ready_s'] = now
        stream = job['stream']
        heappush(queues[stream], eid)
        if stream not in held:
            available.add(stream)

    def finish(eid):
        job = jobs[eid]
        job['end_s'] = now
        stream = job['stream']
        held.remove(stream)
        if queues[stream]:
            available.add(stream)
        for dep in successors.get(eid, ()):
            indegree[dep] -= 1
            if not indegree[dep]:
                ready(dep)

    def activate(eid):
        count = len(jobs[eid]['legs'])
        if not count:
            finish(eid)
            return
        outstanding[eid] = count
        for index in range(count):
            key = eid, index
            remaining[key] = 1.0
            caps[private[key]] = 1.0

    for eid, degree in indegree.items():
        if not degree:
            ready(eid)
    while available or starting or remaining:
        # Process all simultaneous completions before deciding stream order.
        while starting and starting[0][0] <= now:
            activate(heappop(starting)[1])
        # A sub-ULP pure wait can finish during admission, making another
        # operation ready at this same instant. Preserve those releases.
        for stream in sorted(available):
            available.remove(stream)
            eid = heappop(queues[stream])
            held.add(stream)
            job = jobs[eid]
            job['start_s'] = now
            job['active_s'] = now + job['startup_s']
            if not isfinite(job['active_s']):
                raise ArithmeticError("Replay startup exceeds clock range")
            if job['active_s'] > now:
                heappush(starting, (job['active_s'], eid))
            else:
                activate(eid)
        if available:
            continue
        if not remaining and not starting:
            break
        rates = max_min_rates({key: demands[key] for key in remaining}, caps) if remaining else {}
        if any(rate <= 0 or not isfinite(rate) for rate in rates.values()):
            raise ArithmeticError("Replay progress rates must be positive and finite")
        times = {k: remaining[k] / v for k, v in rates.items()}
        next_start = starting[0][0] if starting else inf
        dt = min(next_start - now, min(times.values(), default=inf))
        end = min(now + dt, next_start)
        if not isfinite(end) or end <= now:
            raise ArithmeticError("Replay clock cannot advance")
        if on_interval is not None:
            on_interval(now, end, rates.copy())
        now = end
        for key, rate in rates.items():
            remaining[key] -= dt * rate
            # Tied completions at a late absolute timestamp may leave a
            # sub-ULP residual even when the leg's relative remainder is
            # nontrivial. Complete these together before reallocating rates.
            if times[key] - dt > ulp(now) and remaining[key] > 0:
                continue
            del remaining[key], caps[private[key]]
            eid, index = key
            jobs[eid]['legs'][index]['end_s'] = now
            outstanding[eid] -= 1
            if not outstanding[eid]:
                finish(eid)
    if any(indegree.values()):
        raise ValueError("Dependency cycle")
    return list(jobs.values())
