"""Opt-in fluid replay of a representative-rank DAG with concurrent fabric paths."""

from __future__ import annotations

from collections import defaultdict
from heapq import heappop, heappush
from math import fsum, inf, isfinite, ulp

from .engine import max_min_rates
from .mgraph import last_arrival


def _number(value, name, *, positive=False):
    if type(value) not in (int, float):
        raise ValueError(f'Invalid {name}: {value!r}')
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f'{name} exceeds the floating-point range') from exc
    if not isfinite(value) or value < 0 or (positive and not value):
        raise ValueError(f'Invalid {name}: {value!r}')
    return value


def _solo_time(legs, indices, caps):
    """Replay only siblings if their simultaneous solo rates would overbook a port."""
    if not indices:
        return 0.0
    if len(indices) == 1:
        return legs[indices[0]]['solo_s']
    load = defaultdict(float)
    for i in indices:
        for k, v in legs[i]['work'].items():
            load[k] += v / legs[i]['solo_s']
    if all(speed <= caps[k] * (1 + 1e-12) for k, speed in load.items()):
        return max(legs[i]['solo_s'] for i in indices)
    local = dict(caps)
    work = {}
    for i in indices:
        private = object()
        local[private] = 1.0
        work[i] = {**legs[i]['work'], private: legs[i]['duration_s']}
    left = {i: 1.0 for i in indices}
    elapsed = 0.0
    while left:
        rates = max_min_rates(work, local)
        if any(not isfinite(v) or v <= 0 for v in rates.values()):
            raise ArithmeticError('Invalid isolated collective rates')
        dt, k = min((left[i] / v, i) for i, v in rates.items())
        elapsed += dt
        for i, v in rates.items():
            left[i] -= dt * v
            if i == k or left[i] <= ulp(elapsed) * v:
                del left[i], work[i]
    return elapsed


def replay(events: list[dict], capacities: dict[str, float], *, on_interval=None) -> list[dict]:
    """Schedule logical operations in dependency order; return copies in input order.

    Each operation holds its stream from admission to completion of its last
    leg. Without phases all legs start after the same fixed startup. An
    optional 'phase_delays_s' sequence inserts gaps *between* successive
    groups of legs (zero-based 'stage'). The stream remains reserved until
    the last stage completes, while idle gaps consume no link or memory.
    A leg has a private duration_s floor concurrent with its shared work, so adding bandwidth
    constraints cannot charge its standalone service twice. A positive startup
    with no legs is a wait. Ready operations on the same stream prefer lower ids.

    The optional callback receives (start_s, end_s, rates) on each positive
    half-open interval. Rates are fractions of *whole* legs per second keyed
    by (operation id, leg index). Queuing and startup consume no bandwidth.
    ready_s, start_s, active_s and end_s are timestamps. solo_s is a duration.
    Signals are (producer id, start/end, delivery delay) triples. They
    restrict admission without occupying the receiver or a transfer leg.
    A synchronous cohort holds every arrived stream until the last member
    arrives. Only then does protocol startup begin. A startup that rounds
    to the current clock releases its work immediately.
    """
    caps = {name: _number(v, 'capacity', positive=True) for name, v in capacities.items()}
    jobs, successors, indegree = {}, defaultdict(list), {}
    # A private resource with capacity one limits a leg to 1/duration_s.
    # Object keys cannot alias any resource in the supplied capacity map.
    demands, private = {}, {}
    stages, current = {}, {}
    listeners, cohorts = defaultdict(list), defaultdict(list)
    controllers = {}
    for event in events:
        eid = event['id']
        if type(eid) is not int or eid in jobs:
            raise ValueError(f'Invalid or duplicate event id: {eid!r}')
        if not isinstance(event['stream'], str) or not event['stream']:
            raise ValueError('Expected a nonempty stream name')
        startup = _number(event['startup_s'], 'startup_s')
        if 'control_s' in event:
            startup += _number(event['control_s'], 'control_s', positive=True)
            engines = event.get('engines')
            if type(engines) is not int or not 1 <= engines <= 128:
                raise ValueError('Invalid controller count')
            rank = event.get('rank', 0)
            if rank not in controllers:
                controllers[rank] = [(0., i, None) for i in range(engines)]
            if len(controllers[rank]) != engines:
                raise ValueError('Inconsistent rank-local controller counts')
        if not event['legs'] and not startup:
            raise ValueError('An empty event needs a positive startup_s')
        legs = []
        for index, leg in enumerate(event['legs']):
            floor = _number(leg['duration_s'], 'duration_s', positive=True)
            work = {k: _number(v, 'work') for k, v in leg['work'].items()}
            if work.keys() - caps.keys():
                raise ValueError(f'Event {eid} references an unknown resource')
            solo = max(floor, max((v / caps[k] for k, v in work.items()), default=0.0))
            if not isfinite(startup + solo) or not isfinite(1.0 / solo):
                raise ValueError(f'Unrepresentable solo service for event {eid}, leg {index}')
            legs.append(dict(leg, work=work, solo_s=solo))
        deps = list(event['deps'])
        if any(type(dep) is not int for dep in deps):
            raise ValueError(f'Invalid dependency for event {eid}')
        if 'phase_delays_s' in event:
            delays = [_number(d, 'phase delay') for d in event['phase_delays_s']]
            groups = [[] for _ in range(len(delays) + 1)]
            for index, leg in enumerate(legs):
                stage = leg.get('stage', 0)
                if type(stage) is not int or not 0 <= stage < len(groups):
                    raise ValueError('Invalid transmission stage')
                groups[stage].append(index)
            if not all(groups):
                raise ValueError('Empty transmission stage')
            stages[eid] = groups, delays
            current[eid] = 0
            solo = fsum(_solo_time(legs, group, caps) for group in groups) + fsum(delays)
        else:
            if any(leg.get('stage', 0) != 0 for leg in legs):
                raise ValueError('Missing phase_delays_s for staged leg')
            solo = _solo_time(legs, range(len(legs)), caps)
        if not isfinite(startup + solo):
            raise ValueError('Non-finite collective service')
        jobs[eid] = dict(event, deps=deps, legs=legs, solo_s=startup + solo)
        indegree[eid] = len(set(deps))
        for dep in set(deps):
            successors[dep].append(eid)
        for source, edge, delay in event.get('signals', ()):
            if type(source) is not int or edge not in ('start', 'end') or source == eid:
                raise ValueError(f'Invalid signal for event {eid}')
            listeners[source, edge].append((eid, _number(delay, 'signal delay')))
            indegree[eid] += 1
        if 'cohort' in event:
            cohorts[event['cohort']].append(eid)
    if successors.keys() - jobs.keys() or any(src not in jobs for src, _ in listeners):
        raise ValueError('Missing dependency')
    pending = {key: len(ids) for key, ids in cohorts.items()}
    for ids in cohorts.values():
        if len({jobs[i]['stream'] for i in ids}) != len(ids):
            raise ValueError('Repeated participant stream in rendezvous')

    now = 0.0
    queues = defaultdict(list)
    available = set()
    held = set()
    starting = []
    delivery = []
    remaining, outstanding = {}, {}

    def ready(eid):
        job = jobs[eid]
        job['ready_s'] = now
        stream = job['stream']
        heappush(queues[stream], eid)
        if stream not in held:
            available.add(stream)

    def satisfy(eid):
        indegree[eid] -= 1
        if not indegree[eid]:
            ready(eid)

    def emit(eid, edge):
        for target, delay in listeners.get((eid, edge), ()):
            when = now + delay
            if not isfinite(when):
                raise ArithmeticError('Signal exceeds clock range')
            if when <= now:
                satisfy(target)
            else:
                heappush(delivery, (when, target))

    def finish(eid):
        job = jobs[eid]
        job['end_s'] = now
        stream = job['stream']
        held.remove(stream)
        if queues[stream]:
            available.add(stream)
        for dep in successors.get(eid, ()):
            satisfy(dep)
        if listeners:
            emit(eid, 'end')

    def activate(eid):
        legs = jobs[eid]['legs']
        indices = stages[eid][0][current[eid]] if eid in stages else range(len(legs))
        if not indices:
            finish(eid)
            return
        outstanding[eid] = len(indices)
        for index in indices:
            if eid in stages:
                legs[index]['start_s'] = now
            key = eid, index
            # Only active legs participate in the next water-filling solve.
            # Materializing a private constraint for every future round
            # otherwise dominates memory on an expanded multi-rank graph.
            private[key] = object()
            demands[key] = {**legs[index]['work'], private[key]: legs[index]['duration_s']}
            remaining[key] = 1.0
            caps[private[key]] = 1.0

    def launch(eid):
        job = jobs[eid]
        release = now
        if 'control_s' in job:
            # Issue in arrival order. Do not start a transmission or charge
            # HBM while software prepares the post-rendezvous commands.
            pool = controllers[job.get('rank', 0)]
            free, lane, previous = heappop(pool)
            start = max(free, now)
            release = start + job['control_s']
            job.update(control_start_s=start, control_end_s=release, control_queue_s=start - now,
                       controller=lane, controller_after=previous)
            heappush(pool, (release, lane, eid))
        job['active_s'] = release + job['startup_s']
        if not isfinite(job['active_s']):
            raise ArithmeticError('Replay startup exceeds clock range')
        if job['active_s'] > now:
            heappush(starting, (job['active_s'], eid))
        else:
            activate(eid)

    def arrive(eid):
        job = jobs[eid]
        job['start_s'] = now
        if listeners:
            emit(eid, 'start')
        if 'cohort' not in job:
            launch(eid)
            return
        key = job['cohort']
        pending[key] -= 1
        if pending[key]:
            return
        ids = cohorts[key]
        last, rho = last_arrival((i, jobs[i]['start_s']) for i in ids)
        for i in ids:
            cls = jobs[last]['rank']
            witness = jobs[i].get('witnesses', {}).get(cls, cls)
            jobs[i].update(rendezvous_wait_s=rho - jobs[i]['start_s'], body_start_s=rho,
                           last_arrival_id=last, last_arrival_rank=witness, last_arrival_class=cls)
            launch(i)

    for eid, degree in indegree.items():
        if not degree:
            ready(eid)
    while available or starting or remaining or delivery:
        # Process all simultaneous completions before deciding stream order.
        while delivery and delivery[0][0] <= now:
            satisfy(heappop(delivery)[1])
        while starting and starting[0][0] <= now:
            activate(heappop(starting)[1])
        # A sub-ULP pure wait can finish during admission, making another
        # operation ready at this same instant. Preserve those releases.
        for stream in sorted(available):
            available.remove(stream)
            eid = heappop(queues[stream])
            held.add(stream)
            arrive(eid)
        if available:
            continue
        if not remaining and not starting and not delivery:
            break
        rates = max_min_rates(demands, caps) if remaining else {}
        if any(rate <= 0 or not isfinite(rate) for rate in rates.values()):
            raise ArithmeticError('Replay progress rates must be positive and finite')
        times = {k: remaining[k] / v for k, v in rates.items()}
        next_start = starting[0][0] if starting else inf
        if delivery:
            next_start = min(next_start, delivery[0][0])
        dt = min(next_start - now, min(times.values(), default=inf))
        end = min(now + dt, next_start)
        if not isfinite(end) or end <= now:
            raise ArithmeticError('Replay clock cannot advance')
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
            del remaining[key], caps[private.pop(key)], demands[key]
            eid, index = key
            jobs[eid]['legs'][index]['end_s'] = now
            outstanding[eid] -= 1
            if not outstanding[eid]:
                if eid in stages and current[eid] < len(stages[eid][1]):
                    when = now + stages[eid][1][current[eid]]
                    if not isfinite(when):
                        raise ArithmeticError('Stage delay exceeds clock range')
                    current[eid] += 1
                    heappush(starting, (when, eid))
                else:
                    finish(eid)
    if any(indegree.values()) or held:
        raise ValueError('Dependency cycle or blocked rendezvous')
    return list(jobs.values())
