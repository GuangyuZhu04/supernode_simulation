"""Opt-in fluid replay of a representative-rank DAG with concurrent fabric paths."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from heapq import heappop, heappush
from math import fsum, inf, isfinite, ulp

from .engine import _max_min_rates, _prepare_service, max_min_rates
from .fidelity_host import HostTimeline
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


def _rates(work, caps, weights, services=None):
    """Apply weights only to flows sharing a congested physical port.

    First reserve the ordinary allocation of compute, DMA and flows not in
    a weighted port conflict. Refill the residual resources using the
    original solo ceilings. This prevents a network label from buying a
    larger HBM share from a GEMM, even when memory and fabric are both full.
    """
    baseline = max_min_rates(work, caps) if services is None else _max_min_rates(services, caps)
    if not weights or len(work) == 1:
        return baseline
    users = defaultdict(list)
    for key, amounts in work.items():
        for port, size in amounts.items():
            if size and isinstance(port, str) and port.startswith('port:physical.'):
                users[port].append(key)
    active = set()
    for port, ids in users.items():
        if len(ids) > 1 and len({weights.get(i, 1.0) for i in ids}) > 1:
            load = fsum(work[i][port] * baseline[i] for i in ids)
            if load >= caps[port] * (1 - 1e-10):
                active.update(ids)
    if not active:
        return baseline
    largest = max(weights.get(key, 1.0) for key in active)
    prepared, reserved = {}, defaultdict(float)
    for key, amounts in work.items():
        if key not in active:
            for k, value in amounts.items():
                reserved[k] += value * baseline[key]
            continue
        solo, demands = _prepare_service(amounts, caps)
        scale = weights.get(key, 1.0) / largest
        if scale <= 0 or not isfinite(scale * solo) or scale * solo <= 0:
            raise ArithmeticError('Unrepresentable weighted replay rate')
        prepared[key] = scale * solo, tuple((k, value * scale) for k, value in demands)
    residual = {k: caps[k] - reserved.get(k, 0.0) for _, demands in prepared.values() for k, _ in demands}
    if min(residual.values()) <= 0:
        # Keep the valid baseline when tiny residual capacities round to zero.
        return baseline
    baseline.update(_max_min_rates(prepared, residual))
    return baseline


class _SerialRates:
    """One stream of single-leg jobs cannot have a competing transfer."""

    def __init__(self, caps):
        self.caps = caps
        self.private = object()
        self.caps[self.private] = 1.0
        self.previous = None

    def activate(self, key, leg):
        signature = (leg['work'], leg['duration_s'])
        if signature != self.previous:
            # Use the same normalized arithmetic as the concurrent solver.
            # Taking 1/solo_s directly can change ties by one ULP.
            amounts = {**leg['work'], self.private: leg['duration_s']}
            self.speed = max_min_rates({key: amounts}, self.caps)[key]
            self.previous = signature
        self.current = {key: self.speed}

    def finish(self, key):
        self.current = None

    def solve(self):
        return self.current


class _ActiveRates:
    """Reuse only fractional speeds, never progress, clocks or event IDs.

    A leg's duration is an independent capacity-one constraint, so two
    otherwise identical legs still own separate floors. Only the order of
    flows and their demands, weights and floors can affect a rate solve
    within one replay. Retain that order even for floating-point ties.
    """

    # Intern only small service descriptions. The vector keys hold tokens,
    # not the underlying demand lists, so 256-way groups stay inexpensive.
    _PROFILES = 1024
    _MISS_LIMIT = 32
    _MAX_RESOURCES = 64
    # Short signatures can recur thousands of intervals apart. Cap total
    # vector entries too, so wide physical groups cannot fill 4096 x 256 slots.
    _LIMIT = 4096
    _MAX_FLOWS = 256
    _CACHE_FLOWS = 65536

    def __init__(self, caps):
        self.caps = caps
        self.work = {}
        self.weights = {}
        self.services = {}
        self.tokens = {}
        self.profiles = OrderedDict()
        self.cache = OrderedDict()
        self.cached_flows = 0
        self.profile_misses = 0
        self.current = None

    def activate(self, key, leg):
        private = object()
        self.caps[private] = 1.0
        work = leg['work']
        weight = leg.get('weight', 1)
        floor = leg['duration_s']
        amounts = {**work, private: floor}
        self.work[key] = amounts
        # Overflow entries get a fresh token. A profile evicted while
        # still active cannot be confused with any later allocation.
        signature = (tuple(work.items()), floor, weight) if len(work) <= self._MAX_RESOURCES else None
        known = self.profiles.get(signature)
        if known is None:
            self.profile_misses += 1
            token = object()
            solo, demands = _prepare_service(amounts, self.caps)
            if signature is not None:
                if len(self.profiles) >= self._PROFILES:
                    self.profiles.popitem(last=False)
                self.profiles[signature] = token, solo, demands[:-1], demands[-1][1]
        else:
            self.profile_misses = 0
            self.profiles.move_to_end(signature)
            token, solo, shared, limit = known
            demands = shared + ((private, limit),)
        self.services[key] = solo, demands
        self.tokens[key] = token
        if weight != 1:
            self.weights[key] = weight
        self.current = None

    def finish(self, key):
        amounts = self.work.pop(key)
        # The private duration constraint is always appended last.
        del self.caps[next(reversed(amounts))], self.services[key], self.tokens[key]
        self.weights.pop(key, None)
        self.current = None

    def solve(self):
        if self.current is not None:
            return self.current
        width = len(self.services)
        # Streams of entirely new demands rarely reuse joint rates. Resume
        # admitting combinations as soon as an individual profile repeats.
        cacheable = (
            self.profile_misses < self._MISS_LIMIT and width <= self._MAX_FLOWS and width <= self._CACHE_FLOWS
        )
        if cacheable:
            signature = tuple(self.tokens.values())
            previous = self.cache.get(signature)
            if previous is not None:
                self.cache.move_to_end(signature)
                self.current = dict(zip(self.services, previous, strict=True))
                return self.current
        rates = _rates(self.work, self.caps, self.weights, self.services)
        if cacheable:
            while len(self.cache) >= self._LIMIT or self.cached_flows + width > self._CACHE_FLOWS:
                _, evicted = self.cache.popitem(last=False)
                self.cached_flows -= len(evicted)
            self.cache[signature] = tuple(rates.values())
            self.cached_flows += width
        self.current = rates
        return rates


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
    local = {k: caps[k] for k in load}
    work = {}
    for i in indices:
        private = object()
        local[private] = 1.0
        work[i] = {**legs[i]['work'], private: legs[i]['duration_s']}
    left = {i: 1.0 for i in indices}
    elapsed = 0.0
    while left:
        rates = _rates(work, local, {i: legs[i]['weight'] for i in left if legs[i].get('weight', 1) != 1})
        if any(not isfinite(v) or v <= 0 for v in rates.values()):
            raise ArithmeticError('Invalid isolated collective rates')
        dt, k = min((left[i] / v, i) for i, v in rates.items())
        elapsed += dt
        for i, v in rates.items():
            left[i] -= dt * v
            if i == k or left[i] <= ulp(elapsed) * v:
                del left[i], work[i]
    return elapsed


def replay(
    events: list[dict], capacities: dict[str, float], *, on_interval=None, _take_ownership=False
) -> list[dict]:
    """Schedule logical operations in dependency order; return copies in input order.

    The compiler may transfer ownership of unique, disposable job and leg
    dictionaries. The default preserves every input for independent reruns.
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

    Physical sends can share a phase_group. All members retain their
    streams to the common end of the round, including receive-only members.
    A positive leg weight changes fair sharing, not the isolated service.
    """
    caps = {name: _number(v, 'capacity', positive=True) for name, v in capacities.items()}
    jobs, successors, indegree = {}, defaultdict(list), {}
    stages, current = {}, {}
    groups_by_phase, phase_arrivals = defaultdict(list), defaultdict(dict)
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
                controllers[rank] = [(0.0, i, None) for i in range(engines)]
            if len(controllers[rank]) != engines:
                raise ValueError('Inconsistent rank-local controller counts')
        empty = event.get('empty_expert_group') and event.get('kind') == 'compute'
        if not event['legs'] and not startup and 'phase_group' not in event and not empty:
            raise ValueError('An empty event needs a positive startup_s')
        legs = event['legs'] if _take_ownership else []
        for index, leg in enumerate(event['legs']):
            if 'weight' in leg:
                _number(leg['weight'], 'leg weight', positive=True)
            floor = _number(leg['duration_s'], 'duration_s', positive=True)
            work = {}
            solo = floor
            for k, value in leg['work'].items():
                if k not in caps:
                    raise ValueError(f'Event {eid} references an unknown resource')
                amount = work[k] = _number(value, 'work')
                service = amount / caps[k]
                if service > solo:
                    solo = service
            if not isfinite(startup + solo) or not isfinite(1.0 / solo):
                raise ValueError(f'Unrepresentable solo service for event {eid}, leg {index}')
            if _take_ownership:
                leg.update(work=work, solo_s=solo)
            else:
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
            if not all(groups) and 'phase_group' not in event:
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
        if _take_ownership:
            event.update(deps=deps, legs=legs, solo_s=startup + solo)
            jobs[eid] = event
        else:
            jobs[eid] = dict(event, deps=deps, legs=legs, solo_s=startup + solo)
        if 'phase_group' in event:
            group = event['phase_group']
            if not isinstance(group, str) or not group.strip() or eid not in stages:
                raise ValueError('Expected a named phase group with explicit stages')
            groups_by_phase[group].append(eid)
            jobs[eid]['phase_wait_s'] = 0.0
        predecessors = set(deps)
        indegree[eid] = len(predecessors)
        for dep in predecessors:
            successors[dep].append(eid)
        for source, edge, delay in event.get('signals', ()):
            milestone = isinstance(edge, str) and edge.startswith('part:') and edge[5:].isdecimal()
            if type(source) is not int or (edge not in ('start', 'end') and not milestone) or source == eid:
                raise ValueError(f'Invalid signal for event {eid}')
            listeners[source, edge].append((eid, _number(delay, 'signal delay')))
            indegree[eid] += 1
        if 'cohort' in event:
            cohorts[event['cohort']].append(eid)
    if successors.keys() - jobs.keys() or any(src not in jobs for src, _ in listeners):
        raise ValueError('Missing dependency')
    for src, edge in listeners:
        if edge.startswith('part:'):
            stage = int(edge[5:])
            if (
                jobs[src].get('kind') != 'compute'
                or stage not in jobs[src].get('part_records', {})
                or (stage >= len(jobs[src]['legs']) or jobs[src]['legs'][stage].get('stage', 0) != stage)
            ):
                raise ValueError(f'Unknown compute milestone for event {src}')
    pending = {key: len(ids) for key, ids in cohorts.items()}
    for ids in cohorts.values():
        if len({jobs[i]['stream'] for i in ids}) != len(ids):
            raise ValueError('Repeated participant stream in rendezvous')
    for ids in groups_by_phase.values():
        if len(ids) < 2 or len({jobs[i]['stream'] for i in ids}) != len(ids):
            raise ValueError('A physical phase needs distinct participants')
        if len({len(stages[i][0]) for i in ids}) != 1:
            raise ValueError('Inconsistent physical phase count')
        if any(not any(group) for group in zip(*(stages[i][0] for i in ids))):
            raise ValueError('Empty physical phase')

    first = next(iter(jobs.values()), None)
    serial = first and all(len(j['legs']) <= 1 and j['stream'] == first['stream'] for j in jobs.values())
    active = _SerialRates(caps) if serial else _ActiveRates(caps)
    now = 0.0
    queues = defaultdict(list)
    available = set()
    held = set()
    starting = []
    delivery = []
    host_pending = []
    host = None
    last_finish = {}
    remaining, outstanding = {}, {}

    def enqueue(eid):
        job = jobs[eid]
        job['ready_s'] = now
        stream = job['stream']
        heappush(queues[stream], eid)
        if stream not in held:
            available.add(stream)

    def release_submission(eid):
        when = jobs[eid]['host_ready_s']
        if when > now:
            heappush(host_pending, (when, eid))
        else:
            enqueue(eid)

    def ready(eid):
        job = jobs[eid]
        if 'host_order' not in job:
            enqueue(eid)
            return
        # Host submission and tensor readiness are independent predecessors.
        # Whichever arrives last releases the device stream candidate.
        job['device_ready_s'] = now
        if 'host_ready_s' in job:
            release_submission(eid)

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
        if host:
            last_finish[stream] = now
            host.notify(eid, 'end', release_submission)
        if queues[stream]:
            available.add(stream)
        for dep in successors.get(eid, ()):
            satisfy(dep)
        if listeners:
            emit(eid, 'end')

    def advance(eid):
        if eid in stages and current[eid] < len(stages[eid][1]):
            when = now + stages[eid][1][current[eid]]
            if not isfinite(when):
                raise ArithmeticError('Stage delay exceeds clock range')
            current[eid] += 1
            heappush(starting, (when, eid))
        else:
            finish(eid)

    def complete_phase(eid):
        if 'part_records' in jobs[eid]:
            stage = current.get(eid, 0)
            if stage in jobs[eid]['part_records']:
                emit(eid, f'part:{stage}')
        group = jobs[eid].get('phase_group')
        if group is None:
            advance(eid)
            return
        ids = groups_by_phase[group]
        arrivals = phase_arrivals[group]
        arrivals[eid] = now
        if len(arrivals) != len(ids):
            return
        # Transfer legs are no longer active during the wait. The next
        # stage sees only data available at the last sender's completion.
        for member in ids:
            jobs[member]['phase_wait_s'] += now - arrivals[member]
            advance(member)
        arrivals.clear()

    def activate(eid):
        legs = jobs[eid]['legs']
        indices = stages[eid][0][current[eid]] if eid in stages else range(len(legs))
        if not indices:
            complete_phase(eid)
            return
        outstanding[eid] = len(indices)
        for index in indices:
            if eid in stages:
                legs[index]['start_s'] = now
            key = eid, index
            # Only active legs participate in the next water-filling solve.
            # Materializing a private constraint for every future round
            # otherwise dominates memory on an expanded multi-rank graph.
            active.activate(key, legs[index])
            remaining[key] = 1.0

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
            job.update(
                control_start_s=start,
                control_end_s=release,
                control_queue_s=start - now,
                controller=lane,
                controller_after=previous,
            )
            heappush(pool, (release, lane, eid))
        job['active_s'] = release + job['startup_s']
        if not isfinite(job['active_s']):
            raise ArithmeticError('Replay startup exceeds clock range')
        if job['active_s'] > now:
            heappush(starting, (job['active_s'], eid))
        else:
            activate(eid)

    admitted = 0

    def arrive(eid):
        nonlocal admitted
        job = jobs[eid]
        job['admission_index'] = admitted
        admitted += 1
        job['start_s'] = now
        if host:
            if 'host_order' in job:
                available_at = max(job['device_ready_s'], last_finish.get(job['stream'], 0.0))
                job['host_exposed_s'] = max(0.0, job['host_ready_s'] - available_at)
            host.notify(eid, 'start', release_submission)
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
            jobs[i].update(
                rendezvous_wait_s=rho - jobs[i]['start_s'],
                body_start_s=rho,
                last_arrival_id=last,
                last_arrival_rank=witness,
                last_arrival_class=cls,
            )
            launch(i)

    if any('host_order' in j or 'prepare_s' in j for j in jobs.values()):
        for j in jobs.values():
            # The caller may reuse event dictionaries from another replay.
            for field in ('start_s', 'end_s', 'device_ready_s', 'host_ready_s'):
                j.pop(field, None)
        host = HostTimeline(jobs)
        for rank in host.sequences:
            host.advance(rank, release_submission)
    for eid, degree in indegree.items():
        if not degree:
            ready(eid)
    while available or starting or remaining or delivery or host_pending:
        # Process all simultaneous completions before deciding stream order.
        while host_pending and host_pending[0][0] <= now:
            enqueue(heappop(host_pending)[1])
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
        if available or (starting and starting[0][0] <= now):
            continue
        if not remaining and not starting and not delivery and not host_pending:
            break
        rates = active.solve() if remaining else {}
        next_start = starting[0][0] if starting else inf
        if delivery:
            next_start = min(next_start, delivery[0][0])
        if host_pending:
            next_start = min(next_start, host_pending[0][0])
        dt = next_start - now
        times = {}
        for key, rate in rates.items():
            if rate <= 0 or not isfinite(rate):
                raise ArithmeticError('Replay progress rates must be positive and finite')
            duration = times[key] = remaining[key] / rate
            if duration < dt:
                dt = duration
        end = min(now + dt, next_start)
        if not isfinite(end) or end <= now:
            raise ArithmeticError('Replay clock cannot advance')
        if on_interval is not None:
            on_interval(now, end, rates.copy())
        now = end
        resolution = ulp(now)
        for key, rate in rates.items():
            remaining[key] -= dt * rate
            # Tied completions at a late absolute timestamp may leave a
            # sub-ULP residual even when the leg's relative remainder is
            # nontrivial. Complete these together before reallocating rates.
            if times[key] - dt > resolution and remaining[key] > 0:
                continue
            del remaining[key]
            active.finish(key)
            eid, index = key
            jobs[eid]['legs'][index]['end_s'] = now
            outstanding[eid] -= 1
            if not outstanding[eid]:
                complete_phase(eid)
    if host and host.blocked:
        raise ValueError('Blocked host fence or device queue credit cycle')
    if any(indegree.values()) or held:
        raise ValueError('Dependency cycle or blocked rendezvous')
    return list(jobs.values())
