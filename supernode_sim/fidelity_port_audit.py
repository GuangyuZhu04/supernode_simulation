"""Conservation and overlap ledgers for directed training-port replays.

All clocks are seconds. A scheduler reports fractional *leg* progress/s,
not bytes/s. We integrate a leg's payload once, each directed port's own
work separately, and time in half-open intervals. Consequently neither the
sum of hop bytes nor the sum of pairwise durations is a step-level total.
"""

from __future__ import annotations

import csv
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations_with_replacement
import json
from math import fsum, isclose, isfinite, ulp
from pathlib import Path


WEIGHTS = ('ag', 'rs', 'ar')
ACTIVATIONS = ('alltoallv', 'dispatch', 'combine')
FAMILIES = WEIGHTS + ACTIVATIONS + ('other',)
_TIMES = ('window_overlap_s', 'tx_overlap_s', 'shared_port_s', 'saturated_port_s')
_EPS = 1e-9


def _encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def _mean(amount, duration):
    return amount / duration if duration else None


def _pair_fields(a, b, count):
    # For an intra-family pair there is no canonical left and right stream.
    # Report the combined rate once on side A.
    t = count['shared_port_s']
    return dict(
        shared_a_bytes=count['shared_a_bytes'],
        shared_b_bytes=count['shared_b_bytes'] if a != b else None,
        mean_a_Bps=_mean(count['shared_a_bytes'], t),
        mean_b_Bps=_mean(count['shared_b_bytes'], t) if a != b else None,
    )


def _pairs(groups, order):
    for a, b in combinations_with_replacement(sorted(groups, key=order.get), 2):
        if a != b or len(groups[a]) >= 2:
            yield a, b


def _classes(pairs):
    """Union of overlap categories on *one* scheduling interval."""
    tags = set()
    for a, b in pairs:
        tags.add('')
        if a in WEIGHTS:
            if b in ACTIVATIONS:
                tags.add('weight_activation_')
            elif b in WEIGHTS:
                tags.add('weight_weight_')
    return tags


class _Book:
    """One grouping of operation IDs (family or more specific port class)."""

    def __init__(self, dimension, labels, family):
        self.dimension = dimension
        self.labels = labels
        self.family = family
        self.order = {k: (FAMILIES.index(family[k]), k) for k in family}
        self.groups = defaultdict(Counter)
        self.pairs = defaultdict(Counter)
        self.port_pairs = defaultdict(Counter)
        self.totals = Counter()
        if dimension == 'family':
            # Retain zero measurements for pairs that never meet.
            members = defaultdict(set)
            for eid, name in labels.items():
                members[name].add(eid)
            for pair in _pairs(members, self.order):
                self.pairs[pair] = Counter()

    def record(self, field, pairs, dt):
        for pair in pairs:
            self.pairs[pair][field] += dt
        if self.dimension == 'family':
            for tag in _classes(pairs):
                self.totals[tag + field] += dt

    def windows(self, active, dt):
        groups = defaultdict(set)
        for eid in active:
            groups[self.labels[eid]].add(eid)
        for name in groups:
            self.groups[name]['window_s'] += dt
            if len(active) > 1:
                self.groups[name]['window_overlap_s'] += dt
        if len(active) > 1:
            self.record('window_overlap_s', set(_pairs(groups, self.order)), dt)

    def transfer(self, payload, shared, saturated, dt):
        by_category = defaultdict(set)
        totals = Counter()
        for (eid, _), rate in payload.items():
            name = self.labels[eid]
            by_category[name].add(eid)
            totals[name] += rate
        multi = sum(map(len, by_category.values())) > 1
        for name, speed in totals.items():
            c = self.groups[name]
            c['tx_s'] += dt
            c['payload_bytes'] += speed * dt
            c['peak_Bps'] = max(c['peak_Bps'], speed)
            if multi:
                c['tx_overlap_s'] += dt
        if not multi:
            return totals
        self.record('tx_overlap_s', set(_pairs(by_category, self.order)), dt)

        # A pair may share both a rail and an endpoint, or distinct legs may
        # share different ports. Collapse by *leg identity* before charging
        # endpoint bytes. Port-pair bytes instead retain the local wire work.
        hits = defaultdict(set)
        tight = set()
        for port, wire in shared.items():
            members = defaultdict(set)
            legs = defaultdict(list)
            for leg in wire:
                key = self.labels[leg[0]]
                members[key].add(leg[0])
                legs[key].append(leg)
            for a, b in _pairs(members, self.order):
                hits[a, b].update(legs[a])
                if a != b:
                    hits[a, b].update(legs[b])
                if port in saturated:
                    tight.add((a, b))
                if self.dimension == 'family':
                    c = self.port_pairs[port, a, b]
                    c['shared_port_s'] += dt
                    if port in saturated:
                        c['saturated_port_s'] += dt
                    c['shared_a_bytes'] += fsum(wire[lid] for lid in legs[a]) * dt
                    if a != b:
                        c['shared_b_bytes'] += fsum(wire[lid] for lid in legs[b]) * dt
        for (a, b), keys in hits.items():
            for leg in keys:
                side = 'shared_a_bytes' if self.labels[leg[0]] == a else 'shared_b_bytes'
                self.pairs[a, b][side] += payload[leg] * dt
        for field, pairs in (('shared_port_s', hits), ('saturated_port_s', tight)):
            self.record(field, pairs, dt)
            for name in {s for pair in pairs for s in pair}:
                self.groups[name][field] += dt
        return totals

    def tables(self):
        dim = self.dimension
        by_group = []
        for k in sorted(self.family, key=self.order.get):
            v = self.groups[k]
            by_group.append(
                {
                    **({'class_id': k} if dim == 'class' else {}),
                    'family': self.family[k],
                    **{
                        f: v[f]
                        for f in (
                            'operations',
                            'window_s',
                            'tx_s',
                            'payload_bytes',
                            'peak_Bps',
                            'total_duration_s',
                            'total_solo_s',
                            *_TIMES,
                        )
                    },
                    'mean_Bps': _mean(v['payload_bytes'], v['tx_s']),
                }
            )
        pairs = []
        for a, b in sorted(self.pairs, key=lambda pair: tuple(self.order[k] for k in pair)):
            v = self.pairs[a, b]
            pairs.append(
                {
                    f'{dim}_a': a,
                    f'{dim}_b': b,
                    **{f: v[f] for f in _TIMES},
                    **_pair_fields(a, b, v),
                }
            )
        return by_group, pairs


@dataclass(slots=True)
class _Slice:
    start_s: float
    end_s: float
    lanes: dict
    family: dict
    operation: dict
    ports: dict
    shared: tuple
    saturated: tuple


class _Timeline:
    """Sparse numeric tape rather than hundreds of thousands of dictionaries.

    A transfer can span many rounds with the same allocation. Adjacent
    intervals with identical operation rates and directed states are
    coalesced losslessly for CSV/Trace; the integral itself is per interval.
    """

    def __init__(self, labels, ports):
        self.labels = labels
        self.names = list(ports)
        self.index = {name: i for i, name in enumerate(self.names)}
        self.ids = list(labels)
        self.id_index = {eid: i for i, eid in enumerate(self.ids)}
        self.tape = array('d')
        self.last = None
        self.count = 0

    def __len__(self):
        return self.count

    def append(self, x):
        state = x.lanes, x.operation, x.ports, x.shared, x.saturated
        if state == self.last:
            self.tape[self._end] = x.end_s
            return
        self.last = state
        self._end = len(self.tape)
        self.count += 1
        self.tape.extend((x.end_s, x.lanes.get('SU', 0.0), x.lanes.get('SO', 0.0), len(x.operation)))
        for eid, rate in x.operation.items():
            self.tape.extend((self.id_index[eid], rate))
        self.tape.append(len(x.ports))
        for name, rate in x.ports.items():
            status = 2 if name in x.saturated else int(name in x.shared)
            self.tape.extend((self.index[name], rate, status))

    def __iter__(self):
        start = 0.0
        src = iter(self.tape)
        for end in src:
            lanes = dict(SU=next(src), SO=next(src))
            operations, families = {}, Counter()
            for _ in range(int(next(src))):
                eid, rate = self.ids[int(next(src))], next(src)
                operations[eid] = rate
                families[self.labels[eid]] += rate
            ports, shared, saturated = {}, [], []
            for _ in range(int(next(src))):
                name = self.names[int(next(src))]
                ports[name] = next(src)
                status = next(src)
                if status:
                    shared.append(name)
                if status == 2:
                    saturated.append(name)
            yield _Slice(start, end, lanes, families, operations, ports, tuple(shared), tuple(saturated))
            start = end


class PortAudit:
    """One pass over a replay. Pass `audit.interval` as the progress callback.

    Each job has an ID, a family (ag, rs, ar, alltoallv, dispatch, combine,
    other or compute), and an optional port_class. Directed resource keys
    start with 'port:'. Only positive-payload legs are transfers. Startup,
    protocol gaps, local compute and zero-work replay floors never occupy a
    port. Different legs of one job are allowed to start at different times.

    `shared_port_s` requires distinct transmitting job IDs at the same
    directed resource, and `saturated_port_s` additionally requires that
    specific resource to be at its capacity. For the ports table alone
    `saturated_s` also includes saturations by a single operation. Pair
    rates are endpoint payload B/s integrated over sharing intervals; in
    `pair_ports` the corresponding rates count work at the named port.
    An intra-family pair reports both sides together on side A. An absent
    pair has no observed overlap (family pairs also include explicit zeros).

    When keep_intervals=False the integration still runs, but CSV/trace
    time-series exports are omitted. Use one audit per replay.
    """

    def __init__(self, jobs, capacities, *, keep_intervals=True):
        self.caps = dict(capacities)
        self.ports = {k: v for k, v in self.caps.items() if k.startswith('port:')}
        self.jobs = {}
        self.offsets = {}
        self.expected = Counter()
        self.part = array('d')
        self.slop = array('d')
        self.first = array('d')
        self.last = array('d')
        self.totals = Counter()
        self.port_stats = defaultdict(Counter)
        self.by_id = defaultdict(Counter)
        self.clock = 0.0
        self.count = 0
        self.result = None
        families, classes, class_map = {}, {}, {}
        for job in jobs:
            eid = job['id']
            if eid in self.jobs:
                raise ValueError(f'Duplicate job: {eid}')
            self.jobs[eid] = job
            self.offsets[eid] = len(self.part)
            family = job.get('family', 'compute' if job.get('kind') == 'compute' else 'other')
            if family != 'compute':
                if family not in FAMILIES:
                    raise ValueError(f'Unknown transfer family: {family!r}')
                cls = job.get('port_class', family)
                if not isinstance(cls, str) or not cls or class_map.setdefault(cls, family) != family:
                    raise ValueError('Each port_class must name one transfer family')
                families[eid], classes[eid] = family, cls
            for leg in job['legs']:
                self.part.append(0.0)
                self.slop.append(0.0)
                self.first.append(-1.0)
                self.last.append(-1.0)
                size = leg.get('size', 0)
                if not isfinite(size) or size < 0:
                    raise ValueError('Expected a nonnegative payload')
                work = leg['work']
                for name, value in work.items():
                    if name not in self.caps:
                        raise ValueError(f'Missing resource capacity: {name}')
                    self.expected[name] += value
                    if value and name in self.ports and (not size or family == 'compute'):
                        raise ValueError('Only a transfer leg may occupy a directed port')
        self.family = _Book('family', families, {f: f for f in families.values()})
        self.classes = _Book('class', classes, class_map)
        self.intervals = _Timeline(families, self.ports) if keep_intervals else None

    def interval(self, start, end, rates):
        if self.result is not None or start != self.clock or not (isfinite(end) and end > start):
            raise ValueError('Expected contiguous, positive replay intervals')
        self.count += 1
        self.clock = end
        dt = end - start
        payload = {}
        flows, lane_rates, loads = Counter(), Counter(), Counter()
        users = defaultdict(dict)
        for key, rate in rates.items():
            if not isfinite(rate) or rate <= 0:
                raise ValueError('Invalid fractional progress rate')
            eid, index = key
            if index < 0 or eid not in self.jobs or index >= len(self.jobs[eid]['legs']):
                raise ValueError(f'Unknown leg: {key}')
            leg = self.jobs[eid]['legs'][index]
            idx = self.offsets[eid] + index
            if self.first[idx] < 0:
                self.first[idx] = start
            self.last[idx] = end
            self.part[idx] += dt * rate
            # Sub-ULP tails may complete simultaneously in the scheduler.
            self.slop[idx] += 3 * ulp(end) * rate
            for resource, amount in leg['work'].items():
                load = rate * amount
                loads[resource] += load
                if load and resource in self.ports:
                    users[resource][key] = load
            size = leg.get('size', 0.0)
            if not size or eid not in self.family.labels:
                continue
            lane = leg.get('lane', 'other')
            payload[key] = size * rate
            flows[eid] += size * rate
            lane_rates[lane] += size * rate
        for resource, load in loads.items():
            if not isfinite(load) or load > self.caps[resource] * (1 + _EPS):
                raise ArithmeticError(f'Capacity exceeded on {resource}')
        if not payload:
            if self.intervals is not None:
                self.intervals.append(_Slice(start, end, {}, {}, {}, {}, (), ()))
            return
        shared = {}
        saturated = set()
        port_rates = {}
        sharing, tight = set(), set()
        for key, wire in users.items():
            speed = port_rates[key] = loads[key]
            stat = self.port_stats[key]
            stat['bytes'] += speed * dt
            stat['busy_s'] += dt
            stat['peak_Bps'] = max(stat['peak_Bps'], speed)
            at_cap = speed >= self.ports[key] * (1 - _EPS)
            if at_cap:
                stat['saturated_s'] += dt
            ids = {k[0] for k in wire}
            stat['max_operations'] = max(stat['max_operations'], len(ids))
            if len(ids) > 1:
                shared[key] = wire
                sharing.update(ids)
                stat['shared_port_s'] += dt
                if at_cap:
                    saturated.add(key)
                    tight.update(ids)
                    stat['saturated_port_s'] += dt
        self.totals['tx_s'] += dt
        self.totals['max_operations'] = max(self.totals['max_operations'], len(flows))
        for eid, rate in flows.items():
            stats = self.by_id[eid]
            stats['tx_s'] += dt
            stats['payload_bytes'] += rate * dt
            stats['peak_Bps'] = max(stats['peak_Bps'], rate)
            if len(flows) > 1:
                stats['tx_overlap_s'] += dt
            if eid in sharing:
                stats['shared_port_s'] += dt
            if eid in tight:
                stats['saturated_port_s'] += dt
        family_rates = self.family.transfer(payload, shared, saturated, dt)
        self.classes.transfer(payload, shared, saturated, dt)
        if self.intervals is not None:
            self.intervals.append(
                _Slice(
                    start,
                    end,
                    lane_rates,
                    family_rates,
                    flows,
                    port_rates,
                    tuple(sorted(shared)),
                    tuple(sorted(saturated)),
                )
            )

    def _integrals(self, events):
        max_error = 0.0
        for event in events:
            eid = event['id']
            if len(event['legs']) != len(self.jobs[eid]['legs']):
                raise ValueError(f'Leg count changed for job {eid}')
            for i, leg in enumerate(event['legs']):
                idx = self.offsets[eid] + i
                residual = abs(self.part[idx] - 1.0)
                if self.part[idx] <= 0.0 or not isfinite(residual) or residual > _EPS + self.slop[idx]:
                    raise ArithmeticError(f'Incomplete progress integral for leg {(eid, i)}')
                start = leg.get('start_s', event.get('active_s', event['start_s']))
                end = leg.get('end_s', event['end_s'])
                if self.first[idx] < start or self.last[idx] > end:
                    raise ArithmeticError(f'Out-of-window transfer for leg {(eid, i)}')
                if eid in self.family.labels:
                    max_error = max(max_error, residual * leg.get('size', 0.0))
        return max_error

    def finish(self, events, *, through_s=None):
        if self.result is not None:
            raise ValueError('Audit already finished')
        events = list(events)
        if len(events) != len(self.jobs) or {e['id'] for e in events} != self.jobs.keys():
            raise ValueError('Completed event IDs differ from the audit inputs')
        last = max((e['end_s'] for e in events), default=0.0)
        if (last if through_s is None else through_s) != self.clock or last > self.clock:
            raise ValueError('Incomplete interval coverage')
        max_error = self._integrals(events)
        edges = defaultdict(list)
        for e in events:
            eid = e['id']
            if eid in self.family.labels:
                edges[e['start_s']].append((eid, True))
                edges[e['end_s']].append((eid, False))
        last = 0.0
        active = set()
        for t, changes in sorted(edges.items()):
            dt = t - last
            if active and dt:
                for book in (self.family, self.classes):
                    book.windows(active, dt)
                if len(active) > 1:
                    for eid in active:
                        self.by_id[eid]['window_overlap_s'] += dt
            for eid, begin in changes:
                if begin:
                    active.add(eid)
                else:
                    active.discard(eid)
            last = t
        ops = []
        for e in events:
            eid = e['id']
            if eid not in self.family.labels:
                continue
            c = self.by_id[eid]
            duration = e['end_s'] - e['start_s']
            solo = e['solo_s']
            for book in (self.family, self.classes):
                group = book.groups[book.labels[eid]]
                group['operations'] += 1
                group['total_duration_s'] += duration
                group['total_solo_s'] += solo
            ops.append(
                dict(
                    id=eid,
                    rank=e.get('rank'),
                    node=e.get('node'),
                    bucket=e.get('bucket'),
                    group=e.get('group'),
                    op=e.get('op'),
                    stream=e['stream'],
                    phase=e.get('phase'),
                    layer=e.get('layer'),
                    family=self.family.labels[eid],
                    port_class=self.classes.labels[eid],
                    start_s=e['start_s'],
                    end_s=e['end_s'],
                    duration_s=duration,
                    solo_s=solo,
                    queue_s=e['start_s'] - e['ready_s'],
                    startup_s=e['startup_s'],
                    phase_delay_s=fsum(e.get('phase_delays_s', ())),
                    contention_s=max(
                        0.0,
                        duration
                        - solo
                        - e.get('rendezvous_wait_s', 0)
                        - e.get('control_queue_s', 0)
                        - e.get('phase_wait_s', 0),
                    ),
                    phase_wait_s=e.get('phase_wait_s', 0),
                    rendezvous_wait_s=e.get('rendezvous_wait_s', 0),
                    control_s=e.get('control_s', 0),
                    control_queue_s=e.get('control_queue_s', 0),
                    mean_Bps=_mean(c['payload_bytes'], c['tx_s']),
                    **{k: c[k] for k in ('tx_s', 'payload_bytes', 'peak_Bps', *_TIMES)},
                )
            )

        total = fsum(leg.get('size', 0.0) for eid in self.family.labels for leg in self.jobs[eid]['legs'])
        integrated = fsum(x['payload_bytes'] for x in ops)
        if not isclose(total, integrated, rel_tol=_EPS, abs_tol=1e-3):
            raise ArithmeticError('Payload rate integral does not match input bytes')
        ports = []
        for port, cap in sorted(self.ports.items()):
            val = self.port_stats[port]
            if not isclose(val['bytes'], self.expected[port], rel_tol=_EPS, abs_tol=1e-3):
                raise ArithmeticError(f'Port rate integral does not match {port}')
            ports.append(
                dict(
                    port=port,
                    capacity_Bps=cap,
                    expected_bytes=self.expected[port],
                    mean_busy_Bps=_mean(val['bytes'], val['busy_s']),
                    mean_step_Bps=_mean(val['bytes'], self.clock),
                    **{
                        k: val[k]
                        for k in (
                            'bytes',
                            'busy_s',
                            'peak_Bps',
                            'shared_port_s',
                            'saturated_s',
                            'saturated_port_s',
                            'max_operations',
                        )
                    },
                )
            )
        pair_ports = [
            dict(
                port=p,
                family_a=a,
                family_b=b,
                shared_port_s=v['shared_port_s'],
                saturated_port_s=v['saturated_port_s'],
                **_pair_fields(a, b, v),
            )
            for (p, a, b), v in sorted(self.family.port_pairs.items())
        ]
        families, pairs = self.family.tables()
        classes, class_pairs = self.classes.tables()
        summary = dict(
            step_s=self.clock,
            intervals=self.count,
            bandwidth_intervals=len(self.intervals) if self.intervals is not None else None,
            operations=len(ops),
            tx_s=self.totals['tx_s'],
            max_operations=self.totals['max_operations'],
            payload_bytes=total,
            integrated_payload_bytes=integrated,
            max_integral_error_bytes=max_error,
            **{
                prefix + k: self.family.totals[prefix + k]
                for prefix in ('', 'weight_activation_', 'weight_weight_')
                for k in _TIMES
            },
        )
        self.result = dict(
            summary=summary,
            operations=ops,
            families=families,
            pairs=pairs,
            classes=classes,
            class_pairs=class_pairs,
            ports=ports,
            pair_ports=pair_ports,
        )
        return self.result


def _bandwidth(intervals):
    for x in intervals:
        yield dict(
            start_s=x.start_s,
            end_s=x.end_s,
            SU_Bps=x.lanes.get('SU', 0),
            SO_Bps=x.lanes.get('SO', 0),
            payload_Bps=fsum(x.operation.values()),
            **{k + '_Bps': x.family.get(k, 0) for k in FAMILIES},
            active_operations=len(x.operation),
            shared_ports=_encode(x.shared),
            saturated_ports=_encode(x.saturated),
            operation_Bps=_encode(x.operation),
            port_Bps=_encode(x.ports),
        )


def _trace(audit):
    """Emit right-continuous B/s counters and zero inactive resources."""
    yield dict(ph='M', pid=1, tid=0, name='process_name', args=dict(name='Directed ports · B/s'))
    previous = {}
    last = None
    for x in audit.intervals:
        speed = {k: x.family.get(k, 0.0) for k in FAMILIES}
        if last != speed:
            yield dict(
                ph='C',
                pid=1,
                tid=1,
                cat='training.bandwidth',
                name='payload_Bps',
                ts=x.start_s * 1e6,
                args=speed,
            )
            last = speed
        for name in sorted(previous.keys() | x.ports.keys()):
            value = x.ports.get(name, 0.0)
            if value != previous.get(name):
                yield dict(
                    ph='C',
                    pid=1,
                    tid=2,
                    cat='training.port',
                    name=name,
                    ts=x.start_s * 1e6,
                    args=dict(Bps=value),
                )
        previous = x.ports
    for name in sorted(previous):
        yield dict(
            ph='C', pid=1, tid=2, cat='training.port', name=name, ts=audit.clock * 1e6, args=dict(Bps=0.0)
        )
    yield dict(
        ph='C',
        pid=1,
        tid=1,
        cat='training.bandwidth',
        name='payload_Bps',
        ts=audit.clock * 1e6,
        args=dict.fromkeys(FAMILIES, 0.0),
    )


def _write_csv(path, records, defaults):
    it = iter(records)
    first = next(it, None)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(first) if first else defaults)
        writer.writeheader()
        if first:
            writer.writerow(first)
            writer.writerows(it)


def write_port_audit(out, audit):
    """Write UTF-8 JSON, CSV ledgers, and an optional Perfetto counter trace."""
    if audit.result is None:
        raise ValueError('Finish the audit before exporting')
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    result = audit.result
    (out / 'port_audit.json').write_text(_encode(result), encoding='utf8')
    for key, fields in {
        'operations': ['id', 'op', 'family', 'duration_s'],
        'families': ['family', 'window_s', 'tx_s'],
        'classes': ['class_id', 'family', 'window_s', 'tx_s'],
        'pairs': ['family_a', 'family_b', *_TIMES],
        'class_pairs': ['class_a', 'class_b', *_TIMES],
        'ports': ['port', 'capacity_Bps', 'bytes', 'shared_port_s'],
        'pair_ports': ['port', 'family_a', 'family_b', 'shared_port_s', 'saturated_port_s'],
    }.items():
        _write_csv(out / (key + '.csv'), result[key], fields)
    if audit.intervals is not None:
        _write_csv(out / 'bandwidth.csv', _bandwidth(audit.intervals), ['start_s', 'end_s', 'payload_Bps'])
        with (out / 'port_counters.trace.json').open('w', encoding='utf8') as f:
            f.write('{"displayTimeUnit":"ms","traceEvents":[')
            for i, event in enumerate(_trace(audit)):
                if i:
                    f.write(',')
                f.write(_encode(event))
            f.write(']}')
    return result
