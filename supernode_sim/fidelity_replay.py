"""Optional bounded multi-rank replay on the L4 clock.

A complete operation admits its local successors. A directed port has one
serializer and a finite downstream reservation pool shared across messages.
Packets are store-and-forward, with an optional fixed-size bundle as the unit
of arbitration. A send completes only when its last bundle reaches the peer.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from heapq import heappop, heappush
from itertools import count
from math import inf, isfinite, ulp
from pathlib import Path

from .config import read_data
from .engine import max_min_rates
from .fidelity_kernels import KernelEstimator
from .fidelity_replay_fabric import Fabric, Link, ReplaySpec, ceildiv
from .fidelity_replay_graph import compile_graph


@dataclass(slots=True)
class _Bundle:
    message: int
    packet: int
    count: int
    payload: int
    hop: int = 0
    arrival: float = 0.
    start: float = 0.
    wire: int = 0


@dataclass(slots=True)
class _Port:
    link: Link
    pending: list = field(default_factory=list)
    busy: bool = False
    backlog: int = 0
    reserved: int = 0
    peak_backlog: int = 0
    peak_reserved: int = 0
    blocked: float | None = None
    stall: float = 0.
    busy_s: float = 0.
    max_wait: float = 0.
    wire: int = 0
    events: int = 0

    def report(self):
        link = self.link
        return dict(port=link.name, domain=link.domain, rate_Bps=link.rate, latency_s=link.latency,
                    credit_enabled=link.credit, window_bytes=link.window, credit_return_s=link.return_s,
                    busy_s=self.busy_s, wire_bytes=self.wire, peak_backlog_bytes=self.peak_backlog,
                    peak_reserved_bytes=self.peak_reserved, credit_stall_s=self.stall if link.credit else 0.,
                    buffer_stall_s=self.stall if not link.credit else 0.,
                    max_queue_s=self.max_wait, events=self.events)


# Bound both the number and width of retained service configurations.
_MAX_CACHED_FLOWS = 256


def _solve_rates(capacities, items):
    return max_min_rates({key: dict(demands) for key, demands in items}, capacities)


class _Replay:
    def __init__(self, study, case, spec):
        self.spec, self.case = spec, case
        self.kernel_rows = {}
        self.tasks = compile_graph(spec, case, estimator=KernelEstimator(study),
                                   kernel_rows=self.kernel_rows)
        self.fabric = Fabric(study, spec, self.tasks, case['cards'])
        self.ports = {name: _Port(link) for name, link in self.fabric.links.items()}
        self.capacities = {('port', k): link.rate for k, link in self.fabric.links.items()}
        self.successors = defaultdict(list)
        self.unmet = [len(task.deps) for task in self.tasks]
        self.begun, self.ended = {}, {}
        self.gates, self.done = {}, {}
        self.clock = 0.
        self.agenda = []
        self.serial = count()
        self.dirty = set()
        self.outstanding = {}
        self.first_tx = {}
        self.hops = []
        self.active, self.remaining, self.transfers = {}, {}, {}
        self.ledger = Counter()
        self.sl_ledger = defaultdict(Counter)
        for i, task in enumerate(self.tasks):
            if task.kind == 'gate':
                self.gates[task.op, task.rank] = i
                for key, cap in [('hbm', self.fabric.hbm), ('core', 1.),
                                 ('tx', self.fabric.access), ('rx', self.fabric.access)]:
                    self.capacities[key, task.rank] = cap
            elif task.kind == 'done':
                self.done[task.op, task.rank] = i
            for predecessor in task.deps:
                self.successors[predecessor].append(i)
            if not task.deps:
                self._alarm(task.ready_s, 'admit', i)

        # Capacities are fixed for this window. Only rates repeat between packets,
        # never the remaining work, arrival order or clock.
        self._cached_rates = lru_cache(maxsize=32)(partial(_solve_rates, self.capacities))

    def _alarm(self, at, label, value):
        if not isfinite(at) or at < self.clock:
            raise ValueError('L4 replay time outside representable range')
        heappush(self.agenda, (at, next(self.serial), label, value))

    def _complete(self, i):
        self.ended[i] = self.clock
        for child in self.successors[i]:
            self.unmet[child] -= 1
            if not self.unmet[child]:
                self._alarm(max(self.clock, self.tasks[child].ready_s), 'admit', child)

    def _admit(self, i):
        self.begun[i] = self.clock
        task = self.tasks[i]
        if task.kind == 'compute':
            self.active[i] = ((('core', task.rank), task.duration_s),
                              (('hbm', task.rank), task.hbm_bytes))
            self.remaining[i] = 1.
        elif task.kind == 'send':
            size = self.fabric.net.payload_bytes
            width = self.fabric.widths[i]
            packets = ceildiv(task.payload_bytes, size)
            self.outstanding[i] = ceildiv(packets, width)
            for first in range(0, packets, width):
                length = min(task.payload_bytes - first * size, width * size)
                self._enqueue(_Bundle(i, first, min(packets - first, width), length))
        else:
            self._complete(i)

    def _enqueue(self, unit):
        task = self.tasks[unit.message]
        port = self.ports[self.fabric.paths[unit.message][unit.hop].name]
        unit.arrival = self.clock
        unit.wire = self.fabric.wire(port.link, unit.payload, unit.count)
        priority = task.sl if self.spec.arbitration == 'strict_priority' else 0
        heappush(port.pending, (priority, self.clock, next(self.serial), unit))
        port.backlog += unit.wire
        port.peak_backlog = max(port.peak_backlog, port.backlog)
        self.dirty.add(port.link.name)

    def _dispatch(self, key):
        port = self.ports[key]
        if port.busy or not port.pending:
            return
        unit = port.pending[0][-1]
        # Head-of-line blocking, no skipping a large head to fill leftover slots.
        if port.reserved + unit.wire > port.link.window:
            if port.blocked is None:
                port.blocked = self.clock
            return
        if port.blocked is not None:
            port.stall += self.clock - port.blocked
            port.blocked = None
        heappop(port.pending)
        port.busy = True
        port.reserved += unit.wire
        port.peak_reserved = max(port.peak_reserved, port.reserved)
        unit.start = self.clock
        task = self.tasks[unit.message]
        work = {('port', key): unit.wire}
        # Injection and HBM are charged on payload once at each endpoint.
        # Transit ports carry headers and padding but never touch endpoint HBM.
        if not unit.hop:
            self.first_tx.setdefault(unit.message, self.clock)
            work['hbm', task.rank] = work['tx', task.rank] = unit.payload
        if unit.hop == len(self.fabric.paths[unit.message]) - 1:
            work['hbm', task.dst] = work['rx', task.dst] = unit.payload
        self.active[key] = tuple(work.items())
        self.remaining[key] = 1.
        self.transfers[key] = unit

    def _release(self, link, unit):
        # Occupancy on the previous hop is measured in *that* hop's wire units.
        amount = self.fabric.wire(link, unit.payload, unit.count)
        self._alarm(self.clock + link.return_s, 'release', (link.name, amount))

    def _serialized(self, key):
        unit = self.transfers.pop(key)
        task = self.tasks[unit.message]
        path = self.fabric.paths[unit.message]
        port = self.ports[key]
        port.busy = False
        self.dirty.add(key)
        port.backlog -= unit.wire
        port.wire += unit.wire
        port.events += 1
        wait = unit.start - unit.arrival
        busy = self.clock - unit.start
        port.busy_s += busy
        port.max_wait = max(port.max_wait, wait)
        self.ledger['events'] += 1
        self.ledger['packet_hops'] += unit.count
        self.ledger['wire_byte_hops'] += unit.wire
        lane = self.sl_ledger[key, task.sl]
        lane['events'] += 1
        lane['packets'] += unit.count
        lane['wire_bytes'] += unit.wire
        lane['busy_s'] += busy
        lane['queue_sum_s'] += wait
        lane['max_queue_s'] = max(lane['max_queue_s'], wait)
        delivery = self.clock + port.link.latency
        if len(self.hops) < self.spec.trace_limit:
            self.hops.append(dict(op=task.op, src=task.rank, dst=task.dst, sl=task.sl, chunk=task.chunk,
                                  channel=task.channel,
                                  round=task.round, packet=unit.packet, count=unit.count, hop=unit.hop,
                                  port=key, domain=port.link.domain, arrival_s=unit.arrival,
                                  start_s=unit.start, end_s=self.clock, delivery_s=delivery,
                                  queue_s=wait, payload_bytes=unit.payload, wire_bytes=unit.wire))
        if unit.hop:
            self._release(path[unit.hop - 1], unit)
        unit.hop += 1
        self._alarm(delivery, 'arrive', unit)

    def _arrive(self, unit):
        i = unit.message
        path = self.fabric.paths[i]
        if unit.hop < len(path):
            self._enqueue(unit)
            return
        self._release(path[-1], unit)
        self.ledger['payload_bytes'] += unit.payload
        self.ledger['packets'] += unit.count
        self.outstanding[i] -= 1
        if not self.outstanding[i]:
            self.ledger['messages'] += 1
            self._complete(i)

    def _advance(self):
        # Keep both insertion orders for floating-point sums and simultaneous
        # completions. Include endpoint work and actual tail sizes in the key.
        if len(self.active) <= _MAX_CACHED_FLOWS:
            rates = self._cached_rates(tuple(self.active.items()))
        else:
            rates = _solve_rates(self.capacities, self.active.items())
        if any(not isfinite(v) or v <= 0 for v in rates.values()):
            raise ValueError('L4 replay needs finite, positive service rates')
        times = {k: self.remaining[k] / v for k, v in rates.items()}
        alarm = self.agenda[0][0] if self.agenda else inf
        delta = min(min(times.values()), alarm - self.clock)
        now = min(alarm, self.clock + delta)
        if not isfinite(now) or now <= self.clock:
            raise ValueError('L4 replay cannot advance the clock at this resolution')
        self.clock = now
        for k, rate in rates.items():
            self.remaining[k] -= delta * rate
            if times[k] - delta > ulp(now) and self.remaining[k] > 0:
                continue
            del self.active[k], self.remaining[k]
            if isinstance(k, int):
                self._complete(k)
            else:
                self._serialized(k)

    def run(self):
        while self.agenda or self.active or self.dirty:
            # A freed serializer can start its next packet while the previous
            # one is propagating. Do not jump straight to the delivery alarm.
            if not self.active and not self.dirty:
                self.clock = self.agenda[0][0]
            # Drain zero-time successors and simultaneous arrivals before choosing SL.
            while self.agenda and self.agenda[0][0] <= self.clock:
                _, _, label, item = heappop(self.agenda)
                if label == 'admit':
                    self._admit(item)
                elif label == 'arrive':
                    self._arrive(item)
                else:
                    name, amount = item
                    self.ports[name].reserved -= amount
                    self.dirty.add(name)
            for key in sorted(self.dirty):
                self._dispatch(key)
            self.dirty.clear()
            if self.active:
                self._advance()
        if len(self.ended) != len(self.tasks):
            blocked = [k for k, port in self.ports.items() if port.pending]
            raise ValueError(f'L4 replay stalled, check cyclic credit dependencies on {blocked[:8]}')
        if self.ledger != self.fabric.counts or any(p.reserved or p.backlog for p in self.ports.values()):
            raise ValueError('L4 replay failed payload, wire or buffer conservation')
        return self._result()

    def _result(self):
        operations, messages = [], []
        tx, rx = Counter(), Counter()
        for i, task in enumerate(self.tasks):
            if task.kind != 'send':
                continue
            tx[task.op, task.rank] += task.payload_bytes
            rx[task.op, task.dst] += task.payload_bytes
            released = self.ended[self.gates[task.op,task.rank]]
            peer = self.ended[self.gates[task.op,task.dst]]
            packets = ceildiv(task.payload_bytes, self.fabric.net.payload_bytes)
            messages.append(dict(op=task.op, src=task.rank, dst=task.dst, sl=task.sl, chunk=task.chunk,
                                 channel=task.channel, packets_per_event=self.fabric.widths[i],
                                 source_ready_s=released, peer_ready_s=peer,
                                 peer_gap_s=max(0.,peer-released) if not task.round else 0.,
                                 route=[link.name for link in self.fabric.paths[i]],
                                 round=task.round, payload_bytes=task.payload_bytes,
                                 start_s=self.begun[i], first_tx_s=self.first_tx[i], end_s=self.ended[i],
                                 packets=packets, wire_byte_hops=sum(
                                     self.fabric.wire(link,task.payload_bytes,packets)
                                     for link in self.fabric.paths[i])))
        for op in self.spec.operations:
            first = min(self.ended[self.gates[op.name,rank]] for rank in op.ranks)
            last = max(self.ended[self.gates[op.name,rank]] for rank in op.ranks)
            for rank in op.ranks:
                gate = self.gates[op.name, rank]
                task = self.tasks[gate]
                local = max(task.ready_s, self.ended.get(task.stream_dep, 0.))
                details = self.kernel_rows.get(op.name, {})
                operations.append(dict(op=op.name, kind=op.kind, rank=rank, stream=op.stream, sl=op.sl,
                                       ready_s=task.ready_s, local_ready_s=local, start_s=self.ended[gate],
                                       end_s=self.ended[self.done[op.name, rank]],
                                       dependency_wait_s=self.ended[gate] - local,
                                       group_ready_skew_s=last-first, last_ready_s=last,
                                       kernel_kind=details.get('kind'), kernel_s=details.get('service_s'),
                                       kernel_hbm_bytes=details.get('hbm_bytes'),
                                       sent_bytes=tx[op.name, rank], received_bytes=rx[op.name, rank]))
        ports = [p.report() for p in self.ports.values()]
        summary = {key: self.ledger[key] for key in ('messages', 'packets', 'packet_hops',
                                                      'events', 'payload_bytes', 'wire_byte_hops')}
        summary.update(window_s=max(self.ended.values()), reference_step_s=self.case['step_time_s'],
                       bundle_policy=self.spec.bundle_policy,
                       guarded_ports=sorted(self.fabric.exact_ports),
                       min_bundle_packets=min(self.fabric.widths.values(),default=0),
                       max_bundle_packets=max(self.fabric.widths.values(),default=0),
                       max_group_skew_s=max(r['group_ready_skew_s'] for r in operations),
                       ranks=len({x['rank'] for x in operations}), operations=len(operations),
                       max_queue_s=max((p['max_queue_s'] for p in ports), default=0.),
                       credit_stall_s=sum(p['credit_stall_s'] for p in ports),
                       trace_truncated=len(self.hops) < self.ledger['events'])
        return dict(model=self.case['model'], cards=self.case['cards'], source=self.spec.source.model_dump(),
                    config=self.spec.model_dump(), network=self.fabric.net.model_dump(),
                    rates=dict(hbm_Bps=self.fabric.hbm, access_Bps=self.fabric.access,
                               domain_Bps=self.fabric.rates, su_size=self.fabric.su),
                    summary=summary, operations=operations, messages=messages, ports=ports, hops=self.hops,
                    kernel_details=self.kernel_rows,
                    port_sl=[dict(port=key, sl=sl, **v) for (key, sl), v in sorted(self.sl_ledger.items())])


def run_l4_replay(study, cases, window, *, compute_scales: dict[tuple[str, int], float] | None = None):
    """Bind one L4 window. Optional (operation, rank) factors scale only local core service."""
    if isinstance(window, (str, Path)):
        window = read_data(window)
    elif isinstance(window, ReplaySpec):
        window = window.model_dump()
    spec = ReplaySpec.model_validate(window)
    matches = [case for case in cases if case['level'] == 'L4' and
               (spec.cards is None or case['cards'] == spec.cards) and
               (spec.model is None or case['model'] == spec.model)]
    if len(matches) != 1:
        raise ValueError('l4_replay requires one matching L4 case; specify model, cards and include L4')
    if matches[0]['status'] != 'feasible':
        raise ValueError('l4_replay requires a feasible L4 baseline')
    if compute_scales is not None and (not isinstance(compute_scales, dict) or any(
            not isinstance(k, tuple) or len(k) != 2 or not isinstance(k[0], str)
            or type(k[1]) is not int for k in compute_scales)):
        raise ValueError('Expected compute scales keyed by (operation name, integer rank)')
    try:
        replay = _Replay(study, matches[0], spec)
        if not compute_scales:
            return replay.run()
        # Tasks belong to this invocation. Preserve the source kernel estimates,
        # payloads and HBM demand, then let the packet scheduler recompute waits.
        changes = []
        for i, task in enumerate(replay.tasks):
            key = task.op, task.rank
            if task.kind != 'compute' or key not in compute_scales:
                continue
            factor = compute_scales[key]
            if type(factor) not in (int, float) or factor <= 0:
                raise ValueError(f'Expected a positive compute scale for {key}')
            duration = task.duration_s * factor
            if not isfinite(duration) or duration <= 0:
                raise ValueError(f'Invalid scaled compute service for {key}')
            replay.tasks[i] = replace(task, duration_s=duration)
            changes.append(dict(op=task.op, rank=task.rank, factor=factor,
                                original_s=task.duration_s, scaled_s=duration,
                                hbm_floor_s=task.hbm_bytes / replay.fabric.hbm))
        if len(changes) != len(compute_scales):
            raise ValueError('Every compute scale must identify a local L4 compute operation')
        return dict(replay.run(), compute_changes=changes)
    except ArithmeticError as exc:
        raise ValueError(f'L4 replay arithmetic out of range: {exc}') from exc
