"""Dependency and rendezvous scheduling, following MGraph §3.1, §3.4 and Appendix D.

Prediction uses modeled services in one caller-selected time unit. Replay
extracts service and gaps from a separate aligned execution in microseconds.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from graphlib import TopologicalSorter
from math import fsum, isclose, isfinite
from typing import Annotated, Literal

from pydantic import Field, StrictInt, StrictStr, model_validator

from .config import Source, Spec


Label = Annotated[StrictStr, Field(pattern=r'\S')]
Rank = Annotated[StrictInt, Field(ge=0)]
Nonnegative = Annotated[float, Field(strict=True, ge=0)]
Kind = Literal['compute', 'communication', 'wait']


@dataclass(slots=True)
class Operation:
    """A predicted call. Service excludes any wait for other participants."""

    id: str
    rank: int
    stream: str
    op: str
    kind: Kind
    service: float
    deps: tuple[str, ...] = ()
    collective: str | None = None
    gap: float = 0.0
    release: float | None = None
    # Receiver-side delay for a record/wait from another stream. Delivery
    # can be hidden behind the receiver's current work or a later release.
    notify: float = 0.0


@dataclass(slots=True)
class Schedule:
    events: dict[str, dict]
    critical_path: list[dict]

    @property
    def step(self) -> float:
        return self.critical_path[-1]['end']


def stream_predecessors(entries):
    """Link submitted calls in program order, independently of their ready times.

    The untimed DAG also uses this on expanded bucket IDs. Its input order
    is the producer's submission order, which need not be numeric ID order.
    """
    tail = {}
    for key, rank, stream in entries:
        lane = rank, stream
        if lane in tail:
            yield key, tail[lane]
        tail[lane] = key


def last_arrival(arrivals):
    """Return the last participant and time. Ties follow group input order."""
    return max(arrivals, key=lambda pair: pair[1])


class Release(Spec):
    """A fixed time or a delay from the end of a signal, instead of a fixed gap."""

    signal: Label | None = None
    offset_us: Nonnegative


class Node(Spec):
    id: Label
    rank: Rank
    stream: Label
    op: Label
    kind: Kind
    deps: list[Label] = Field(default_factory=list)
    collective: Label | None = None
    release: Release | None = None
    start_us: Nonnegative
    end_us: Nonnegative

    @model_validator(mode='after')
    def interval(self):
        if self.end_us < self.start_us or (self.collective and self.kind != 'communication'):
            raise ValueError(f'Invalid interval or collective kind for {self.id}')
        return self


class Execution(Spec):
    source: Source
    collectives: dict[Label, list[Rank]] = Field(default_factory=dict)
    nodes: list[Node] = Field(min_length=1)


class Edit(Spec):
    """Select unique calls by ID, or all calls to the named op on chosen ranks."""

    ids: list[Label] | None = Field(default=None, min_length=1)
    op: Label | None = None
    ranks: list[Rank] | None = Field(default=None, min_length=1)
    duration_scale: Nonnegative | Literal['mean'] | None = None
    gap_scale: Nonnegative | None = None
    deps: list[Label] | None = None

    @model_validator(mode='after')
    def selector(self):
        if (self.ids is None) == (self.op is None) or (self.ids and self.ranks):
            raise ValueError('Select ids or op with optional ranks')
        if self.ranks and len(self.ranks) != len(set(self.ranks)):
            raise ValueError('Select distinct ranks')
        if self.deps is not None and (not self.ids or len(self.ids) != 1):
            raise ValueError('Replacing explicit dependencies requires a single id')
        if self.duration_scale is None and self.gap_scale is None and self.deps is None:
            raise ValueError('Empty edit')
        return self


class Experiment(Spec):
    candidates: dict[Label, Annotated[list[Edit], Field(min_length=1)]] = Field(default_factory=dict)


@dataclass(slots=True)
class Result:
    summary: dict
    events: dict[str, dict]
    critical_path: list[dict]


def _activity(events):
    """Union lengths on each rank. Overlapping streams must not double count."""
    edges = defaultdict(list)
    for event in events.values():
        kind = event['kind']
        if kind == 'wait':
            continue
        lane = 0 if kind == 'compute' else 1 if event['collective'] else 2
        start, end = event['service_start_us'], event['end_us']
        if start < end:
            edges[event['rank']].extend(((start, lane, 1), (end, lane, -1)))
    rows = []
    for rank in sorted({e['rank'] for e in events.values()}):
        active = [0, 0, 0]
        compute = body = covered = unsplit = exposed = previous = 0.0
        for now, lane, sign in sorted(edges[rank]):
            dt = now - previous
            if active[0]:
                compute += dt
            if active[1]:
                body += dt
                if active[0]:
                    covered += dt
            if active[2]:
                unsplit += dt
            if (active[1] or active[2]) and not active[0]:
                exposed += dt
            previous = now
            active[lane] += sign
        rows.append(dict(rank=rank, compute_us=compute, body_us=body, covered_body_us=covered,
                         exposed_body_us=body - covered, unsplit_comm_us=unsplit,
                         exposed_comm_us=exposed))
    return rows


def _critical(events):
    """One deterministic maximizing chain. An early rank's wait is not service."""
    path = []
    key = max(events, key=lambda k: events[k]['end'])
    while key is not None:
        job = events[key]
        arrival = events[job['last_arrival_id']]
        key = arrival['blocker_id']
        previous = events[key]['end'] if key else 0.0
        path.append(dict(id=job['id'], rank=job['rank'], op=job['op'], kind=job['kind'],
                         arrival_id=arrival['id'], arrival_rank=arrival['rank'],
                         blocker_id=key, delay=arrival['start'] - previous,
                         service=job['service'], end=job['end']))
    path.reverse()
    length = fsum(row['delay'] + row['service'] for row in path)
    if not isclose(length, path[-1]['end'], rel_tol=1e-9):
        raise ArithmeticError('Critical chain does not account for the full window')
    return path


class _Topology:
    """Cache the stream edges and topological order across service edits."""

    def __init__(self, nodes: Iterable[Operation | Node], releases: dict[str, tuple[str | None, float]]):
        self.nodes = {}
        self._releases = releases
        self.groups = defaultdict(list)
        for n in nodes:
            if n.id in self.nodes:
                raise ValueError('Duplicate node id')
            self.nodes[n.id] = n
            # One vertex per rendezvous, not a clique of all participants.
            self.groups[self._vertex(n)].append(n)
        if not self.nodes:
            raise ValueError('Empty operation graph')
        self.stream_pred = dict(stream_predecessors(
            (n.id, n.rank, n.stream) for n in self.nodes.values()
        ))
        for (collective, name), members in self.groups.items():
            if collective and len({n.rank for n in members}) != len(members):
                raise ValueError(f'Duplicate rank in collective {name}')
        for key, (signal, _) in releases.items():
            if signal is not None and signal not in self.nodes:
                raise ValueError(f'Unknown signal for {key}')
        self.deps = {n.id: self._deps(n, n.deps) for n in self.nodes.values()}
        self.order = self._order(self.deps)

    @staticmethod
    def _vertex(n):
        return (True, n.collective) if n.collective else (False, n.id)

    def _deps(self, node, explicit):
        deps = list(explicit)
        if node.id in self.stream_pred:
            deps.append(self.stream_pred[node.id])
        if node.id in deps or any(k not in self.nodes for k in deps):
            raise ValueError(f'Invalid dependency for {node.id}')
        return tuple(dict.fromkeys(deps))

    def _order(self, deps):
        graph = TopologicalSorter()
        for key, members in self.groups.items():
            upstream = set()
            for n in members:
                upstream.update(self._vertex(self.nodes[k]) for k in deps[n.id])
                if n.id in self._releases:
                    signal, _ = self._releases[n.id]
                    if signal is not None:
                        upstream.add(self._vertex(self.nodes[signal]))
            graph.add(key, *sorted(upstream))
        return list(graph.static_order())

    def _solve(self, service, gaps, deps) -> Schedule:
        events = {}
        for key in self.order if deps is self.deps else self._order(deps):
            members = self.groups[key]
            for n in members:
                k = n.id
                upstream = deps[k]
                if len(upstream) < 2:
                    blocker = upstream[0] if upstream else None
                else:
                    blocker = max(upstream, key=lambda p: events[p]['end'])
                ready = events[blocker]['end'] if blocker else 0.0
                start = ready + gaps[k]
                if isinstance(n, Operation) and n.notify:
                    for dep in n.deps:
                        p = self.nodes[dep]
                        if (p.rank, p.stream) != (n.rank, n.stream):
                            delivered = events[dep]['end'] + n.notify
                            if delivered > start:
                                blocker, start = dep, delivered
                if k in self._releases:
                    signal, offset = self._releases[k]
                    release = (events[signal]['end'] if signal else 0.0) + offset
                    if release > start:
                        blocker, start = signal, release
                events[k] = dict(id=k, rank=n.rank, stream=n.stream, op=n.op, kind=n.kind,
                                 collective=n.collective, ready=ready, start=start,
                                 gap=start - ready, blocker_id=blocker, deps=deps[k])
            if len(members) == 1:
                last = members[0].id
                rho = events[last]['start']
            else:
                last, rho = last_arrival((n.id, events[n.id]['start']) for n in members)
            for n in members:
                row = events[n.id]
                duration = service[n.id]
                if not isfinite(rho + duration):
                    raise ArithmeticError(f'Nonfinite completion time for {n.id}')
                row.update(last_arrival_id=last, wait=rho - row['start'],
                           service_start=rho, service=duration, end=rho + duration)
        return Schedule(events, _critical(events))


def _check_time(key, value):
    if type(value) not in (float, int) or not isfinite(value) or value < 0:
        raise ValueError(f'Expected finite nonnegative times for {key}')


def _compile_prediction(operations: Iterable[Operation]):
    """Validate a static prediction graph once, including releases and stream order."""
    operations = tuple(operations)
    gaps, releases = {}, {}
    for n in operations:
        if not isinstance(n, Operation):
            raise ValueError('Expected an Operation')
        if not isinstance(n.deps, (tuple, list)):
            raise ValueError(f'Invalid dependencies for {n.id}')
        labels = (n.id, n.stream, n.op, *n.deps)
        if n.collective is not None:
            labels += (n.collective,)
        if any(not isinstance(label, str) or not label.strip() for label in labels):
            raise ValueError('Expected nonempty operation labels and IDs')
        if type(n.rank) is not int or n.rank < 0:
            raise ValueError(f'Invalid rank for {n.id}')
        if n.kind not in ('compute', 'communication', 'wait') or (n.collective and n.kind != 'communication'):
            raise ValueError(f'Invalid operation or collective kind for {n.id}')
        for value in (n.service, n.gap, n.notify, n.release if n.release is not None else 0.0):
            _check_time(n.id, value)
        gaps[n.id] = n.gap
        if n.release is not None:
            releases[n.id] = (None, n.release)
    return _Prediction(_Topology(operations, releases), gaps)


@dataclass(slots=True)
class _Prediction:
    graph: _Topology
    gaps: dict[str, float]

    def run(self, services=None) -> Schedule:
        """Reprice services without carrying times or critical paths between runs."""
        if services is None:
            services = {key: n.service for key, n in self.graph.nodes.items()}
        else:
            for key, value in services.items():
                _check_time(key, value)
        return self.graph._solve(services, self.gaps, self.graph.deps)


def schedule(operations: Iterable[Operation]) -> Schedule:
    """Schedule modeled calls with start = max(ready + gap, absolute release).

    Input order fixes each rank-local stream. Dependencies may refer forward
    across streams. A collective ID denotes one synchronous call and its
    supplied ranks, which may be a single representative of symmetric peers.
    """
    return _compile_prediction(operations).run()


_MICROSECONDS = {k: k + '_us' for k in ('ready', 'start', 'gap', 'wait', 'service_start', 'service', 'end', 'delay')}


def _with_us_keys(row):
    """Retain the trace export schema and field order."""
    return {_MICROSECONDS.get(k, k): value for k, value in row.items()}


class Replay(_Topology):
    """Bind original gaps and per-participant bodies once, before any edits."""

    def __init__(self, trace: Execution):
        releases = {n.id: (n.release.signal, n.release.offset_us) for n in trace.nodes if n.release}
        super().__init__(trace.nodes, releases)
        self.observed_us = max(n.end_us for n in trace.nodes)
        if self.observed_us <= 0:
            raise ValueError('Empty time window')
        for n in trace.nodes:
            if n.collective and n.collective not in trace.collectives:
                raise ValueError(f'Undeclared collective {n.collective}')
        for name, ranks in trace.collectives.items():
            members = self.groups[True, name]
            if len(ranks) < 2 or sorted(n.rank for n in members) != sorted(ranks):
                raise ValueError(f'Incomplete or duplicate participants in {name}')
        self.gaps, self.service = {}, {}
        self.clipped = 0
        for members in self.groups.values():
            rho = max(n.start_us for n in members)
            for n in members:
                if n.end_us < rho:
                    raise ValueError(f'{n.id} ends before rendezvous, check clocks or asynchronous transfers')
                ready = max((self.nodes[k].end_us for k in self.deps[n.id]), default=0.0)
                gap = n.start_us - ready
                if gap < -0.001 * self.observed_us:
                    raise ValueError(f'Negative gap exceeds 0.1% of window at {n.id}')
                self.clipped += gap < 0
                self.gaps[n.id] = max(0.0, gap)
                self.service[n.id] = n.end_us - rho
        # An explicit release already accounts for the observed launch gap.
        self._launch_gaps = self.gaps | dict.fromkeys(releases, 0.0) if releases else self.gaps
        self.baseline = self._run({}, {}, self.deps)
        self._check_identity()

    def _check_identity(self):
        result = self.baseline
        delta = abs(result.summary['step_us'] - self.observed_us)
        residual = max(max(abs(row['start_us'] - self.nodes[k].start_us),
                           abs(row['end_us'] - self.nodes[k].end_us))
                       for k, row in result.events.items())
        if max(delta, residual) > self.observed_us * 0.001:
            raise ValueError('Unmodified replay exceeds 0.1% tolerance, check dependencies and releases')
        result.summary.update(observed_us=self.observed_us, error_us=delta,
                              max_timestamp_error_us=residual, clipped_gaps=self.clipped)

    def targets(self, edit):
        if edit.ids:
            if len(set(edit.ids)) != len(edit.ids) or set(edit.ids) - self.nodes.keys():
                raise ValueError(f'Unknown or duplicate ids: {edit.ids}')
            return edit.ids
        ranks = set(edit.ranks or ())
        ids = [n.id for n in self.nodes.values() if n.op == edit.op and (not ranks or n.rank in ranks)]
        if not ids or ranks - {self.nodes[k].rank for k in ids}:
            raise ValueError(f'No matching call on one or more selected ranks for {edit.op}')
        return ids

    def candidate(self, edits: list[Edit]) -> Result:
        """Fork from the same normalized graph. Never cascade candidate edits."""
        service, gaps, deps, changed = {}, {}, self.deps, set()
        for edit in edits:
            ids = self.targets(edit)
            if changed.intersection(ids):
                raise ValueError('Combine changes to the same node in one edit')
            changed.update(ids)
            if edit.duration_scale == 'mean':
                if (len(ids) < 2 or len({self.nodes[k].op for k in ids}) != 1
                        or any(self.nodes[k].kind != 'compute' for k in ids)
                        or len({self.nodes[k].rank for k in ids}) != len(ids)):
                    raise ValueError('Mean requires one matching compute per rank across peers')
                mean = fsum(self.service[k] for k in ids) / len(ids)
                service.update(dict.fromkeys(ids, mean))
            elif edit.duration_scale is not None:
                service.update((k, self.service[k] * edit.duration_scale) for k in ids)
            for k in ids:
                if edit.deps is not None:
                    if deps is self.deps:
                        deps = self.deps.copy()
                    deps[k] = self._deps(self.nodes[k], edit.deps)
                    if not deps[k] and not self.nodes[k].release:
                        # A newly independent root stays anchored to its observed start.
                        gaps[k] = self.nodes[k].start_us
                if edit.gap_scale is not None:
                    if not self.deps[k] or not deps[k] or self.nodes[k].release:
                        raise ValueError(f'Cannot scale an anchored or explicitly released start: {k}')
                    gaps[k] = self.gaps[k] * edit.gap_scale
        result = self._run(service, gaps, deps)
        base = self.baseline.summary['step_us']
        saved = base - result.summary['step_us']
        result.summary.update(edited_nodes=len(changed), saved_us=saved, reduction_pct=100 * (saved / base))
        return result

    def _run(self, service, gaps, deps):
        result = self._solve(self.service | service if service else self.service,
                             self._launch_gaps | gaps if gaps else self._launch_gaps, deps)
        events = result.events
        for key, row in events.items():
            events[key] = _with_us_keys(row)
        path = [_with_us_keys(row) for row in result.critical_path]
        calls = [e for e in events.values() if e['kind'] == 'communication']
        summary = dict(step_us=path[-1]['end_us'], last_id=path[-1]['id'],
                       critical_delay_us=fsum(p['delay_us'] for p in path),
                       critical_comm_us=fsum(p['service_us'] for p in path if p['kind'] == 'communication'),
                       critical_compute_us=fsum(p['service_us'] for p in path if p['kind'] == 'compute'),
                       critical_wait_us=fsum(p['service_us'] for p in path if p['kind'] == 'wait'),
                       raw_comm_us=fsum(e['end_us'] - e['start_us'] for e in calls),
                       rendezvous_wait_us=fsum(e['wait_us'] for e in calls),
                       body_us=fsum(e['service_us'] for e in calls if e['collective']),
                       unsplit_comm_us=fsum(e['service_us'] for e in calls if not e['collective']),
                       activity_by_rank=_activity(events))
        return Result(summary, events, path)
