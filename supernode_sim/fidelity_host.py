"""Rank-local host submission, runtime enqueue and command preparation.

The host and runtime are separate in-order servers. Runtime FIFO credit
returns on dequeue; a stream's descriptor slot returns on device admission.
Only explicit fences wait for device work before a host submission. Jobs
carry their own structural descriptors so expansion can remap rank IDs
without creating visible compute or communication calls.
"""

from __future__ import annotations

from collections import defaultdict, deque
from graphlib import CycleError, TopologicalSorter
from heapq import heappop, heappush
from math import fsum, isfinite
from typing import Literal

from pydantic import Field, model_validator

from .config import Spec
from .fidelity_kernels import Count, Label, Nonnegative, Rate
from .mgraph import Operation


class HostHook(Spec):
    """Block the CPU before the selected consumer bucket is submitted."""

    producer: Nonnegative
    consumer: Nonnegative
    at: Literal['start', 'end'] = 'end'
    producer_bucket: Nonnegative | None = None
    consumer_bucket: Nonnegative = 0
    cycles: Nonnegative = 0


class HostRule(Spec):
    """Override per-call CPU/runtime cycle budgets for a named set of ops."""

    ops: list[Label] = Field(min_length=1)
    submit_cycles: Nonnegative | None = None
    runtime_cycles: Nonnegative | None = None

    @model_validator(mode='after')
    def nonempty(self):
        if self.submit_cycles is None and self.runtime_cycles is None:
            raise ValueError('Empty host budget rule')
        return self


class HostPlan(Spec):
    clock_hz: Rate
    submit_cycles: Nonnegative
    runtime_cycles: Nonnegative
    runtime_clock_hz: Rate | None = None
    runtime_depth: Count
    queue_depth: Count
    prepare_engines: Count = Field(default=1, le=128)
    prepare_clock_hz: Rate | None = None
    prepare_cycles_per_command: Count | None = None
    hooks: list[HostHook] = Field(default_factory=list)
    rules: list[HostRule] = Field(default_factory=list)
    # Optional complete graph node order, including nodes skipped by the CPU.
    order: list[Nonnegative] | None = Field(default=None, min_length=1)
    skip_ops: list[Label] = Field(default_factory=list)

    @model_validator(mode='after')
    def unique(self):
        names = [*self.skip_ops, *(name for rule in self.rules for name in rule.ops)]
        if len(set(names)) != len(names):
            raise ValueError('Overlapping host selectors')
        if self.order and len(set(self.order)) != len(self.order):
            raise ValueError('Duplicate host node')
        if (self.prepare_clock_hz is None) != (self.prepare_cycles_per_command is None):
            raise ValueError('Specify both preparation clock and cycles per command')
        return self


def _seconds(cycles, hz):
    try:
        value = cycles / hz
    except OverflowError as e:
        raise ValueError('Unrepresentable host work') from e
    if not isfinite(value) or (cycles and not value):
        raise ValueError('Unrepresentable host work')
    return value


def _program(jobs):
    """Recover global IDs from immutable rank-local (node,bucket) references."""
    lookup = {}
    sequences = defaultdict(list)
    for j in jobs.values():
        rank = j.get('rank', 0)
        lookup[rank, j['node'], j['bucket']] = j['id']
        if 'host_order' in j:
            sequences[rank].append(j)
        elif 'prepare_s' in j:
            raise ValueError('Preparing commands requires host submission')
    for rank, seq in sequences.items():
        seq.sort(key=lambda j: j['host_order'])
        streams = defaultdict(list)
        for i, j in enumerate(seq):
            depth, capacity = j['runtime_depth'], j['queue_depth']
            lane = streams[j['stream']]
            if j['host_order'] != i:
                raise ValueError('Invalid rank-local host submission order')
            j.update(
                host_after=seq[i - 1]['id'] if i else None,
                runtime_credit_after=seq[i - depth]['id'] if i >= depth else None,
                device_credit_after=lane[-capacity] if len(lane) >= capacity else None,
                host_dependencies=[
                    (lookup[rank, node, bucket], edge) for node, bucket, edge in j['host_fences']
                ],
            )
            lane.append(j['id'])
    return sequences


def attach_host(plan: HostPlan, jobs, first, last, level, *, node_order=None):
    """Validate the host program even at L0, without adding a timed L0 cost.

    first and last are offsets within this rank slice. Its device IDs and
    dependencies can already be globally numbered by the rank expander.
    """
    order = list(plan.order or (node_order if node_order is not None else first))
    if len(order) != len(first) or set(order) != set(first):
        raise ValueError('Host order must be a complete permutation of graph node IDs')
    skip = set(plan.skip_ops)
    rules = {op: rule for rule in plan.rules for op in rule.ops}
    missing = (skip | set(rules)) - {j['op'] for j in jobs}
    if missing:
        raise ValueError(f'Unknown host operations: {sorted(missing)}')
    tasks = {}
    selected = {}
    for node in order:
        for eid in range(first[node], last[node] + 1):
            j = jobs[eid]
            tasks[j['id']] = j if level else dict(j)
            # Fused EP transfers are already part of the parent kernel launch.
            if j['kind'] == 'ep' or j.get('moe_subtask') or j['op'] in skip:
                if j['op'] in rules or 'prepare_s' in j:
                    raise ValueError('Fused or skipped operations cannot have a host budget or preparation')
                continue
            selected[eid] = tasks[j['id']]
    if not selected:
        raise ValueError('Expected at least one host submission')
    if level and plan.prepare_clock_hz and not any('prepare_s' in j for j in selected.values()):
        raise ValueError('Preparation hardware requires nonzero prepare_commands')
    hook_edges = defaultdict(list)
    costs = defaultdict(int)

    def bucket(node, index):
        if node not in first or first[node] + index > last[node]:
            raise ValueError(f'Unknown host hook node or bucket: {node}/{index}')
        return first[node] + index

    for h in plan.hooks:
        src = bucket(h.producer, h.producer_bucket or 0)
        if h.producer_bucket is None and h.at == 'end':
            src = last[h.producer]
        dest = bucket(h.consumer, h.consumer_bucket)
        entry = h.producer, jobs[src]['bucket'], h.at
        if src == dest or dest not in selected or entry in hook_edges[dest]:
            raise ValueError('Self, duplicate or unsubmitted host hook')
        hook_edges[dest].append(entry)
        costs[dest] += h.cycles
    for seq, (eid, j) in enumerate(selected.items()):
        rule = rules.get(j['op'])
        cpu = plan.submit_cycles if rule is None or rule.submit_cycles is None else rule.submit_cycles
        rt = plan.runtime_cycles if rule is None or rule.runtime_cycles is None else rule.runtime_cycles
        if 'prepare_s' in j and plan.prepare_clock_hz:
            j['prepare_s'] = _seconds(
                j['prepare_commands'] * plan.prepare_cycles_per_command, plan.prepare_clock_hz
            )
        j.update(
            host_order=seq,
            runtime_depth=plan.runtime_depth,
            queue_depth=plan.queue_depth,
            host_fences=tuple(hook_edges.get(eid, ())),
            prepare_engines=plan.prepare_engines,
            host_submit_s=_seconds(cpu + costs[eid], plan.clock_hz),
            runtime_s=_seconds(rt, plan.runtime_clock_hz or plan.clock_hz),
        )

    # Collapse CPU -> runtime here only for cycle detection. Runtime issue is
    # ordered and waits for the previous runtime, so reverse dependencies on
    # earlier runtime credits do not introduce additional cycles.
    _program(tasks)
    graph = TopologicalSorter()
    for eid, j in tasks.items():
        parents = [*j['deps'], *(s for s, _, _ in j.get('signals', ()))]
        if 'host_order' in j:
            gate = -1 - eid
            deps = [p for p, _ in j['host_dependencies']]
            if j['host_after'] is not None:
                deps.append(-1 - j['host_after'])
            if j['device_credit_after'] is not None:
                deps.append(j['device_credit_after'])
            graph.add(gate, *deps)
            parents.append(gate)
        graph.add(eid, *parents)
    try:
        graph.prepare()
    except CycleError as exc:
        raise ValueError(f'Cyclic host fence or queue credit dependencies: {exc.args[-1][:12]}') from exc


class HostTimeline:
    """Compute deterministic CPU/runtime clocks up to the next unresolved credit.

    A future CPU enqueue can be priced in advance once all of its predecessors
    are known. Device admission is still an event on the common replay clock.
    """

    def __init__(self, jobs):
        self.jobs = jobs
        self.sequences = {r: deque(seq) for r, seq in _program(jobs).items()}
        self.blocked = {}
        self.engines = {
            r: [(0.0, lane, None) for lane in range(q[0]['prepare_engines'])]
            for r, q in self.sequences.items()
        }

    def advance(self, rank, release):
        q = self.sequences[rank]
        while q:
            j = q[0]
            fences = j['host_dependencies']
            credit = j['device_credit_after']
            waits = [*fences, (credit, 'start')] if credit is not None else fences
            for i, edge in waits:
                if edge + '_s' not in self.jobs[i]:
                    self.blocked[i, edge] = rank
                    return
            q.popleft()
            prev = self.jobs.get(j['host_after'], {})
            cpu = prev.get('host_end_s', 0.0)
            fence = max((self.jobs[i][edge + '_s'] for i, edge in fences), default=0.0)
            wake = max(cpu, fence)
            slot = self.jobs.get(j['runtime_credit_after'], {}).get('runtime_start_s', 0.0)
            start = max(wake, slot)
            submitted = start + j['host_submit_s']
            queued = max(submitted, prev.get('runtime_end_s', 0.0))
            dequeue = max(queued, self.jobs.get(credit, {}).get('start_s', 0.0))
            release_at = dequeue + j['runtime_s']
            j.update(
                host_start_s=start,
                host_end_s=submitted,
                host_fence_s=wake - cpu,
                host_backpressure_s=start - wake,
                runtime_start_s=dequeue,
                runtime_end_s=release_at,
                runtime_queue_s=queued - submitted,
                device_backpressure_s=dequeue - queued,
            )
            if 'prepare_s' in j:
                pool = self.engines[rank]
                free, engine, older = heappop(pool)
                begin = max(release_at, free)
                j.update(
                    prepare_engine=engine,
                    prepare_after=older,
                    prepare_queue_s=begin - release_at,
                    prepare_start_s=begin,
                )
                release_at = begin + j['prepare_s']
                j['prepare_end_s'] = release_at
                heappush(pool, (release_at, engine, j['id']))
            if not isfinite(release_at):
                raise ArithmeticError('Host pipeline exceeds clock range')
            j['host_ready_s'] = release_at
            if 'device_ready_s' in j:
                release(j['id'])

    def notify(self, i, edge, release):
        rank = self.blocked.pop((i, edge), None)
        if rank is not None:
            self.advance(rank, release)


def host_vertices(event, rank):
    """Construct independent MGraph vertices for the CPU and preparation clocks."""
    i = event['id']
    cpu, accepted, runtime, prep = f'h{i}', f'q{i}', f't{i}', f'p{i}'
    prev = event['host_after']
    runtime_slot = event['runtime_credit_after']
    device_slot = event['device_credit_after']
    deps = [f'h{prev}'] if prev is not None else []
    if runtime_slot is not None:
        deps.append(f'q{runtime_slot}')
    deps.extend(('a' if edge == 'start' else 'b') + str(src) for src, edge in event['host_dependencies'])
    enqueue = [cpu]
    if prev is not None:
        enqueue.append(f't{prev}')
    if device_slot is not None:
        enqueue.append(f'a{device_slot}')
    ops = [
        Operation(cpu, rank, cpu, 'host_submit', 'wait', event['host_submit_s'], tuple(deps)),
        Operation(accepted, rank, accepted, 'runtime_dequeue', 'wait', 0.0, tuple(enqueue)),
        Operation(runtime, rank, runtime, 'runtime_enqueue', 'wait', event['runtime_s'], (accepted,)),
    ]
    if 'prepare_s' in event:
        older = event['prepare_after']
        parents = (runtime,) if older is None else (runtime, f'p{older}')
        ops.append(Operation(prep, rank, prep, 'aicpu_prepare', 'wait', event['prepare_s'], parents))
    return ops


def host_summary(events):
    """Per-rank cumulative work. Stream-local delay can overlap other useful work."""
    events = list(events)
    selected = [e for e in events if 'host_order' in e]
    result = dict(
        submissions=len(selected),
        prepared_calls=sum('prepare_s' in e for e in selected),
        prepare_commands=sum(e.get('prepare_commands', 0) for e in selected),
        host_finish_s=max((e['host_end_s'] for e in selected), default=0.0),
        runtime_finish_s=max((e['runtime_end_s'] for e in selected), default=0.0),
    )
    for k in (
        'host_submit',
        'host_fence',
        'host_backpressure',
        'runtime',
        'runtime_queue',
        'device_backpressure',
        'prepare',
        'prepare_queue',
        'host_exposed',
    ):
        result[k + '_sum_s'] = fsum(e.get(k + '_s', 0) for e in selected)

    # Separate union coverage from per-call waiting. Any arrival blocked by
    # the host while another stream runs is not a device-idle interval.
    def union(spans):
        finish = elapsed = 0.0
        for lo, hi in sorted(spans):
            elapsed += max(0.0, hi - max(lo, finish))
            finish = max(finish, hi)
        return elapsed

    intervals = [(e['start_s'], e['end_s']) for e in events]
    pending = [
        (e['host_ready_s'] - e['host_exposed_s'], e['host_ready_s'])
        for e in selected
        if e['host_exposed_s']
    ]
    result['host_blocked_union_s'] = union(pending)
    result['host_only_idle_s'] = max(0.0, union(intervals + pending) - union(intervals))

    # Credit is reserved BEFORE processing on the producer and returned by
    # the consumer. A tied return precedes the next instantaneous reservation.
    def peak(spans):
        changes = [(time, delta) for lo, hi in spans if hi > lo for time, delta in ((lo, 1), (hi, -1))]
        high = busy = 0
        for _, delta in sorted(changes):
            busy += delta
            high = max(busy, high)
        return high

    lanes = defaultdict(list)
    for e in selected:
        lanes[e['stream']].append((e['runtime_start_s'], e['start_s']))
    result['runtime_slots_peak'] = peak((e['host_start_s'], e['runtime_start_s']) for e in selected)
    result['device_slots_peak'] = {lane: peak(v) for lane, v in lanes.items()}
    if selected and (
        result['runtime_slots_peak'] > selected[0]['runtime_depth']
        or max(result['device_slots_peak'].values()) > selected[0]['queue_depth']
    ):
        raise ArithmeticError('Host/runtime queue capacity exceeded')
    return result
