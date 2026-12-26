"""FSDP hook queues for untimed training graphs.

The user supplies unit boundaries and bucket producers. No inferred timestamp
is used as a release. Buffer capacities refer to complete gathered tensors,
whereas transport legs contain only remote endpoint payloads.
"""

from __future__ import annotations

from collections import defaultdict, deque
from math import ceil, fsum

from pydantic import Field

from .config import Spec
from .fidelity_kernels import Count, Label, Nonnegative


class GatherUnit(Spec):
    gather: Nonnegative
    consume: Nonnegative
    release: Nonnegative


class PrefetchQueue(Spec):
    name: Label
    units: list[GatherUnit] = Field(min_length=1)
    begin_after: list[Nonnegative] = Field(default_factory=list)
    distance: Nonnegative = 1
    slots: Count = 2
    buffer_bytes: Count | None = None


class GradientUnit(Spec):
    reduce: Nonnegative
    # Optional producer node per bucket in transfer order.
    ready: list[Nonnegative] | None = Field(default=None, min_length=1)
    # If the host hook waits for a queue slot, its continuation also waits.
    continuation: Nonnegative | None = None
    replica: Nonnegative | None = None


class ReductionQueue(Spec):
    name: Label
    units: list[GradientUnit] = Field(min_length=1)
    depth: Count = 2
    # Depth of the optional post-RS replica AllReduce submission pipeline.
    replica_lag: Nonnegative = 0
    drain_to: list[Nonnegative] = Field(default_factory=list)


def attach_queues(config, jobs, first, last):
    """Compile stream-independent prefetch and reduction edges.

    A FIFO list of conservative reservations is sufficient even if actual
    consumers finish out of order: every evicted reservation must have
    completed before its replacement starts, and submissions are ordered.
    """
    names = set()
    claimed = set()

    def checked(i):
        if i not in first:
            raise ValueError(f'Unknown FSDP node {i}')
        return i

    def require(event, node):
        src = last[checked(node)]
        if src not in jobs[event]['deps']:
            jobs[event]['deps'].append(src)

    def after_launch(target, node):
        src = first[checked(node)]
        jobs[first[target]].setdefault('signals', []).append((src, 'start', 0.0))

    def collective(node, expected):
        j = jobs[first[checked(node)]]
        if j['kind'] != 'hccl' or j['collective'] != expected or node in claimed:
            raise ValueError(f'Expected a unique FSDP {expected} node: {node}')
        claimed.add(node)
        return j

    def claim(name):
        if name in names:
            raise ValueError(f'Duplicate FSDP queue name: {name}')
        names.add(name)

    for q in config.prefetch:
        claim(q.name)
        held = deque()
        reserved = 0
        for i, u in enumerate(q.units):
            job = collective(u.gather, 'allgather')
            checked(u.consume)
            checked(u.release)
            members = len(job['ranks'])
            payload = fsum(
                leg['size'] for ev in jobs[first[u.gather] : last[u.gather] + 1] for leg in ev['legs']
            )
            size = ceil(payload * members / (members - 1))
            if q.buffer_bytes is not None and size > q.buffer_bytes:
                raise ValueError(f'Gather {u.gather} cannot fit its FSDP buffer')
            for parent in q.begin_after:
                require(first[u.gather], parent)
            if i:
                after_launch(u.gather, q.units[i - 1].gather)
            if not q.distance and i:
                require(first[u.gather], q.units[i - 1].release)
            elif i >= q.distance > 0:
                after_launch(u.gather, q.units[i - q.distance].consume)
            while len(held) >= q.slots or (q.buffer_bytes and reserved + size > q.buffer_bytes):
                evicted, amount = held.popleft()
                require(first[u.gather], evicted)
                reserved -= amount
            require(first[u.consume], u.gather)
            if u.release != u.consume:
                require(first[u.release], u.consume)
            reserved += size
            held.append((u.release, size))
            job.update(fsdp_queue=q.name, fsdp_unit=i, reserved_bytes=size, release_event=last[u.release])

    for q in config.reductions:
        claim(q.name)
        if q.replica_lag and not any(u.replica is not None for u in q.units):
            raise ValueError('replica_lag requires replica AllReduce units')
        for i, u in enumerate(q.units):
            job = collective(u.reduce, 'reducescatter')
            job.update(fsdp_queue=q.name, fsdp_unit=i)
            if u.ready is not None:
                if len(u.ready) != last[u.reduce] - first[u.reduce] + 1:
                    raise ValueError(f'Expected one producer per bucket of {u.reduce}')
                for j, parent in enumerate(u.ready):
                    require(first[u.reduce] + j, parent)
            if i:
                after_launch(u.reduce, q.units[i - 1].reduce)
            if u.continuation is not None:
                checked(u.continuation)
            if i >= q.depth:
                older = q.units[i - q.depth]
                require(first[u.reduce], older.reduce)
                if u.continuation is not None:
                    require(first[u.continuation], older.reduce)
            if u.replica is not None:
                collective(u.replica, 'allreduce')
                require(first[u.replica], u.reduce)
                if q.replica_lag:
                    target = q.units[min(i + q.replica_lag, len(q.units) - 1)]
                    after_launch(u.replica, target.reduce)
            for dst in q.drain_to:
                require(first[checked(dst)], u.replica if u.replica is not None else u.reduce)


def occupancy(events, config):
    """Account from first admitted bucket through last consumer completion."""
    by_id = {e['id']: e for e in events}
    edges = defaultdict(list)
    for e in events:
        if 'release_event' in e:
            # A release at a tied timestamp precedes a new reservation.
            name = e['fsdp_queue']
            size = e['reserved_bytes']
            edges[name].append((e['start_s'], 1, size))
            edges[name].append((by_id[e['release_event']]['end_s'], -1, -size))
    result = {}
    for q in config.prefetch:
        held = peak = slots = high = 0
        for _, delta, size in sorted(edges[q.name]):
            held += size
            slots += delta
            peak, high = max(held, peak), max(slots, high)
            if held < 0 or slots < 0:
                raise ArithmeticError(f'FSDP release before reservation: {q.name}')
        if held or slots or high > q.slots or (q.buffer_bytes and peak > q.buffer_bytes):
            raise ArithmeticError(f'FSDP buffer invariant failed: {q.name}')
        result[q.name] = dict(peak_gathered_bytes=peak, peak_units=high, units=len(q.units))
    return result
