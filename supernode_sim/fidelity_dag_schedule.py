"""Structural launch rules for a heterogeneous, untimed training DAG.

Only program order, record/wait edges and hardware cycles enter the launch
model. MGraph checks the resulting stream, signal and rendezvous equations
using contention-adjusted services, never measured event clocks.
"""

from __future__ import annotations

from math import isclose
from typing import Literal

from pydantic import Field, model_validator

from .config import Source, Spec
from .fidelity_control import ControlPlan
from .fidelity_fsdp import PrefetchQueue, ReductionQueue, attach_queues
from .fidelity_kernels import Count, Label, Nonnegative
from .mgraph import Operation, schedule, stream_predecessors


class Signal(Spec):
    producer: Nonnegative
    consumer: Nonnegative
    at: Literal['start', 'end'] = 'end'
    # Default to the first launch or the final completed bucket.
    producer_bucket: Nonnegative | None = None
    consumer_bucket: Nonnegative = 0
    notify_cycles: Nonnegative = 0


class RankVariant(Spec):
    rank: Nonnegative
    # Structural local recipes, for instance a different expert row histogram.
    replace: dict[Label, Label] = Field(min_length=1)


class RankMesh(Spec):
    """Represent XOR-equivalent ranks by the bits that vary their work."""

    mask: Count
    sync_ops: list[Label] = Field(min_length=1)
    variants: list[RankVariant] = Field(default_factory=list)
    max_events: Count = 250_000
    max_legs: Count = 4_000_000


class DagSchedule(Spec):
    source: Source
    fifo_streams: list[Label] = Field(default_factory=list)
    signals: list[Signal] = Field(default_factory=list)
    ranks: RankMesh | None = None
    prefetch: list[PrefetchQueue] = Field(default_factory=list)
    reductions: list[ReductionQueue] = Field(default_factory=list)
    control: ControlPlan | None = None

    @model_validator(mode='after')
    def validate_lists(self):
        if len(set(self.fifo_streams)) != len(self.fifo_streams):
            raise ValueError('Duplicate FIFO stream')
        if '*' in self.fifo_streams and len(self.fifo_streams) > 1:
            raise ValueError('Select * or a list of FIFO streams')
        return self


def rank_domains(mesh, graph, jobs):
    """Validate the symmetry assumption and build each collective's cosets.

    Only selected synchronous calls use a rendezvous. Group translations
    preserve the physical SU/SO split on a binary, uniformly wired mesh.
    Other calls continue independently on each rank's own resources.
    """
    if graph.cards & (graph.cards - 1) or mesh.mask >= graph.cards:
        raise ValueError('Rank compression needs a binary mesh and in-range mask')
    count = 1 << mesh.mask.bit_count()
    if count * len(jobs) > mesh.max_events:
        raise ValueError('Rank expansion exceeds max_events')
    if count * sum(len(j['legs']) for j in jobs) > mesh.max_legs:
        raise ValueError('Rank expansion exceeds max_legs')
    base = graph.rank
    ranks = [base]
    for bit in range(mesh.mask.bit_length()):
        if mesh.mask & (1 << bit):
            ranks += [r ^ (1 << bit) for r in ranks]
    selected = set(mesh.sync_ops)
    if len(selected) != len(mesh.sync_ops):
        raise ValueError('Duplicate synchronization operation')
    domains = {}
    found = set()
    for job in jobs:
        if job['op'] not in selected:
            continue
        if job['kind'] != 'hccl' or job['collective'] == 'p2p':
            raise ValueError('Only explicit external collectives can rendezvous')
        found.add(job['op'])
        group = job['group']
        if group in domains:
            continue
        offsets = {r ^ base for r in graph.groups[group]}
        # A subgroup of XOR has a binary basis of log2(size) vectors.
        basis = {}
        for v in offsets:
            while v and v.bit_length() in basis:
                v ^= basis[v.bit_length()]
            if v:
                basis[v.bit_length()] = v
        if len(offsets) != 1 << len(basis):
            raise ValueError(f'Group {group} is not an XOR subgroup')
        projection = {x & mesh.mask for x in offsets}
        if len(projection) < 2:
            raise ValueError(f'Synchronized group {group} does not span rank classes')
        domains[group] = {r: min(r ^ x for x in projection) for r in ranks}
    if selected - found:
        raise ValueError(f'Unknown synchronization operation: {sorted(selected - found)}')
    changes = {}
    local = {j['recipe'] for j in jobs if j['kind'] == 'compute'}
    for variant in mesh.variants:
        r = variant.rank
        if r not in ranks[1:] or r in changes:
            raise ValueError('Select distinct non-primary rank classes for recipe changes')
        if variant.replace.keys() - local or any(
            not hasattr(graph.recipes.get(v), 'parts') for v in variant.replace.values()
        ):
            raise ValueError('Rank variants may replace only existing local compute recipes')
        changes[r] = variant.replace
    return ranks, domains, changes


def expand_ranks(compiler, jobs, capacities):
    """Materialize only distinct representatives. Do not share endpoint caps."""
    mesh = compiler.schedule.ranks
    if compiler.study.su_size & (compiler.study.su_size - 1):
        raise ValueError('Rank compression requires a power-of-two SU size')
    ranks, domains, changes = rank_domains(mesh, compiler.graph, jobs)
    all_jobs, all_caps = [], capacities.copy()
    sync = set(mesh.sync_ops)
    templates = {}
    used_legs = 0
    for rank in ranks:
        offset = len(all_jobs)
        prefix = f'peer{rank}/' if offset else ''
        names = {k: prefix + k for k in capacities}
        witnesses = {}
        members = {}
        for name, group in compiler.graph.groups.items():
            members[name] = [x ^ compiler.graph.rank ^ rank for x in group]
            if name in domains:
                choices = {}
                for peer in members[name]:
                    cls = (peer & mesh.mask) | (rank & ~mesh.mask)
                    choices.setdefault(cls, peer)
                choices[rank] = rank
                witnesses[name] = choices
        if offset:
            if any(x['stream'].startswith(prefix) for x in jobs) or capacities.keys() & set(names.values()):
                raise ValueError(f'Reserved peer prefix {prefix} already used')
            all_caps.update({names[k]: v for k, v in capacities.items()})
        for original in jobs:
            j = dict(original, rank=rank)
            if 'group' in j:
                j['ranks'] = members[j['group']]
            if j['op'] in sync:
                j['cohort'] = f'{j["id"]}@{domains[j["group"]][rank]}'
                j['witnesses'] = witnesses[j['group']]
            if offset:
                j.update(
                    id=offset + j['id'],
                    stream=prefix + j['stream'],
                    resource_prefix=prefix,
                    deps=[i + offset for i in j['deps']],
                )
                if 'signals' in j:
                    j['signals'] = [(i + offset, edge, delay) for i, edge, delay in j['signals']]
                if 'fifo_after' in j:
                    j['fifo_after'] += offset
                if 'release_event' in j:
                    j['release_event'] += offset
                key = changes.get(rank, {}).get(j['recipe'])
                if key:
                    if key not in templates:
                        (templates[key],) = compiler._compute(key, compiler.graph.recipes[key])
                    j.pop('phase_delays_s', None)
                    j.update(templates[key], recipe=key)
                j['legs'] = [dict(x, work={names[k]: v for k, v in x['work'].items()}) for x in j['legs']]
            used_legs += len(j['legs'])
            if used_legs > mesh.max_legs:
                raise ValueError('Rank variants exceed max_legs')
            all_jobs.append(j)
    return all_jobs, all_caps, ranks


def attach(config, graph, jobs, first, last, hz):
    """Append edges only. Never remove a data or ordered-after dependency."""
    selected = set(config.fifo_streams)
    if '*' in selected:
        selected = {n.stream for n in graph.nodes}
    missing = selected - {n.stream for n in graph.nodes}
    if missing:
        raise ValueError(f'Unknown FIFO streams: {sorted(missing)}')
    entries = (
        (i, graph.rank, n.stream)
        for n in graph.nodes
        if n.stream in selected
        for i in range(first[n.id], last[n.id] + 1)
    )
    for current, prior in stream_predecessors(entries):
        jobs[current]['fifo_after'] = prior
        if prior not in jobs[current]['deps']:
            jobs[current]['deps'].append(prior)

    def bucket(node, index):
        if node not in first or first[node] + index > last[node]:
            raise ValueError(f'Unknown node or bucket {node}/{index}')
        return first[node] + index

    signals = set()
    for edge in config.signals:
        src = bucket(edge.producer, edge.producer_bucket or 0)
        if edge.producer_bucket is None and edge.at == 'end':
            src = last[edge.producer]
        dst = bucket(edge.consumer, edge.consumer_bucket)
        key = src, dst, edge.at
        if src == dst or key in signals:
            raise ValueError('Self or duplicate signal')
        signals.add(key)
        jobs[dst].setdefault('signals', []).append((src, edge.at, edge.notify_cycles / hz))
    attach_queues(config, jobs, first, last)


def audit_schedule(events, rank):
    """Re-solve each launch and finish, including the actual stream arbitration.

    Split each call into a zero-time admission and its contended body so a
    start notification can release other streams even before rendezvous.
    Explicit signal vertices carry the notification cost once. Each body
    has its own lane as FIFO edges are already explicit on the admissions.
    """
    by_id = {e['id']: e for e in events}
    ordered = sorted(events, key=lambda e: (e['start_s'], e['end_s'], e['id']))
    prior = dict(stream_predecessors((e['id'], e.get('rank', rank), e['stream']) for e in ordered))
    ops = []
    for e in events:
        i = e['id']
        local = e.get('rank', rank)
        admission, body = f'a{i}', f'b{i}'
        parents = list(dict.fromkeys([*e['deps'], *([prior[i]] if i in prior else [])]))
        deps = [f'b{p}' for p in parents]
        for j, (producer, edge, seconds) in enumerate(e.get('signals', ())):
            src = ('a' if edge == 'start' else 'b') + str(producer)
            key = f's{i}.{j}'
            ops.append(Operation(key, local, key, 'notify', 'wait', seconds, (src,)))
            deps.append(key)
        ops.append(Operation(admission, local, admission, e['op'], 'wait', 0.0, tuple(deps)))
        kind = 'compute' if e['kind'] == 'compute' else 'communication'
        cohort = e.get('cohort')
        duration = e['end_s'] - e.get('body_start_s', e['start_s'])
        if 'control_s' in e:
            ready, command = f'r{i}', f'c{i}'
            ops.append(Operation(ready, local, ready, e['op'], kind, 0.0, (admission,), cohort))
            after = e['controller_after']
            parents = (ready,) if after is None else (ready, f'c{after}')
            ops.append(Operation(command, local, command, 'control', 'wait', e['control_s'], parents))
            duration = e['end_s'] - e['control_end_s']
            admission, cohort = command, None
        ops.append(Operation(body, local, body, e['op'], kind, duration, (admission,), cohort))
    result = schedule(ops)
    residual = 0.0
    for i, e in by_id.items():
        finish = result.events[f'b{i}']
        row = result.events.get(f'r{i}', finish)
        if 'control_s' in e:
            residual = max(residual, abs(finish['start'] - e['control_end_s']))
        residual = max(
            residual,
            abs(row['start'] - e['start_s']),
            abs(row['service_start'] - e.get('body_start_s', e['start_s'])),
            abs(finish['end'] - e['end_s']),
        )
    if residual > 1e-11 or not isclose(result.step, max(e['end_s'] for e in events), abs_tol=1e-11):
        raise ArithmeticError(f'MGraph DAG clock mismatch: {residual:g} s')
    path = []
    for row in result.critical_path:
        # Omit zero-cost admissions, preserving cross-rank and signal causes.
        if row['id'][0] == 'a':
            continue
        idx = int(row['id'][1:].split('.')[0])
        event = by_id[idx]
        path.append(
            dict(
                vertex=row['id'],
                event=idx,
                node=event['node'],
                bucket=event['bucket'],
                phase=event['phase'],
                layer=event['layer'],
                rank=row['rank'],
                arrival_rank=row['arrival_rank'],
                op=row['op'],
                kind=row['kind'],
                arrival_id=row['arrival_id'],
                blocker_id=row['blocker_id'],
                service_s=row['service'],
                end_s=row['end'],
            )
        )
    return path, residual
