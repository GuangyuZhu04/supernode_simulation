"""Unroll several updates into one device, host and network schedule.

Data for the next update can run ahead. A checkpoint here is a synchronous
copy to host memory. Persisting it to storage is outside this boundary.
"""

from __future__ import annotations
from collections import Counter, defaultdict
from copy import deepcopy
from math import ceil, floor, fsum, isclose
from typing import Literal

from pydantic import Field, model_validator

from .config import Source, Spec
from .fidelity_kernels import Count, Label, Nonnegative
from .fidelity_offload import HostLinks, IOPlan, Copy
from .fidelity_workload import WorkloadPlan, materialize
from .fidelity_ranks import RankVariant


class Update(Spec):
    name: Label
    input_bytes: Nonnegative = 0
    checkpoint_bytes: Nonnegative = 0
    workload: WorkloadPlan | None = None


class Iterations(Spec):
    source: Source
    updates: list[Update] = Field(min_length=1)
    input_lookahead: Literal[0, 1] = 0
    host_links: HostLinks | None = None
    max_nodes: Count = 100_000

    @model_validator(mode='after')
    def validate_updates(self):
        if len({x.name for x in self.updates}) != len(self.updates):
            raise ValueError('Each update needs its own name')
        if any(x.input_bytes or x.checkpoint_bytes for x in self.updates) and self.host_links is None:
            raise ValueError('Input and checkpoint copies require explicit host link budgets')
        return self


def unroll(graph, config, series: Iterations):
    """Resolve per-step loads first, then remap all device and host edges."""
    from .fidelity_dag import Graph, Node, Compute, Part, Work
    from .fidelity_dag_schedule import DagSchedule
    from .fidelity_board import BoardPlacement

    if len(graph.nodes) * len(series.updates) > series.max_nodes:
        raise ValueError('Series exceeds max_nodes before expansion')
    if any(n.iteration is not None for n in graph.nodes):
        raise ValueError('This graph is already unrolled')
    # materialize() takes its workload explicitly. Keep the full update list
    # out of its deep copy, especially when each update has a different load.
    base = config.model_copy(update={'workload': None, 'iterations': None})
    merged = base.model_copy(deep=True)
    merged.io = None
    merged.signals = []
    merged.prefetch = []
    merged.reductions = []
    merged.windows = []
    if merged.host:
        merged.host.hooks = []
        merged.host.order = None
    if merged.ranks:
        merged.ranks.variants = []
        merged.ranks.sync_nodes = []
    if merged.board:
        for pool in merged.board.residency:
            pool.tensors = []
    assignments = defaultdict(dict)
    recipes = {}
    aliases = {}
    nodes = []
    copies = []
    feeds = defaultdict(list)
    host_orders = []
    endpoints = []
    reports = []
    serial = 0
    links = series.host_links
    used = {n.op for n in graph.nodes}
    if used.intersection({'input.h2d', 'checkpoint.d2h'}):
        raise ValueError('Reserved series I/O name already in use')

    def intern(recipe):
        key = recipe.model_dump_json()
        if key not in aliases:
            label = f'series.{len(aliases)}'
            aliases[key] = label
            recipes[label] = recipe
        return aliases[key]

    def transfer(step, size, kind, deps):
        nonlocal serial
        direction = 'h2d' if kind == 'input' else 'd2h'
        op = f'{kind}.{direction}'
        recipe = intern(
            Compute(
                parts=[
                    Part(
                        name=op,
                        kernel=Work(
                            operations=0,
                            read_bytes=size if direction == 'd2h' else 0,
                            write_bytes=size if direction == 'h2d' else 0,
                        ),
                    )
                ]
            )
        )
        n = Node(id=serial, phase=kind, iteration=step.name, op=op, stream=op, recipe=recipe, deps=deps)
        copies.append(
            Copy(node=serial, buffer=f'{step.name}.{op}', direction=direction, size=size, purpose=kind)
        )
        if merged.board:
            merged.board.operations.setdefault(op, BoardPlacement(path='sdma'))
        serial += 1
        return n

    def resolve(requested):
        if requested is not None:
            g, s, profile = materialize(graph, base, requested)
        else:
            g, s, profile = graph, base, None
        names = {key: intern(rec) for key, rec in g.recipes.items()}
        # Structural IDs in this template are local to one update. Keep the
        # source order for overrides and detect sinks from explicit data edges.
        nonterminal = {p for node in g.nodes for p in node.deps}
        terminal = [n.id for n in g.nodes if n.id not in nonterminal]
        overrides = []
        if s.ranks:
            for v in s.ranks.variants:
                for n in g.nodes:
                    rep = v.by_node.get(n.id, v.replace.get(n.recipe))
                    if rep:
                        overrides.append((v.rank, n.id, names[rep]))
        return g, s, profile, names, terminal, overrides

    # Bound reuse to this unroll and at most two templates. Recompute the
    # actual IDs, stream edges, hooks and I/O dependencies for every update.
    common = previous_load = alternate = None
    for i, step in enumerate(series.updates):
        if step.workload is None or step.workload == config.workload:
            if common is None:
                common = resolve(config.workload)
            g, s, profile, names, terminal, overrides = common
        else:
            if step.workload != previous_load:
                alternate = resolve(step.workload)
                previous_load = step.workload
            g, s, profile, names, terminal, overrides = alternate
        prefix = f'{i}.'
        if merged.board:
            for name, place in s.board.operations.items():
                merged.board.operations.setdefault(name, place)
        ids = {n.id: serial + j for j, n in enumerate(g.nodes)}
        serial += len(g.nodes)
        if serial > series.max_nodes:
            raise ValueError('Series exceeds max_nodes after load resolution')

        def remap(values):
            return [ids[k] for k in values]

        previous = endpoints[-1] if endpoints else []
        entry = list(previous)
        if step.input_bytes:
            submit = max(0, i - series.input_lookahead)
            wait = endpoints[submit - 1] if submit else []
            copy = transfer(step, step.input_bytes, 'input', wait)
            feeds[submit].append(copy)
            entry.append(copy.id)
        sinks = remap(terminal)
        if not sinks:
            raise ValueError('Update has no terminal nodes')
        local = []
        for n in g.nodes:
            local.append(
                n.model_copy(
                    update=dict(
                        id=ids[n.id],
                        iteration=step.name,
                        recipe=names[n.recipe],
                        deps=remap(n.deps) if n.deps else entry.copy(),
                        ordered_after=remap(n.ordered_after),
                    )
                )
            )
        host_order = remap(s.host.order) if s.host and s.host.order else [n.id for n in local]
        if step.checkpoint_bytes:
            cp = transfer(step, step.checkpoint_bytes, 'checkpoint', sinks)
            local.append(cp)
            host_order.append(cp.id)
            sinks = [cp.id]
        endpoints.append(sinks)
        nodes.append(local)
        host_orders.append(host_order)
        for signal in s.signals:
            merged.signals.append(
                signal.model_copy(update=dict(producer=ids[signal.producer], consumer=ids[signal.consumer]))
            )
        if s.host:
            for hook in s.host.hooks:
                merged.host.hooks.append(
                    hook.model_copy(update=dict(producer=ids[hook.producer], consumer=ids[hook.consumer]))
                )
        if s.ranks:
            merged.ranks.sync_nodes.extend(remap(s.ranks.sync_nodes))
            for rank, node, recipe in overrides:
                assignments[rank][ids[node]] = recipe
        for window in s.windows:
            merged.windows.append(
                window.model_copy(update=dict(name=prefix + window.name, nodes=remap(window.nodes)))
            )
        for q in s.prefetch:
            a = q.model_copy(deep=True)
            a.name = prefix + q.name
            a.begin_after = remap(a.begin_after)
            for u in a.units:
                u.gather, u.consume, u.release = remap([u.gather, u.consume, u.release])
                for read in u.reads:
                    read.node = ids[read.node]
            merged.prefetch.append(a)
        for q in s.reductions:
            a = q.model_copy(deep=True)
            a.name = prefix + q.name
            a.drain_to = remap(a.drain_to)
            for u in a.units:
                u.reduce = ids[u.reduce]
                if u.ready:
                    u.ready = remap(u.ready)
                if u.contributions:
                    u.contributions = [remap(x) for x in u.contributions]
                if u.replica is not None:
                    u.replica = ids[u.replica]
                if u.continuation is not None:
                    u.continuation = ids[u.continuation]
            merged.reductions.append(a)
        if s.board:
            for old, dest in zip(s.board.residency, merged.board.residency, strict=True):
                for tensor in old.tensors:
                    a = tensor.model_copy(deep=True)
                    a.name = prefix + a.name
                    a.writer.node = ids[a.writer.node]
                    for r in a.readers:
                        r.node = ids[r.node]
                    dest.tensors.append(a)
        if s.io:
            budget = HostLinks.model_validate(s.io.model_dump(exclude={'copies'}))
            if links and links != budget:
                raise ValueError('All steps must share the same host link capacities')
            links = budget
            copies.extend(
                c.model_copy(update=dict(node=ids[c.node], buffer=prefix + c.buffer)) for c in s.io.copies
            )
        reports.append(
            dict(
                name=step.name,
                graph_nodes=len(g.nodes),
                input_bytes=step.input_bytes,
                checkpoint_bytes=step.checkpoint_bytes,
                workload=deepcopy(profile),
            )
        )
    if merged.ranks:
        merged.ranks.variants = [
            RankVariant(rank=r, by_node=value) for r, value in sorted(assignments.items())
        ]
    if copies:
        merged.io = IOPlan(**links.model_dump(), copies=copies)
    if merged.host:
        merged.host.order = [
            node for i, items in enumerate(host_orders) for node in [*[n.id for n in feeds[i]], *items]
        ]
    sequence = [node for i, items in enumerate(nodes) for node in [*feeds[i], *items]]
    if len(sequence) > series.max_nodes:
        raise ValueError('Series including host copies exceeds max_nodes')
    if merged.io and any(n.op in ('input.h2d', 'checkpoint.d2h') for n in sequence):
        if '*' not in merged.fifo_streams:
            for stream in ('input.h2d', 'checkpoint.d2h'):
                if stream not in merged.fifo_streams and any(n.stream == stream for n in sequence):
                    merged.fifo_streams.append(stream)
    combined = graph.model_copy(
        update=dict(nodes=sequence, recipes=recipes, positions=graph.positions * len(nodes))
    )
    return (
        Graph.model_validate(combined.model_dump()),
        DagSchedule.model_validate(merged.model_dump()),
        dict(
            source=series.source.model_dump(mode='json'),
            updates=reports,
            input_lookahead=series.input_lookahead,
        ),
    )


def iteration_stats(events):
    """Durations are differences of successive all-rank completion maxima."""
    finishes = defaultdict(dict)
    reads = Counter()
    writes = Counter()
    for e in events:
        step = e.get('iteration')
        if step is None:
            continue
        rank = e.get('rank', 0)
        if e.get('io_purpose') == 'input':
            reads[step] += e['io_bytes']
        elif e.get('io_purpose') == 'checkpoint':
            writes[step] += e['io_bytes']
        finish = finishes[step]
        finish[rank] = max(finish.get(rank, 0), e['end_s'])
    if not finishes:
        return None
    rows = []
    prior = 0.0
    for step, times in finishes.items():
        latest = max(times, key=times.get)
        end = times[latest]
        if end < prior:
            raise ArithmeticError('Nonmonotonic iteration clock')
        rows.append(
            dict(
                update=step,
                start_s=prior,
                end_s=end,
                elapsed_s=end - prior,
                last_rank=latest,
                finish_spread_s=end - min(times.values()),
                input_bytes=reads[step],
                checkpoint_bytes=writes[step],
            )
        )
        prior = end
    times = sorted(row['elapsed_s'] for row in rows)

    def quantile(ratio):
        x = (len(times) - 1) * ratio
        return times[floor(x)] + (x - floor(x)) * (times[ceil(x)] - times[floor(x)])

    if not isclose(fsum(times), max(e['end_s'] for e in events), abs_tol=1e-11):
        raise ArithmeticError('Iteration clocks do not cover the makespan')
    return dict(
        updates=rows,
        first_s=rows[0]['elapsed_s'],
        p50_s=quantile(0.5),
        p95_s=quantile(0.95),
        max_s=max(times),
        mean_s=fsum(times) / len(times),
    )
