"""Derive compute geometry and communication from the same untimed load.

This pass runs once, before graph compilation. Its result is a normal graph
and a normal schedule that can be submitted again without this load file.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from math import fsum, isclose
from typing import Literal

from pydantic import Field, model_validator

from .config import Source, Spec
from .fidelity_kernels import Count, Label, Nonnegative
from .fidelity_offload import HostLinks, IOPlan
from .fidelity_ranks import RankVariant, _partition


class Packing(Spec):
    ranks: list[Nonnegative] = Field(min_length=1)
    nodes: list[Nonnegative] = Field(min_length=1)
    lengths: list[Count] = Field(min_length=1)
    # Optional communicator whose ranks must share the same packed context.
    cp_group: Label | None = None


class Exchange(Spec):
    nodes: list[Nonnegative] = Field(min_length=1)
    direction: Literal['to_experts', 'to_sources']
    bytes_per_row: Count


class ExpertFlow(Spec):
    group: Label
    top_k: Count
    tokens: list[Count] = Field(min_length=2)
    # Source-group index x global expert. Local selections are included.
    assignments: list[list[Nonnegative]] = Field(min_length=2)
    owners: list[Nonnegative] | None = None
    compute: list[Nonnegative] = Field(min_length=1)
    exchanges: list[Exchange] = Field(min_length=1)

    @model_validator(mode='after')
    def valid(self):
        size = len(self.tokens)
        width = len(self.assignments[0])
        if len(self.assignments) != size or width < self.top_k:
            raise ValueError('Expected one routing row per source and at least top_k experts')
        for t, row in zip(self.tokens, self.assignments, strict=True):
            if len(row) != width or sum(row) != t * self.top_k or max(row) > t:
                raise ValueError(
                    'Expected distinct expert selections totaling tokens times top_k per source'
                )
        if self.owners is None:
            if width % size:
                raise ValueError('Uneven expert ownership needs explicit owners')
        elif len(self.owners) != width or set(self.owners) != set(range(size)):
            raise ValueError('Every expert needs an owner, every member needs a local expert')
        return self


class Activation(Spec):
    name: Label
    producer: Nonnegative
    consumer: Nonnegative
    restore_after: Nonnegative
    size: Count
    save_stream: Label = 'activation.d2h'
    restore_stream: Label = 'activation.h2d'


class WorkloadPlan(Spec):
    source: Source
    packing: list[Packing] = Field(default_factory=list)
    expert_flows: list[ExpertFlow] = Field(default_factory=list)
    host_links: HostLinks | None = None
    activations: list[Activation] = Field(default_factory=list)

    @model_validator(mode='after')
    def populated(self):
        if not (self.packing or self.expert_flows or self.activations):
            raise ValueError('Empty training load')
        if bool(self.host_links) != bool(self.activations):
            raise ValueError('Specify both activation lifetimes and host link rates')
        if len({x.name for x in self.activations}) != len(self.activations):
            raise ValueError('Duplicate activation buffer name')
        return self


def _counts(flow):
    size = len(flow.tokens)
    owners = flow.owners or [i * size // len(flow.assignments[0]) for i in range(len(flow.assignments[0]))]
    matrix = [[0] * size for _ in range(size)]
    local = [[] for _ in range(size)]
    for idx, dest in enumerate(owners):
        total = 0
        for src, row in enumerate(flow.assignments):
            matrix[src][dest] += row[idx]
            total += row[idx]
        local[dest].append(total)
    if sum(map(sum, local)) != sum(flow.tokens) * flow.top_k:
        raise ArithmeticError('Routed expert rows do not reconcile')
    for dest, counts in enumerate(local):
        if sum(counts) != sum(row[dest] for row in matrix):
            raise ArithmeticError('Dispatch receives disagree with grouped expert rows')
    return matrix, local


def materialize(graph, schedule, plan: WorkloadPlan):
    """Return validated copies. Refuse ambiguous per-layer ownership changes."""
    from .fidelity_board import BoardPlacement
    from .fidelity_dag import Compute, Graph, Node, Part, Work
    from .fidelity_dag_schedule import DagSchedule
    from .fidelity_physical import PhysicalCollective

    g = graph.model_copy(deep=True)
    s = schedule.model_copy(deep=True)
    s.workload = None
    mesh = s.ranks
    if (plan.expert_flows or plan.packing) and (mesh is None or mesh.mode == 'mask'):
        raise ValueError('Rank-specific loads require adaptive or full rank mode')
    if plan.expert_flows and (not s.physical or mesh.mode != 'full'):
        raise ValueError('Asymmetric dispatch matrices require full physical mode')
    lookup = {n.id: n for n in g.nodes}
    order = {n.id: i for i, n in enumerate(g.nodes)}
    variants = {x.rank: x for x in mesh.variants} if mesh else {}
    record = dict(source=plan.source.model_dump(mode='json'), packing=[], expert_flows=[], activations=[])
    assigned = set()
    pending = {}
    aliases = {}
    original_recipe = {k: n.recipe for k, n in lookup.items()}
    op_count = Counter(n.op for n in g.nodes)

    def get(node):
        if node not in lookup:
            raise ValueError(f'Unknown workload node {node}')
        return lookup[node]

    def put(recipe):
        tag = recipe.model_dump_json()
        if tag not in aliases:
            name = f'load_{len(aliases)}'
            while name in g.recipes:
                name += '_'
            g.recipes[name] = recipe
            aliases[tag] = name
        return aliases[tag]

    def replace(rank, node, kind, field, values):
        n = get(node)
        if rank >= g.cards or (rank, node) in assigned:
            raise ValueError('Unknown rank or duplicate load override')
        v = variants.get(rank)
        if v and (node in v.by_node or n.recipe in v.replace):
            raise ValueError('Workload overlaps an existing rank variant')
        assigned.add((rank, node))
        r = g.recipes[original_recipe[node]].model_copy(deep=True)
        if not isinstance(r, Compute):
            raise ValueError('Expected a compute recipe for a rank-local change')
        for parts in [r.parts] + ([r.refined] if r.refined else []):
            hits = [p for p in parts if p.kernel.kind == kind]
            if len(hits) != 1:
                raise ValueError(f'Expected one {kind} kernel in each selected chain')
            k = hits[0].kernel
            if field == 'lengths' and sum(values) != sum(k.lengths):
                raise ValueError('Changing packed lengths cannot change the token budget')
            if field == 'rows' and len(values) != len(k.rows):
                raise ValueError('Local expert width differs from the declared kernel')
            setattr(k, field, list(values))
        if field == 'rows':
            r.empty_expert_group = not any(values)
        pending[rank, node] = put(r)

    for change in plan.packing:
        if change.cp_group:
            if change.cp_group not in g.groups:
                raise ValueError('Unknown CP communicator')
            teams, _ = _partition(mesh, g, change.cp_group)
            selected = set(change.ranks)
            if any(selected.intersection(team) and not selected.issuperset(team) for team in teams):
                raise ValueError('All ranks in a CP group must share the packed context')
        for node in change.nodes:
            for rank in change.ranks:
                replace(rank, node, 'flash', 'lengths', change.lengths)
        record['packing'].append(
            dict(
                nodes=change.nodes,
                ranks=change.ranks,
                tokens=sum(change.lengths),
                documents=len(change.lengths),
                causal_pairs=sum(m * (m + 1) // 2 for m in change.lengths),
            )
        )
    used_transfers = set()
    for flow in plan.expert_flows:
        if flow.group not in g.groups or len(g.groups[flow.group]) != len(flow.tokens):
            raise ValueError('Expert load and existing communicator must have equal width')
        teams, _ = _partition(mesh, g, flow.group)
        matrix, local = _counts(flow)
        fractions = defaultdict(list)
        for node in flow.compute:
            r = g.recipes[get(node).recipe]
            if not isinstance(r, Compute):
                raise ValueError('Expected a local expert computation')
            match = [p for p in r.parts if p.kernel.kind == 'megamoe']
            if len(match) != 1:
                raise ValueError('Expected a single grouped MoE kernel')
            part = match[0]
            fractions[part.kernel.phase].append(part.repeat * part.fraction)
            for team in teams:
                for i, rank in enumerate(team):
                    replace(rank, node, 'megamoe', 'rows', local[i])
        if any(not isclose(fsum(costs), 1.0) for costs in fractions.values()):
            raise ValueError('All chunks of a routed expert phase must sum to one')
        transfers = []
        for ex in flow.exchanges:
            buckets = []
            for idx in ex.nodes:
                n = get(idx)
                r = g.recipes[n.recipe]
                if (
                    getattr(r, 'kind', None) != 'alltoallv'
                    or r.group != flow.group
                    or idx in used_transfers
                ):
                    raise ValueError('Expected a unique AllToAllV node in the selected expert group')
                used_transfers.add(idx)
                buckets.extend([idx] * len(r.buckets))
            rows = matrix if ex.direction == 'to_experts' else list(zip(*matrix))
            per_node = defaultdict(list)
            total = 0
            count = len(buckets)
            for part, idx in enumerate(buckets):
                traffic = [
                    [
                        0
                        if src == dst
                        else ((part + 1) * x // count - part * x // count) * ex.bytes_per_row
                        for dst, x in enumerate(row)
                    ]
                    for src, row in enumerate(rows)
                ]
                if not sum(map(sum, traffic)):
                    raise ValueError('Empty network chunk; coalesce or omit local-only exchanges')
                total += sum(map(sum, traffic))
                per_node[idx].append(traffic)
            remote = sum(sum(row) - row[i] for i, row in enumerate(matrix))
            if total != remote * ex.bytes_per_row:
                raise ArithmeticError('Token dispatch lost rows at a chunk boundary')
            for idx, matrices in per_node.items():
                n = get(idx)
                r = g.recipes[n.recipe]
                target = s.physical.collectives.get(n.op, PhysicalCollective(algorithm='direct'))
                if target.matrices or r.peer_bytes or r.matrix_bytes:
                    raise ValueError('A routing matrix has already been specified for the operation')
                n.recipe = put(
                    r.model_copy(
                        update=dict(
                            matrix_bytes=matrices,
                            buckets=[sum(map(sum, m)) / len(flow.tokens) for m in matrices],
                        )
                    )
                )
            transfers.append(
                dict(
                    nodes=ex.nodes,
                    direction=ex.direction,
                    bytes_per_row=ex.bytes_per_row,
                    sent_bytes_per_group=total,
                    remote_rows_per_group=remote,
                )
            )
        record['expert_flows'].append(
            dict(
                group=flow.group,
                teams=teams,
                assigned_rows=sum(map(sum, matrix)),
                local_rows=sum(row[i] for i, row in enumerate(matrix)),
                matrix_rows=matrix,
                expert_rows=local,
                empty_experts=sum(x == 0 for counts in local for x in counts),
                transfers=transfers,
            )
        )

    # A primary-only override must not silently modify the other ranks.
    for idx in sorted({idx for _, idx in pending}):
        primary = pending.get((g.rank, idx), original_recipe[idx])
        get(idx).recipe = primary
        for rank in range(g.cards):
            if rank == g.rank:
                continue
            v = variants.get(rank)
            if v and (idx in v.by_node or original_recipe[idx] in v.replace):
                if primary != original_recipe[idx]:
                    raise ValueError(
                        'Changing the primary recipe would rebind a pre-existing rank override'
                    )
                continue
            actual = pending.get((rank, idx), original_recipe[idx])
            if actual != primary:
                if v is None:
                    variants[rank] = RankVariant(rank=rank, by_node={idx: actual})
                else:
                    v.by_node[idx] = actual
    if mesh:
        mesh.variants = [variants[r] for r in sorted(variants)]

    if plan.activations:
        if s.io:
            raise ValueError('Already configured host I/O')
        after = defaultdict(list)
        copies = []
        serial = max(lookup)
        for a in plan.activations:
            producer, trigger, consumer = map(get, (a.producer, a.restore_after, a.consumer))
            if not (order[producer.id] <= order[trigger.id] < order[consumer.id]):
                raise ValueError('Expected save, prefetch, consume order for activation offload')
            pair = []
            for tag, source, stream in [
                ('d2h', producer, a.save_stream),
                ('h2d', trigger, a.restore_stream),
            ]:
                serial += 1
                op = f'{a.name}.{tag}'
                if op in op_count:
                    raise ValueError('Host copy name collides with an existing operation')
                dma = Work(
                    operations=0,
                    read_bytes=a.size if tag == 'd2h' else 0,
                    write_bytes=a.size if tag == 'h2d' else 0,
                )
                key = put(Compute(parts=[Part(name=op, kernel=dma)]))
                added = Node(
                    id=serial,
                    op=op,
                    recipe=key,
                    phase=source.phase,
                    layer=source.layer,
                    stream=stream,
                    deps=[source.id, *pair],
                )
                after[source.id].append(added)
                if s.board:
                    s.board.operations.setdefault(op, BoardPlacement(path='sdma'))
                copies.append(dict(node=serial, direction=tag, buffer=a.name, size=a.size))
                pair.append(serial)
            consumer.deps.append(pair[-1])
            record['activations'].append(
                dict(
                    name=a.name,
                    save=pair[0],
                    restore=pair[1],
                    producer=producer.id,
                    consumer=consumer.id,
                    bytes=a.size,
                )
            )
        g.nodes = [x for n in g.nodes for x in (n, *after[n.id])]
        if s.host and s.host.order:
            s.host.order = [idx for node in s.host.order for idx in (node, *(x.id for x in after[node]))]
        s.io = IOPlan(**plan.host_links.model_dump(), copies=copies)
    return Graph.model_validate(g.model_dump()), DagSchedule.model_validate(s.model_dump()), record
