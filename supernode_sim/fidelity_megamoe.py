"""Build one untimed MegaMoE invocation for the standard training DAG solver.

This is a balanced EP endpoint. Expert rows can be skewed locally but total
incoming rows equal outgoing rows. Payloads are per-rank sends excluding
self, before wire overhead. A backward call uses the gradient payloads
supplied for that call and visits Combine before Dispatch.
"""
from __future__ import annotations

from typing import Literal

from pydantic import Field

from .config import Source, Spec
from .fidelity_dag import Compute, Graph, Node, Part, Transfer, Work
from .fidelity_dag_schedule import DagSchedule
from .fidelity_kernels import Count, Label, MegaMoE, Nonnegative, Precision, Rate
from .fidelity_ports import PortModel


class _Controller(Spec):
    clock_hz: Rate
    cycles_per_command: Count
    engines: Count = Field(le=128)


class MegaMoEInvocation(Spec):
    source: Source
    model: Label
    cards: Count
    rank: Nonnegative
    ep_group: list[Nonnegative] = Field(min_length=2)
    phase: Literal['forward', 'backward']
    tokens: Count
    expert_rows: list[Nonnegative] = Field(min_length=1, max_length=65536)
    hidden: Count | None = None
    intermediate: Count | None = None
    shared_experts: Nonnegative | None = Field(default=None, le=65536)
    shared_dtype: Precision = 'bf16'
    routed_dtype: Precision = 'fp8'
    chunks: Count = Field(le=65536)
    dispatch_bytes: Count
    combine_bytes: Count
    scatter: Literal['materialized', 'direct'] = 'materialized'
    control: _Controller


def build_megamoe(study, raw, *, reference=False):
    """Return an independent study, graph, ports and schedule; do not time them.

    Both modes keep identical row counts, payloads, staging and DAG edges.
    The reference uses single panels, SDMA and no on-device descriptor cost.
    """
    cfg = MegaMoEInvocation.model_validate(raw)
    if not study.ascend or not study.operator_model:
        raise ValueError('MegaMoE requires an Ascend profile and operator_model')
    if cfg.model not in study.models or cfg.cards not in study.cards:
        raise ValueError('Select a model and card count from the study')
    model = study.models[cfg.model]
    if len(cfg.ep_group) != study.ep or len(cfg.expert_rows) * study.ep != model.experts:
        raise ValueError('EP members and local expert count must match the study')
    rows = cfg.tokens * model.top_k
    if model.top_k > model.experts or sum(cfg.expert_rows) != rows:
        raise ValueError('Balanced EP requires sum(expert_rows) = tokens * top_k')
    if cfg.chunks > min(rows, cfg.dispatch_bytes, cfg.combine_bytes):
        raise ValueError('Each chunk needs routed work and positive payloads in both directions')
    # The shared kernel is also the admission gate for this DAG. Never
    # turn an explicitly routed-only invocation into nonzero shared work.
    shared = model.shared if cfg.shared_experts is None else cfg.shared_experts
    if not model.shared or not shared:
        raise ValueError('MegaMoE requires a shared expert entry for admission')
    if shared > 65536:
        raise ValueError('Too many shared experts')
    hidden = cfg.hidden or model.hidden
    intermediate = cfg.intermediate or model.intermediate
    study = study.model_copy(deep=True)
    options = study.operator_model
    options.fused_policy = 'staged'
    options.moe.projection_policy = 'dataflow'
    options.moe.panel_policy = 'tile' if reference else 'paired'

    # The BF16 staging tensor is distinct from EP's own packed send and
    # receive buffers. Direct packing keeps row indices and AIV operations.
    elements = rows * hidden
    staged = 2 * elements if cfg.scatter == 'materialized' else 0
    scatter = Work(operations=elements, read_bytes=4 * rows + staged, write_bytes=staged)

    def experts(name, dtype, counts, fraction):
        op = MegaMoE(hidden=hidden, intermediate=intermediate, rows=counts, dtype=dtype, phase=cfg.phase)
        return Compute(parts=[Part(name=name, kernel=op, fraction=fraction)])

    recipes = {
        'scatter': Compute(parts=[Part(name='scatter', kernel=scatter)]),
        'shared': experts('shared', cfg.shared_dtype, [cfg.tokens] * shared, 1.0),
        # Split the service of the entire grouped kernel, including its
        # weight traffic, rather than pricing a new set of weights per chunk.
        'routed': experts('routed', cfg.routed_dtype, cfg.expert_rows, 1 / cfg.chunks),
    }
    nodes = []

    def add(op, stream, deps, recipe=None):
        index = len(nodes)
        nodes.append(Node(id=index, op=op, recipe=recipe or op, phase=cfg.phase,
                          layer=0, stream=stream, deps=deps))
        return index

    def exchange(op, i, predecessor):
        payload = cfg.dispatch_bytes if op == 'dispatch' else cfg.combine_bytes
        size, remainder = divmod(payload, cfg.chunks)
        size += int(i < remainder)
        key = f'{op}_{size}'
        if key not in recipes:
            recipes[key] = Transfer(kind='alltoallv', group='ep', buckets=[size], fused=True,
                                    algorithm='direct')
        return add(op, 'ep', [predecessor], key)

    first, last = ('dispatch', 'combine') if cfg.phase == 'forward' else ('combine', 'dispatch')
    ready = add('scatter', 'aiv', [])
    compute = add('shared', 'expert', [ready])
    # Dispatch i+1 may start before routed i ends. The common EP stream
    # admits only ready work, without a FIFO edge from Combine i to Dispatch i+1.
    for i in range(cfg.chunks):
        ready = exchange(first, i, ready)
        compute = add('routed', 'expert', [ready, compute])
        exchange(last, i, compute)
    graph = Graph(source=cfg.source, rank=cfg.rank, cards=cfg.cards, positions=cfg.tokens,
                  groups={'ep': cfg.ep_group}, recipes=recipes, nodes=nodes)
    ports = PortModel(routes={op: dict(family=op) for op in ('dispatch', 'combine')})
    schedule = DagSchedule(
        source=cfg.source,
        board=dict(ep=dict(path='sdma' if reference else 'mte')),
        control=None if reference else dict(**cfg.control.model_dump(), rules=[]),
        moe_dispatch=None if reference else dict(entry_op='shared', routed_ops=['routed']),
    )
    return study, graph, ports, schedule
