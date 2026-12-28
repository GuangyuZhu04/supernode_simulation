"""Small structural interventions on the PanGu input graphs. No profiling times."""

from __future__ import annotations

from collections import defaultdict
from math import isclose, fsum

from supernode_sim.fidelity_dag import Compute, Node

BRANCHES = (
    'milestone',
    'lifecycle',
    'dispatch',
    'selected',
    'natural',
    'striped',
    'hierarchical',
    'vision',
    'offload',
    'distributed',
    'per_call',
    'visual_tree',
    'visual_xor',
)


def handoff_fabric(op, order, host_Bps=320e9):
    """Four assumed eight-card hosts, one SU, fixed installation across candidates."""
    algorithm = 'hierarchical' if order == 'hierarchical' else 'ring'
    perm = list(range(32)) if order != 'striped' else [i + 8 * j for i in range(8) for j in range(4)]
    return dict(
        source=dict(
            status='assumed',
            description='32 participants, four 8-card hosts in one SU. '
            'Group order and uplinks are counterfactual.',
        ),
        placement=[dict(rank=i, host=f'h{i // 8}', rack='cab0', plane='p0', su='su0') for i in range(32)],
        endpoint_Bps=160e9,
        host_Bps=host_Bps,
        intra_host_us=2.1,
        intra_rack_us=2.1,
        collectives={op: dict(algorithm=algorithm, order=perm)},
    )


def handoff(g, new):
    op = 'dense_rs' if new else '稠密 RS'
    nodes = [
        n
        for n in g.nodes
        if n.phase in (('B1',) if new else ('B1', 'B2', 'B3')) and n.layer == -1 and n.op == op
    ]
    if len(nodes) != (1 if new else 3) or any(
        len(g.groups[g.recipes[n.recipe].group]) != 32 for n in nodes
    ):
        raise ValueError('Expected a 32-way vocabulary RS at the microbatch boundary')
    return op, [n.id for n in nodes]


def physical_handoff(g, plan, new, variant):
    op, ids = handoff(g, new)
    plan['ranks']['sync_nodes'] = ids
    plan['windows'] = [dict(name='vocabulary', nodes=ids, fabric=handoff_fabric(op, variant))]
    return ids


def _split_layers(g, trigger):
    """Deaggregate exactly 24 repeats, including the matching recomputation.

    The single-use merger projections precede the layer gradients. A single
    block of ancillary memory traffic is distributed evenly over the layers.
    """
    by = {x.id: x for x in g.nodes}
    back = by[trigger.deps[0]]
    redo = by[back.deps[0]]
    if (back.op, redo.op) != ('ViT 与视觉合并', '视觉注意力与合并重算'):
        raise ValueError('The historical visual graph has changed')
    if [x.id for x in g.nodes if back.id in x.deps] != [trigger.id]:
        raise ValueError('A new direct consumer needs explicit gradient ordering')

    def split(n, tag):
        recipe = g.recipes[n.recipe]
        block = []
        merger = []
        for p in recipe.refined or recipe.parts:
            if p.kernel.kind == 'work':
                block.append(p.model_copy(update={'fraction': p.fraction / 24}))
            elif p.repeat == 1:
                merger.append(p)
            else:
                if p.repeat % 24:
                    raise ValueError('Visual work is not a multiple of 24 layers')
                block.append(p.model_copy(update={'repeat': p.repeat // 24}))
        g.recipes[tag + '.block'] = Compute(parts=block)
        g.recipes[tag + '.merger'] = Compute(parts=merger)
        n.recipe = tag + '.merger'

    split(redo, 'visual_redo')
    split(back, 'visual_grad')
    prev = back
    tail = []
    seq = max(by)
    for layer in reversed(range(24)):
        for original, name in [(redo, 'visual_redo.block'), (back, 'visual_grad.block')]:
            seq += 1
            x = Node(
                id=seq,
                recipe=name,
                op=original.op,
                stream=original.stream,
                phase=original.phase,
                layer=layer,
                deps=[prev.id],
            )
            tail.append(x)
            prev = x
    i = g.nodes.index(back) + 1
    g.nodes[i:i] = tail
    return [back.id] * 2 + [n.id for n in tail[1::2]] + [tail[-1].id] * 2


def visual_hooks(g, new):
    """Move each bucket to a producer hook, keep the final drain ID."""
    (aggregate,) = [n for n in g.nodes if n.op == ('vision_grad_ar' if new else '视觉梯度 AR')]
    recipe = g.recipes[aggregate.recipe]
    if new:
        ready = [n.id for n in g.nodes if n.phase == 'vision_backward' and n.op == 'vision_tp_ar']
    else:
        ready = _split_layers(g, aggregate)
    if len(ready) != len(recipe.buckets) or len(set(ready)) < 24:
        raise ValueError('Incorrect number of visual gradient producers')
    after = defaultdict(list)
    last = None
    nodes = []
    serial = max(n.id for n in g.nodes)
    for i, (src, amount) in enumerate(zip(ready, recipe.buckets, strict=True)):
        key = f'visual_bucket.{i}'
        if key in g.recipes:
            raise ValueError('Visual bucket ID collision')
        g.recipes[key] = recipe.model_copy(update={'buckets': [amount]})
        serial += 1
        idx = aggregate.id if i == len(ready) - 1 else serial
        n = aggregate.model_copy(
            update={'id': idx, 'recipe': key, 'deps': [src] + ([last] if last is not None else [])}
        )
        after[src].append(n)
        last = n.id
        nodes.append(n)
    g.nodes = [x for n in g.nodes if n.id != aggregate.id for x in [n, *after[n.id]]]
    if not isclose(fsum(g.recipes[n.recipe].buckets[0] for n in nodes), fsum(recipe.buckets)):
        raise ArithmeticError('Changed visual gradient volume')
    return len(ready)


def visual_offload(g, plan):
    """Assume one BF16 hidden buffer per ViT layer, no timing observations."""
    fwd = {n.layer: n for n in g.nodes if n.phase == 'vision_forward' and n.op == 'vision_blocks'}
    bwd = {n.layer: n for n in g.nodes if n.phase == 'vision_backward' and n.op == 'vision_blocks'}
    if set(fwd) != set(range(24)) or set(fwd) != set(bwd):
        raise ValueError('Expected a layer-resolved visual graph')
    (first,) = [n.id for n in g.nodes if n.op == 'vision_grad_scatter']
    ops = []
    for layer in range(24):
        shape = g.recipes[fwd[layer].recipe].parts[0].kernel
        if shape.kind != 'gemm' or shape.dtype != 'bf16':
            raise ValueError('Expected BF16 visual projection')
        ops.append(
            dict(
                name=f'vision.{layer}',
                producer=fwd[layer].id,
                consumer=bwd[layer].id,
                restore_after=first if layer == 23 else bwd[layer + 1].id,
                size=shape.m * shape.k * 2,
            )
        )
    plan['workload'] = dict(
        source=dict(
            status='assumed',
            description='One saved BF16 context per vision layer. '
            'Each representative has a dedicated host link budget in this sensitivity study.',
        ),
        host_links=dict(h2d_Bps=40e9, d2h_Bps=40e9, dram_Bps=80e9),
        activations=ops,
    )
    return sum(x['size'] for x in ops)


def visual_fabric(g, plan, new, stage):
    """Synthetic host hierarchy. No claim about the physical order of the training hosts."""
    op = 'vision_grad_ar' if new else '视觉梯度 AR'
    calls = [n.id for n in g.nodes if n.op == op]
    width = 32 if new else 256
    if new:
        # The visual group uses one rank per host.
        hosts = list(range(width))
    else:
        hosts = [i // 8 for i in range(width)]
    placement = [
        dict(rank=r, host=f'h{h}', rack=f'r{h // 8}', plane=f'p{h // 16}') for r, h in enumerate(hosts)
    ]
    cfg = dict(
        source=dict(
            status='assumed',
            description='Regular 32-host stress fixture. '
            'Four synthetic racks only; the actual cabinet mapping is not known.',
        ),
        placement=placement,
        endpoint_Bps=160e9,
        host_Bps=320e9,
        rack_Bps=1.28e12,
        plane_Bps=1.28e12,
        collectives={op: dict(algorithm='hierarchical' if stage == 'visual_tree' else 'recursive')},
    )
    if op not in plan['ranks']['sync_ops']:
        plan['ranks']['sync_ops'].append(op)
    plan['windows'] = [dict(name='vision_gradients', nodes=calls, fabric=cfg)]
    return calls
