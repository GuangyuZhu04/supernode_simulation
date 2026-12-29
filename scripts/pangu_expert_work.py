"""Optional direct AIV packing for the historical PanGu training graph.

Assume Scatter produces the input of the fused EP exchange on chip. The
existing EP blocks own the payload reads, writes and network traffic. Only
the extra BF16 staging tensor disappears. Keep the scatter arithmetic and
one int32 destination index per routed row on the preparation side.
"""

from collections import Counter

from scripts.pangu_layout_work import _HIDDEN, _TOPK
from supernode_sim.fidelity_dag import Compute, Graph, Transfer, Work
from supernode_sim.fidelity_kernels import Auxiliary


def fuse_scatter(graph: Graph) -> dict[str, int]:
    """Refine active Scatter recipes in place and report per-rank work.

    Requires the layout adapter's explicit read/write/index byte ledger and
    a direct handoff to the same layer's fused exchange. Do not infer fusion
    from an operator name alone or touch unrelated graph consumers.
    """
    consumers = set()
    for n in graph.nodes:
        r = graph.recipes[n.recipe]
        if isinstance(r, Transfer) and r.kind == 'alltoallv' and r.fused:
            consumers.update((n.iteration, n.phase, n.layer, dep) for dep in n.deps)
    calls = Counter()
    for n in graph.nodes:
        if n.op == '专家 Scatter':
            if (n.iteration, n.phase, n.layer, n.id) not in consumers:
                raise ValueError('Scatter needs a direct fused EP consumer in its layer')
            calls[n.recipe] += 1
    if not calls or any(n.recipe in calls and n.op != '专家 Scatter' for n in graph.nodes):
        raise ValueError('Expected dedicated historical expert Scatter recipes')

    replacements = {}
    saved = indices = operations = 0
    for key, count in calls.items():
        recipe = graph.recipes[key]
        if not isinstance(recipe, Compute) or not recipe.refined:
            raise ValueError('Expected a refined Scatter recipe')
        parts = list(recipe.refined)
        positions = [i for i, p in enumerate(parts) if p.kernel.kind == 'scatter']
        if len(positions) != 1:
            raise ValueError('Expected exactly one materialized Scatter per recipe')
        pos = positions[0]
        part = parts[pos]
        k = part.kernel
        if not isinstance(k, Auxiliary) or k.dtype != 'bf16' or k.elements % (_HIDDEN * _TOPK):
            raise ValueError('Expected full BF16 activation rows')
        rows = k.elements // _HIDDEN
        if k.bytes_moved != 4 * (k.elements + rows):
            raise ValueError('Incompatible Scatter staging byte ledger')
        work = Work(operations=k.elements if k.operations is None else k.operations,
                    read_bytes=4 * rows, write_bytes=0)
        parts[pos] = part.model_copy(update={'kernel': work})
        replacements[key] = recipe.model_copy(update={'refined': parts})
        factor = part.repeat * part.fraction
        if not (rows * factor).is_integer() or not (work.operations * factor).is_integer():
            raise ValueError('Scatter parts must preserve whole rows and operations')
        saved += count * int(4 * k.elements * factor)
        indices += count * int(work.read_bytes * factor)
        operations += count * int(work.operations * factor)
    graph.recipes.update(replacements)
    return dict(nodes=sum(calls.values()), recipes=len(calls), saved_hbm_bytes=saved,
                index_bytes=indices, vector_ops=operations)
