"""Structural PanGu 200B-VL adapter. No wall times or fitted rates are inputs."""

from __future__ import annotations

from collections import Counter

from supernode_sim.fidelity_dag import Compute, Graph
from supernode_sim.fidelity_kernels import Gemm
from supernode_sim.fidelity_training_ops import engram_parts, head_parts, mhc_parts, router_parts


def apply_local(graph: Graph, new: bool, *, router_only: bool = False) -> Graph:
    """Install refined recipes, retaining the graph's original coarse parts.

    The first four chunks of each microbatch share a gathered weight but
    occupy distinct activation rows. The graph reduces its dW at each
    microbatch boundary, so the next chunk sequence starts a fresh sum.
    """
    if router_only:
        ops = {"router"} if new else {"Router 统计与 TopK"}
    else:
        ops = (
            {"mhc_norm", "engram", "lm_head"}
            if new
            else {"mHC 与归一化", "Engram 门控", "输出投影与分块损失", "输出头局部反传"}
        )
    # Use the logical projection height of the same microbatch. The four
    # CP4 samples have different row counts. CP8 uses padded local rows.
    rows = {}
    for n in graph.nodes:
        if n.op not in ("Router", "router"):
            continue
        for p in graph.recipes[n.recipe].parts:
            k = p.kernel
            if isinstance(k, Gemm) and k.phase in ("forward", "dgrad"):
                if rows.setdefault(n.phase, k.m) != k.m:
                    raise ValueError(f"Inconsistent router rows in {n.phase}")

    seen = {}
    chunks = Counter()
    for n in graph.nodes:
        if n.op not in ops or (n.op == "mhc_norm" and n.layer == 40):
            continue
        rec = graph.recipes[n.recipe]
        if not isinstance(rec, Compute):
            raise ValueError(f"Expected a Compute recipe for {n.op}")
        matrices = [p for p in rec.parts if isinstance(p.kernel, Gemm)]
        backward = n.phase.startswith("B")
        has_dw = n.op in ("输出头局部反传", "lm_head")
        accumulate = has_dw and chunks[n.phase] > 0
        if has_dw:
            chunks[n.phase] += 1
        key = n.recipe, n.op, backward, rows.get(n.phase), accumulate
        if key not in seen:
            if router_only:
                parts = router_parts(
                    rows[n.phase], 3584, 256, 8, backward=backward, projections=matrices if new else None
                )
            elif n.op in ("mhc_norm", "mHC 与归一化"):
                parts = mhc_parts(rows[n.phase], 3584, streams=4, iterations=20, backward=backward)
            elif n.op in ("engram", "Engram 门控"):
                parts = engram_parts(
                    matrices, streams=4, heads=24, table_rows=3_900_486, table_bytes=1 if new else 2
                )
            else:
                parts = head_parts(matrices, accumulate=accumulate, softcap=new)
            if matrices != [p for p in parts if isinstance(p.kernel, Gemm)]:
                raise ValueError(f"Projection identity changed for {n.op}")
            # Create an alias only for a genuinely different recipe, such as
            # a later output chunk with accumulation or forward/backward TopK.
            name = f"local_{n.recipe}_{int(backward)}_{int(accumulate)}"
            data = Compute(parts=rec.parts, refined=parts)
            if name in graph.recipes and graph.recipes[name] != data:
                raise ValueError(f"Recipe key collision: {name}")
            graph.recipes[name] = data
            seen[key] = name
        n.recipe = seen[key]
    return graph
