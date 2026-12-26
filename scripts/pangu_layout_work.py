"""Optional packed MLA / routed-row traffic accounting for the historical PanGu graph.

This adapter uses the dimensions in the original HTML's F7/F36/F37 and
B7/B36/B37 samples. It consumes neither profile clocks nor measured service.
All views with a visible materialization are still charged a read and a write.
In particular, TensorMove and Transpose are not assumed to alias one another.
"""

from __future__ import annotations

from collections import defaultdict

from supernode_sim.fidelity_dag import Compute, Graph, Part, Work
from supernode_sim.fidelity_kernels import Auxiliary, Gemm


_MLA = {"MLA QKV", "MLA QKV 重算", "MLA 输出投影"}
_HEADS, _PLAIN, _ROPE, _VALUE = 64, 192, 64, 256
_HIDDEN, _TOPK = 3584, 8
_PACKED = _PLAIN + _VALUE
_STRIDED = 4096 * _HEADS * _PACKED - _PLAIN


def _move(name: str, elements: int, *, repeats: int = 1) -> Part:
    """The activation data type is BF16. Count actual selected elements."""
    return Part(
        name=name,
        repeat=repeats,
        kernel=Work(operations=0, read_bytes=2 * elements, write_bytes=2 * elements),
    )


def _scatter(part: Part) -> Part:
    k = part.kernel
    if not isinstance(k, Auxiliary) or k.kind != "scatter" or k.bytes_moved is not None:
        return part
    if k.dtype != "bf16" or k.elements % (_TOPK * _HIDDEN):
        raise ValueError("Expected whole BF16 rows in historical expert scatter")
    # One destination index per (token, selected expert), reused across
    # hidden columns. Retain one read and one write per activation element.
    routed_rows = k.elements // _HIDDEN
    return part.model_copy(
        update={"kernel": k.model_copy(update={"bytes_moved": 4 * k.elements + 4 * routed_rows})}
    )


def _refine(parts: list[Part], op: str, direction: str, modes: frozenset[str]) -> list[Part]:
    if op == "专家 Scatter":
        return [_scatter(p) for p in parts]
    if op not in _MLA or not modes:
        return parts
    first = next((p.kernel for p in parts if isinstance(p.kernel, Gemm)), None)
    if first is None or first.phase == "wgrad":
        return parts
    rows = first.m
    heads = rows * _HEADS
    sliding = "滑窗注意力" in modes
    global_attn = "全局注意力" in modes
    dual = sliding and global_attn
    gradient = direction == "B" and op == "MLA QKV"
    q_branch = first.n == _HEADS * (_PLAIN + _ROPE) and not gradient
    out = []
    for part in parts:
        k = part.kernel
        if not isinstance(k, Work) or k.unit != "vector" or part.fraction != 1.0:
            out.append(part)
            continue
        count = k.read_bytes // 2
        if part.name == "ReduceSum" and count in (heads * _ROPE, heads * _VALUE):
            # K rotary gradients reduce across heads to [rows,1,64];
            # CLA gate gradients across V channels to [rows,64,1].
            out.append(
                part.model_copy(update={"kernel": k.model_copy(update={"write_bytes": 4 * rows * 64})})
            )
            continue
        if k.operations or k.read_bytes != k.write_bytes or k.read_bytes % 2:
            out.append(part)
            continue
        if part.name == "AsStrided" and count == _STRIDED and global_attn:
            # The saved extent omits just the first 192 keys; it is the
            # backing span for V, not the number of selected values.
            out.append(_move("layout.gather_v", heads * _VALUE, repeats=part.repeat))
        elif part.name == "ConcatD" and count == heads * (_VALUE + _ROPE):
            # A flat 256-wide parent supplies only its 192 non-RoPE columns.
            out.append(_move("layout.concat_q", heads * (_PLAIN + _ROPE), repeats=part.repeat))
        elif part.name == "ConcatD" and count == heads * (_VALUE + _VALUE) and gradient:
            out.append(_move("layout.concat_dkv", heads * _PACKED, repeats=part.repeat))
        elif part.name == "分段复制" and count == heads * _PACKED:
            if op == "MLA 输出投影" or q_branch:
                # The slice at the SWA input supplies only V.
                out.append(_move("layout.swa_v", heads * _VALUE))
            else:
                # One K-nope slice for each expanded KV branch. On the
                # local branch assume the separate early slice supplies
                # the halo sent to its neighbor, not all local positions.
                out.append(_move("layout.slice_k", heads * _PLAIN, repeats=part.repeat))
                if sliding and (not dual or direction == "F"):
                    out.append(_move("layout.halo_v", min(127, rows) * _HEADS * _VALUE))
        elif part.name == "分段复制" and count == heads * _VALUE:
            # Q uses only its rotary suffix. In backward we also slice
            # one dK suffix per branch. Local-only B36 explicitly slices
            # the Q prefix too, unlike the flattened dQ concat in B7/B37.
            out.append(_move("layout.rope_suffix", heads * _ROPE, repeats=2 + int(dual) if gradient else 1))
            if gradient and not global_attn:
                out.append(_move("layout.q_prefix", heads * _PLAIN))
        elif part.name == "分段复制" and dual and count == rows * (512 + _ROPE) and part.repeat == 2:
            # The two low-rank slices partition [512 | 64] once.
            out.append(_move("layout.split_latent_kv", count))
        else:
            out.append(part)
    return out


def apply_layout(graph: Graph, new: bool) -> Graph:
    """Install an opt-in refinement on matching nodes and keep coarse parts intact."""
    if new:
        return graph
    groups = defaultdict(set)
    for n in graph.nodes:
        if n.op in {"全局注意力", "滑窗注意力"}:
            groups[n.phase, n.layer].add(n.op)
    cache = {}
    for n in graph.nodes:
        if n.op not in _MLA and n.op != "专家 Scatter":
            continue
        recipe = graph.recipes[n.recipe]
        if not isinstance(recipe, Compute):
            raise ValueError("Unexpected transfer in MLA or expert compute node")
        modes = frozenset(groups[n.phase, n.layer])
        direction = n.phase[0]
        key = n.recipe, n.op, direction, modes
        if key not in cache:
            parts = recipe.refined or recipe.parts
            result = _refine(parts, n.op, direction, modes)
            name = n.recipe
            if result != parts:
                name = f"layout_{n.recipe}_{len(cache)}"
                if name in graph.recipes:
                    raise ValueError(f"Layout recipe collision: {name}")
                graph.recipes[name] = Compute(parts=recipe.parts, refined=result)
            cache[key] = name
        n.recipe = cache[key]
    return graph
