"""Untimed training primitives for the representative-rank DAG.

All sizes are local elements or bytes. Each Work describes the materialized
boundary of one operation; the DAG compiler combines its arithmetic and HBM
floors under contention. GEMMs remain separate, preserving their dtype, shape,
repeat and dataflow model. These functions never add communication edges.
"""

from __future__ import annotations

from math import ceil, log2

from .fidelity_dag import Part, Work
from .fidelity_kernels import Gemm


def _positive(*values):
    if any(type(v) is not int or v < 1 for v in values):
        raise ValueError("Expected positive integer dimensions")


def _stage(name, ops, read, write, repeat=1, unit="vector"):
    return Part(
        name=name, repeat=repeat, kernel=Work(unit=unit, operations=ops, read_bytes=read, write_bytes=write)
    )


def _projection(parts, expected_repeats):
    """Validate a shared (rows, output channels, input channels) for F/dX/dW."""
    shapes = set()
    by_phase = {}
    for part in parts:
        k = part.kernel
        if not isinstance(k, Gemm) or part.repeat != expected_repeats or part.fraction != 1:
            raise ValueError("Expected full projection GEMMs with matching repeat")
        if k.phase in by_phase or k.phase not in ("forward", "dgrad", "wgrad"):
            raise ValueError("Invalid or duplicate projection phase")
        by_phase[k.phase] = part
        if k.phase == "forward":
            shapes.add((k.m, k.n, k.k))
        elif k.phase == "dgrad":
            shapes.add((k.m, k.k, k.n))
        else:
            shapes.add((k.k, k.n, k.m))
    if len(shapes) != 1 or ("dgrad" in by_phase) != ("wgrad" in by_phase):
        raise ValueError("Inconsistent projection axes or incomplete backward pair")
    return shapes.pop(), by_phase


def mhc_parts(
    rows: int,
    hidden: int,
    *,
    streams: int,
    iterations: int,
    backward: bool,
    branches: int = 2,
    recompute: bool = True,
) -> list[Part]:
    """Fused mHC pre/Sinkhorn/post for attention and FFN branches.

    The pre-kernel projects S*H to S*(S+2) gates with a matrix unit. The
    activation stays on chip for the weighted reduction so it is read once.
    Each row and column sweep saves an FP32 S*S state for backward. When the
    pre-mix inputs are rematerialized the final post output need not be rebuilt.
    """
    _positive(rows, hidden, streams, iterations, branches)
    if streams < 2:
        raise ValueError("mHC requires at least two streams")
    h = rows * hidden
    packed = streams * h
    gates = streams * (streams + 2)
    weights = hidden * streams * gates
    coeff = rows * gates
    matrix = rows * streams**2
    tape = 2 * iterations * matrix
    # Mixed cube/vector fused pre: serialized arithmetic phases, single
    # activation read; intermediate normalized S*H is not written to HBM.
    pre = [
        _stage("mhc.pre.project", 2 * rows * weights, 2 * (packed + weights), 4 * coeff, unit="bf16"),
        _stage("mhc.pre.rms_mix", 5 * packed + 3 * h, 4 * coeff, 2 * h + 4 * rows),
    ]
    # Row chunks stay on chip across both normalization directions.
    sink = _stage("mhc.sinkhorn", 4 * iterations * matrix, 4 * matrix, 4 * (matrix + tape))
    post = _stage("mhc.post", 2 * packed * (streams + 1), 2 * (packed + h) + 4 * coeff, 2 * packed)
    if not backward:
        return (pre + [sink, post]) * branches
    parts = []
    if recompute:
        for i in range(branches):
            parts.extend(pre)
            if i + 1 < branches:
                parts.append(post)
    # Gradients for post mixer, Sinkhorn, input mixing, gate matrix and RMS.
    parts.extend(
        [
            _stage(
                "mhc.post.grad",
                4 * packed * (streams + 1),
                4 * packed + 2 * h + 4 * coeff,
                2 * (packed + h) + 4 * coeff,
            ),
            _stage("mhc.sinkhorn.grad", 8 * iterations * matrix, 4 * (matrix + tape), 4 * matrix),
            _stage("mhc.pre.gate_grad", 4 * packed + 5 * h, 2 * (packed + h) + 4 * coeff, 4 * coeff),
            _stage(
                "mhc.pre.projection_grad",
                4 * rows * weights,
                2 * (weights + packed) + 4 * coeff,
                4 * weights + 2 * packed,
                unit="bf16",
            ),
            _stage("mhc.pre.rms_grad_accumulate", 8 * packed, 6 * packed + 4 * rows, 2 * packed),
        ]
        * branches
    )
    return parts


def engram_parts(
    projections: list[Part],
    *,
    table_rows: int,
    heads: int,
    streams: int,
    table_bytes: int = 2,
    grad_bytes: int = 2,
    materialize: bool = True,
) -> list[Part]:
    """Partitioned n-gram embedding and gated residual, excluding AllToAllV.

    One projection produces the shared value and S projections produce keys.
    The full local gradient table is cleared once per dense embedding backward.
    Index-add traffic is proportional to the selected rows, not table size.
    """
    _positive(table_rows, heads, streams, table_bytes, grad_bytes)
    (rows, hidden, width), by_phase = _projection(projections, streams + 1)
    if width % heads or len(by_phase) == 3:
        raise ValueError("Engram requires integral head width and a single direction")
    ids = rows * heads
    selected = rows * width
    table = table_rows * (width // heads)
    single = rows * hidden
    active = streams * single
    gates = rows * streams
    rounds = max(1, ceil(log2(ids)))

    # Two RMS normalizations per stream. Materialized FP32 casts, reductions
    # and elementwise intermediates can be removed in a fused implementation.
    def norm(back):
        copies = 2 * streams
        if not materialize:
            return [
                _stage(
                    "engram.rms_grad" if back else "engram.rms",
                    (9 if back else 4) * single,
                    (6 if back else 2) * single,
                    2 * single,
                    copies,
                )
            ]
        seq = [
            _stage("engram.cast", single, 2 * single, 4 * single, copies),
            _stage("engram.square", single, 4 * single, 4 * single, copies),
            _stage("engram.rms_reduce", single + 3 * rows, 4 * single, 4 * rows, copies),
            _stage("engram.divide", single, 4 * (single + rows), 4 * single, copies),
            _stage("engram.affine", single, 4 * (single + hidden), 4 * single, copies),
        ]
        if back:
            seq += [
                _stage("engram.affine_grad", 3 * single, 8 * single, 4 * (hidden + single), copies),
                _stage("engram.rms_grad_reduce", 2 * single, 8 * single, 4 * rows, copies),
                _stage("engram.rms_grad_apply", 4 * single, 8 * single + 4 * rows, 2 * single, copies),
            ]
        return seq

    if "forward" in by_phase:
        return [
            _stage("engram.hash_partition", 4 * ids, 8 * ids, 8 * ids),
            _stage("engram.sort_ids", rounds * ids, 8 * ids, 12 * ids),
            _stage("engram.lookup", 0, 8 * ids + table_bytes * selected, 2 * selected),
            _stage("engram.unpermute", 0, 4 * ids + 2 * selected, 2 * selected),
            *projections,
            *norm(False),
            _stage("engram.dot_gate", 2 * active + 9 * gates, 8 * active, 4 * gates),
            _stage("engram.mix", 2 * active, 4 * gates + 2 * single, 2 * active),
            _stage("engram.norm_add", 5 * active, 4 * active, 2 * active),
        ]
    return [
        _stage("engram.norm_add_grad", 9 * active, 6 * active, 2 * active),
        _stage("engram.gate_grad", 5 * active + 12 * gates, 6 * active + 4 * gates, 2 * (active + single)),
        *norm(True),
        _stage("engram.pack_grad", 0, 2 * active, 2 * active),
        *projections,
        _stage("engram.accumulate_input_grad", selected, 4 * selected, 2 * selected, streams),
        _stage("engram.index_zero", 0, 0, grad_bytes * selected),
        _stage("engram.index_add", selected, 4 * ids + (2 + grad_bytes) * selected, grad_bytes * selected),
        _stage("engram.sort_grad_ids", rounds * ids, 8 * ids, 12 * ids),
        _stage("engram.table_zero", 0, 0, grad_bytes * table),
        _stage("engram.table_scatter", selected, 8 * ids + 2 * grad_bytes * selected, grad_bytes * selected),
    ]


def head_parts(projections: list[Part], *, accumulate: bool, softcap: bool = False) -> list[Part]:
    """One BF16 vocabulary chunk. dX and dW can be in a separate backward node.

    Each chunk contributes disjoint hidden rows but updates the same gradient
    matrix. Wgrad already writes its FP32 output; only subsequent chunks read
    both that output and the live gradient, then write their sum.
    """
    (rows, vocab, hidden), by_phase = _projection(projections, 1)
    cells = rows * vocab
    if any(k.kernel.output != ("fp32" if p == "wgrad" else "bf16") for p, k in by_phase.items()):
        raise ValueError("Expected BF16 logits/dX and FP32 dW")
    result = []
    if "forward" in by_phase:
        result.append(by_phase["forward"])
        if softcap:
            result.append(_stage("head.softcap", 6 * cells, 2 * cells, 2 * cells))
        result += [
            _stage("head.upcast", cells, 2 * cells, 4 * cells),
            _stage("head.max", cells, 4 * cells, 4 * rows),
            _stage("head.exp_sum", 3 * cells, 4 * (cells + rows), 4 * (cells + rows)),
            _stage("head.loss", 3 * rows, 16 * rows, 4 * rows),
        ]
    if "dgrad" in by_phase:
        result.append(_stage("head.softmax_grad_cast", 3 * cells, 4 * cells + 16 * rows, 2 * cells))
        if softcap:
            result.append(_stage("head.softcap_grad", 4 * cells, 4 * cells, 2 * cells))
        result.extend([by_phase["dgrad"], by_phase["wgrad"]])
        if accumulate:
            weights = hidden * vocab
            result.append(_stage("head.accumulate_wgrad", weights, 8 * weights, 4 * weights))
    return result


def router_parts(
    rows: int, hidden: int, experts: int, top_k: int, *, backward: bool, projections: list[Part] | None = None
) -> list[Part]:
    """FP32 router logits with auxiliary loss, normalized top-k and histograms.

    Use the optional BF16 input/FP32 compute projections for an integrated
    recipe. For a split DAG the projector remains on its existing node.
    """
    _positive(rows, hidden, experts, top_k)
    if top_k > experts:
        raise ValueError("Cannot route to more than all experts")
    if projections is not None:
        shape, phases = _projection(projections, 1)
        if shape != (rows, experts, hidden) or phases.keys() != (
            {"dgrad", "wgrad"} if backward else {"forward"}
        ):
            raise ValueError("Router projection does not match rows, expert count, hidden or direction")
    matrix = projections or []
    x, scores, picked = rows * hidden, rows * experts, rows * top_k
    if backward:
        return [
            _stage("router.selected_grad", 6 * picked, 12 * picked + 4 * rows, 4 * picked),
            _stage("router.scores_zero", 0, 0, 4 * scores),
            _stage("router.scatter_grad", picked, 12 * picked, 4 * picked),
            _stage("router.balance_grad", 8 * scores, 16 * scores + 4 * experts, 8 * scores),
            _stage("router.sigmoid_grad", 3 * scores, 8 * scores, 4 * scores, 2),
            _stage("router.logsumexp_grad", 4 * scores, 4 * scores + 8 * rows, 4 * scores),
            _stage("router.merge_grad", 2 * scores, 12 * scores, 4 * scores),
            *matrix,
            _stage("router.cast_grad", x, 4 * x, 2 * x),
        ]
    return [
        _stage("router.cast", x, 2 * x, 4 * x),
        *matrix,
        _stage("router.max", scores, 4 * scores, 4 * rows),
        _stage("router.logsumexp", 3 * scores + 3 * rows, 4 * scores + 4 * rows, 4 * rows),
        _stage("router.sigmoid", 4 * scores, 4 * scores, 4 * scores, 2),
        _stage("router.bias", scores, 4 * scores + 4 * experts, 4 * scores),
        _stage("router.topk", scores * max(1, ceil(log2(top_k))), 4 * scores, 8 * picked),
        _stage("router.gather_normalize", 3 * picked, 8 * picked, 4 * picked + 4 * rows),
        _stage("router.histogram", picked, 4 * picked, 4 * experts, 2),
        _stage("router.aux_reduce", 3 * scores + 2 * experts, 8 * scores + 4 * experts, 4 * experts),
        _stage("router.pack_ids", 2 * picked, 8 * picked, 4 * picked),
    ]
