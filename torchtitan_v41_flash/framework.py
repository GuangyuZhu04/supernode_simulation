"""TorchTitan-NPU c787b59e service accounting for the Issue #5 text crops.

All measurements are from round one. Calls are logical operations, not HCCL
kernel counts. Bytes are per-rank average sends or explicitly local traffic.
See FRAMEWORK.md for the code paths and assumptions behind the ledger.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log2
from statistics import harmonic_mean, mean

from . import engine, model
from .model import CARDS, CP, DIM, EXPERTS, H, INDEX_DIM, Q_RANK, ROLES, TOP_K, VOCAB, WINDOW

REMOTE = (CARDS - 1) / CARDS
KERNEL_FIELDS = ("adam_ms", "head_ms", "attention_ms", "routed_ms", "shared_ms", "vector_ms",
                 "mhc_ms", "norm_ms", "embedding_ms", "other_ms")
MEASUREMENTS = KERNEL_FIELDS + ("compute_ms", "exposed_ms", "overlap_ms", "free_ms",
                                "peak_gib", "state_gib", "ag_gbs", "rs_gbs", "ep_gbs")


@dataclass(frozen=True)
class Recipe:
    chunks: int = 8
    divide: bool = True

    def __post_init__(self):
        if type(self.chunks) is not int or self.chunks < 1 or type(self.divide) is not bool:
            raise ValueError("Expected positive integer chunks and a boolean divide flag")


def work(job, *, chunks=8, divide=True):
    """Reconstruct logical operations from configuration only. No timings here."""
    Recipe(chunks, divide)
    x = model.geometry(job)
    t, depth = x["local_tokens"], job.depth
    width, tail = divmod(t, chunks)
    if tail or not width:
        raise ValueError("Loss chunks must evenly divide local tokens")
    forward = 1 + int(job.full_ac)
    traversals = forward + 1  # forward, optional replay, one autograd reverse
    # One final norm and collapse outside decoder checkpointing. A backward
    # pass has one forward-equivalent vector weight in this proxy.
    norm = depth * (2 * H + Q_RANK + DIM) * t
    restore = cmp_count = idx_count = cmp_bytes = idx_bytes = 0
    for layer in job.layer_ids:
        mode, ratio, _ = ROLES[layer]
        if not ratio:
            continue
        # Replicated inputs at CP consumers. Reuse still reads compressed KV.
        cmp_count += 1
        cmp_bytes += (t // ratio) * DIM * 2
        if mode != "reuse":
            idx_count += 1
            idx_bytes += (t // ratio) * INDEX_DIM * 2
        if mode == "full":
            restore += 1  # identity partition for a single aligned document
            norm += (t // ratio) * (DIM + INDEX_DIM)
    # One boundary per two ranks. Exclude self copies and local sentinels.
    window_bytes = depth * (WINDOW - 1) * DIM * 2 // CP
    # Local expert group width one. Both gathers prepare local parameters
    # even with FullAC off. The backward preparation serves replay as well.
    n = x["routed_params"] // CARDS
    local = dict(prepare_bytes=n * 2 * (6 + 4), pack_bytes=n * 6,
                 divide_bytes=n * 8 if divide else 0, copy_bytes=n * 8, clip_bytes=n * 12)
    # Standard dispatcher with absorb_router_scores. Count exchange is no_grad,
    # scalar scores and both hidden-state exchanges have reverse operations.
    rows = t * TOP_K
    count = depth * forward
    scores = depth * traversals
    activations = depth * 2 * traversals
    dense = x["dense_params"]
    units = depth + 2
    return dict(
        **x, **local, expert_local_bytes=sum(local.values()), expert_remote_bytes=0,
        head_chunk_tokens=width, head_gemm_calls=3 * chunks, head_syncs=1,
        logits_bf16_bytes=width * VOCAB * 2, logits_fp32_bytes=width * VOCAB * 4,
        hidden_grad_bytes=t * H * 4, grouped_mm_calls=3 * depth * (forward + 2),
        mhc_work=t * 4 * H * (2 * depth * traversals + 2), norm_work=norm * traversals + 2 * t * H,
        fsdp_ag_calls=2 * units, fsdp_rs_calls=units, prefetch_edges=2 * (units - 1),
        ag_bytes=dense * 2 * 2 * REMOTE, rs_bytes=dense * 4 * REMOTE,
        # Exclude first forward (embedding) and first backward (norm + head).
        prefetch_bytes=(2 * dense - 2 * H * VOCAB - H) * 2 * REMOTE,
        ep_count_calls=count, ep_score_calls=scores, ep_activation_calls=activations,
        ep_calls=count + scores + activations, split_d2h_copies=2 * count,
        ep_count_bytes=count * EXPERTS * 8 * REMOTE,
        ep_score_bytes=scores * rows * 4 * REMOTE,
        ep_activation_bytes=activations * rows * H * 2 * REMOTE,
        cp_calls=traversals * (depth + restore + cmp_count + idx_count),
        cp_restore_calls=traversals * restore, cp_window_bytes=traversals * window_bytes,
        cp_compressed_bytes=traversals * cmp_bytes, cp_index_bytes=traversals * idx_bytes,
    )


def inputs(job, base, recipe, study):
    if (base["seq"], base["depth"], base["level"]) != (job.seq, job.depth, "L4"):
        raise ValueError("Expected matching L4 geometry")
    x = work(job, chunks=recipe.chunks, divide=recipe.divide)
    head = engine.chunk_head(study, recipe.chunks)
    moe = base["moe_ms"] - (0 if job.full_ac else base["moe_replay_ms"])
    routed = base["routed_ms"] - (0 if job.full_ac else base["routed_replay_ms"])
    return dict(**x, head_input_ms=sum(head.values()), head_forward_ms=head["forward"],
                head_dgrad_ms=head["dgrad"], head_wgrad_ms=head["wgrad"],
                routed_input_ms=routed, shared_router_input_ms=moe - routed,
                one_way_us=study.hardware.su_rtt_us[CARDS] / 2,
                su_gbs=study.hardware.su_Bps * study.assumptions.su_efficiency / 1e9)


def network(x, rates):
    """Use rank-0 effective rates as relative weights, not physical bandwidth."""
    def service(size, calls, gbps, group=CARDS):
        return size / (gbps * 1e6) + calls * log2(group) * x["one_way_us"] / 1000

    ag = service(x["ag_bytes"], x["fsdp_ag_calls"], rates["ag_gbs"])
    rs = service(x["rs_bytes"], x["fsdp_rs_calls"], rates["rs_gbs"])
    ep = service(x["ep_activation_bytes"] + x["ep_count_bytes"] + x["ep_score_bytes"],
                 x["ep_calls"], rates["ep_gbs"])
    cp = service(x["cp_window_bytes"] + x["cp_compressed_bytes"] + x["cp_index_bytes"],
                 x["cp_calls"], x["su_gbs"], CP)
    # A prefetch is an edge, not a new AG. Exclude blocking count and split waits.
    eligible = service(x["prefetch_bytes"], x["prefetch_edges"], rates["ag_gbs"])
    eligible += service(x["ep_activation_bytes"], x["ep_activation_calls"], rates["ep_gbs"])
    return dict(ag=ag, rs=rs, ep=ep, cp=cp, total=ag + rs + ep + cp, eligible=eligible)


def fit(train, raw):
    if set(train) != {model.Job(ids, model.REFERENCE_SEQ, True) for ids in model.FIT_CROPS}:
        raise ValueError("Expected exactly the four round-one observations")
    study = engine.study_for(model.REFERENCE_SEQ)
    samples = []
    for job, row in train.items():
        y = {k: float(row[k]) for k in MEASUREMENTS}
        if not all(isfinite(v) and v > 0 for v in y.values()):
            raise ValueError(f"Invalid round-one measurements for {job}")
        samples.append((job.depth, inputs(job, raw[job.seq, job.depth], Recipe(), study), y))

    def scale(observed, work_key):
        return sum(y[observed] for _, _, y in samples) / sum(x[work_key] for _, x, _ in samples)

    # Two depth means identify only a layer slope and a shared term. Use logical
    # expert bytes for that slope. The remaining vector cost scales with tokens.
    v1, v2 = (mean(y["vector_ms"] for d, _, y in samples if d == n) for n in (1, 2))
    local_gb = mean(x["expert_local_bytes"] / d / 1e9 for d, x, _ in samples)
    rates = {k: harmonic_mean(y[k] for _, _, y in samples) for k in ("ag_gbs", "rs_gbs", "ep_gbs")}
    nets = [network(x, rates) for _, x, _ in samples]
    comm_scale = sum(y["exposed_ms"] + y["overlap_ms"] for _, _, y in samples) / sum(
        n["total"] for n in nets)
    # A kernel sum need not equal the union of active intervals. Never add
    # the old residual layer coefficients or another global communication fee.
    gap = mean((sum(y[k] for k in KERNEL_FIELDS) - y["compute_ms"]) / d for d, _, y in samples)
    coefficients = dict(
        **rates, adam_GBps=1000 / scale("adam_ms", "adam_gb"),
        attention_TFps=1000 / scale("attention_ms", "attention_tflop"),
        head_scale=scale("head_ms", "head_input_ms"),
        routed_scale=scale("routed_ms", "routed_input_ms"),
        shared_router_scale=scale("shared_ms", "shared_router_input_ms"),
        local_ms_per_GB=(v2 - v1) / local_gb, vector_other_ref_ms=2 * v1 - v2,
        mhc_ms_per_element=scale("mhc_ms", "mhc_work"), norm_ms_per_element=scale("norm_ms", "norm_work"),
        miscellaneous_ref_ms=mean(y["embedding_ms"] + y["other_ms"] for _, _, y in samples),
        family_gap_ms_per_layer=gap, comm_scale=comm_scale,
        overlap_fraction=sum(y["overlap_ms"] for _, _, y in samples)
                         / (comm_scale * sum(n["eligible"] for n in nets)),
        free_ms=mean(y["free_ms"] for _, _, y in samples),
        nonstate_gib=mean(y["peak_gib"] - y["state_gib"] for _, _, y in samples),
    )
    if not all(isfinite(v) and v > 0 for v in coefficients.values()) or coefficients["overlap_fraction"] > 1:
        raise ValueError("Round-one measurements inconsistent with the framework model")
    return coefficients


def predict(job, base, factors, recipe=Recipe()):
    x = inputs(job, base, recipe, engine.study_for(job.seq))
    net = network(x, factors)
    fraction = job.seq / model.REFERENCE_SEQ
    compute_parts = dict(
        adam_ms=1000 * x["adam_gb"] / factors["adam_GBps"],
        head_ms=x["head_input_ms"] * factors["head_scale"],
        attention_ms=1000 * x["attention_tflop"] / factors["attention_TFps"],
        routed_ms=x["routed_input_ms"] * factors["routed_scale"],
        shared_router_ms=x["shared_router_input_ms"] * factors["shared_router_scale"],
        local_ms=x["expert_local_bytes"] / 1e9 * factors["local_ms_per_GB"],
        vector_other_ms=fraction * factors["vector_other_ref_ms"],
        mhc_ms=x["mhc_work"] * factors["mhc_ms_per_element"],
        norm_ms=x["norm_work"] * factors["norm_ms_per_element"],
        miscellaneous_ms=fraction * factors["miscellaneous_ref_ms"],
    )
    gap = job.depth * factors["family_gap_ms_per_layer"]
    compute = sum(compute_parts.values()) - gap
    scale = factors["comm_scale"]
    comm = net["total"] * scale
    overlap = min(comm, compute - compute_parts["adam_ms"], net["eligible"] * scale * factors["overlap_fraction"])
    exposed = comm - overlap
    stage = compute + exposed + factors["free_ms"]
    peak = x["state_gib"] + factors["nonstate_gib"] if job.full_ac else None
    return dict(**x, **compute_parts, family_gap_ms=gap, compute_ms=compute,
                ag_ms=net["ag"] * scale, rs_ms=net["rs"] * scale, ep_ms=net["ep"] * scale,
                cp_ms=net["cp"] * scale, comm_ms=comm, overlap_ms=overlap,
                exposed_ms=exposed, free_ms=factors["free_ms"], stage_ms=stage,
                wall_ms=stage, peak_gib=peak)
