"""Flash job geometry and the original V1 control. See framework.py for the revised model."""
from __future__ import annotations

from dataclasses import dataclass
import json
from math import isfinite
from statistics import mean


# TorchTitan-NPU c787b59e, models/deepseek_v4_1/__init__.py, Flash text stack.
H, VOCAB, EXPERTS, MID, TOP_K = 5120, 129280, 384, 2304, 6
HEADS, DIM, Q_RANK, O_RANK, GROUPS = 64, 512, 1280, 1024, 8
INDEX_HEADS, INDEX_DIM, INDEX_K, WINDOW = 32, 128, 512, 128
CARDS, CP, BATCH = 8, 2, 4
REFERENCE_SEQ = 8192
EXPERT = 3 * H * MID
PROJECTIONS = (H * Q_RANK + Q_RANK * HEADS * DIM + H * DIM
               + HEADS * DIM * O_RANK + GROUPS * O_RANK * H)
# Two mHC projections (hc_mult=4), sink logits, norms, router and shared FFN.
COMMON = (PROJECTIONS + 2 * 24 * 4 * H + 2 * (24 + 3) + HEADS + 2 * H
          + Q_RANK + DIM + H * EXPERTS + EXPERT)
ROLES = {
    # original id -> mode, compression ratio, required prior source
    0: ("window", 0, None),
    2: ("full", 2, None),
    3: ("reuse", 2, 2),
    20: ("full", 1, None),
    24: ("reindex", 1, 20),
}


@dataclass(frozen=True)
class Job:
    layer_ids: tuple[int, ...]
    seq: int
    full_ac: bool

    def __post_init__(self):
        ids = self.layer_ids
        if not 1 <= len(ids) <= 2 or any(type(i) is not int or i not in ROLES for i in ids):
            raise ValueError(f"Unsupported crop: {ids}")
        if tuple(sorted(set(ids))) != ids or any(
            ROLES[i][2] is not None and ROLES[i][2] not in ids[:j] for j, i in enumerate(ids)
        ):
            raise ValueError(f"Check order and KV/index sources: {ids}")
        if type(self.seq) is not int or not 4096 <= self.seq <= 8192 or self.seq % 1024:
            raise ValueError("Use full sequence length 4096..8192 in steps of 1024")
        if type(self.full_ac) is not bool:
            raise ValueError("full_ac must be boolean")

    @property
    def depth(self):
        return len(self.layer_ids)

    def key(self):
        return dict(layer_ids=json.dumps(self.layer_ids, separators=(",", ":")),
                    seq=self.seq, full_ac="on" if self.full_ac else "off")


def geometry(job: Job):
    """Logical pairs per *full* document, FLOPs and mean parameter ownership per rank."""
    seq = job.seq
    passes = 3 + int(job.full_ac)  # forward, dX, dW and optional decoder replay
    dense = 2 * H * VOCAB + H + job.depth * COMMON
    routed = job.depth * EXPERTS * EXPERT
    window = job.depth * sum(min(t, WINDOW) for t in range(1, seq + 1))
    sparse = scored = selected = 0
    projection = 2 * passes * seq * job.depth * PROJECTIONS
    for i in job.layer_ids:
        mode, ratio, _ = ROLES[i]
        if not ratio:
            continue
        pairs = sum(min(t // ratio, INDEX_K) for t in range(1, seq + 1))
        sparse += pairs
        if mode == "reuse":
            continue
        # The configured candidate limit (2048 * 8) exceeds every supported S.
        scored += sum(t // ratio for t in range(1, seq + 1))
        selected += pairs
        query = Q_RANK * INDEX_HEADS * INDEX_DIM + H * INDEX_HEADS
        dense += query
        # attention.py detaches indexer inputs. Compute weight gradients but no dX.
        projection += 2 * (passes - 1) * seq * query
        if mode == "full":
            # Wkv, optional Wgate for ratio 2, and index key projection.
            compressor, key = H * DIM * ratio, DIM * INDEX_DIM
            dense += compressor + key + DIM + INDEX_DIM
            projection += 2 * passes * seq * compressor
            projection += 2 * (passes - 1) * (seq // ratio) * key
    attention = 4 * passes * HEADS * DIM * (window + sparse)
    index = INDEX_HEADS * INDEX_DIM * (2 * (1 + int(job.full_ac)) * scored + 4 * selected)
    owned = (dense + routed) / CARDS
    return dict(roles="+".join(ROLES[i][0] for i in job.layer_ids),
                local_tokens=seq // CP, tokens_per_step=seq * BATCH,
                window_pairs=window, sparse_pairs=sparse, index_pairs=scored,
                attention_tflop=(projection + attention + index) / CP / 1e12,
                dense_params=dense, routed_params=routed, owned_params=owned,
                state_gib=16 * owned / 2**30, adam_gb=28 * owned / 1e9)


def features(job: Job, base: dict):
    """Rebuild service inputs from a depth-matched L4 case. Never use its wall as a feature."""
    g = geometry(job)
    # L4 output GEMMs already exclude replay here. The model has one LM head.
    moe = base["moe_ms"] - (0 if job.full_ac else base["moe_replay_ms"])
    fsdp = base["fsdp_ms"] * g["dense_params"] / base["proxy_dense_params"]
    # EP forward and backward dispatch/combine pairs, CP three KV and one dKV.
    ep = base["ep_ms"] * (1 if job.full_ac else 4 / 6)
    cp = base["cp_ms"] * (1 if job.full_ac else 3 / 4)
    return dict(**g, moe_ms=moe, head_input_ms=base["head_no_replay_ms"],
                fsdp_input_ms=fsdp, ep_input_ms=ep, cp_input_ms=cp,
                comm_input_ms=fsdp + ep + cp)


# Explicit allowlist for the fit. No wall, Stage, old predictions, or second-round data.
FIT_FIELDS = ("adam_ms", "head_ms", "attention_ms", "compute_ms", "exposed_ms",
              "overlap_ms", "free_ms", "peak_gib", "state_gib")
FIT_CROPS = {(0,), (2,), (2, 3), (20, 24)}


def fit(train: dict[Job, dict], raw: dict):
    if set(train) != {Job(ids, REFERENCE_SEQ, True) for ids in FIT_CROPS}:
        raise ValueError("Expected exactly four round-one FullAC crops at S=8192")
    samples = []
    residual = {1: [], 2: []}
    for job, obs in train.items():
        x = features(job, raw[job.seq, job.depth])
        y = {k: float(obs[k]) for k in FIT_FIELDS}
        if not all(isfinite(v) and v > 0 for v in y.values()):
            raise ValueError(f"Missing or invalid first-round measurements for {job}")
        samples.append((x, y))
        # Net unmodelled computing, not an additional sum of vector kernel times.
        residual[job.depth].append(y["compute_ms"] - y["adam_ms"] - y["head_ms"]
                                   - y["attention_ms"] - x["moe_ms"])
    one, two = mean(residual[1]), mean(residual[2])
    factors = dict(
        adam_GBps=1000 * sum(x["adam_gb"] for x, _ in samples) / sum(y["adam_ms"] for _, y in samples),
        head_scale=sum(y["head_ms"] for _, y in samples) / sum(x["head_input_ms"] for x, _ in samples),
        attention_TFps=1000 * sum(x["attention_tflop"] for x, _ in samples)
                        / sum(y["attention_ms"] for _, y in samples),
        local_ms_per_layer=two - one,
        other_ms_at_reference=2 * one - two,
        comm_scale=sum(y["exposed_ms"] + y["overlap_ms"] for _, y in samples)
                   / sum(x["comm_input_ms"] for x, _ in samples),
        overlap_ms_per_layer=mean(float(y["overlap_ms"]) / j.depth for j, y in train.items()),
        free_ms=mean(y["free_ms"] for _, y in samples),
        nonstate_gib=mean(y["peak_gib"] - y["state_gib"] for _, y in samples),
    )
    if not all(isfinite(v) and v > 0 for v in factors.values()):
        raise ValueError("Invalid fitted services. Check scope, units and family definitions.")
    return factors


def predict(job: Job, base: dict, factors: dict):
    x = features(job, base)
    adam = 1000 * x["adam_gb"] / factors["adam_GBps"]
    head = x["head_input_ms"] * factors["head_scale"]
    attention = 1000 * x["attention_tflop"] / factors["attention_TFps"]
    local = job.depth * factors["local_ms_per_layer"]
    other = job.seq / REFERENCE_SEQ * factors["other_ms_at_reference"]
    compute = adam + head + attention + x["moe_ms"] + local + other
    comm = x["comm_input_ms"] * factors["comm_scale"]
    overlap = min(comm, compute, job.depth * factors["overlap_ms_per_layer"])
    exposed = comm - overlap
    stage = compute + exposed + factors["free_ms"]
    # No cross-window offset from measured wall. AC-off activation peak is unknown.
    peak = x["state_gib"] + factors["nonstate_gib"] if job.full_ac else None
    return dict(**x, adam_ms=adam, head_ms=head, attention_ms=attention, local_ms=local,
                other_ms=other, compute_ms=compute, comm_ms=comm, overlap_ms=overlap,
                exposed_ms=exposed, free_ms=factors["free_ms"], stage_ms=stage,
                wall_ms=stage, peak_gib=peak)
