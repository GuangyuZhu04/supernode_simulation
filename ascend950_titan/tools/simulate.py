"""A prefix-specific BF16 cost model feeding the repository's L1 trace exporter.

One balanced rank, FSDP = EP = world, no CP/TP/PP or accumulation. Work is
aggregated by family. All rates and prefetch overlap are explicit hypotheses.
"""
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

from experiment import EXPERTS, HIDDEN, INTERMEDIATE, ROOT, TOP_K, VOCAB, Workload


def inventory(w: Workload):
    h = HIDDEN
    expert = 3 * h * INTERMEDIATE
    # Low-rank Q, one shared KV, grouped low-rank O. Two mHC pre projections.
    proj = h * 1280 + 1280 * 64 * 512 + h * 512 + 64 * 512 * 1024 + 8 * 1024 * h
    non_gemm = 2 * h + 1280 + 512 + 64 + 2 * (24 + 3)
    block_gemm = proj + h * EXPERTS + expert + 2 * 24 * 4 * h
    # Only layer 2 owns the compressed KV and index keys in this prefix.
    source = int(w.layers >= 3)
    selector = source * (2 * h * 512 + 1280 * 32 * 128 + h * 32 + 512 * 128)
    dense = (2 * VOCAB * h + h + w.layers * (block_gemm + non_gemm)
             + selector + source * (512 + 128))
    routed = w.layers * expert * EXPERTS
    return dict(dense=dense, routed=routed, total=dense + routed,
                block_gemm=w.layers * block_gemm + selector,
                routed_gemm=w.layers * expert * TOP_K,
                fp32_state_grad_adam_GiB=16 * (dense + routed) / w.cards / 2**30)


def phases(op, comm, hidden):
    """Serialize standard AllToAll. Hide only prefetched dense AG under GEMMs."""
    graph = {}
    cursor = 0.

    def append(name, duration, *, concurrent=False):
        nonlocal cursor
        graph[name] = dict(start_s=cursor, end_s=cursor + duration, duration_s=duration)
        if not concurrent:
            cursor += duration

    append("gather_exposed", comm["fsdp_ag_dense"] - hidden)
    append("prefetch_dense", hidden, concurrent=True)
    append("dense_and_shared", op["dense_and_shared"])
    append("causal_attention", op["causal_attention"])
    append("ep_dispatch_combine_exposed", comm["ep_dispatch_combine"])
    append("routed_experts", op["routed_experts"])
    append("reduce_scatter", comm["fsdp_rs_dense"])
    append("adam", op["adam"])
    return graph


def estimate(w, hw):
    for key in ("bf16_flops", "fp32_flops", "hbm_Bps", "su_Bps", "latency_us",
                "compute_efficiency", "hbm_efficiency", "su_efficiency", "prefetch_fraction"):
        v = hw[key]
        if not math.isfinite(v) or (v <= 0 and key != "prefetch_fraction") or v < 0:
            raise ValueError(f"Bad hardware rate or fraction: {key}")
        if key.endswith(("efficiency", "fraction")) and v > 1:
            raise ValueError(f"{key} must be <= 1")
    p = inventory(w)
    s, layers, cards = w.seq_len, w.layers, w.cards
    owned = p["total"] / cards
    # Logical pairs for the released 128-token window and the optional
    # compressed branch. Full AC replays the forward of each decoder block.
    window = sum(min(t, 128) for t in range(1, s + 1))
    pooled = sum(min(t // 2, 512) for t in range(1, s + 1))
    pairs = layers * window + max(layers - 2, 0) * pooled
    index_pairs = sum(t // 2 for t in range(1, s + 1))
    index = int(layers >= 3) * 32 * 128 * (4 * index_pairs + 4 * pooled)
    dense_flops = 8 * s * p["block_gemm"] + 6 * s * HIDDEN * VOCAB
    work = {
        "dense_and_shared": (dense_flops, 8 * p["dense"] + 8 * s * VOCAB),
        "causal_attention": (16 * 64 * 512 * pairs + index, 16 * layers * s * 64 * 512),
        "routed_experts": (8 * p["routed_gemm"] * s,
                           8 * p["routed"] / cards + 16 * layers * s * TOP_K * (HIDDEN + INTERMEDIATE)),
        "adam": (15 * owned, 28 * owned),
    }
    operators = {}
    for name, (flops, size) in work.items():
        peak = hw["fp32_flops" if name == "adam" else "bf16_flops"]
        operators[name] = max(flops / (peak * hw["compute_efficiency"]),
                              size / (hw["hbm_Bps"] * hw["hbm_efficiency"]))
    # Dense weights gathered twice in BF16. Gradients reduced in FP32.
    # Routed experts are local to EP ranks, expert shard group size is one.
    transfers = {
        "fsdp_ag_dense": (2 * (layers + 2), 4 * p["dense"]),
        "fsdp_rs_dense": (layers + 2, 4 * p["dense"]),
        "ep_dispatch_combine": (6 * layers, 6 * layers * s * TOP_K * HIDDEN * 2),
        "fsdp_ag_expert": (0, 0), "fsdp_rs_expert": (0, 0),
        "cp_kv_and_dkv": (0, 0), "dp_gradient_ar": (0, 0),
    }
    traffic, comm = {}, {}
    for key, (calls, size) in transfers.items():
        sent = size * (cards - 1) / cards
        rounds = cards - 1 if key.startswith("ep_") else math.ceil(math.log2(cards))
        traffic[key] = dict(calls=calls, group=cards if calls else 1, su_bytes=sent, so_bytes=0)
        comm[key] = (calls * rounds * hw["latency_us"] * 1e-6
                     + sent / (hw["su_Bps"] * hw["su_efficiency"]))
    hidden = hw["prefetch_fraction"] * min(operators["dense_and_shared"], comm["fsdp_ag_dense"])
    graph = phases(operators, comm, hidden)
    step = graph["adam"]["end_s"]
    useful = (6 * s * (p["block_gemm"] + p["routed_gemm"] + HIDDEN * VOCAB)
              + 12 * 64 * 512 * pairs + index - int(layers >= 3) * 2 * 32 * 128 * index_pairs)
    return dict(model=f"V41-Flash-text-{layers}L-BF16-S{s}", cards=cards, level="L1",
                status="feasible", step_time_s=step, phase_graph=graph,
                workload=dict(**asdict(w), effective_tokens=w.tokens, global_batch_size=cards),
                inventory=dict(**p, active_params_by_operator={}), mfu=useful / (step * hw["bf16_flops"]),
                operator_work_per_rank={k: dict(flops=f, hbm_bytes=b) for k, (f, b) in work.items()},
                operator_service_s=operators, comm_by_collective=traffic,
                compute_service_s=sum(operators.values()), comm_service_s=sum(comm.values()),
                comm_exposed_s=sum(comm.values()) - hidden, comm_service_by_collective_s=comm,
                overlap_s=dict(fsdp=hidden, cp=0., ep=0.))


def simulate(workload, output: Path, hardware: Path):
    sys.path.insert(0, str(ROOT.parent))
    from supernode_sim.fidelity_trace import step_trace
    from supernode_sim.fidelity_trace_export import export_traces

    hw = json.loads(hardware.read_text(encoding="utf-8"))
    case = estimate(workload, hw)
    case["operator_trace"] = step_trace(case)
    result = dict(generator="V4.1-Flash BF16 analytical L1 adapter", hardware=hw,
                  capacity_checked=False, cases=[case])
    output.mkdir(parents=True, exist_ok=True)
    export_traces(result, output)
    (output / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                                   allow_nan=False), encoding="utf-8")
    print(f"Simulated {case['step_time_s'] * 1000:.3f} ms/step (assumptions) -> {output / 'timeline.json'}")
    return output / "timeline.json"
