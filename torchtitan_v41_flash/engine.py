"""Run the repository training-fidelity engine unchanged, with a local manifest."""
from __future__ import annotations

import hashlib
from math import isclose
from pathlib import Path
import platform
import subprocess

import pydantic
import yaml

import supernode_sim
from supernode_sim.fidelity_kernels import Gemm, KernelEstimator
from supernode_sim.fidelity_shapes import linear_axes
from supernode_sim.training_fidelity import load_fidelity_study, run_training_fidelity
from .model import BATCH, CARDS, CP, DIM, EXPERTS, H, MID, TOP_K, VOCAB

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = HERE / "config/l4.yaml"


def digest(path):
    # Stable under Git's LF/CRLF conversion on Windows.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def provenance():
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                           stderr=subprocess.DEVNULL).rstrip()
        except (OSError, subprocess.CalledProcessError):
            return None

    tree = ROOT / "supernode_sim"
    if Path(supernode_sim.__file__).resolve().parent != tree:
        raise RuntimeError("Run with this checkout's supernode_sim package")
    sources = sorted(tree.rglob("*.py"), key=lambda p: p.relative_to(tree).as_posix())
    listing = "".join(f"{digest(p)}  {p.relative_to(tree).as_posix()}\n" for p in sources)
    changes = git("status", "--porcelain", "-uall", "--", "supernode_sim", "skills/supernode-modeling")
    return dict(head=git("rev-parse", "HEAD"), version=supernode_sim.__version__,
                python=platform.python_version(), pydantic=pydantic.__version__, yaml=yaml.__version__,
                engine_python_files=len(sources),
                engine_python_sha256=hashlib.sha256(listing.encode()).hexdigest(),
                engine_and_skill_changes=changes.splitlines() if changes is not None else None,
                skill_sha256=digest(ROOT / "skills/supernode-modeling/SKILL.md"))


def study_for(seq, adam_GBps=None):
    cfg = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    cfg.update(sequence_length=seq, local_sequence_length=seq // CP)
    s = load_fidelity_study(cfg)
    op = s.operator_model
    if (not op or (op.weight_dtype, op.gradient_dtype) != ("bf16", "fp32")
            or op.rules or op.auxiliary_per_layer or op.calibration_scope or op.moe.rows
            or op.adam_effective_Bps is not None or s.hardware.calibrated_efficiencies
            or not s.ascend or s.ascend.kernels or s.mgraph):
        raise ValueError("Expected the unfitted BF16/FP32 representative study")
    if s.cards != [CARDS] or not (s.ep == s.fsdp == s.su_size == CARDS):
        raise ValueError("This study assumes eight devices in a single UB domain")
    for model in s.models.values():
        if (model.hidden, model.head_dim, model.experts, model.top_k, model.shared,
                model.intermediate, model.vocab) != (H, DIM, EXPERTS, TOP_K, 1, MID, VOCAB):
            raise ValueError("Baseline and Flash dimensions disagree")
    if adam_GBps is not None:
        cfg["operator_model"]["adam_effective_Bps"] = adam_GBps * 1e9
        cfg["operator_model"]["source"] = dict(
            status="assumed", description="Round 1 AdamW equivalent GB/s, unchanged proxy inventory.")
        return load_fidelity_study(cfg)
    return s


def chunk_head(study, chunks):
    """Estimate the actual chunk GEMMs, without a decoder replay of the LM head."""
    tokens, remainder = divmod(study.local_sequence_length, chunks)
    if remainder or tokens < 1:
        raise ValueError("Loss chunks must evenly partition the local sequence")
    rates = KernelEstimator(study, 4)
    services = {}
    for phase in ("forward", "dgrad", "wgrad"):
        m, n, k = linear_axes(tokens, H, VOCAB, phase)
        kernel = Gemm(implementation="output", phase=phase, m=m, n=n, k=k,
                      dtype="bf16", output="fp32" if phase == "wgrad" else "bf16")
        services[phase] = chunks * 1000 * rates.gemm(kernel)["service_s"]
    return services


def _extract(c, depth, seq, rates):
    w = c["workload"]
    if (c["status"] != "feasible" or w["effective_tokens"] != seq * BATCH
            or w["cp"] != CP or w["global_batch_size"] != BATCH or c["so_sent_bytes"]):
        raise ValueError(f"Invalid workload or infeasible case: {seq}, {depth}, {c['level']}")
    row = dict(seq=seq, depth=depth, level=c["level"], local_tokens=w["local_sequence_length"],
               tokens_per_step=w["effective_tokens"], effective_bf16_TFps=rates.peak["bf16"] * rates.efficiency / 1e12,
               effective_hbm_GBps=rates.bandwidth / 1e9, wall_ms=c["step_time_s"] * 1000,
               peak_gib=c["hbm_peak_bytes"] / 2**30, su_bytes=c["su_sent_bytes"], so_bytes=c["so_sent_bytes"])
    if c["level"] == "L0":
        return row  # resource bound only

    families = c["operator_service_s"]
    network = c["comm_service_by_collective_s"]
    kernels = c["kernel_details"]
    if network["fsdp_ag_expert"] or network["fsdp_rs_expert"] or network["dp_gradient_ar"]:
        raise ValueError("Unexpected expert sharding or outer DP traffic")

    def service(prefix, phase=None):
        return 1000 * sum(r["calls"] * r["service_s"] for r in kernels
                          if r["role"].startswith(prefix) and (phase is None or r.get("phase") == phase))

    moe = ("moe.", "megamoe")
    inv = c["inventory"]
    row.update(compute_ms=1000 * c["compute_service_s"], exposed_ms=1000 * c["comm_exposed_s"],
               comm_ms=1000 * c["comm_service_s"], overlap_ms=1000 * sum(c["overlap_s"].values()),
               adam_ms=1000 * families["adam"], dense_ms=1000 * families["dense_and_shared"],
               causal_ms=1000 * families["causal_attention"], routed_ms=1000 * families["routed_experts"],
               head_no_replay_ms=service("output") - service("output", "recompute"),
               head_replay_ms=service("output", "recompute"),
               moe_ms=service(moe), moe_replay_ms=service(moe, "recompute"),
               routed_replay_ms=service("megamoe", "recompute"),
               proxy_dense_params=inv["total_params"] - inv["routed_params"],
               fsdp_ms=1000 * (network["fsdp_ag_dense"] + network["fsdp_rs_dense"]),
               cp_ms=1000 * network["cp_kv_and_dkv"], ep_ms=1000 * network["ep_dispatch_combine"])
    if (not isclose(row["wall_ms"], row["compute_ms"] + row["exposed_ms"])
            or not isclose(row["comm_ms"], row["overlap_ms"] + row["exposed_ms"])
            or not 0 < row["head_replay_ms"] < row["head_no_replay_ms"]
            or not 0 < row["moe_replay_ms"] < row["moe_ms"]):
        raise ValueError("Unrecognized engine timing or replay semantics")
    return row


def simulate(lengths, adam_GBps=None):
    rows = []
    for seq in sorted(set(lengths)):
        study = study_for(seq, adam_GBps)
        result = run_training_fidelity(study, levels=None if adam_GBps is None else ["L4"])
        if result["status"] != "complete":
            raise RuntimeError(f"Incomplete study at S={seq}")
        rates = KernelEstimator(study)
        for c in result["cases"]:
            rows.append(_extract(c, study.models[c["model"]].layers, seq, rates))
    return rows
