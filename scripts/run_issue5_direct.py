"""Issue #5: forward-only training-fidelity experiment and separate scoring.

Run 'predict' before 'score'. The simulation phase has no dependency on the
measurements, the calibration script or the earlier simulation outputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from supernode_sim.config import read_data
from supernode_sim.fidelity_kernels import KernelEstimator
from supernode_sim.training_fidelity import load_fidelity_study, run_training_fidelity, write_fidelity_report

LENGTHS = (4096, 6144, 8192)
MODES = ("legacy", "shapes", "bf16_compute", "bf16", "board")
ROLES = ("attention.q", "attention.k", "attention.v", "attention.output", "moe.router",
         "moe.shared.gate_up", "moe.shared.down", "output", "flash", "megamoe")
DEFAULT = ROOT / "outputs" / "issue5" / "direct"


def manifest(mode, seq):
    """Change one modeling choice at a time. The host always has eight active cards."""
    if mode not in MODES or seq not in LENGTHS:
        raise ValueError((mode, seq))
    cfg = read_data(ROOT / "examples/training_fidelity_issue5.yaml")
    cfg.update(sequence_length=seq, local_sequence_length=seq // 2)
    if mode != "board":
        cfg["ascend"] = read_data(ROOT / "examples/npu_sim/ascend-issue5.yaml")
    if mode != "legacy":
        # 64x64 fits the modeled 512 KiB scratchpad for head_dim=512 in both dtypes.
        opt = dict(source=dict(status="assumed", description="Balanced rows, no measured floors or rates."),
                   flash=dict(query_tile=64, key_tile=64))
        cfg["operator_model"] = opt
        if mode != "shapes":
            # Undo the old BF16-in-FP8 rate alias before selecting BF16 kernels.
            peak = read_data(ROOT / "profiles/hardware/ascend950dt_64.yaml")["hardware"]["npu"]["flops"]
            cfg["hardware"]["fp8_flops"] = peak["fp8"]
            cfg["assumptions"]["fp32_to_fp8_peak"] = peak["fp32"] / peak["fp8"]
            opt["bf16_peak_flops"] = peak["bf16"]
            if mode == "bf16_compute":
                opt["role_dtype"] = dict.fromkeys(ROLES, "bf16")
            else:
                opt.update(weight_dtype="bf16", gradient_dtype="fp32")
    cfg["source"]["description"] = (
        f"Issue #5 / {mode}. Homogeneous GQA proxy with FullAC and uniform routing. No timing fit.")
    return cfg


def dump_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_config(seq, depth, ac):
    # Same GQA proxy as the homogeneous study. This separate engine exposes
    # a checkpoint flag; its recompute scope is wider than TorchTitan's.
    source = read_data(ROOT / "examples/training_fidelity_issue5.yaml")
    shape = source["models"][f"proxy_{depth}L"]
    hw = read_data(ROOT / "profiles/hardware/ascend950dt_64.yaml")["hardware"]
    hw.update(name="950DT single UB domain", npu_count=8, su_size=8, npus_per_host=8)
    hw["npu"]["hbm_bytes"] = source["hardware"]["hbm_bytes"]
    model = dict(name=f"proxy_{depth}L", layers=depth, hidden_dim=shape["hidden"],
                 num_heads=shape["hidden"] // shape["head_dim"], head_dim=shape["head_dim"],
                 kv_heads=shape["kv_heads"],
                 architecture=dict(vocab_size=shape["vocab"], attention_by_layer=["GQA"] * depth,
                                   ffn_by_layer=["MoE"] * depth,
                                   moe=dict(num_experts=shape["experts"], top_k=shape["top_k"],
                                            num_shared_experts=shape["shared"],
                                            intermediate_dim=shape["intermediate"])))
    execution = dict(pp=1, tp=1, dp=1, cp=2, attention_dp=4, ep=8, expert_tp=1, expert_dp=1,
                     fsdp_domain=dict(implementation="fsdp2", dense_degree=8, expert_degree=1),
                     features=dict(activation_checkpointing=ac),
                     precision=dict(weight="bf16", compute="bf16", gradient="fp32", master="fp32",
                                    optimizer="fp32", kv="bf16", weight_transfer="bf16",
                                    activation="bf16", communication="bf16"))
    return dict(model=model, hardware=hw, execution=execution,
                workload=dict(scenario="training", batch_size=4, sequence_length=seq,
                              gradient_accumulation=1, training_steps=1),
                sources={"*": dict(status="assumed", description="Issue 5 geometry proxy, independent native control.")})

def native_control(out, hashes):
    from supernode_sim.analysis import run
    from supernode_sim.config import load_config
    from supernode_sim.report import write_report

    rows = []
    # No sim-to-sim offsets: compare this pair only within the native engine.
    for state in ("on", "off"):
        folder = out / "native" / state
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "input.yaml"
        path.write_text(yaml.safe_dump(native_config(8192, 1, state == "on"), sort_keys=False), encoding="utf-8")
        result = run(load_config(path), "simulate", full_detail=False)
        if result["status"] != "feasible" or result["metrics"]["training_tokens"] != 32768:
            raise ValueError("Invalid native proxy or incorrect token count")
        write_report(result, folder)
        metrics = result["metrics"]
        rows.append(dict(full_ac=state, seq=8192, layer_ids="[2]",
                         wall_ms=1000 * metrics["step_time_s"],
                         recomputed_flops=metrics["training_accounting"]["model_recompute_flops"]))
        hashes[path.relative_to(out).as_posix()] = digest(path)
    dump_csv(out / "native.csv", rows)
    hashes["native.csv"] = digest(out / "native.csv")


def predict(out):
    out.mkdir(parents=True, exist_ok=True)
    rows, hashes = [], {}
    for mode in MODES:
        for seq in LENGTHS:
            folder = out / mode / str(seq)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "input.yaml"
            path.write_text(yaml.safe_dump(manifest(mode, seq), sort_keys=False), encoding="utf-8")
            study = load_fidelity_study(path)
            opt = study.operator_model
            if (study.hardware.calibrated_efficiencies or (study.ascend and study.ascend.kernels)
                    or (opt and (opt.rules or opt.adam_effective_Bps is not None or opt.moe.rows
                                 or opt.auxiliary_per_layer or opt.calibration_scope))):
                raise ValueError("Unexpected calibration or external trace inputs")
            result = run_training_fidelity(study)
            if result["status"] != "complete":
                raise ValueError(f"Incomplete simulation: {mode} at {seq}")
            write_fidelity_report(result, folder)
            estimator = KernelEstimator(study)
            dtype = "bf16" if mode in ("bf16", "bf16_compute", "board") else "fp8"
            for c in result["cases"]:
                ops = c.get("operator_service_s", {})
                scheduled = c["level"] != "L0"
                rows.append(dict(
                    mode=mode, seq=seq, local_tokens=seq // 2, depth=study.models[c["model"]].layers,
                    level=c["level"], wall_ms=c["step_time_s"] * 1000, peak_gib=c["hbm_peak_bytes"] / 2**30,
                    compute_ms=c["compute_service_s"] * 1000 if scheduled else "",
                    exposed_ms=c["comm_exposed_s"] * 1000 if scheduled else "",
                    overlap_ms=sum(c["overlap_s"].values()) * 1000 if scheduled else "",
                    adam_ms=ops["adam"] * 1000 if scheduled else "",
                    dense_ms=ops["dense_and_shared"] * 1000 if scheduled else "",
                    attention_ms=ops["causal_attention"] * 1000 if scheduled else "",
                    routed_ms=ops["routed_experts"] * 1000 if scheduled else "",
                    effective_tflops=estimator.peak[dtype] * estimator.efficiency / 1e12,
                    effective_hbm_gbs=estimator.bandwidth / 1e9,
                    tokens_per_step=c["workload"]["effective_tokens"]))
            for item in (path, folder / "result.json"):
                hashes[item.relative_to(out).as_posix()] = digest(item)
    dump_csv(out / "predictions.csv", rows)
    hashes["predictions.csv"] = digest(out / "predictions.csv")
    native_control(out, hashes)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    (out / "prediction_manifest.json").write_text(
        json.dumps(dict(commit=commit, sha256=hashes), indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} fidelity cases and a native AC pair saved in {out}")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def score(out):
    """Validate the frozen simulation files before opening the measured data."""
    index = json.loads((out / "prediction_manifest.json").read_text(encoding="utf-8"))
    for path, expected in index["sha256"].items():
        if digest(out / path) != expected:
            raise ValueError(f"Prediction file changed: {path}")
    predicted = read_csv(out / "predictions.csv")
    actual = read_csv(ROOT / "examples/training_fidelity_issue5_round2.csv")
    if len({(r["layer_ids"], r["seq"], r["full_ac"]) for r in actual}) != len(actual):
        raise ValueError("Duplicate test observations")
    metrics = ("wall_ms", "compute_ms", "exposed_ms", "overlap_ms", "adam_ms", "peak_gib")
    comparison = []
    summary = []
    for mode in MODES:
        for level in ("L0", "L1", "L2", "L3", "L4"):
            estimates = {(p["seq"], int(p["depth"])): p for p in predicted
                         if p["level"] == level and p["mode"] == mode}
            group = []
            for r in actual:
                if r["full_ac"] != "on":
                    continue  # The representative full-step graph always replays the forward.
                depth = len(json.loads(r["layer_ids"]))
                p = estimates[r["seq"], depth]
                row = dict(mode=mode, level=level, layer_ids=r["layer_ids"], seq=r["seq"])
                for k in metrics:
                    y = float(r[k])
                    value = float(p[k]) if p[k] else None
                    row.update({f"real_{k}": y, f"sim_{k}": value,
                                f"delta_{k}": value - y if value is not None else None,
                                f"{k}_error_pct": 100 * (value / y - 1) if value is not None else None})
                group.append(row)
            comparison.extend(group)
            stats = dict(mode=mode, level=level, n=len(group))
            for k in metrics:
                delta = [r[f"delta_{k}"] for r in group if r[f"delta_{k}"] is not None]
                pct = [r[f"{k}_error_pct"] for r in group if r[f"{k}_error_pct"] is not None]
                stats[f"{k}_mae"] = mean(map(abs, delta)) if delta else None
                stats[f"{k}_mape"] = mean(map(abs, pct)) if pct else None
            summary.append(stats)
    dump_csv(out / "comparison.csv", comparison)
    dump_csv(out / "summary.csv", summary)
    pair = []
    for p in read_csv(out / "native.csv"):
        r = next(r for r in actual if all(p[k] == r[k] for k in ("layer_ids", "seq", "full_ac")))
        observed, estimate = float(r["wall_ms"]), float(p["wall_ms"])
        pair.append(dict(**p, real_wall_ms=observed, delta_ms=estimate - observed,
                         error_pct=100 * (estimate / observed - 1)))
    dump_csv(out / "native_comparison.csv", pair)
    print(f"{len(comparison)} comparisons. Native AC pair scored separately.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["predict", "score"])
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.action == "predict":
        predict(args.output)
    else:
        score(args.output)


if __name__ == "__main__":
    main()
