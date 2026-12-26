"""Reproduce the homogeneous baselines and cross-check the four issue #5 summaries.

Run from the repository root with python scripts/analyze_training_issue5.py.
Add --v2 for the Ascend profile rerun and controlled sensitivity experiments.
All time columns use ms. The diagnostic counterfactuals use measured values.
Only fit() consumes training measurements when generating held-out predictions.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from supernode_sim.config import read_data
from supernode_sim.training_fidelity import LEVELS, load_fidelity_study, run_training_fidelity


SOURCE = "https://github.com/GuangyuZhu04/supernode_simulation/issues/5"
V2_SOURCE = SOURCE + "#issuecomment-7939381454"
V2_PROFILE = ROOT / "examples" / "npu_sim" / "ascend-issue5.yaml"
EXAMPLE = ROOT / "examples" / "training_fidelity_issue5"


def observations():
    with EXAMPLE.with_suffix(".csv").open(encoding="utf-8", newline="") as stream:
        rows = []
        for row in csv.DictReader(stream):
            label, depth = row.pop("case"), int(row.pop("layers"))
            rows.append(dict(case=label, layers=depth, **{k: float(v) for k, v in row.items()}))
        return rows


def baselines(*, v2=False):
    study = load_fidelity_study(EXAMPLE.with_suffix(".yaml"), ascend_profile=V2_PROFILE if v2 else None)
    result = run_training_fidelity(study)
    control = study.model_dump()
    control["network"]["l4_credit_domains"] = []
    no_credit = run_training_fidelity(control, ["L4"])
    by_depth = {}
    for case in result["cases"]:
        model = study.models[case["model"]]
        row = by_depth.setdefault(model.layers, {"layers": model.layers})
        level = case["level"]
        row[level] = 1000 * case["step_time_s"]
        if level != "L0":
            service = {k: 1000 * v for k, v in case["operator_service_s"].items()}
            row.setdefault("operator_ms", {})[level] = service
        if level == "L1":
            inv = case["inventory"]
            op = case["operator_service_s"]
            dense = inv["active_params_by_operator"]["dense_and_shared"]
            output_share = dense["output"] / sum(dense.values())
            row.update(owned_b=inv["total_params"] / study.fsdp / 1e9,
                       routed_b=inv["routed_params"] / 1e9,
                       ep_gb=case["comm_by_collective"]["ep_dispatch_combine"]["su_bytes"] / 1e9,
                       head=1000 * op["dense_and_shared"] * output_share,
                       adam=1000 * op["adam"], compute=1000 * case["compute_service_s"],
                       exposed=1000 * case["comm_exposed_s"], cards=case["cards"])
        if level == "L4":
            row.update(l4_compute=1000 * case["compute_service_s"],
                       l4_exposed=1000 * case["comm_exposed_s"])
    for case in no_credit["cases"]:
        by_depth[study.models[case["model"]].layers]["L4_no_credit"] = 1000 * case["step_time_s"]
    return by_depth


def sensitivity():
    """Isolate rate limits from the pipeline, then vary one sampling assumption at a time."""
    ref = read_data(V2_PROFILE)
    study = load_fidelity_study(EXAMPLE.with_suffix(".yaml"), ascend_profile=V2_PROFILE)
    results = {}

    def run(name, *, ascend=False, levels=None, **changes):
        cfg = read_data(EXAMPLE.with_suffix(".yaml"))
        if ascend:
            cfg["ascend"] = ref
        for section, fields in changes.items():
            cfg[section].update(fields)
        runs = results[name] = {}
        for c in run_training_fidelity(cfg, levels)["cases"]:
            entry = runs.setdefault(c["model"], {})
            entry[c["level"]] = c["step_time_s"] * 1000
            if c["level"] == "L3":
                entry["routed_ms"] = c["operator_service_s"]["routed_experts"] * 1000
                entry["hit_fraction"] = c["sample_metrics"]["l2_hit_fraction"]
                entry["dense_hit_fraction"] = c["compute_probes"]["dense_and_shared"]["cache"]["hit_fraction"]

    run("v1")
    run("hbm_only", hardware={"hbm_Bps": study.ascend.out_Bps})
    run("fp32_only", assumptions={"fp32_to_fp8_peak": study.ascend.fp32_peak_flops / study.hardware.fp8_flops})
    run("v2", ascend=True)
    # Negative control: applying the effective Adam rate globally also throttles GEMMs.
    run("global_adam_rate", ascend=True, hardware={"hbm_Bps": 316.68e9 / study.assumptions.hbm_efficiency})
    for count in (1, 2, 4, 8, 16):
        run(f"tiles_{count}", ascend=True, levels=["L3"], compute={"sample_tiles": count})
    for count in (1, 2, 4, 8):
        run(f"chunks_{count}", ascend=True, levels=["L3"], schedule={"moe_chunks": count})
    return results


def diagnose(r, b):
    """Bridge L1 to Stage and wall separately. None of these values enter prediction."""
    families = ("adam", "vector", "head", "routed", "attention", "shared", "mhc",
                "norm", "other", "embedding")
    kernel_sum = sum(r[k + "_ms"] for k in families)
    adam_delta = r["adam_ms"] - b["adam"]
    # Reverse the issue's 28 B/owned parameter convention solely to audit the
    # effective rates. Serial HCOM durations need not equal the device union.
    total_b = r["adam_ms"] * r["adam_gbs"] * b["cards"] / (28 * 1000)
    dense_endpoint_b = (total_b - b["routed_b"]) * (1 - 1 / b["cards"])
    ag = 1000 * 4 * dense_endpoint_b / r["ag_gbs"]
    rs2 = 1000 * 2 * dense_endpoint_b / r["rs_gbs"]
    ep = 1000 * b["ep_gb"] / r["ep_gbs"]
    non_adam = r["compute_ms"] - r["adam_ms"]
    l2_non_adam = sum(ms for op, ms in b["operator_ms"]["L2"].items() if op != "adam")
    return dict(case=r["case"], wall_gap=r["wall_ms"] - b["L1"],
                adam_delta=adam_delta,
                rest_compute_delta=r["compute_ms"] - b["compute"] - adam_delta,
                l2_rest_compute_delta=non_adam - l2_non_adam,
                exposed_delta=r["exposed_ms"] - b["exposed"], free=r["free_ms"],
                median_residual=r["stage_ms"] - r["compute_ms"] - r["exposed_ms"] - r["free_ms"],
                wall_minus_stage=r["wall_ms"] - r["stage_ms"],
                kernel_sum_minus_compute=kernel_sum - r["compute_ms"],
                head_delta=r["head_ms"] - b["head"],
                l4_compute_delta=r["compute_ms"] - b["l4_compute"],
                l4_exposed_delta=r["exposed_ms"] - b["l4_exposed"],
                ag=ag, ep=ep, rs2=rs2, serial_2B=ag + rs2 + ep, serial_4B=ag + 2 * rs2 + ep,
                comm_union=r["comm_ms"], comm_kernel_sum=r["comm_kernels_ms"],
                peak_minus_state_gib=r["peak_gib"] - r["state_gib"])


def fit(train, b):
    """Single-depth calibration. All examples in a fold have the same baseline."""
    if not train or any(r["layers"] != b["layers"] for r in train):
        raise ValueError("Fit on exactly one depth with its corresponding L1 baseline")
    wall = mean(r["wall_ms"] for r in train)
    adam = mean(r["adam_ms"] for r in train)
    rest = mean(r["compute_ms"] for r in train) - adam
    return dict(wall_ratio=wall / b["L1"],
                residual_ms_per_b=(wall - b["L1"]) / b["owned_b"],
                adam_ms_per_b=adam / b["owned_b"],
                rest_ms_per_layer=(rest - (b["compute"] - b["adam"])) / b["layers"],
                exposed_ms_per_layer=(mean(r["exposed_ms"] for r in train) - b["exposed"]) / b["layers"],
                free=mean(r["free_ms"] for r in train),
                wall_minus_stage=mean(r["wall_ms"] - r["stage_ms"] for r in train))


def predict(f, b):
    """Use only geometry and simulated times from the held-out depth."""
    adam = f["adam_ms_per_b"] * b["owned_b"]
    compute = b["compute"] - b["adam"] + adam + f["rest_ms_per_layer"] * b["layers"]
    exposed = b["exposed"] + f["exposed_ms_per_layer"] * b["layers"]
    stage = compute + exposed + f["free"]
    return dict(multiplier=b["L1"] * f["wall_ratio"],
                adam_only=b["L1"] - b["adam"] + adam,
                pooled=b["L1"] + b["owned_b"] * f["residual_ms_per_b"],
                adam=adam, compute=compute, exposed=exposed, stage=stage,
                split=stage + f["wall_minus_stage"])


def evaluate(rows, sims):
    """Hold out both roles at a depth together. Score only after predicting."""
    if {r["layers"] for r in rows} != set(sims) or len(sims) != 2:
        raise ValueError("Expected the same two depths in observations and simulation")
    predictions, folds = [], []
    for depth, target in sims.items():
        train = [r for r in rows if r["layers"] != depth]
        source = sims[train[0]["layers"]]
        factors = fit(train, source)
        forecast = predict(factors, target)
        folds.append(dict(train=[r["case"] for r in train], test_depth=depth, factors=factors,
                          split_single_anchor_ms={r["case"]: predict(fit([r], source), target)["split"]
                                                  for r in train}))
        for r in rows:
            if r["layers"] == depth:
                predictions.append(dict(case=r["case"], wall_ms=r["wall_ms"], L1=target["L1"],
                                        L2=target["L2"], L3=target["L3"], L4=target["L4"],
                                        native=r["native_ms"], **forecast,
                                        split_error_pct=100 * (forecast["split"] / r["wall_ms"] - 1),
                                        compute_error=forecast["compute"] - r["compute_ms"],
                                        exposed_error=forecast["exposed"] - r["exposed_ms"],
                                        stage_error=forecast["stage"] - r["stage_ms"]))
    return predictions, folds


def score(rows, predictions):
    actual = {r["case"]: r for r in rows}

    def metrics(key, reference):
        pairs = [(p[key], actual[p["case"]][reference]) for p in predictions]
        pct = [100 * abs(est - ref) / ref for est, ref in pairs]
        return dict(mae_ms=mean(abs(est - ref) for est, ref in pairs),
                    mape_pct=mean(pct), max_ape_pct=max(pct))

    methods = ("L1", "L2", "L3", "L4", "native", "multiplier", "adam_only", "pooled", "split")
    return dict(wall_scores={k: metrics(k, "wall_ms") for k in methods},
                split_scores={k: metrics(k, k + "_ms") for k in ("adam", "compute", "exposed", "stage")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--v2", action="store_true", help="Reproduce issue #5's npusim_v100 rerun")
    args = parser.parse_args()
    out = args.output or ROOT / "outputs" / "issue5" / ("v2" if args.v2 else "")
    rows, sims = observations(), baselines(v2=args.v2)
    prefix = "v2_" if args.v2 else ""
    max_diff = max(abs(r[prefix + level + "_ms"] - sims[r["layers"]][level]) for r in rows for level in LEVELS)
    if max_diff > 0.005:
        raise ValueError(f"Baseline differs from the published rounded times by up to {max_diff:.4f} ms")
    diagnostics = [diagnose(r, sims[r["layers"]]) for r in rows]
    predictions, folds = evaluate(rows, sims)
    scores = score(rows, predictions)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("diagnostics", diagnostics), ("holdout", predictions)):
        with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    result = dict(source=SOURCE, max_baseline_difference_ms=max_diff, baselines=sims, folds=folds,
                  diagnostics=diagnostics, holdout=predictions, **scores)
    if args.v2:
        result.update(simulation_source=V2_SOURCE, sensitivity=sensitivity())
    (out / "analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
