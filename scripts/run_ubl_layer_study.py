"""Re-run the wired PC16 study with paired end-of-step and layerwise Adam schedules."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from itertools import product
from math import isclose
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_ubl_rail_study import REFERENCE, evaluate_point, make_runner
from supernode_sim.case_studies.weak_scaling.ubl_rails import GROUPED_FLEETS, STUDY_FLEETS
from supernode_sim.config import read_data

TOPOLOGY = ROOT / "outputs" / "ascend-ubl-16rail-GBps-clos"
OUTPUT = ROOT / "outputs" / "ascend-ubl-16rail-GBps-layerwise-20261211"


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def snapshot_inputs(out, topology):
    dest = out / "inputs"
    dest.mkdir(parents=True, exist_ok=True)
    files = [REFERENCE / "scenario.json", REFERENCE / "skill-inputs.yaml",
             topology / "route-checks.json", topology / "group-layout.json",
             *(topology / f"ubl-{cards}.yaml" for cards in STUDY_FLEETS)]
    files.extend(sorted(topology.glob("*.svg")))
    for source in files:
        shutil.copyfile(source, dest / source.name)
    profiles = {cards: read_data(dest / f"ubl-{cards}.yaml")["hardware"] for cards in STUDY_FLEETS}
    for cards, profile in profiles.items():
        so = profile["scale_out"]
        if profile["npu_count"] != cards or so["rail_count"] != (16 if cards in GROUPED_FLEETS else 8):
            raise ValueError(f"PC16 fleet/profile mismatch at {cards} cards")
    grouped = profiles[GROUPED_FLEETS[0]]["scale_out"]
    if any(profiles[cards]["scale_out"] != grouped for cards in GROUPED_FLEETS):
        raise ValueError("Large fleets require separate service rates if their SO profiles differ")
    small = profiles[STUDY_FLEETS[0]]["scale_out"]
    if any(profiles[cards]["scale_out"] != small for cards in STUDY_FLEETS if cards not in GROUPED_FLEETS):
        raise ValueError("Small fleets require separate service rates if their SO profiles differ")
    return grouped, small


def run_arm(folder, scale_out, *, small_scale_out=None, layerwise=False, phase_consistent=True):
    folder.mkdir(parents=True, exist_ok=True)
    reference, runner = make_runner(folder, scale_out, small_scale_out=small_scale_out,
                                    layerwise_update=layerwise, phase_consistent=phase_consistent)
    rows = []
    for bucket in runner.ds.buckets:
        extra = runner.cfg["extra_local_lengths_per_context"].get(str(bucket.sequence_length), [])
        for local, cards, su, model in product(
                [*runner.cfg["local_lengths"], *extra], STUDY_FLEETS,
                runner.cfg["primary_su_sizes"], runner.study.models):
            p = reference.Point(model=model, target=cards, su=su)
            row = evaluate_point(runner, p, bucket, local)
            # The rail-reachability guard runs before the HSDP/schedule sweep.
            if "id" not in row:
                row.update(id=f"{model}-{p.hardware}-{cards}-SU{su}-{p.variant}-{bucket.name}-L{local}",
                           target=cards, active=cards, cases=[])
            if phase_consistent:
                row["update_policy"] = "layerwise" if layerwise else "end_of_step"
            rows.append(row)
    reference.csv_dump(folder / "metrics.csv", [
        {k: v for k, v in row.items() if not isinstance(v, (list, dict))} for row in rows])
    if phase_consistent:
        write_json(folder / "results.json", rows)
        reference.csv_dump(folder / "candidates.csv", runner.candidates)
        reference.csv_dump(folder / "su128_pairs.csv", list(reference.su_pairs(rows)))
    print(f"{folder.name}: {len(rows)} placements, {len(runner.candidates)} HSDP/schedule candidates", flush=True)
    return rows, runner.candidates


def verify(layered, baseline, layer_candidates, base_candidates, previous, legacy):
    checks = Counter()

    def equal(a, b, label):
        if not isclose(a, b, rel_tol=1e-9, abs_tol=1e-8):
            raise ValueError(f"{label}: {a!r} != {b!r}")
        checks[label] += 1

    def require(value, label):
        if not value:
            raise ValueError(label)
        checks[label] += 1

    def placement(r):
        return (r["model"], r["hardware"], r["installed"], r["su"], r["variant"], r["bucket"],
                r["local_sequence_length"])

    def candidate(r):
        return (r["id"], r["hsdp"], r["schedule"])

    old = {placement(r): r for r in previous}
    base_by_point = {placement(r): r for r in baseline}
    controls = {candidate(r): r for r in base_candidates}
    require(len(old) == len(base_by_point) == len(layered) == len(set(map(placement, layered))) == 120,
            "complete, uniquely keyed PC16 matrix")
    require(controls.keys() == {candidate(r) for r in layer_candidates}, "paired candidate grid")
    for r in legacy:
        before = old[placement(r)]
        require(all(r.get(k) == v for k, v in before.items()), "original-policy replay matches historical record")
    for r in layer_candidates:
        base = controls[candidate(r)]
        require(r["status"] == base["status"], "fixed-candidate admission")
        if r["status"] != "feasible":
            continue
        for k in ("su_sent_bytes", "so_sent_bytes", "hbm_peak_bytes", "training_flops_per_step",
                  "compute_raw_s", "hbm_raw_s"):
            equal(r[k], base[k], f"fixed-candidate conservation: {k}")
        equal(r["comm_service_s"] - base["comm_service_s"], r["dp_extra_startup_s"],
              "only DP launch latency added to communication service")
        equal(r["comm_hidden_s"] - r["gradient_comm_hidden_s"], base["comm_hidden_s"],
              "same fixed-candidate foreground credit in both arms")
        equal(base["step_time_s"] - r["step_time_s"], r["gradient_comm_hidden_s"] +
              r["optimizer_hidden_s"] - r["dp_extra_startup_s"], "fixed-candidate update effect")
        equal(r["comm_exposed_s"] + r["comm_hidden_s"], r["comm_service_s"], "communication partition")
        equal(r["optimizer_hidden_s"] + r["optimizer_exposed_s"], r["optimizer_service_s"],
              "optimizer partition")
        equal(r["step_time_s"], r["compute_service_s"] + r["comm_exposed_s"] +
              r["ddr_transfer_s"] - r["optimizer_hidden_s"], "critical path ledger")
        equal(r["effective_mfu"], r["mfu"] * r["ttr"], "fault-adjusted MFU")
    for r in [*baseline, *layered]:
        if r["status"] != "feasible":
            continue
        if "upper_rail_extra_serialization_s" in r:
            access = r["so_sent_bytes"] / r["effective_so_Bps"]
            equal(access + r["group_uplink_extra_serialization_s"] + r["upper_rail_extra_serialization_s"],
                  r["so_transfer_s"], "SO access, group and upper-rail serialization")
            equal(r["cross_group_effective_Bps_per_card"],
                  min(r["group_uplink_share_Bps_per_card"], r["global_rail_share_Bps_per_card"]),
                  "group and fleet budgets enforce the tighter cross-group rate")
        phases = list(r["phase_schedule"].values())
        equal(sum(p["foreground_service_s"] for p in phases) + r["gradient_comm_service_s"],
              r["comm_service_s"], "phase network work conserved")
        for p in phases:
            require(p["duration_s"] + 1e-9 >= max(p["compute_s"], p["foreground_service_s"]),
                    "phase respects compute and network lower bounds")
        equal(sum(p["foreground_hidden_s"] for p in phases) + r["gradient_comm_hidden_s"],
              r["comm_hidden_s"], "phase overlap credits conserved")
    for r in layered:
        base = base_by_point[placement(r)]
        require(base["status"] == r["status"], "placement admission")
        if r["status"] != "feasible":
            require("step_time_s" not in r, "no timing on rejected placement")
            continue
        equal(r["comm_exposed_fraction"], r["comm_exposed_s"] / r["step_time_s"],
              "exposure fraction of healthy step")
        equal(sum(r["comm_exposed_by_collective_s"].values()), r["comm_exposed_s"],
              "collective exposure closes")
        equal(r["su_exposed_s"] + r["so_exposed_s"], r["comm_exposed_s"], "SU/SO exposure closes")
        require(r["degraded_step_time_s"] >= r["step_time_s"], "impaired SO replay recomputed")
        trace = r["layer_update_trace"]
        # Forward requires 1/4 of CP, 1/3 of EP, and the first of two parameter gathers.
        coll = r["comm_service_by_collective_s"]
        fwd_network = (coll["cp_kv_and_dkv"] / 4 + coll["ep_dispatch_combine"] / 3
                       + sum(t for name, t in coll.items() if name.startswith("fsdp_ag_")) / 2)
        require(trace[0]["backward_start_s"] >= fwd_network - 1e-8,
                "first backward after forward network service")
        require([s["layer"] for s in trace] == list(reversed(range(r["gradient_bucket_count"]))),
                "all layers updated once in backward order")
        for s in trace:
            require(s["gradient_ready_s"] <= s["sync_start_s"] <= s["sync_end_s"] <= s["adam_start_s"]
                    <= s["update_done_s"] <= s["update_drained_s"], "per-layer dependencies")
        for prev, nxt in zip(trace, trace[1:]):
            require(prev["update_drained_s"] <= nxt["gradient_ready_s"], "one outstanding gradient")
            equal(sum(max(0., min(prev["sync_end_s"], b) - max(prev["sync_start_s"], a))
                      for a, b in nxt["backward_foreground_network_intervals_s"]), 0.,
                  "one network stream across prefetch, activation and gradient collectives")
            for start, end, credit in (("sync_start_s", "sync_end_s", "gradient_comm_hidden_s"),
                                       ("adam_start_s", "update_done_s", "optimizer_hidden_s")):
                actual = sum(max(0., min(prev[end], b) - max(prev[start], a))
                             for a, b in nxt["backward_compute_intervals_s"])
                equal(actual, prev[credit], "trace verifies " + credit)
        equal(trace[-1]["update_drained_s"], r["step_time_s"], "last update drained at step barrier")
        equal(trace[-1]["optimizer_hidden_s"] + trace[-1]["gradient_comm_hidden_s"], 0,
              "no successor credit for final layer")
    return {"status": "passed", "checks_executed": sum(checks.values()), "checks": dict(checks),
            "placements_per_policy": len(layered), "candidates_per_policy": len(layer_candidates),
            "feasible_per_policy": sum(r["status"] == "feasible" for r in layered)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--topology", type=Path, default=TOPOLOGY, help="Hardware and matching end-of-step study directory.")
    args = parser.parse_args()
    out = args.output.resolve()
    topology = args.topology.resolve()
    if out in {REFERENCE, topology, topology / "study"}:
        parser.error("Use a separate output directory for the paired study")
    sys.dont_write_bytecode = True
    scale_out, small = snapshot_inputs(out, topology)
    previous = json.loads((topology / "study/results.json").read_text(encoding="utf-8"))
    legacy, _ = run_arm(out / "historical", scale_out, small_scale_out=small, phase_consistent=False)
    base, base_candidates = run_arm(out / "baseline", scale_out, small_scale_out=small)
    layered, layer_candidates = run_arm(out, scale_out, small_scale_out=small, layerwise=True)
    checks = verify(layered, base, layer_candidates, base_candidates, previous, legacy)
    write_json(out / "verification.json", checks)
    from scripts.ubl_layer_exposure import write_exposure
    from scripts.ubl_layer_report import check_links, render
    sources = [*sorted((out / "inputs").glob("*")), *(REFERENCE / f for f in
               ("reproduce.py", "performance_model.py", "reliability_model.py")),
               *(ROOT / "supernode_sim/case_studies/weak_scaling" / f for f in
                 ("inputs.py", "performance.py", "ubl_rails.py", "ubl_group_timing.py", "ubl_layer_update.py")),
               ROOT / "supernode_sim/training_reliability.py", ROOT / "supernode_sim/config.py",
               ROOT / "supernode_sim/topology.py", REFERENCE / "report.css",
               *(ROOT / "scripts" / f for f in ("run_ubl_rail_study.py", "run_ubl_layer_study.py",
                                                "ubl_layer_exposure.py", "ubl_layer_report.py"))]
    write_json(out / "manifest.json", {
        "entrypoint": "report.html", "run": "python scripts/run_ubl_layer_study.py",
        "base_study": str(topology.relative_to(ROOT) if topology.is_relative_to(ROOT) else topology),
        "reference": str(REFERENCE.relative_to(ROOT)),
        "hardware_profiles": [f"inputs/ubl-{n}.yaml" for n in STUDY_FLEETS],
        "workload_and_model_inputs": ["inputs/scenario.json", "inputs/skill-inputs.yaml"],
        "matrix": "Latest wired PC16 study: 950DT, 2T/10T/20T, SU128/SU1024, four fleets, five workloads",
        "update_policies": {"results.json": "phase-bounded layerwise", "baseline/results.json": "phase-bounded end-of-step",
                            "historical/metrics.csv": "replay of the original whole-step overlap accounting"},
        "source_sha256": {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p):
                          hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    })
    focus = write_exposure(out, layered, base, base_candidates)
    render(out, layered, base, focus)
    checks["report"] = check_links(out)
    write_json(out / "verification.json", checks)
    print(out / "report.html")


if __name__ == "__main__":
    main()
