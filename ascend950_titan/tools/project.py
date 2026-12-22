"""Replay calibrated services through the same BF16 phase schedule."""
import json
from pathlib import Path
from statistics import mean, median

from tools import trace_fit
from tools.simulate import phases


def parameters(report):
    # Only training samples can affect the projection, including the gap
    # estimate. Never use the target run's aggregate timing for a transfer.
    samples = [r for r in report["samples"] if r["representative"] and r["split"] == "train"]
    if not samples or any(min(r["compute_ms"], r["communication_ms"]) <= 0 for r in samples):
        return None
    base = report["simulation"]
    if min(base["compute_ms"], base["communication_ms"]) <= 0:
        return None
    return dict(
        compute=median(r["compute_ms"] / base["compute_ms"] for r in samples),
        communication=median(r["communication_ms"] / base["communication_ms"] for r in samples),
        overlap_fraction=median(r["overlap_ms"] / min(r["compute_ms"], r["communication_ms"])
                                for r in samples),
        gap_ms=median(r["unclassified_ms"] for r in samples),
    )


def replay(case, factors, synthetic):
    """Keep projected wall = compute + communication - overlap + gap."""
    op = {k: v * factors["compute"] for k, v in case["operator_service_s"].items()}
    comm = {k: v * factors["communication"] for k, v in case["comm_service_by_collective_s"].items()}
    desired = min(sum(op.values()), sum(comm.values())) * factors["overlap_fraction"]
    overlap = min(desired, op["dense_and_shared"], comm["fsdp_ag_dense"])
    schedule = phases(op, comm, overlap)
    device_end = schedule["adam"]["end_s"]
    gap = factors["gap_ms"] / 1000
    events = []

    def emit(name, kind, start, duration, **args):
        if duration <= 0:
            return
        tid = {"step": 1, "compute": 2, "communication": 3, "gap": 4}[kind]
        events.append(dict(name=name, ph="X", pid=1, tid=tid, cat="training." + kind,
                           ts=start * 1e6, dur=duration * 1e6,
                           args=dict(synthetic=synthetic, basis="calibrated_prediction", **args)))

    emit("Calibrated prediction", "step", 0, device_end + gap, model=case["model"],
         cards=case["cards"], level="L1", tokens=case["workload"]["effective_tokens"])
    mapping = {"gather_exposed": "fsdp_ag_dense", "prefetch_dense": "fsdp_ag_dense",
               "ep_dispatch_combine_exposed": "ep_dispatch_combine", "reduce_scatter": "fsdp_rs_dense"}
    for stage, node in schedule.items():
        key = mapping.get(stage, stage)
        emit(key, "compute" if key in op else "communication",
             node["start_s"], node["duration_s"], operator=key, stage=stage)
    emit("Unclassified time (pooled)", "gap", device_end, gap)
    return {"traceEvents": events, "displayTimeUnit": "ms"}


def project(run: Path, report=None, reference: Path | None = None):
    """Create a loadable predicted timeline and optional out-of-sample errors."""
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    if reference:
        if reference.resolve() == run.resolve():
            raise ValueError("Calibration source must be a different run")
        source = read(reference / "fit/report.json")
        if report and (source["synthetic"], source["initialization"]) != (
                report["synthetic"], report["initialization"]):
            raise ValueError("Calibration and evaluation require the same weight mode and data origin")
    else:
        source = report
    factors = parameters(source)
    if factors is None:
        if reference:
            raise ValueError("Calibration source lacks compute or communication measurements")
        print("Skipping replay: missing device compute or communication samples")
        return
    case = read(run / "sim/result.json")["cases"][0]
    dest = run / "fit"
    dest.mkdir(exist_ok=True)
    trace = dest / "calibrated.trace.json"
    trace.write_text(json.dumps(replay(case, factors, source["synthetic"]), allow_nan=False), encoding="utf-8")
    prediction = trace_fit.simulation(trace)
    result = dict(prediction=prediction, factors=factors, synthetic=source["synthetic"],
                  initialization=source.get("initialization"), source_workload=source.get("workload"),
                  reference=str(reference) if reference else None, fit_steps=source["train_steps"])
    if report:
        rows = [r for r in report["samples"] if r["representative"]
                and (r["split"] == "holdout" or reference and r["split"] == "train")]
        if rows:
            result["eval_steps"] = [r["step"] for r in rows]
            for label, prior in (("before", report["simulation"]), ("after", prediction)):
                result[label + "_mape_pct"] = mean(
                    100 * abs(prior["wall_ms"] / r["wall_ms"] - 1) for r in rows)
        report["projection"] = result
        trace_fit.write_report(report, dest)
    (dest / "projection.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Replayed step: {prediction['wall_ms']:.3f} ms -> {trace}")
