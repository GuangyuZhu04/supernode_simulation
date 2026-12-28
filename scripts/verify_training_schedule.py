"""Verify independent CLI reruns and the multi-step, all-rank example."""

from __future__ import annotations

import argparse
import csv
import gzip
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path


def read(path):
    content = path.read_bytes()
    return json.loads(gzip.decompress(content) if path.suffix == ".gz" else content)


def csvrows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f, strict=True)
        if not rows.fieldnames or len(rows.fieldnames) != len(set(rows.fieldnames)):
            raise ValueError(f"Invalid or duplicate columns in {path}")
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(
                    f"Inconsistent column count in {path} line {rows.line_num}"
                )
            yield row


def check(a, b, msg):
    if not isclose(a, b, rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError(f"{msg}: {a} != {b}")


def activity(trace, expected):
    spans = read(trace)["traceEvents"]
    elapsed = fsum(
        s.get("dur", s.get("args", {}).get("duration_s", 0) * 1e6)
        for s in spans
        if s.get("cat") == "training.activity"
    )
    check(elapsed / 1e6, expected, "Trace activity")


def _omit_null_fields(obj):
    if isinstance(obj, dict):
        return {k: _omit_null_fields(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_omit_null_fields(v) for v in obj]
    return obj


def replay(root, dataset):
    primary = root / dataset / "selected" / "L4"
    export = root / "trace" / dataset
    for before, after in (
        ("graph.json.gz", "graph.resolved.json.gz"),
        ("schedule.json", "schedule.resolved.json"),
        ("study.json", "L4/study.json"),
    ):
        if _omit_null_fields(read(primary / before)) != _omit_null_fields(
            read(export / after)
        ):
            raise ValueError(f"CLI inputs differ from {dataset}/{before}")
    original = read(primary / "summary.json")
    (case,) = read(export / "summary.json")["cases"]
    for k in (
        "step_s",
        "global_step_s",
        "compute_s",
        "exposed_s",
        "single_exposed_s",
        "multi_exposed_s",
        "overlap_s",
        "idle_s",
        "waiting_s",
        "comm_s",
        "events",
    ):
        check(original[k], case[k], k)
    for k in ("flops", "HBM", "SU", "SO"):
        check(original["work"][k], case["work"][k], k)
    max_error = 0.0
    records = read(primary / "events.json.gz")
    marks = 0
    for ev, actual in zip(records, csvrows(export / "L4/events.csv"), strict=True):
        if any(
            str(ev[k]) != actual[k]
            for k in ("node", "op", "stream", "recipe", "bucket")
        ):
            raise ValueError("Event identity differs")
        for key in (
            "ready_s",
            "start_s",
            "active_s",
            "end_s",
            "duration_s",
            "rendezvous_wait_s",
            "control_s",
            "host_ready_s",
        ):
            error = abs(ev.get(key, 0) - float(actual[key] or 0))
            max_error = max(max_error, error)
        marks_now = json.loads(actual["part_record_s"] or "{}")
        if marks_now != json.loads(ev.get("part_record_s") or "{}"):
            raise ValueError("Intra-operation record differs from primary run")
        if marks_now:
            for end in marks_now.values():
                if not float(actual["start_s"]) <= end <= float(actual["end_s"]):
                    raise ValueError("Record outside producer")
                marks += 1
    if marks != (148 if dataset == "matched" else 0):
        raise ValueError(f"Unexpected milestone count for {dataset}")
    if max_error > 1e-10:
        raise ValueError(f"Changed event clock: {max_error}")
    sub = case["port_summary"]
    check(sub["payload_bytes"], sub["integrated_payload_bytes"], "integrated payload")
    check(
        sub["payload_bytes"],
        original["work"]["SU"] + original["work"]["SO"],
        "network work",
    )
    check(
        fsum(float(r["service_s"]) for r in csvrows(export / "L4/mgraph_path.csv")),
        case["global_step_s"],
        "critical path",
    )
    activity(export / "traces/L4.trace.json", case["step_s"])
    return dict(
        events=len(records),
        max_clock_error_ns=max_error * 1e9,
        milestones=marks,
        intervals=sub["intervals"],
        payload_bytes=sub["payload_bytes"],
        port_max_error_bytes=sub["max_integral_error_bytes"],
    )


def joint(root):
    out = root / "joint"
    cases = read(out / "summary.json")["cases"]
    if [c["level"] for c in cases] != [f"L{i}" for i in range(5)]:
        raise ValueError("Expected five joint levels")
    result = []
    for q in cases:
        level = q["level"]
        f = q["physical"]
        check(f["payload_bytes"], 41308672 * 3, "physical bytes")
        check(f["hbm_bytes"], 2 * f["payload_bytes"], "communication memory")
        check(
            f["payload_bytes"],
            fsum(item["rx_bytes"] for item in f["rank_work"].values()),
            "receive total",
        )
        check(
            f["payload_bytes"],
            fsum(item["tx_bytes"] for item in f["rank_work"].values()),
            "send total",
        )
        bound = max(q["resource_bounds_s"].values())
        if q.get("global_step_s", q["step_s"]) + 1e-12 < bound:
            raise ValueError("Device below physical bound")
        row = dict(
            level=level,
            elapsed_us=q.get("global_step_s", q["step_s"]) * 1e6,
            resource_bound_us=bound * 1e6,
            ranks=f["ranks"],
            payload_bytes=f["payload_bytes"],
        )
        if level != "L0":
            activity(out / q["trace_file"], q["step_s"])
            check(q["port_summary"]["payload_bytes"], f["payload_bytes"], "port bytes")
            check(
                fsum(
                    float(x["elapsed_s"]) for x in csvrows(out / level / "updates.csv")
                ),
                q["global_step_s"],
                "step sum",
            )
            check(q["mgraph_max_error_s"], 0.0, "host and phase audit")
            for r in q["rank_activity"]:
                check(
                    r["step_s"],
                    fsum(
                        r[k]
                        for k in [
                            "compute_only_s",
                            "overlap_s",
                            "single_exposed_s",
                            "multi_exposed_s",
                            "idle_s",
                        ]
                    ),
                    "rank partition",
                )
            row.update(
                updates_us=[r["elapsed_s"] * 1e6 for r in q["iterations"]["updates"]],
                l2_hbm_bound_s=q["board"]["bound_s"],
                clock_error_ns=q["mgraph_max_error_s"] * 1e9,
            )
        result.append(row)
    return result


def windows(root):
    """A three-bucket gather cannot be counted twice in the outer graph."""
    out = root / "window"
    cases = read(out / "summary.json")["cases"]
    if [c["level"] for c in cases] != [f"L{i}" for i in range(5)]:
        raise ValueError("Expected all five window levels")
    results = []
    for case in cases:
        level = case["level"]
        path = out / level
        probes = list(csvrows(path / "physical_windows.csv"))
        if [(int(p["node"]), int(p["bucket"])) for p in probes] != [
            (0, i) for i in range(3)
        ]:
            raise ValueError("Expected one probe per DenseAG bucket")
        payload = fsum(float(q["payload_bytes"]) for q in probes)
        check(payload, 229376 + 114688 + 175616, "DenseAG total")
        for probe in probes:
            check(
                float(probe["su_sent_bytes"]) + float(probe["so_sent_bytes"]),
                float(probe["payload_bytes"]),
                "DenseAG domains",
            )
        if level != "L0":
            activity(out / case["trace_file"], case["step_s"])
            check(case["mgraph_max_error_s"], 0, "window MGraph residual")
            calls = [q for q in csvrows(path / "events.csv") if q["window"]]
            for probe, job in zip(probes, calls, strict=True):
                if (job["window"], job["bucket"], job["algorithm"]) != (
                    probe["name"],
                    probe["bucket"],
                    "hierarchical",
                ):
                    raise ValueError("Incorrect window projection")
                for lane in ("su", "so"):
                    check(
                        float(probe[lane + "_sent_bytes"]),
                        float(job[lane + "_bytes"]),
                        lane,
                    )
                check(
                    float(probe["isolated_transport_s"]),
                    float(job["isolated_transport_s"]),
                    "probe",
                )
                if float(job["duration_s"]) + 1e-12 < float(
                    probe["isolated_transport_s"]
                ):
                    raise ValueError("Outer service below the isolated probe")
        results.append(dict(level=level, buckets=len(probes), payload_bytes=payload))
    return results


def racks(root):
    """Reconcile all simultaneous DP groups and check the known inventory."""
    folder = root / "racks"
    manifest = read(folder / "manifest.json")
    if manifest["observed"] != dict(cards=256, hosts=32, racks=7, planes=2):
        raise ValueError("Unexpected inventory")
    expected = {
        (layout, algorithm, groups)
        for layout in ("contiguous", "interleaved")
        for algorithm in ("ring", "recursive", "hierarchical")
        for groups in (1, 2, 4, 8)
    }
    filenames = {"comparison.json", "comparison.csv"}
    for layout, algorithm, groups in expected:
        filenames.update(
            f"{layout}-{algorithm}-{groups}/{file}.json"
            for file in ("study", "graph", "schedule", "ports", "summary")
        )
    if set(manifest["files"]) != filenames:
        raise ValueError("Missing or unrecognized physical group artifacts")
    for name, digest in manifest["files"].items():
        path = folder / name
        if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid physical group artifact: {name}")
    items = read(folder / "comparison.json")
    comparisons = {(r["layout"], r["algorithm"], r["groups"]): r for r in items}
    if set(comparisons) != expected or len(items) != len(expected):
        raise ValueError(
            "Expected two placements, three algorithms and four group counts"
        )
    for (layout, algorithm, groups), row in comparisons.items():
        case = folder / f"{layout}-{algorithm}-{groups}"
        place = read(case / "schedule.json")["physical"]["placement"]
        if (
            len(place) != groups * 32
            or len({q["host"] for q in place}) != 32
            or len({q["rack"] for q in place}) != 7
            or len({q["plane"] for q in place}) != 2
        ):
            raise ValueError("Unexpected number of participants or locations")
        report = read(case / "summary.json")
        fabric = report["physical"]
        check(report["global_step_s"] * 1e6, row["global_us"], "group end")
        check(fabric["cross_plane_bytes"], row["cross_plane_bytes"], "plane payload")
        check(fabric["payload_bytes"], groups * 32 * 20570112, "shared host payload")
        check(
            report["port_summary"]["integrated_payload_bytes"],
            fabric["payload_bytes"],
            "link audit",
        )
        check(
            row["cross_plane_pct"],
            100 * fabric["cross_plane_bytes"] / fabric["payload_bytes"],
            "crossing share",
        )
        check(
            row["relative_to_one"],
            row["global_us"] / comparisons[layout, algorithm, 1]["global_us"],
            "group ratio",
        )
        check(report["mgraph_max_error_s"], 0, "group MGraph")
    return dict(
        scenarios=len(items),
        inventory=manifest["observed"],
        max_integral_error_bytes=max(r["integral_error_bytes"] for r in items),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--runs",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs/pangu-schedule-v3",
    )
    p.add_argument(
        "--demo", action="store_true", help="Only verify the two synthetic examples"
    )
    args = p.parse_args()
    root = args.runs
    result = (
        {}
        if args.demo
        else {name: replay(root, name) for name in ["matched", "issue6"]}
    )
    if not args.demo:
        result["racks"] = racks(root)
    result["joint"] = joint(root)
    result["window"] = windows(root)
    filename = "demo-verification.json" if args.demo else "verification.json"
    (root / filename).write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf8"
    )
    print(result)


if __name__ == "__main__":
    main()
