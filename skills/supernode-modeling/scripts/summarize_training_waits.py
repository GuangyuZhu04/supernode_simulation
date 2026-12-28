#!/usr/bin/env python3
"""Audit the primary rank's initial collective waits in a training DAG export.

Group spans measure earliest to latest admission. A primary wait starts at
the primary admission and stops at that last arrival. Only groups spanning
multiple simulated states get samples. No rank multiplicities are applied.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from math import ceil, floor, fsum, isclose, isfinite
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Invalid CSV header in {path}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Invalid row {reader.line_num} in {path}")
            yield row


def union(intervals):
    out = []
    for a, b in sorted(intervals):
        if not (0 <= a <= b and isfinite(b)):
            raise ValueError("Invalid device interval")
        if a == b:
            continue
        if out and out[-1][1] >= a:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def duration(intervals, local):
    waits = union(intervals)
    i = 0
    hidden = []
    for a, b in waits:
        while i < len(local) and local[i][1] <= a:
            i += 1
        j = i
        while j < len(local) and local[j][0] < b:
            hidden.append(min(b, local[j][1]) - max(a, local[j][0]))
            j += 1
    total = fsum(end - start for start, end in waits)
    return total, max(0.0, total - fsum(hidden))


def percentile(values, p):
    values = sorted(values)
    i = (len(values) - 1) * p
    return values[floor(i)] + (values[ceil(i)] - values[floor(i)]) * (i - floor(i))


def check(a, b, label):
    if not isclose(a, b, rel_tol=1e-9, abs_tol=1e-11):
        raise ValueError(f"Mismatch in {label}: {a} vs {b}")


def summarize(coverage, arrivals, events):
    """Join by program cohort, including the node and bucket identity, never by time."""
    by_id = {}
    for r in arrivals:
        cohort = r["cohort"]
        if not cohort or cohort in by_id:
            raise ValueError("Missing or duplicate collective id")
        by_id[cohort] = r
    local = []
    groups = defaultdict(list)
    all_waits = []
    eligible = set()
    for e in events:
        begin = float(e["start_s"])
        if e["kind"] not in ("hccl", "compute", "ep"):
            raise ValueError("Unrecognized operation type")
        if e["kind"] != "hccl":
            local.append((begin, float(e["end_s"])))
            continue
        if not e["cohort"]:
            continue
        r = by_id.pop(e["cohort"], None)
        if r is None or any(r[k] != e[k] for k in ("op", "group", "node", "bucket", "phase", "layer")):
            raise ValueError(f"Unmatched or repeated primary cohort {e['cohort']}")
        end = float(e["body_start_s"])
        first = float(r["first_s"])
        if not 0 <= first <= begin <= end <= float(e["end_s"]):
            raise ValueError("Unordered arrival or wait interval")
        check(end, float(r["last_s"]), "cohort release")
        check(end - begin, float(e["rendezvous_wait_s"]), "primary wait")
        if not 1 <= int(r["classes"]) <= int(r["physical_ranks"]):
            raise ValueError("Invalid group state count")
        if int(r["classes"]) == 1:
            check(begin, end, "single-class wait")
            if r["arrival_span_s"]:
                raise ValueError("A single state cannot measure arrival skew")
            continue
        key = e["op"], e["group"], e["collective"], e["window"]
        if int(e["calls"]) != 1:
            raise ValueError("Wait quantiles require one bucket per scheduled event")
        check(end - first, float(r["arrival_span_s"]), "arrival span")
        if end > begin and (not r["witness_rank"] or not r["last_arrival_class"]):
            raise ValueError("Missing last-arrival witness")
        groups[key].append((begin, end, end - first, r))
        all_waits.append((begin, end))
    local = union(local)
    stats = []
    for record in coverage:
        row = {k: record[k] for k in ("op", "group", "kind", "window", "mode")}
        row.update({k: int(record[k]) for k in ("calls", "physical_ranks", "primary_classes")})
        row.update(
            samples=0,
            positive=None,
            span_p50_us=None,
            span_p95_us=None,
            wait_p50_us=None,
            wait_p95_us=None,
            wait_max_us=None,
            wait_union_ms=None,
            exposed_wait_ms=None,
            peak_phase=None,
            peak_layer=None,
            peak_node=None,
            peak_bucket=None,
            last_class=None,
            witness_rank=None,
        )
        stats.append(row)
        if record["mode"] != "rendezvous":
            continue
        key = record["op"], record["group"], record["kind"], record["window"]
        values = groups.pop(key, [])
        if len(values) != row["calls"] or not values:
            raise ValueError(f"Missing modeled waits in {key}")
        if any(
            int(r["classes"]) != row["primary_classes"] or int(r["physical_ranks"]) != row["physical_ranks"]
            for _, _, _, r in values
        ):
            raise ValueError(f"Group coverage mismatch in {key}")
        spans = [s for _, _, s, _ in values]
        waits = [b - a for a, b, _, _ in values]
        check(fsum(waits), float(record["rank_wait_s"]), "per-call wait sum")
        total, exposed = duration(((a, b) for a, b, _, _ in values), local)
        peak = max(waits)
        row.update(
            samples=len(values),
            positive=sum(w > 0 for w in waits),
            span_p50_us=percentile(spans, 0.5) * 1e6,
            span_p95_us=percentile(spans, 0.95) * 1e6,
            wait_p50_us=percentile(waits, 0.5) * 1e6,
            wait_p95_us=percentile(waits, 0.95) * 1e6,
            wait_max_us=peak * 1e6,
            wait_union_ms=total * 1e3,
            exposed_wait_ms=exposed * 1e3,
        )
        if peak:
            r = values[waits.index(peak)][3]
            row.update(
                peak_phase=r["phase"],
                peak_layer=int(r["layer"]),
                peak_node=int(r["node"]),
                peak_bucket=int(r["bucket"]),
                last_class=int(r["last_arrival_class"]),
                witness_rank=int(r["witness_rank"]),
            )
        eligible.add(key)
    if groups:
        raise ValueError("Primary collective without a matching coverage row")
    if not stats:
        raise ValueError("Expected collective coverage for at least one operation")
    whole, exposed = duration(all_waits, local)
    return dict(
        operations=stats,
        modeled_groups=len(eligible),
        samples=len(all_waits),
        wait_union_ms=whole * 1e3 if all_waits else None,
        exposed_wait_ms=exposed * 1e3 if all_waits else None,
    )


def analyze(root):
    summary = json.loads((root / "summary.json").read_bytes())
    checks = {}
    for case in summary["cases"]:
        level = case["level"]
        if level == "L0":
            continue
        if level not in {"L1", "L2", "L3", "L4"} or level in checks:
            raise ValueError("Invalid or repeated execution level")
        folder = root / level
        path = folder / "rendezvous.csv"
        stats = summarize(
            rows(folder / "group_coverage.csv"),
            rows(path) if path.is_file() else [],
            rows(folder / "events.csv"),
        )
        if stats["samples"] or case.get("waiting_s"):
            check((stats["wait_union_ms"] or 0) * 1e-3, case["waiting_s"], "global wait union")
            check((stats["exposed_wait_ms"] or 0) * 1e-3, case["exposed_wait_s"], "global exposed wait")
        checks[level] = stats
    if not checks:
        raise ValueError("L0 has no scheduled arrivals")
    for level, stats in checks.items():
        with (root / level / "waits.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(stats["operations"][0]))
            writer.writeheader()
            writer.writerows(stats["operations"])
    (root / "waits.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path, help="DAG output folders with summary.json")
    args = p.parse_args()
    for root in args.runs:
        try:
            data = analyze(root)
        except (ValueError, KeyError, OSError, csv.Error) as e:
            p.error(f"{root}: {e}")
        print(root, {key: q["samples"] for key, q in data.items()})


if __name__ == "__main__":
    main()
