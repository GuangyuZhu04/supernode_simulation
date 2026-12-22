#!/usr/bin/env python3
"""Inspect Ascend Chrome traces and calibrate a simulated training step offline."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from decimal import Decimal, InvalidOperation
import gzip
import json
import math
from pathlib import Path
import re
from statistics import mean, median


MS = {"s": 1000.0, "ms": 1.0, "us": 1e-3, "ns": 1e-6}
METRICS = ("wall_ms", "compute_ms", "communication_ms", "overlap_ms")
MARKERS = (r"^TrainStep#(\d+)$", r"^ProfilerStep#(\d+)$", r"^Step#(\d+)$")
BINS = 256


def events(path, precise=False):
    """Stream a Chrome event array, optionally wrapped in a traceEvents object.

    Device traces can be several GB. Discard each decoded event before loading
    the next chunk. displayTimeUnit only affects viewers, never ts or dur.
    """
    decoder = json.JSONDecoder(parse_float=Decimal if precise else float)
    data, pos = "", 0
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8-sig") as f:
        def refill():
            nonlocal data, pos
            chunk = f.read(1 << 20)
            if not chunk:
                raise ValueError(f"{path}: unexpected EOF or malformed Chrome trace")
            data, pos = data[pos:] + chunk, 0

        def peek():
            nonlocal pos
            while True:
                if pos == len(data):
                    refill()
                if not data[pos].isspace():
                    return data[pos]
                pos += 1

        def consume(token):
            nonlocal pos
            if peek() != token:
                raise ValueError(f"{path}: expected {token!r} in Chrome trace")
            pos += 1

        def value():
            nonlocal pos
            peek()
            while True:
                try:
                    obj, end = decoder.raw_decode(data, pos)
                except json.JSONDecodeError:
                    refill()
                    continue
                if end == len(data) and isinstance(obj, (int, float, Decimal)):
                    refill()
                    continue
                pos = end
                return obj

        wrapped = peek() == "{"
        if wrapped:
            consume("{")
            while True:
                if peek() == "}":
                    raise ValueError(f"{path}: missing traceEvents array")
                key = value()
                consume(":")
                if key == "traceEvents":
                    break
                value()
                if peek() != "}":
                    consume(",")
        consume("[")
        while peek() != "]":
            row = value()
            if not isinstance(row, dict):
                raise ValueError(f"{path}: expected Chrome event objects")
            yield row
            if peek() != "]":
                consume(",")
        consume("]")
        if wrapped:
            while peek() == ",":
                consume(",")
                value()
                consume(":")
                value()
            consume("}")


def spans(path, tracks=None, origin=None):
    """Yield complete intervals. Retain zero-duration simulator step markers."""
    def timestamp(raw):
        if origin is None:
            return float(raw)
        # Remove the epoch before converting Ascend fractional timestamps to
        # floats. In epoch ns, float(ts) + dur can lose an entire short kernel.
        if not origin:
            origin.append(int(Decimal(raw)))
        return float(Decimal(raw) - origin[0])

    stacks = defaultdict(list)
    for row in events(path, precise=origin is not None):
        key = row.get("pid"), row.get("tid")
        ph = row.get("ph")
        if ph == "M" and tracks is not None:
            label = str((row.get("args") or {}).get("name", ""))
            if row.get("name") == "process_name":
                tracks[key[0]] = label
            elif row.get("name") == "thread_name":
                tracks[key] = label
        if ph == "B":
            stacks[key].append(row)
            continue
        elif ph == "E" and stacks[key]:
            end = timestamp(row["ts"])
            row = stacks[key].pop()
            row["dur"] = end - timestamp(row["ts"])
        elif ph != "X":
            continue
        ts, dur = timestamp(row["ts"]), float(row["dur"])
        if not math.isfinite(ts) or not math.isfinite(dur) or dur < 0:
            raise ValueError(f"{path}: invalid time for {row.get('name')!r}")
        yield row, ts, ts + dur


def union(intervals):
    out = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1] = out[-1][0], max(out[-1][1], end)
        else:
            out.append((start, end))
    return out


def activity(start, end, rows, unit):
    """Union like intervals across streams before intersecting the two lanes."""
    if not (end > start and rows):
        raise ValueError("No device intervals in step. Check markers, units, collection and --mapping.")
    lanes, labels = defaultdict(list), defaultdict(list)
    for left, right, lane, label in rows:
        span = max(left, start) - start, min(right, end) - start
        if span[1] > span[0]:
            lanes[lane].append(span)
            labels[lane, label].append(span)
    if not lanes:
        raise ValueError("No recognized events intersect the selected window")
    scale = MS[unit]
    wall = end - start
    compute, comm = union(lanes["compute"]), union(lanes["communication"])
    i = j = 0
    overlap = 0.0
    while i < len(compute) and j < len(comm):
        a, b = compute[i]
        c, d = comm[j]
        overlap += max(0.0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1

    def total(ranges):
        return math.fsum(b - a for a, b in ranges)

    def bins(ranges):
        # Fraction of each normalized step bin covered by this lane.
        values = [0.] * BINS
        for a, b in ranges:
            x, y = BINS * a / wall, BINS * b / wall
            for idx in range(int(x), min(BINS, math.ceil(y))):
                values[idx] += min(y, idx + 1) - max(x, idx)
        return [round(v * 100) for v in values]

    top = sorted((dict(lane=lane, name=name, calls=len(ranges),
                       union_ms=total(union(ranges)) * scale)
                  for (lane, name), ranges in labels.items()),
                 key=lambda r: -r["union_ms"])[:20]
    x, y = total(compute), total(comm)
    return dict(wall_ms=wall * scale, compute_ms=x * scale, communication_ms=y * scale,
                overlap_ms=overlap * scale, unclassified_ms=max(0., wall - x - y + overlap) * scale,
                top=top, compute_bins=bins(compute), communication_bins=bins(comm))


def simulation(path, case_id=None, sim_rank="npu0", sim_step=None):
    """Read either training-fidelity or a full-detail discrete-event timeline."""
    if path.is_dir():
        path = path / "timeline.json"
    cases, ends = {}, {}
    for row, start, end in spans(path):
        if row.get("cat") == "training.step":
            cases[int(row["pid"])] = start, end, row["args"]
        match = re.fullmatch(r"train\.step(\d+)\.done", row.get("name", ""))
        if match:
            ends[int(match[1])] = end
    selected = []
    if cases:
        if case_id is None and len(cases) == 1:
            case_id = next(iter(cases))
        if case_id not in cases:
            raise ValueError(f"Choose one --case-id from {sorted(cases)} (Chrome pid)")
        start, end, args = cases[case_id]
        if args.get("level") == "L0" or args.get("limiting_resource"):
            raise ValueError("L0 is a resource lower bound. Use a scheduled L1–L4 trace.")
        info = dict(case_id=case_id, model=args.get("model"), cards=args.get("cards"),
                    level=args.get("level"), tokens=args.get("tokens"), basis=args.get("basis"))
        # Exclude attribution, estimated sub-operators and summary tracks.
        for row, a, b in spans(path):
            if int(row["pid"]) == case_id and row.get("cat") in ("training.compute", "training.communication"):
                selected.append((a, b, row["cat"].split(".")[1], row["args"]["operator"]))
    elif ends:
        step = max(ends) if sim_step is None else sim_step
        if step not in ends or (step > 0 and step - 1 not in ends):
            raise ValueError(f"Missing --sim-step {step} or its preceding step marker")
        start, end = ends.get(step - 1, 0.), ends[step]
        info = dict(step=step, rank=sim_rank, basis="discrete_simulation")
        for row, a, b in spans(path):
            if b <= start or a >= end or b <= a:
                continue
            args = row.get("args") or {}
            if args.get("kernel"):
                if args.get("rank") == sim_rank or sim_rank + "." in str(row.get("tid")):
                    selected.append((a, b, "compute", args["kernel"]))
            elif sim_rank in (args.get("src"), args.get("dst")) and all(
                    str(args.get(key)).startswith("npu") for key in ("src", "dst")):
                op = args.get("collective") or args.get("traffic_class") or args.get("operation")
                selected.append((a, b, "communication", op or "transfer"))
    else:
        raise ValueError("Expected training-fidelity L1–L4 or simulate --full-detail training timeline")
    return dict(path=str(path), **info, **activity(start, end, selected, "us"))


DEVICE = re.compile(r"kernel|ascend hardware|ai[_ ]?(?:core|cpu|vector)|mix_ai[cv]|\baic\b|\baiv\b|"
                    r"\bhccl\b|communication|hcom|hardware task", re.I)
COMM = re.compile(r"hccl|hcom|communication|all[_ -]?(?:reduce|gather|to[_ -]?all)|reduce[_ -]?scatter|"
                  r"broadcast|sendrecv", re.I)
HOST = re.compile(r"cpu_op|user_annotation|python|torch_op|runtime|^acl|^cann|^aten::|^c10d::|^autograd", re.I)


def classify(row, tracks, rules):
    args = row.get("args") or {}
    pid, tid = row.get("pid"), row.get("tid")
    name, cat = str(row.get("name", "")), str(row.get("cat", ""))
    task = str(args.get("Task Type", args.get("task_type", "")))
    track = f"{tracks.get(pid, '')} {tracks.get((pid, tid), '')}"
    context = f"{cat} {task} {track}"
    text = f"{name} {context}"
    for lane in ("ignore", "communication", "compute"):
        if lane in rules and rules[lane].search(text):
            return lane
    if HOST.search(cat) or HOST.search(name):
        return "ignore"
    # A host c10d launch also contains "all_reduce". Require device evidence.
    if not DEVICE.search(context):
        return "unknown"
    if COMM.search(text):
        return "communication"
    if re.search(r"memcpy|memset|event[_ ]?(?:record|wait)|notify[_ ]?(?:record|wait)|sdma", text, re.I):
        return "ignore"
    return "compute"


def rank_name(path, index):
    for part in (path, *path.parents[:3]):
        match = re.search(r"(?:^|[._-])rank[_-]?(\d+)(?:$|[._-])", part.name, re.I)
        if match:
            return f"rank{match[1]}"
        if part != path:
            matches = list(part.glob("profiler_info_*.json"))
            if len(matches) == 1 and matches[0].stem.split("_")[-1].isdigit():
                return "rank" + matches[0].stem.split("_")[-1]
    return f"file{index}"


def trace_files(path):
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise ValueError(f"Trace path not found: {path}")
    # Avoid counting an embedded msprof export twice in torch_npu output.
    for pattern in ("trace_view.json", "*.pt.trace.json", "msprof*.json", "*.trace.json", "trace.json", "*rank*.json"):
        found = sorted(p for p in [*path.rglob(pattern), *path.rglob(pattern + ".gz")] if p.is_file())
        if found:
            return found
    raise ValueError(f"No trace_view.json, *.pt.trace.json, msprof*.json or rank traces in {path}")


def real_steps(path, rank, unit, patterns, single, rules):
    tracks = {}
    origin = []
    synthetic = False
    train_steps = []
    candidates = [[] for _ in patterns]
    # Metadata often follows the kernels in a torch_npu export.
    for row, a, b in spans(path, tracks, origin):
        if (row.get("args") or {}).get("synthetic") is True:
            synthetic = True
        if b <= a:
            continue
        name = str(row.get("name", ""))
        train = re.fullmatch(MARKERS[0], name)
        if train:
            train_steps.append(int(train[1]))
        if single:
            continue
        for pattern, group in zip(patterns, candidates):
            match = pattern.search(name)
            if match:
                group.append((a, b, int(match[1]) if match.groups() else None))
                break
    marker, windows = ("device_envelope", [(-math.inf, math.inf, 0)]) if single else next(
        ((rx.pattern, group) for rx, group in zip(patterns, candidates) if group), (None, []))
    if not windows:
        raise ValueError(f"{path}: no step markers. Use --step-regex or --single-step for one isolated step.")
    windows.sort()
    if any(y[0] < x[1] for x, y in zip(windows, windows[1:])):
        raise ValueError(f"{path}: overlapping step markers. Choose a specific --step-regex.")
    starts = [a for a, _, _ in windows]
    buckets = [[] for _ in windows]
    counts, unknown = Counter(), Counter()
    for row, a, b in spans(path, origin=origin):
        if b <= a or b <= starts[0] or a >= windows[-1][1]:
            continue
        name = str(row.get("name", ""))
        if any(rx.search(name) for rx in patterns):
            continue
        lane = classify(row, tracks, rules)
        counts[lane] += 1
        if lane == "unknown":
            unknown[str(row.get("cat", "")) + " / " + name[:100]] += 1
        if lane not in ("compute", "communication"):
            continue
        i = max(0, bisect_right(starts, a) - 1)
        while i < len(windows) and windows[i][0] < b:
            if windows[i][1] > a:
                buckets[i].append((a, b, lane, name))
            i += 1
    summaries = []
    for i, ((a, b, step), bucket) in enumerate(zip(windows, buckets)):
        if single and bucket:
            a, b = min(e[0] for e in bucket), max(e[1] for e in bucket)
        if not bucket:
            raise ValueError(f"{path}: no device intervals in step {step}; check --mapping or profiling settings")
        start = Decimal(origin[0]) + Decimal(str(a))
        summaries.append(dict(step=step if step is not None else i, rank=rank,
                              start_in_trace_units=str(start), **activity(a, b, bucket, unit)))
    return summaries, dict(path=str(path), rank=rank, marker=marker, synthetic=synthetic,
                           train_step_markers=sorted(train_steps),
                           counts=dict(counts), unknown_top=[list(pair) for pair in unknown.most_common(10)])


def fit(steps, sim):
    """Use whole global steps for splitting, never individual ranks or events."""
    training = [row for row in steps if row["split"] == "train"]
    validation = [row for row in steps if row["split"] == "holdout"]

    def errors(rows, key, prediction):
        diffs = [prediction - row[key] for row in rows]
        pct = [100 * abs(d) / r[key] for d, r in zip(diffs, rows) if r[key] > 0]
        return dict(n=len(diffs), mae_ms=mean(map(abs, diffs)), bias_ms=mean(diffs),
                    mape_pct=mean(pct) if pct else None, mape_n=len(pct))

    metrics = {}
    for key in METRICS:
        prior = sim[key]
        required = ("compute_ms", "communication_ms") if key == "overlap_ms" else (key,)
        missing = [k for k in required if training and not any(row[k] > 0 for row in training)]
        valid = training and prior > 0 and not missing
        factor = median(r[key] / prior for r in training) if valid else None
        item = dict(sim_ms=prior, scale=factor, missing_lanes=missing,
                    calibrated_ms=prior * factor if factor is not None else None)
        for group, rows in (("train", training), ("holdout", validation)):
            if rows:
                item[group] = dict(before=errors(rows, key, prior),
                                   after=errors(rows, key, prior * factor) if factor is not None else None)
        metrics[key] = item
    return metrics


def training_metrics(directory, tokens):
    """Aggregate JSONL logged outside the profile marker across the full run."""
    grouped, roster = defaultdict(dict), set()
    for path in sorted(directory.glob("metrics.rank*.jsonl")):
        match = re.fullmatch(r"metrics\.rank(\d+)\.jsonl", path.name)
        if not match:
            continue
        rank = int(match[1])
        roster.add(rank)
        with path.open(encoding="utf-8-sig") as f:
            for number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                step = row["step"]
                if (not isinstance(step, int) or row["rank"] != rank or rank in grouped[step]
                        or not math.isfinite(row["wall_ms"]) or row["wall_ms"] <= 0
                        or not math.isfinite(row["peak_gib"]) or row["peak_gib"] < 0
                        or (rank == 0 and not all(math.isfinite(row[k]) for k in ("loss", "grad_norm")))):
                    raise ValueError(f"{path}:{number}: invalid or duplicate rank/step measurement")
                grouped[step][rank] = row
    if not grouped or roster != set(range(len(roster))):
        raise ValueError(f"{directory}: expected metrics.rank0.jsonl and contiguous rank files")
    out = []
    for step, rows in sorted(grouped.items()):
        if set(rows) != roster:
            raise ValueError(f"Incomplete training metrics at step {step}, missing ranks {sorted(roster-set(rows))}")
        slowest = max(rows.values(), key=lambda r: r["wall_ms"])
        out.append(dict(step=step, ranks=len(roster), loss=rows[0]["loss"], grad_norm=rows[0]["grad_norm"],
                        wall_ms=slowest["wall_ms"], slowest_rank=slowest["rank"],
                        peak_gib=max(row["peak_gib"] for row in rows.values()),
                        tokens_per_s=1000 * tokens / slowest["wall_ms"] if tokens else None))
    return out


def verify_run(directory, training, sources):
    """Check the full capture before applying --skip or reserving holdout steps."""
    if not directory or not (directory / "run.json").is_file():
        return {}
    run = json.loads((directory / "run.json").read_text(encoding="utf-8-sig"))
    if not isinstance(run, dict) or not isinstance(run.get("workload", {}), dict):
        raise ValueError("Invalid run.json or workload")
    workload = run.get("workload", {})
    if "steps" in run and len(training) != run["steps"]:
        raise ValueError(f"Training logs contain {len(training)} steps, expected {run['steps']} per run.json")
    if "cards" in workload and training[0]["ranks"] != workload["cards"]:
        raise ValueError(f"Training logs contain {training[0]['ranks']} ranks, expected {workload['cards']} per run.json")

    profile = run.get("profile")
    if profile is not None and any(s["train_step_markers"] for s in sources):
        if (not isinstance(profile, list) or len(profile) != 2 or not all(type(i) is int for i in profile)
                or profile[0] >= profile[1]):
            raise ValueError("Expected run.json profile to be a nonempty [start, end) interval")
        ranks = run.get("profile_ranks")
        if not isinstance(ranks, list) or not all(type(i) is int for i in ranks) or len(set(ranks)) != len(ranks):
            raise ValueError("Expected run.json profile_ranks to contain unique rank IDs")
        observed = defaultdict(list)
        for source in sources:
            observed[source["rank"]].extend(source["train_step_markers"])
        if len(observed) != len(ranks):
            raise ValueError(f"Captured {len(observed)} ranks, expected {len(ranks)} per run.json profile_ranks")
        expected = range(*profile)
        for rank, steps in observed.items():
            if len(steps) != len(expected) or sorted(steps) != list(expected):
                raise ValueError(f"{rank} TrainStep markers do not cover run.json profile [{profile[0]}, {profile[1]})")
    return {"initialization": run.get("initialization"), "workload": workload}


def analyze(opts):
    raw_rules = json.loads(opts.mapping.read_text(encoding="utf-8-sig")) if opts.mapping else {}
    if not isinstance(raw_rules, dict) or set(raw_rules) - {"ignore", "compute", "communication"}:
        raise ValueError("Mapping must be a JSON object with ignore, compute or communication regexes")
    rules = {key: re.compile(pattern, re.I) for key, pattern in raw_rules.items()}
    patterns = [re.compile(rx) for rx in ([opts.step_regex] if opts.step_regex else MARKERS)]
    sim = simulation(opts.sim, opts.case_id, opts.sim_rank, opts.sim_step) if opts.sim else None
    tokens = opts.tokens if opts.tokens is not None else (sim or {}).get("tokens")
    if tokens is not None and (not math.isfinite(tokens) or tokens <= 0 or int(tokens) != tokens):
        raise ValueError("Provide a positive global token count per optimizer step")
    training = training_metrics(opts.metrics, tokens) if opts.metrics else []
    samples, sources, by_step = [], [], defaultdict(dict)
    for index, path in enumerate(trace_files(opts.real)):
        rank = rank_name(path, index)
        rows, source = real_steps(path, rank, opts.real_unit, patterns, opts.single_step, rules)
        sources.append(source)
        for row in rows:
            step = row["step"]
            if rank in by_step[step]:
                raise ValueError(f"Duplicate rank/step {rank}/{step}. Isolate one run.")
            by_step[step][rank] = row
            samples.append(row)
    run = verify_run(opts.metrics, training, sources)
    ids = sorted(by_step)[opts.skip:]
    if not ids or opts.skip < 0 or opts.holdout < 0:
        raise ValueError("Check --skip and --holdout. At least one complete step is needed.")
    if sim and opts.holdout >= len(ids) and not (len(ids) == opts.holdout == 1):
        raise ValueError("--holdout must leave at least one training step")
    ranks = {s["rank"] for s in sources}
    if len({s["marker"] for s in sources}) > 1:
        raise ValueError("Ranks use different step markers. Set --step-regex for a consistent window.")
    holdout = set(ids[-opts.holdout:]) if sim and opts.holdout and len(ids) > 1 else set()
    representatives = []
    for step, rows in sorted(by_step.items()):
        if step in ids and set(rows) != ranks:
            raise ValueError(f"Missing ranks at step {step}: {sorted(ranks-set(rows))}. Check rank directories.")
        rep = max(rows.values(), key=lambda x: x["wall_ms"])
        split = "train" if sim and len(ids) > opts.holdout else "inspect"
        if step in holdout:
            split = "holdout"
        if step not in ids:
            split = "skip"
        else:
            representatives.append(rep)
        for row in rows.values():
            row.update(split=split, representative=row is rep)
    metrics = fit(representatives, sim) if sim else {}
    synthetic = opts.synthetic or run.get("initialization") == "demo" or any(s["synthetic"] for s in sources)
    return dict(schema_version=1, synthetic=synthetic, **run,
                real_unit=opts.real_unit,
                tokens=tokens, training=training, metrics_dir=str(opts.metrics) if opts.metrics else None,
                mapping=raw_rules, sources=sources, simulation=sim, samples=samples,
                representative="max_wall_ms_per_step", calibration="median_real_over_sim_per_metric",
                train_steps=[x["step"] for x in representatives if x["split"] == "train"],
                holdout_steps=sorted(holdout), metrics=metrics)


def write_report(report, out):
    out.mkdir(parents=True, exist_ok=True)

    def dump(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)

    (out / "report.json").write_text(dump(report), encoding="utf-8")
    calibration = {key: value for key, value in report.items() if key not in ("samples", "training")}
    (out / "calibration.json").write_text(dump(calibration), encoding="utf-8")
    with (out / "steps.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("step", "rank", "split", "representative",
                                "start_in_trace_units", *METRICS, "unclassified_ms"), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(report["samples"], key=lambda r: (r["step"], r["rank"])))
    if report["training"]:
        with (out / "training.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=tuple(report["training"][0]))
            writer.writeheader()
            writer.writerows(report["training"])
    template = Path(__file__).with_name("trace_report.html").read_text(encoding="utf-8")
    data = json.dumps(report, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    (out / "report.html").write_text(template.replace("__REPORT_DATA__", data), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", type=Path, required=True, help="One rank trace or one multi-rank run directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, help="Run directory containing all metrics.rank{N}.jsonl files")
    parser.add_argument("--tokens", type=int, help="Global tokens per optimizer step (default simulator tokens)")
    parser.add_argument("--sim", type=Path, help="training-fidelity trace or simulate --full-detail timeline.json")
    parser.add_argument("--case-id", type=int, help="Select the pid of a training-fidelity case")
    parser.add_argument("--sim-step", type=int, help="Discrete simulation step (default last)")
    parser.add_argument("--sim-rank", default="npu0", help="Discrete simulation rank")
    parser.add_argument("--real-unit", choices=MS, default="us", help="Chrome ts/dur unit (default us)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--step-regex", help="Marker name regex with optional integer first capture group")
    group.add_argument("--single-step", action="store_true", help="One isolated step per rank file, device envelope")
    parser.add_argument("--skip", type=int, default=0, help="Skip the first N global steps")
    parser.add_argument("--holdout", type=int, default=1, help="Reserve final N global steps, 0 disables validation")
    parser.add_argument("--mapping", type=Path, help="Custom JSON regexes for ignore, communication, compute")
    parser.add_argument("--synthetic", action="store_true", help="Label the entire run as synthetic")
    opts = parser.parse_args(argv)
    try:
        report = analyze(opts)
        write_report(report, opts.out)
    except (OSError, ValueError, TypeError, KeyError, re.error, InvalidOperation, OverflowError) as exc:
        parser.error(str(exc))
    print(f"Report: {opts.out / 'report.html'}")
    if report["metrics"]:
        print("wall_ms", json.dumps(report["metrics"]["wall_ms"], allow_nan=False))
    return report


if __name__ == "__main__":
    main()
