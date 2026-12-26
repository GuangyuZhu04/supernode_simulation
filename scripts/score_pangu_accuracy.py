"""Score frozen PanGu L4 runs without loading the simulator or fitting parameters.

Each <dataset>/<variant>/L4/frozen.json commits a run. Incomplete runs with no
manifest are ignored. A broken manifest, missing output or digest mismatch fails
the score before results are written. Only rank-local activity is comparable to
experiments 8 and 9. Issue #6 supplies a host clock only.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from itertools import combinations
import json
from math import fsum, isclose, isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "outputs"
RUNS = ROOT / "pangu-accuracy-v2"
REFERENCE = ROOT / "pangu-trace-comparison"
ORDER = ("base", "streams", "ranks", "moe", "fsdp", "control", "operators", "gemm",
         "grouped", "layout", "phases", "panels")
WEIGHTS = {
    "dense_ag",
    "dense_rs",
    "expert_ag",
    "expert_rs",
    "dense_ar",
    "table_ag",
    "table_rs",
    "table_ar",
    "vis_ar",
    "unsharded",
}
EXCHANGE = {"cp", "table", "boundary"}
STEP = ("device", "compute", "comm", "overlap", "exposed", "one", "multi", "multi_exposed", "aa", "aw", "cpw")
PARTS = {
    "mHC 与归一化": ("mhc", {"mHC 与归一化", "mhc_norm"}),
    "Engram": ("engram", {"Engram 门控", "engram"}),
    "Router 与 TopK": ("router", {"Router", "Router 统计与 TopK", "router"}),
    "全局 FA": ("fa", {"全局注意力", "attention"}),
    "滑窗 FA": ("swa", {"滑窗注意力", "swa"}),
    "MegaMoE": ("moe", {"路由专家", "共享专家", "shared", "routed"}),
}


def number(value):
    return None if value is None or value == "" else float(value)


def check(a, b, label):
    if not isclose(a, b, abs_tol=1e-6, rel_tol=1e-10):
        raise ValueError(f"{label}: {a} != {b}")


def read_frozen(folder: Path):
    manifest = json.loads((folder / "frozen.json").read_bytes())
    if (manifest["dataset"], manifest["step"], manifest["level"]) != (
        folder.parents[1].name,
        folder.parent.name,
        4,
    ):
        raise ValueError(f"Identity mismatch for {folder}")
    required = {"summary.json", "events.json.gz", "recipes.json.gz"}
    if not required <= set(manifest["outputs"]):
        raise ValueError(f"Incomplete frozen outputs for {folder}")
    data = {}
    for name, expected in manifest["outputs"].items():
        file = folder / name
        if name != file.name or file.is_symlink() or not file.is_file():
            raise ValueError(f"Invalid or missing frozen output: {name}")
        raw = file.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Frozen hash mismatch: {file}")
        if name in required:
            data[name] = raw
    return (
        json.loads(data["summary.json"]),
        json.loads(gzip.decompress(data["events.json.gz"])),
        json.loads(gzip.decompress(data["recipes.json.gz"])),
    )


def discover(root):
    def order(p):
        step = p.parent.name
        key = step.split("-")[0]
        return (p.parents[1].name != "matched", ORDER.index(key) if key in ORDER else len(ORDER), step)

    return sorted(
        (m.parent for m in root.glob("*/*/L4/frozen.json") if m.parents[2].name in ("matched", "issue6")),
        key=order,
    )


def references(folder):
    result = {}
    for name in ("step", "comm", "comm_pairs", "compute", "gemm", "issue6_wall"):
        with (folder / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
            result[name] = list(csv.DictReader(f))
    return result


def intervals(events, aliases):
    """Sweep half-open operation spans. A fused EP transfer is local activity.

    Per-family windows and pair intersections use the same per-call multiplicity
    as comm.csv. Aggregate overlap metrics always count the interval once.
    """
    edges = defaultdict(list)
    ops = defaultdict(Counter)
    pairs = Counter()
    totals = Counter()
    for i, e in enumerate(events):
        name = e["op"]
        tag = None
        if e["kind"] == "hccl":
            if name == "范数标量 AR":
                name += "@" + e["stream"]
            tag = aliases.get(name, "unmapped:" + name)
            ops[tag]["calls"] += e["calls"]
        elif e["kind"] not in ("compute", "ep"):
            raise ValueError(f"Unrecognized event type: {e['kind']}")
        if not 0 <= e["start_s"] < e["end_s"] or not isfinite(e["end_s"]):
            raise ValueError(f"Invalid duration at event {i}")
        edges[e["start_s"]].append((1, i, tag))
        edges[e["end_s"]].append((-1, i, tag))
    active = {}
    last = 0.0
    for t, changes in sorted(edges.items()):
        dt = (t - last) * 1000
        local = None in active.values()
        ext = [k for k in active.values() if k]
        tags = set(ext)
        n = len(ext)
        if local:
            totals["compute"] += dt
        if n:
            totals["comm"] += dt
            totals["overlap" if local else "exposed"] += dt
            if n >= 2:
                totals["multi"] += dt
            if not local:
                totals["one" if n == 1 else "multi_exposed"] += dt
            if tags & EXCHANGE:
                totals["aa"] += dt
                if tags & WEIGHTS:
                    totals["aw"] += dt
                    if "cp" in tags:
                        totals["cpw"] += dt
            for k in ext:
                ops[k]["window"] += dt
                ops[k]["overlap" if local else "exposed"] += dt
                if not local and n == 1:
                    ops[k]["only_exposed"] += dt
            for pair in combinations(sorted(ext), 2):
                pairs[pair] += dt
        for sign, i, tag in sorted(changes):
            if sign > 0:
                active[i] = tag
            else:
                del active[i]
        last = t
    totals["device"] = totals["compute"] + totals["exposed"]
    totals["step"] = last * 1000
    check(totals["comm"], totals["overlap"] + totals["exposed"], "communication")
    check(totals["one"], fsum(v["only_exposed"] for v in ops.values()), "exclusive exposure")
    return totals, ops, pairs


def union_ms(rows):
    spans = sorted((e["start_s"], e["end_s"]) for e in rows)
    if not spans:
        return None
    total = end = 0.0
    for left, right in spans:
        total += max(0.0, right - max(end, left))
        end = max(end, right)
    return total * 1000


def compute_windows(events, observed, matched):
    local = [e for e in events if e["kind"] in ("compute", "ep")]
    groups = defaultdict(list)
    for e in local:
        op, p = e["op"], e["phase"]
        if e["kind"] == "ep" or op in PARTS["MegaMoE"][1]:
            groups["moe", p, e["layer"]].append(e)
        else:
            for key, ops in PARTS.values():
                if op in ops:
                    groups[key, p, e["layer"]].append(e)
    for row in observed:
        name = row["operator"]
        scope = row["scope"]
        windows = row["windows"]
        if scope == "全步融合核" and name.startswith("MegaMoE "):
            direction = "F" if name.endswith("前向") else "B"
            key = "moe_" + direction.lower()
            chunks = [es for (k, p, _), es in groups.items() if k == "moe" and p.startswith(direction)]
            value = union_ms(e for es in chunks for e in es)
            count = len(chunks)
        elif scope == "层窗合计" and name.rsplit(" ", 1)[0] in PARTS:
            family = PARTS[name.rsplit(" ", 1)[0]][0]
            key = family + "_window" if family == "moe" else family
            key += "_" + windows[0].lower()
            pieces = []
            for w in windows.split(","):
                layer = int(w[1:])
                if not matched and family == "engram" and layer == 15:
                    layer = 12
                pieces.append(union_ms(groups[family, w[0] + "2", layer]))
            count = len(pieces)
            value = fsum(pieces) if None not in pieces else None
        elif windows == "F2" and name.startswith("词表投影"):
            key = "head"
            count = 1
            value = union_ms(
                e
                for e in local
                if e["phase"] == "F2" and e["op"] in ("输出投影与分块损失", "输出头局部反传", "lm_head")
            )
        elif scope == "阶段计算" and windows == "整阶段":
            key, old, new = {
                "视觉前向与分发": ("vision_f", "ViT-F", "vision_forward"),
                "视觉反向与同步": ("vision_b", "ViT-B", "vision_backward"),
                "优化器与收尾": ("optimizer", "Update", "optimizer"),
            }[name]
            count = 1
            value = union_ms(e for e in local if e["phase"] == (old if matched else new))
        else:
            continue
        yield key, value, count, row


def gemms(events, recipes):
    """Only used recipe parts are eligible. Times are per GEMM, counts per step."""
    matrices = {}
    calls = Counter()
    for e in events:
        if e["kind"] != "compute":
            continue
        for part in recipes[e["recipe"]]:
            g = part["result"]
            if g["kind"] != "gemm":
                continue
            if g.get("matched"):
                raise ValueError("Unexpected fitted GEMM")
            shape = tuple(g[k] for k in ("phase", "m", "n", "k", "dtype", "output"))
            latency = g["service_s"] * 1e6
            if shape in matrices:
                check(matrices[shape], latency, f"Ambiguous GEMM {shape}")
            matrices[shape] = latency
            calls[shape] += part["repeat"] * part["fraction"]
    return matrices, calls


def wape(details, run, expected):
    if len(details) != expected or any(r["pred"] is None or r["real" + run] is None for r in details):
        return None
    denom = fsum(r["real" + run] for r in details)
    return 100 * fsum(abs(r["delta" + run]) for r in details) / denom if denom else None


def score(path, reference):
    raw, events, recipes = read_frozen(path)
    dataset, step = path.parents[1].name, path.parent.name
    matched = dataset == "matched"
    prefix = "old" if matched else "new"
    if raw["level"] != "L4" or not events or raw["events"] != len(events):
        raise ValueError(f"Incomplete L4 data: {path}")
    summary = dict(dataset=dataset, step=step)
    details = []
    checks = []

    def record(
        kind,
        key,
        name,
        scope,
        metric,
        pred,
        row,
        *,
        unit="ms",
        calls=None,
        base=None,
        compare=True,
        measure="real{}_ms",
        counts="n{}",
        **extra,
    ):
        result = dict(
            dataset=dataset,
            step=step,
            kind=kind,
            key=key,
            name=name,
            scope=scope,
            metric=metric,
            unit=unit,
            pred=pred,
            calls=calls,
            **extra,
        )
        for run in ("8", "9"):
            real = number(row.get(measure.format(run))) if matched else None
            valid = compare and real is not None and pred is not None
            result["real" + run] = real
            result["calls" + run] = number(row.get(counts.format(run))) if matched else None
            result["delta" + run] = pred - real if valid else None
            result["err" + run + "_pct"] = 100 * (pred / real - 1) if valid and real else None
        details.append(result)
        if step == "base" and base is not None:
            expected = number(base)
            if expected is not None:
                if pred is None:
                    raise ValueError(f"Base missing {dataset}/{kind}/{key}/{metric}")
                checks.append(abs(pred - expected))
                check(pred, expected, f"{dataset}/{kind}/{key}/{metric}")
        return result

    aliases = {tag: r["key"] for r in reference["comm"] for tag in r[prefix + "_mapping"].split("|") if tag}
    totals, ops, pairs = intervals(events, aliases)
    for k in ("device", "compute", "comm", "overlap", "exposed", "step"):
        check(totals[k], raw[k + "_s"] * 1000, k)
    check(totals["device"] + raw["idle_s"] * 1000, totals["step"], "step coverage")
    summary.update({k + "_ms": totals[k] for k in STEP})
    for k in ("step", "idle", "waiting", "exposed_wait", "wait_only", "control_sum", "control_queue_sum"):
        summary[k + "_ms"] = raw[k + "_s"] * 1000 if k + "_s" in raw else None
    summary["global_step_ms"] = raw.get("global_step_s", raw["step_s"]) * 1000
    for k in ("commands", "control_calls", "finishing_rank", "rendezvous_calls"):
        summary[k] = raw.get(k)
    summary["events"] = len(events)
    for r in reference["step"]:
        key = r["metric"]
        if key not in STEP:
            continue
        entry = record(
            "step",
            key,
            r["name"],
            "代表卡",
            "window",
            totals[key],
            r,
            measure="exp{}_ms",
            base=r["matched_l4_ms" if matched else "issue6_l4_ms"],
        )
        for run in ("8", "9"):
            summary[key + "_err" + run + "_pct"] = entry["err" + run + "_pct"]
    host = (
        None if matched else float(next(r["wall_ms"] for r in reference["issue6_wall"] if "P50" in r["name"]))
    )
    summary.update(
        host_p50_ms=host,
        host_delta_ms=summary["global_step_ms"] - host if host else None,
        host_err_pct=100 * (summary["global_step_ms"] / host - 1) if host else None,
    )
    if host:
        record(
            "step",
            "host",
            "全局训练窗对照主机 P50",
            "异口径",
            "window",
            summary["global_step_ms"],
            {},
            host_p50_ms=host,
            host_delta_ms=summary["host_delta_ms"],
            host_err_pct=summary["host_err_pct"],
        )

    comm = []
    for r in reference["comm"]:
        key = r["key"]
        v = ops.get(key)
        if not matched and not v:
            continue
        for k in ("window", "exposed", "only_exposed", "overlap", "mean_us"):
            field = "ms" if k == "window" else k if k == "mean_us" else k + "_ms"
            pred = None if not v else v["window"] * 1000 / v["calls"] if k == "mean_us" else v[k]
            entry = record(
                "comm",
                key,
                r["op"],
                r["match"] if matched else "仿真",
                k,
                pred,
                r,
                unit="us" if k == "mean_us" else "ms",
                calls=v["calls"] if v else None,
                measure="exp{}_" + field,
                counts="exp{}_calls",
                compare=r["match"] == "同族",
                base=r[prefix + "_" + field],
            )
            if k == "window" and r["match"] == "同族":
                comm.append(entry)
    for key in sorted(k for k in ops if k.startswith("unmapped:")):
        record("comm", key, key, "新操作", "window", ops[key]["window"], {}, calls=ops[key]["calls"])
    for r in reference["comm_pairs"]:
        pair = r["a"], r["b"]
        value = pairs[pair] if all(k in ops for k in pair) else None
        if value is None and not matched:
            continue
        record(
            "pair",
            "|".join(pair),
            r["pair"],
            "外部通信",
            "overlap",
            value,
            r,
            measure="exp{}_ms",
            base=r[prefix + "_ms"],
        )
    for key, value, count, r in compute_windows(events, reference["compute"], matched):
        summary[key + "_ms"] = value
        windows = r["windows"]
        if not matched and key.startswith("engram_"):
            windows = windows.replace("15", "12")
        record(
            "compute",
            key,
            r["operator"],
            windows,
            "window",
            value,
            r,
            calls=count,
            base=r["sim_" + prefix + "_ms"],
        )
    matrix, calls = gemms(events, recipes)
    gemm = []
    for r in reference["gemm"]:
        if not matched and not r["new_m"]:
            continue
        pre = "" if matched else "new_"
        dims = tuple(int(r[pre + i]) for i in "mnk")
        dtype = r["dtype_proxy" if matched else "new_dtype"]
        shape = (r["phase"], *dims, dtype, r["output_proxy"])
        key = "|".join([r["operator"], r["phase"], "×".join(map(str, dims))])
        gemm.append(
            record(
                "gemm",
                key,
                r["operator"],
                r["windows"] if matched else "全步",
                "service",
                matrix.get(shape),
                r,
                unit="us",
                calls=calls.get(shape),
                measure="real{}_us",
                base=r["sim_l4_us" if matched else "new_l4_us"],
                phase=r["phase"],
                dtype=dtype,
                output_dtype=r["output_proxy"],
                m=dims[0],
                n=dims[1],
                k=dims[2],
            )
        )
    for run in ("8", "9"):
        summary["comm_wape" + run + "_pct"] = wape(comm, run, 22) if matched else None
        summary["gemm_wape" + run + "_pct"] = wape(gemm, run, 31) if matched else None
    summary["comm_groups"] = sum(r["pred"] is not None for r in comm) if matched else len(ops)
    summary["gemm_shapes"] = sum(r["pred"] is not None for r in gemm)
    summary["base_checks"] = len(checks)
    summary["base_max_abs_diff"] = max(checks, default=None)
    return summary, details


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args(argv)
    out = args.output or args.runs / "scores"
    ref = references(args.reference)
    results = [score(p, ref) for p in discover(args.runs)]
    if not results:
        parser.error("No frozen L4 predictions")
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("summary", [s for s, d in results]), ("details", [r for s, d in results for r in d])]:
        with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
        (out / (name + ".json")).write_text(
            json.dumps(rows, allow_nan=False, ensure_ascii=False, indent=2), encoding="utf8"
        )
    print(f"{len(results)} frozen L4 studies scored in {out}")


if __name__ == "__main__":
    main()
