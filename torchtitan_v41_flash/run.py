"""Reproduce Issue #5 without importing TorchTitan, CANN or a training dataset."""
from __future__ import annotations

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

import yaml

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from torchtitan_v41_flash import engine, framework, model

HERE = Path(__file__).resolve().parent
TRAIN = HERE / "data/round1.csv"
TEST = HERE / "data/round2.csv"
COUNTS = HERE / "data/round2_counts.csv"
PLAN = HERE / "config/plan.yaml"
METRICS = ("wall_ms", "compute_ms", "exposed_ms", "overlap_ms", "adam_ms",
           "stage_ms", "free_ms", "peak_gib")
FILES = ("baseline.csv", "adam_only.csv", "v1_coefficients.json", "v1.csv",
         "coefficients.json", "predictions.csv", "sensitivity.csv")
SCORES = ("comparison.csv", "summary.csv", "structure.csv")
SOURCES = (TRAIN, engine.MANIFEST, HERE / "engine.py", HERE / "model.py",
           HERE / "framework.py", HERE / "run.py")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    if row["full_ac"] not in ("on", "off"):
        raise ValueError("Unknown checkpoint state")
    return model.Job(tuple(json.loads(row["layer_ids"])), int(row["seq"]), row["full_ac"] == "on")


def indexed(rows):
    items = {key(r): r for r in rows}
    if not items or len(items) != len(rows):
        raise ValueError("Missing or duplicate observations")
    return items


def plan_jobs(path):
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or any(
        not isinstance(r, dict) or set(r) != {"layer_ids", "seq", "full_ac"} for r in entries
    ):
        raise ValueError("Plan entries must contain only layer_ids, seq and full_ac")
    jobs = [model.Job(tuple(r["layer_ids"]), r["seq"], r["full_ac"]) for r in entries]
    if not jobs or len(set(jobs)) != len(jobs):
        raise ValueError("Empty or duplicate prediction keys")
    return jobs


def forecast(out: Path, plan=PLAN):
    jobs = plan_jobs(plan)
    out.mkdir(parents=True, exist_ok=True)
    lengths = {model.REFERENCE_SEQ, *(j.seq for j in jobs)}
    # Freeze the unmodified engine output before reading even the training data.
    baseline = engine.simulate(lengths)
    write_csv(out / "baseline.csv", baseline)
    raw = {(r["seq"], r["depth"]): r for r in baseline if r["level"] == "L4"}
    train = indexed(read_csv(TRAIN))
    old = model.fit(train, raw)
    write_json(out / "v1_coefficients.json", old)
    write_csv(out / "v1.csv", [dict(**j.key(), **model.predict(j, raw[j.seq, j.depth], old)) for j in jobs])
    factors = framework.fit(train, raw)
    write_json(out / "coefficients.json", factors)
    adam = engine.simulate(lengths, factors["adam_GBps"])
    write_csv(out / "adam_only.csv", adam)
    predictions, contrasts = [], []
    for job in jobs:
        base = raw[job.seq, job.depth]
        reference = framework.predict(job, base, factors)
        predictions.append(dict(**job.key(), **reference))
        # Counterfactuals reuse the fitted default recipe. No refit on toggles.
        for name, recipe in (("four_chunks", framework.Recipe(chunks=4)),
                             ("copy_only", framework.Recipe(divide=False))):
            variant = framework.predict(job, base, factors, recipe)
            contrasts.append(dict(**job.key(), variant=name, chunks=recipe.chunks,
                                  divide=recipe.divide, head_ms=variant["head_ms"],
                                  local_ms=variant["local_ms"], wall_ms=variant["wall_ms"],
                                  delta_ms=variant["wall_ms"] - reference["wall_ms"],
                                  logits_fp32_bytes=variant["logits_fp32_bytes"],
                                  expert_local_bytes=variant["expert_local_bytes"]))
    write_csv(out / "predictions.csv", predictions)
    write_csv(out / "sensitivity.csv", contrasts)
    write_json(out / "freeze.json", dict(
        engine=engine.provenance(), plan_sha256=engine.digest(plan),
        input_sha256={p.relative_to(HERE).as_posix(): engine.digest(p) for p in SOURCES},
        prediction_sha256={name: engine.digest(out / name) for name in FILES},
    ))
    print(f"Frozen {len(baseline)} engine cases and {len(jobs)} local forecasts in {out}")


def verify(out, plan):
    freeze = json.loads((out / "freeze.json").read_text(encoding="utf-8"))
    if freeze["plan_sha256"] != engine.digest(plan):
        raise ValueError("Prediction plan changed")
    if (set(freeze["prediction_sha256"]) != set(FILES)
            or set(freeze["input_sha256"]) != {p.relative_to(HERE).as_posix() for p in SOURCES}):
        raise ValueError("Incomplete prediction manifest")
    for root, hashes in [(HERE, freeze["input_sha256"]), (out, freeze["prediction_sha256"])]:
        for name, expected in hashes.items():
            if engine.digest(root / name) != expected:
                raise ValueError(f"Changed since prediction: {name}")
    return engine.digest(out / "freeze.json")


def check(out, plan):
    """Check saved forecasts and scores without running or rewriting the simulation."""
    frozen = verify(out, plan)
    evaluation = json.loads((out / "evaluation.json").read_text(encoding="utf-8"))
    if (evaluation["freeze_sha256"] != frozen or evaluation["round2_sha256"] != engine.digest(TEST)
            or evaluation["counts_sha256"] != engine.digest(COUNTS)):
        raise ValueError("Scores do not match this prediction run or evaluation dataset")
    for name in SCORES:
        if engine.digest(out / name) != evaluation["score_sha256"][name]:
            raise ValueError(f"Changed since scoring: {name}")
    old = json.loads((out / "freeze.json").read_text(encoding="utf-8"))["engine"]
    current = engine.provenance()
    print("Verified prediction and scoring files.")
    for field in ("engine_python_sha256", "skill_sha256"):
        if current[field] != old[field]:
            print(f"Warning: {field} differs from this checkout. Re-run before comparing versions.")


def split(job, train):
    if not job.full_ac:
        return "ac_off"
    if job in train:
        return "repeat"
    if any(job.layer_ids == j.layer_ids for j in train):
        return "length"
    return "composition"


def compare(job, group, method, obs, pred):
    row = dict(**job.key(), group=group, method=method)
    for metric in METRICS:
        real = float(obs[metric])
        if not isfinite(real) or real <= 0:
            raise ValueError(f"Invalid denominator for {job}: {metric}")
        row[f"real_{metric}"] = real
        if pred.get(metric) not in (None, ""):
            value = float(pred[metric])
            if not isfinite(value) or value < 0:
                raise ValueError(f"Invalid prediction for {job}: {metric}")
            row[f"pred_{metric}"] = value
            row[f"delta_{metric}"] = value - real
            row[f"error_pct_{metric}"] = 100 * (value - real) / real
    return row


def summarize(rows):
    groups = dict(full_ac={"repeat", "length", "composition"}, repeat={"repeat"},
                  new={"length", "composition"}, length={"length"},
                  composition={"composition"}, ac_off={"ac_off"})
    for group, labels in groups.items():
        for method in ("L4", "adam_only", "v1", "case"):
            subset = [r for r in rows if r["group"] in labels and r["method"] == method]
            for metric in METRICS:
                deltas = [r[f"delta_{metric}"] for r in subset if f"delta_{metric}" in r]
                if not deltas:
                    continue
                ape = [abs(r[f"error_pct_{metric}"]) for r in subset if f"error_pct_{metric}" in r]
                yield dict(group=group, method=method, metric=metric, n=len(deltas),
                           bias=mean(deltas), mae=mean(map(abs, deltas)),
                           mape_pct=mean(ape), max_ape_pct=max(ape))


def compare_counts(forecasts):
    """Independent structural checks. EP + CP cannot explain absolute HCOM counts."""
    pair = indexed(read_csv(COUNTS))
    on, off = (model.Job((2,), 8192, ac) for ac in (True, False))
    if set(pair) != {on, off}:
        raise ValueError("Expected the measured [2] AC ablation pair")
    rows = []
    for j in (on, off):
        for field in ("ep_calls", "grouped_mm_calls"):
            ref, pred = int(pair[j][field]), int(forecasts[j][field])
            rows.append(dict(**j.key(), metric=field, observed=ref, predicted=pred, delta=pred - ref))
    ref = int(pair[on]["hcom_kernels"]) - int(pair[off]["hcom_kernels"])
    pred = sum(int(forecasts[on][k]) - int(forecasts[off][k]) for k in ("ep_calls", "cp_calls"))
    rows.append(dict(layer_ids="[2]", seq=8192, full_ac="on_minus_off", metric="ep_cp_vs_hcom_change",
                     observed=ref, predicted=pred, delta=pred - ref))
    return rows


def score(out: Path, plan=PLAN):
    frozen = verify(out, plan)
    forecasts = indexed(read_csv(out / "predictions.csv"))
    previous = indexed(read_csv(out / "v1.csv"))
    raw = {(int(r["seq"]), int(r["depth"])): r for r in read_csv(out / "baseline.csv")
           if r["level"] == "L4"}
    adam = {(int(r["seq"]), int(r["depth"])): r for r in read_csv(out / "adam_only.csv")}
    train = indexed(read_csv(TRAIN))
    actual = indexed(read_csv(TEST))
    if not set(forecasts) == set(previous) == set(actual) == set(plan_jobs(plan)):
        raise ValueError("Prediction keys must match all round-two observations exactly")
    rows = []
    for job, obs in actual.items():
        group = split(job, train)
        if job.full_ac:
            for name, table in [("L4", raw), ("adam_only", adam)]:
                rows.append(compare(job, group, name, obs, table[job.seq, job.depth]))
        rows.append(compare(job, group, "v1", obs, previous[job]))
        rows.append(compare(job, group, "case", obs, forecasts[job]))
    summary = list(summarize(rows))
    structure = compare_counts(forecasts)
    write_csv(out / "comparison.csv", rows)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "structure.csv", structure)
    write_json(out / "evaluation.json", dict(
        freeze_sha256=frozen, round2_sha256=engine.digest(TEST),
        counts_sha256=engine.digest(COUNTS),
        score_sha256={n: engine.digest(out / n) for n in SCORES}))
    for r in summary:
        if r["metric"] == "wall_ms":
            print("{group:12} {method:10} n={n} MAE {mae:7.2f} ms MAPE {mape_pct:6.2f}%".format(**r))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["predict", "score", "all", "check"], nargs="?", default="all")
    parser.add_argument("-o", "--output", type=Path, default=HERE / "outputs")
    parser.add_argument("--plan", type=Path, default=PLAN, help="Use predict for unmeasured configurations")
    args = parser.parse_args()
    if args.action in ("predict", "all"):
        forecast(args.output, args.plan)
    if args.action in ("score", "all"):
        score(args.output, args.plan)
    if args.action == "check":
        check(args.output, args.plan)


if __name__ == "__main__":
    main()
