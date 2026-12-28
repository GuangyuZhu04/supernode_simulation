"""Build the offline schedule review from validated, frozen ablations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "outputs"
LABELS = {
    "reference": "已同步版本",
    "classes": "自动划分类，负载不变",
    "milestone": "量化前通知",
    "lifecycle": "细化 FSDP 生命周期",
    "dispatch": "CPU 与 Runtime 入队",
    "selected": "主对照 · 双 die 资源",
    "natural": "词表 RS · 自然环",
    "striped": "词表 RS · 交替跨主机环",
    "hierarchical": "词表 RS · 分层",
    "vision": "视觉梯度逐层就绪",
    "offload": "视觉激活卸载与回迁",
    "visual_tree": "视觉 AR · 分层",
    "visual_xor": "视觉 AR · 递归交换",
    "distributed": "改变负载放置",
    "per_call": "按指定节点和组汇合",
    "adaptive": "压力测试 · 整组同步",
    "signals": "整组同步 + 量化前通知",
    "hooks": "整组同步 + 生命周期",
    "host": "整组同步 + 命令预备",
    "board": "整组同步 + 板内资源",
    "affinity": "整组同步 + DMA 亲和",
    "die": "整组同步 + 单 die OUT 假设",
}


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build(root, ref, windows):
    data = {
        k: read(root / "scores" / (k + ".json"))
        for k in ["summary", "levels", "fusion", "handoffs"]
    }
    data["details"] = read(root / "scores/details.json")
    seen = set()
    for row in data["details"]:
        key = tuple(row[k] for k in ("dataset", "step", "kind", "metric", "key"))
        if key in seen:
            raise ValueError(f"Duplicate comparison in report: {key}")
        seen.add(key)
        if row["unit"] != ("us" if row["metric"] in ("mean_us", "service") else "ms"):
            raise ValueError(f"Inconsistent comparison units: {key}")
    data["labels"] = LABELS
    data["check"] = read(root / "verification.json")
    data["racks"] = read(root / "racks/comparison.json")
    if len(data["racks"]) != data["check"]["racks"]["scenarios"]:
        raise ValueError("Inconsistent cabinet scenarios")
    data["waits"] = {}
    data["measured"] = {}
    for n in ("8", "9"):
        obs = {
            r["metric"] + "_ms": float(r[f"exp{n}_ms"])
            for r in rows(ref / "step.csv")
            if r[f"exp{n}_ms"]
        }
        for r in rows(windows / "fusion_comparison.csv"):
            if r["direction"] == "B" and r["metric"] in (
                "comm_ms",
                "s46",
                "s47",
                "s56",
            ):
                key = r["metric"]
                obs["bwd_" + ("hccl" if key == "comm_ms" else key) + "_ms"] = float(
                    r["exp" + n + "_ms"]
                )
                if key == "comm_ms":
                    obs["bwd_hccl_hits"] = int(r["exp" + n + "_n"])
        data["measured"][n] = obs
    for dataset in ("matched", "issue6"):
        summaries = [r for r in data["summary"] if r["dataset"] == dataset]
        expected = set(LABELS) - (
            {"offload"} if dataset == "matched" else {"milestone", "signals"}
        )
        if {r["step"] for r in summaries} != expected or len(expected) != len(
            summaries
        ):
            raise ValueError("Incomplete, unregistered or repeated ablation")
        (primary,) = [r for r in summaries if r["step"] == "selected"]
        (case,) = read(root / "trace" / dataset / "summary.json")["cases"]
        waits = read(root / "trace" / dataset / "waits.json")["L4"]
        if any(
            abs(waits[key] - primary[metric]) > 1e-6
            for key, metric in (
                ("wait_union_ms", "waiting_ms"),
                ("exposed_wait_ms", "exposed_wait_ms"),
            )
        ):
            raise ValueError("Primary waiting coverage differs from the schedule")
        data["waits"][dataset] = waits
        if abs(primary["global_step_ms"] - case["global_step_s"] * 1000) > 1e-6:
            raise ValueError("Independent replay and primary report disagree")
        if dataset == "issue6" and any(
            any(
                r[k + n] is not None
                for n in ("8", "9")
                for k in ("real", "delta", "calls")
            )
            for r in data["details"]
            if r["dataset"] == dataset
        ):
            raise ValueError("Missing device metrics cannot be inferred from host logs")
    encoded = json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    template = (
        Path(__file__).with_name("pangu_schedule.html").read_text(encoding="utf8")
    )
    if template.count("__RESULTS__") != 1:
        raise ValueError("Expected a unique report data placeholder")
    (root / "report.html").write_text(
        template.replace("__RESULTS__", encoded), encoding="utf8"
    )
    print(
        f"Report: {len(data['summary'])} scenarios, {len(data['levels'])} level checks."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=BASE / "pangu-schedule-v3")
    p.add_argument("--reference", type=Path, default=BASE / "pangu-trace-comparison")
    p.add_argument("--windows", type=Path, default=BASE / "pangu-next-review")
    args = p.parse_args()
    build(args.runs, args.reference, args.windows)
