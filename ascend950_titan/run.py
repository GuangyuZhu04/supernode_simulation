#!/usr/bin/env python3
"""Single-node DeepSeek-V4.1-Flash text training and trace calibration on Ascend 950."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from experiment import LAYERS, ROOT, Workload
from tools import weights, trace_fit
from tools.simulate import inventory, simulate
from tools.project import project


OVERRIDES = [
    "common.rms_norm.asc",
    "common.rope.asc_partial",
    "deepseek_v4_1.mhc.asc_hc_post",
    "deepseek_v4_1.mhc.asc_sinkhorn",
    "common.swiglu_group.asc",
    "common.swiglu_group.asc_shared_experts",
    "deepseek_v4_1.sparse_attn.asc",
    "deepseek_v4_1.lightning_indexer.asc",
    "common.token_dispatcher.asc",
]


def args_for(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name, help_text in (
        ("plan", "Offline weight list, space and launcher preview"),
        ("prepare", "Fetch and dequantize the requested prefix"),
        ("validate", "Check the A5 environment and parse the exact TorchTitan recipe"),
        ("train", "Run TorchTitan without profiling"),
        ("profile", "Run with torch_npu profiling, simulate and fit"),
        ("all", "Check, prepare, profile, simulate and fit"),
        ("simulate", "Generate the analytical BF16 L1 timeline"),
        ("demo", "Offline pipeline test with synthetic device events"),
    ):
        sub = actions.add_parser(name, help=help_text)
        sub.add_argument("--layers", type=int, choices=LAYERS, default=1)
        if name in ("prepare", "all"):
            sub.add_argument("--source", type=Path, default=ROOT / "weights/raw")
            sub.add_argument("--offline", action="store_true", help="Allow only local weight files")
            sub.add_argument("--endpoint", default=os.getenv("HF_ENDPOINT", "https://huggingface.co"))
        if name not in ("simulate", "demo"):
            sub.add_argument("--assets", type=Path, help="Converted HF prefix, default weights/bf16-N")
        if name == "prepare":
            sub.add_argument("--download-only", action="store_true")
            continue
        sub.add_argument("--cards", type=int, choices=(4, 8), default=8)
        sub.add_argument("--seq-len", type=int, default=2048)
        sub.add_argument("--out", type=Path, help="Fresh run directory (default outputs/<action>-<timestamp>)")
        if name not in ("train", "validate"):
            sub.add_argument("--hardware", type=Path, default=ROOT / "config/950dt.json")
            sub.add_argument("--calibration", type=Path, help="Earlier run directory for frozen-factor replay")
        if name in ("simulate", "demo"):
            continue
        sub.add_argument("--steps", type=int, default=8)
        sub.add_argument("--lr", type=float, default=1e-5)
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--text", type=Path, default=ROOT / "data/sample.txt", help="Local UTF-8 corpus")
        sub.add_argument("--save", action="store_true", help="Write last model-only BF16 DCP")
        init = sub.add_mutually_exclusive_group()
        init.add_argument("--random-init", action="store_true", help="Untrained performance run, no HF assets")
        init.add_argument("--local-weights", "--weights", type=Path,
                          help="Read an existing HF V4.1-Flash checkpoint offline (raw or BF16)")
        sub.add_argument("--tokenizer-path", type=Path, help="Tokenizer directory for --local-weights")
        if name != "train":
            sub.add_argument("--profile-start", type=int, default=4, help="First recorded step (1-based)")
            sub.add_argument("--profile-count", type=int, default=4)
            sub.add_argument("--profile-ranks", default="0", help="all or comma-separated logical ranks")
            sub.add_argument("--holdout", type=int, default=1)
    return parser.parse_args(argv)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def make_spec(args, workload, out, assets):
    if args.steps < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("steps and lr must be positive")
    profile, ranks = None, []
    if args.action != "train" and (args.action in ("profile", "all")
                                   or args.steps >= args.profile_start + args.profile_count - 1):
        profile = [args.profile_start, args.profile_start + args.profile_count]
        if profile[0] < 2 or profile[1] > args.steps + 1 or not 1 <= args.holdout < args.profile_count:
            raise ValueError("Need warmup, at least one fit step and one held-out step within --steps")
        ranks = (list(range(workload.cards)) if args.profile_ranks == "all"
                 else [int(n) for n in args.profile_ranks.split(",")])
        if len(set(ranks)) != len(ranks) or any(not 0 <= r < workload.cards for r in ranks):
            raise ValueError("Invalid or duplicate profile ranks")
    random_init = args.random_init
    if (random_init or args.local_weights) and args.assets:
        raise ValueError("Choose exactly one of --random-init, --assets and --local-weights")
    if args.tokenizer_path and not args.local_weights:
        raise ValueError("--tokenizer-path needs --local-weights")
    if args.local_weights:
        assets = out / "local-hf"
    if not args.text.is_file() or not args.text.stat().st_size:
        raise ValueError(f"Missing or empty text file: {args.text}")
    return dict(workload=asdict(workload), output=str(out), steps=args.steps, lr=args.lr,
                seed=args.seed, text=str(args.text.resolve()), text_sha256=weights.sha256(args.text),
                assets=None if random_init else str(assets), random_init=random_init,
                initialization="random" if random_init else "local" if args.local_weights else "prepared-bf16",
                local_source=str(args.local_weights.resolve()) if args.local_weights else None,
                weights_revision=None if random_init or args.local_weights else weights.MANIFEST["revision"],
                profile=profile, profile_ranks=ranks, save=args.save,
                precision="BF16 FSDP / FP32 reduce", optimizer="AdamW", full_ac=True)


def recipe_args():
    return ["--module", "titan_recipe", "--config", "flash_prefix", "--override.imports",
            *["torchtitan_npu.override." + op for op in OVERRIDES]]


def command(spec):
    # Same Python interpreter for the launcher and its workers.
    return [sys.executable, "-m", "torch.distributed.run", "--standalone",
            "--nproc-per-node", str(spec["workload"]["cards"]), "-m", "torchtitan_npu.train",
            *recipe_args()]


def prepare(args, assets):
    options = ["--layers", str(args.layers), "--source", str(args.source),
               "--output", str(assets), "--endpoint", args.endpoint]
    if args.offline:
        options.append("--offline")
    if getattr(args, "download_only", False):
        options.append("--download-only")
    weights.main(options)


def execute(command_line, log, env):
    with log.open("w", encoding="utf-8") as output:
        with subprocess.Popen(command_line, cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace", env=env) as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                output.write(line)
                output.flush()
            if proc.wait():
                raise RuntimeError(f"Process exited with status {proc.returncode}. See {log}")


def synthetic_trace(out, workload):
    # Fixed synthetic timing, independent of the simulator's estimated times.
    # Keep the label inside the raw traces too, in case they are copied.
    write_json(out / "run.json", dict(initialization="demo", workload=asdict(workload)))
    for rank in range(workload.cards):
        events = []
        with (out / f"metrics.rank{rank}.jsonl").open("w", encoding="utf-8") as metrics:
            for step, wall in enumerate((87000, 83000, 85000, 86000), 4):
                base = step * 200000
                wall += rank * 1000
                for name, cat, start, duration, tid in (
                    (f"TrainStep#{step}", "user_annotation", 0, wall, 0),
                    ("HcomAllGather", "Communication", 1000, 9000, 1),
                    ("MatMulV2", "Kernel", 7000, 22000, 2),
                    ("HcomAllToAll", "Communication", 27000, 4000, 1),
                    ("GroupedMatmul", "Kernel", 32000, 16000, 2),
                    ("HcomReduceScatter", "Communication", 49000, 8000, 1),
                    ("AdamW", "Kernel", 58000, wall - 61000, 2),
                ):
                    events.append(dict(name=name, cat=cat, ts=base + start, dur=duration,
                                       tid=tid, pid=int(tid > 0), ph="X", args={"synthetic": True}))
                metrics.write(json.dumps(dict(step=step, rank=rank, loss=9 - 0.1 * step,
                                              grad_norm=2, peak_gib=32, wall_ms=wall / 1000,
                                              synthetic=True)) + "\n")
        if rank >= 2:
            continue
        folder = out / "traces" / f"rank{rank}"
        folder.mkdir(parents=True)
        write_json(folder / "trace_view.json", {"synthetic": True, "traceEvents": events})


def main(argv=None):
    args = args_for(argv)
    assets = (getattr(args, "assets", None) or ROOT / f"weights/bf16-{args.layers}").resolve()
    if args.action == "prepare":
        return prepare(args, assets)
    w = Workload(args.layers, args.cards, args.seq_len)
    default = f"{args.action}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    out = (args.out or ROOT / "outputs" / default).resolve()
    spec = None
    if args.action not in ("simulate", "demo"):
        spec = make_spec(args, w, out, assets)
        spec["command"] = command(spec)
        if args.action == "plan":
            pinned = spec["initialization"] == "prepared-bf16"
            print(json.dumps(dict(run=spec, weights=weights.plan(w.layers) if pinned else None,
                                  estimates=inventory(w)), indent=2))
            return
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Use a new --out to avoid mixing traces or resuming an old checkpoint: {out}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"Output: {out}", flush=True)
    if spec:
        write_json(out / "run.json", spec)
        env = dict(os.environ, A5_RUN_SPEC=str(out / "run.json"), HF_HUB_OFFLINE="1",
                   HF_DATASETS_OFFLINE="1", PYTHONUNBUFFERED="1")
        env.setdefault("HCCL_CONNECT_TIMEOUT", "3600")
        execute([sys.executable, "env/check.py", "--min-devices", str(w.cards)], out / "env.log", env)
        if args.local_weights:
            from tools.local_weights import link_prefix
            source = args.local_weights.resolve()
            meta = link_prefix(source, out / "local-hf", w.layers, args.tokenizer_path)
            spec["initialization"] = "local-quantized" if meta["quantized"] else "local-bf16"
            spec["local_checkpoint"] = meta
            write_json(out / "run.json", spec)
        elif spec["assets"]:
            if args.action == "all":
                prepare(args, assets)
            w.check_weights(assets)
            if args.action != "all":
                weights.verify_output(assets, weights.plan(w.layers))
        print("Initialization:", spec["initialization"], flush=True)
        # Parse with the very same Tyro override inputs before launching ranks.
        execute([sys.executable, "validate_recipe.py", *recipe_args()], out / "config.log", env)
        if args.action == "validate":
            return
    if args.action != "train":
        sim = simulate(w, out / "sim", args.hardware)
        if args.action == "simulate":
            if args.calibration:
                project(out, reference=args.calibration)
            return
    if args.action == "demo":
        synthetic_trace(out, w)
    else:
        execute(spec["command"], out / "train.log", env)
        if args.action == "train":
            rows = trace_fit.training_metrics(out, w.tokens)
            if len(rows) != args.steps or rows[0]["ranks"] != w.cards:
                raise ValueError("Missing steps or ranks in training metrics")
            write_json(out / "training.json", rows)
            return
    fit_args = ["--sim", str(sim), "--real", str(out / "traces"), "--metrics", str(out),
                "--out", str(out / "fit"), "--holdout", str(getattr(args, "holdout", 1))]
    if args.action == "demo":
        fit_args.append("--synthetic")
    report = trace_fit.main(fit_args)
    project(out, report, args.calibration)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        sys.exit(f"Error: {exc}")
