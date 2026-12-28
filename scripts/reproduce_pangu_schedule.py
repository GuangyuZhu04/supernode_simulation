"""Reproduce the training DAG example or the complete PanGu schedule comparison.

The default runs only the synthetic example. The full mode requires the two
archived duration-free inputs and the separate observation tables. The check
mode scores the frozen predictions again without running any simulation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TOOL = "skills/supernode-modeling/scripts/run_training_dag.py"
STAMP = "skills/supernode-modeling/scripts/skill_watermark.py"
WAITS = "skills/supernode-modeling/scripts/summarize_training_waits.py"
DEFAULT = Path("outputs/pangu-schedule-v3")


def commands(mode: str, output: Path):
    if mode == "full":
        for levels in (["4"], ["0", "1", "2", "3", "--stages", "selected"]):
            yield [
                "scripts/study_pangu_schedule.py",
                "-o",
                str(output),
                "--levels",
                *levels,
            ]
        yield ["scripts/study_pangu_rack_groups.py", "-o", str(output / "racks")]
    if mode != "demo":
        yield ["scripts/assess_pangu_schedule.py", "--runs", str(output)]
    if mode != "check":
        for case in ("joint", "window"):
            args = [
                TOOL,
                "examples/training_dag_precision.yaml",
                "--graph",
                "examples/training_dag_synthetic.yaml",
                "--ports",
                "examples/training_dag_ports.yaml",
                "--schedule",
                f"examples/training_dag_{case}.yaml",
            ]
            if case == "joint":
                args.extend(
                    [
                        "--workload",
                        "examples/training_dag_workload.yaml",
                        "--iterations",
                        "examples/training_dag_iterations.yaml",
                    ]
                )
            yield [*args, "-o", str(output / case)]
    if mode == "demo":
        yield [WAITS, str(output / "joint"), str(output / "window")]
        yield ["scripts/verify_training_schedule.py", "--runs", str(output), "--demo"]
        return
    if mode == "full":
        for data in ("issue6", "matched"):
            folder = output / data / "selected/L4"
            yield [
                TOOL,
                str(folder / "study.json"),
                "--graph",
                str(folder / "graph.json.gz"),
                "--ports",
                str(folder / "ports.json"),
                "--schedule",
                str(folder / "schedule.json"),
                "--levels",
                "L4",
                "-o",
                str(output / "trace" / data),
            ]
    yield [
        WAITS,
        *(
            str(output / run)
            for run in ("joint", "window", "trace/matched", "trace/issue6")
        ),
    ]
    yield ["scripts/verify_training_schedule.py", "--runs", str(output)]
    yield ["scripts/report_pangu_schedule.py", "--runs", str(output)]
    yield [STAMP, "stamp", str(output / "report.html")]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("demo", "check", "full"), default="demo")
    p.add_argument(
        "--list", action="store_true", help="Print the sequence without writing files"
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Result folder relative to the repository root",
    )
    args = p.parse_args(argv)
    output = args.output or (
        Path("outputs/dag-demo") if args.mode == "demo" else DEFAULT
    )
    for cmd in commands(args.mode, output):
        print(subprocess.list2cmdline(["python", "-X", "utf8", *cmd]), flush=True)
        if not args.list:
            subprocess.run([sys.executable, "-X", "utf8", *cmd], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
