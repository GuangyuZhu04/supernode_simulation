"""The portable study must be usable without private traces for a dry run."""

from collections import Counter
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.reproduce_pangu_schedule import commands
from scripts.study_pangu_rack_groups import (
    GROUP_COUNTS,
    LAYOUTS,
    placement,
    measure,
    scenario,
)
from scripts.verify_training_schedule import csvrows, read
from supernode_sim.fidelity_dag import Transfer
from supernode_sim.training_fidelity import load_fidelity_study

ROOT = Path(__file__).resolve().parents[1]


def test_reproduction_order_respects_prediction_freeze_and_independent_checker(
    tmp_path,
):
    seq = list(commands("full", tmp_path))
    assert [cmd[0] for cmd in seq[:4]] == [
        "scripts/study_pangu_schedule.py",
        "scripts/study_pangu_schedule.py",
        "scripts/study_pangu_rack_groups.py",
        "scripts/assess_pangu_schedule.py",
    ]
    assert seq[0][-1:] == ["4"]
    assert seq[1][-6:] == ["0", "1", "2", "3", "--stages", "selected"]
    assert list(commands("check", tmp_path)) == [seq[3], *seq[-4:]]
    assert len([c for c in seq if "--graph" in c]) == 4
    assert all(str(tmp_path) in " ".join(c) for c in seq)
    assert all(
        "pangu-accuracy-v2" not in " ".join(c) for c in commands("demo", tmp_path)
    )


def test_reproduction_demo_from_unrelated_directory(tmp_path):
    out = tmp_path / "with spaces"
    subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            ROOT / "scripts/reproduce_pangu_schedule.py",
            "-o",
            out,
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    demo = read(out / "demo-verification.json")
    assert read(out / "window/waits.json")["L4"]["wait_union_ms"] is None
    assert read(out / "joint/waits.json")["L4"]["samples"] == 33
    assert [row["level"] for row in demo["joint"]] == ["L0", "L1", "L2", "L3", "L4"]
    assert len(demo["joint"][-1]["updates_us"]) == 3
    assert demo["window"][-1]["payload_bytes"] == 519680
    assert not (out / "verification.json").exists()


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("groups", GROUP_COUNTS)
def test_seven_rack_inventory_is_invariant_under_active_group_count(layout, groups):
    rows = placement(layout, groups)
    assert [p["rank"] for p in rows] == list(range(32 * groups))
    assert sorted(Counter(p["host"] for p in rows).values()) == [groups] * 32
    assert sorted(Counter(p["rack"] for p in rows).values()) == [groups * 4] * 4 + [
        groups * 5
    ] * 2 + [groups * 6]
    assert sorted(Counter(p["plane"] for p in rows).values()) == [16 * groups] * 2
    assert sorted(Counter(p["su"] for p in rows).values()) == [8 * groups] * 4
    assert (rows[0]["plane"] == rows[groups]["plane"]) == (layout == "contiguous")


def test_same_dp_traffic_can_cross_two_or_all_ring_links_and_replay(tmp_path):
    study = load_fidelity_study(ROOT / "examples/training_dag_precision.yaml")
    recipe = Transfer(kind="allreduce", group="visual_dp", buckets=[20570112.0] * 24)
    isolated = measure(study, recipe, "contiguous", 1, "ring", tmp_path)
    interleaved = measure(study, recipe, "interleaved", 1, "ring")
    assert isolated["rounds"] == interleaved["rounds"] == 62
    assert isolated["cross_plane_pct"] == pytest.approx(100 * 2 / 32)
    assert interleaved["cross_plane_pct"] == pytest.approx(100)
    assert isolated["payload_bytes"] == interleaved["payload_bytes"]
    assert len(recipe.buckets) == 24 and study.cards == [8]
    out = tmp_path / "rerun"
    subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            ROOT / "skills/supernode-modeling/scripts/run_training_dag.py",
            tmp_path / "study.json",
            "--graph",
            tmp_path / "graph.json",
            "--ports",
            tmp_path / "ports.json",
            "--schedule",
            tmp_path / "schedule.json",
            "--levels",
            "L4",
            "-o",
            out,
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    (case,) = read(out / "summary.json")["cases"]
    assert case["global_step_s"] * 1e6 == pytest.approx(isolated["global_us"])
    assert case["port_scope"] == "all_physical_ranks"


def test_sharing_and_plane_first_sharding_are_consistent():
    study = load_fidelity_study(ROOT / "examples/training_dag_precision.yaml")
    recipe = Transfer(kind="allreduce", group="visual_dp", buckets=[20570112.0])
    one = measure(study, recipe, "contiguous", 1, "hierarchical")
    full = measure(study, recipe, "interleaved", 8, "hierarchical")
    assert one["rounds"] == full["rounds"] == 32
    assert one["cross_plane_pct"] == full["cross_plane_pct"] == pytest.approx(100 / 31)
    assert full["payload_bytes"] == one["payload_bytes"] * 8
    assert full["host_bound_us"] == pytest.approx(one["host_bound_us"] * 8)
    assert full["global_us"] > one["global_us"]


def test_reject_mismatched_bucket_and_ambiguous_csv(tmp_path):
    study = load_fidelity_study(ROOT / "examples/training_dag_precision.yaml")
    recipe = Transfer(kind="allreduce", group="visual_dp", buckets=[1024.0, 512.0])
    with pytest.raises(ValueError, match="specific bucket"):
        scenario(study, recipe, "contiguous", 1, "ring")
    path = tmp_path / "events.csv"
    path.write_text("id,part_record_s,part_record_s\n1,0,0\n", encoding="utf8")
    with pytest.raises(ValueError, match="duplicate"):
        list(csvrows(path))
    path.write_text("id,part_record_s\n1,0,0\n", encoding="utf8")
    with pytest.raises(ValueError, match="column count"):
        list(csvrows(path))
