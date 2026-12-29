"""Synthetic checks for the matched vision/vocabulary physical-window adapter."""

from copy import deepcopy
from pathlib import Path

import pytest

from scripts.pangu_external_work import apply_external
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_schedule import DagSchedule
from supernode_sim.fidelity_ports import PortModel
from supernode_sim.training_fidelity import load_fidelity_study


def case():
    study = load_fidelity_study(Path(__file__).resolve().parents[1] / "examples/training_dag_precision.yaml")
    study.cards = [32]
    study.su_size = 16
    study.hardware.su_rtt_us[16] = study.hardware.su_rtt_us[4]

    def block():
        kernel = dict(
            kind="gemm", phase="dgrad", m=128, n=128, k=64,
            dtype="bf16", output="bf16", implementation="test",
        )
        return dict(parts=[dict(name="layer", kernel=kernel, repeat=24), dict(name="merge", kernel=kernel)])

    def node(i, op, recipe, stream, layer=-1):
        return dict(id=i, phase="test", layer=layer, op=op, stream=stream, recipe=recipe, deps=[i-1] if i else [])

    shard = 2048 * 256 * 15 / 16
    graph = Graph(
        source={}, cards=32, rank=0, positions=1,
        groups=dict(world=list(range(32)), shard=list(range(16))),
        recipes={
            "weight": dict(kind="allgather", group="shard", buckets=[2 * shard]),
            "gradient": dict(kind="reducescatter", group="shard", buckets=[4 * shard]),
            "redo": block(),
            "back": block(),
            "vision": dict(kind="allreduce", group="world", buckets=[65536] * 28),
            "bc": dict(kind="broadcast", group="world", buckets=[1024]),
        },
        nodes=[
            node(0, "稠密 AG", "weight", "ag"),
            node(1, "稠密 AG", "weight", "ag", layer=2),
            node(2, "稠密 RS", "gradient", "rs"),
            node(3, "视觉注意力与合并重算", "redo", "c"),
            node(4, "ViT 与视觉合并", "back", "c"),
            node(5, "视觉梯度 AR", "vision", "v"),
            node(6, "视觉权重广播", "bc", "b"),
        ],
    )
    plan = dict(source={}, fifo_streams=["*"], ranks=dict(mode="adaptive", sync_ops=["视觉梯度 AR"]))
    return study, graph, PortModel(keep_intervals=False), plan


def test_windows_replace_transport_keep_payload_and_layer_dependencies():
    study, g, ports, plan = case()

    def run():
        c = Compiler(study, g, 4, Mechanisms.detailed(), ports=ports, schedule=DagSchedule.model_validate(plan))
        return c.run(audit=False)

    base, before = run()
    metadata = apply_external(study, g, ports, plan)
    assert metadata["vocab_weights"]["buckets"] == 1
    assert metadata["visual_gradients"]["buckets"] == 28
    assert plan["ranks"]["sync_nodes"] == [0, 2]
    visual = [n for n in g.nodes if n.op == "视觉梯度 AR"]
    assert [n.id for n in visual] == plan["windows"][0]["nodes"]
    assert visual[-1].id == 5 and len({n.deps[0] for n in visual}) == 25
    updated, after = run()
    assert updated["work"] == pytest.approx(base["work"])
    assert updated["mgraph_max_error_s"] < 1e-9
    assert len(after) == len(before) + 48
    windows = updated["collective_windows"]
    assert len(windows) == 30 and all(row["algorithm"] == "recursive" for row in windows)
    assert {row["node"] for row in windows}.isdisjoint({1, 6})
    assert all(row["cross_host_bytes_per_call"] > 0 for row in windows)
    assert sum(row["payload_bytes"] for row in windows) == sum(r["per_rank_bytes"] for r in metadata.values())


def test_windows_validate_group_geometry_and_vocabulary_bytes_before_splitting():
    study, g, ports, plan = case()
    wrong = g.model_copy(deep=True)
    wrong.groups["shard"].reverse()
    with pytest.raises(ValueError, match="natural rank order"):
        apply_external(study, wrong, ports, plan)
    bad_plan = deepcopy(plan)
    bad_plan["ranks"]["communicators"] = {"shard": [list(range(16)), list(reversed(range(16, 32)))]}
    with pytest.raises(ValueError, match="Explicit communicators"):
        apply_external(study, g, ports, bad_plan)
    g.recipes["gradient"].buckets[0] /= 2
    with pytest.raises(ValueError, match="vocabulary"):
        apply_external(study, g, ports, plan)
    assert len(g.nodes) == 7 and "windows" not in plan


def test_cannot_double_charge_physical_windows():
    study, g, ports, plan = case()
    apply_external(study, g, ports, plan)
    with pytest.raises(ValueError, match="pre-existing"):
        apply_external(study, g, ports, plan)


def test_vision_control_leaves_vocabulary_calls_untouched():
    study, g, ports, plan = case()
    metadata = apply_external(study, g, ports, plan, vocabulary=False)
    assert list(metadata) == ["visual_gradients"]
    assert not plan["ranks"]["sync_nodes"]
    assert len(plan["windows"]) == 1
    assert len(plan["windows"][0]["nodes"]) == 28
