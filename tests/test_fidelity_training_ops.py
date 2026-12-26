"""Structural local-work tests. No profiles, fit rules or latency targets."""

from pathlib import Path

import pytest

from scripts.pangu_local_work import apply_local
from supernode_sim.fidelity_dag import Compiler, Compute, Graph, Mechanisms, Part, Work
from supernode_sim.fidelity_kernels import Gemm
from supernode_sim.fidelity_training_ops import engram_parts, head_parts, mhc_parts, router_parts
from supernode_sim.training_fidelity import load_fidelity_study


def mm(rows=128, output=256, inputs=128, repeat=1, direction="both"):
    shapes = {
        "forward": (rows, output, inputs),
        "dgrad": (rows, inputs, output),
        "wgrad": (inputs, output, rows),
    }
    return [
        Part(
            name=phase,
            repeat=repeat,
            kernel=Gemm(
                implementation="linear",
                dtype="bf16",
                phase=phase,
                output="fp32" if phase == "wgrad" else "bf16",
                m=m,
                n=n,
                k=k,
            ),
        )
        for phase, (m, n, k) in shapes.items()
        if direction == "both" or (phase == "forward") == (direction == "forward")
    ]


def work_bytes(parts):
    return sum(
        (p.kernel.read_bytes + p.kernel.write_bytes) * p.repeat for p in parts if isinstance(p.kernel, Work)
    )


def test_mhc_fusion_sinkhorn_tape_and_rematerialization():
    def stages(back, redo=True, steps=20):
        return mhc_parts(64, 128, streams=4, iterations=steps, backward=back, recompute=redo)

    fwd = stages(False)
    grad = stages(True)
    original = stages(True, False)
    assert sum(p.name == "mhc.pre.project" for p in fwd) == 2
    assert sum(p.name == "mhc.pre.project" for p in grad) == 2
    assert sum(p.name == "mhc.post" for p in grad) == 1
    # One extra row+column pass writes two FP32 maps on each branch,
    # then reads exactly those two saved maps in backward.
    for back in (False, True):
        assert work_bytes(stages(back, steps=21)) - work_bytes(stages(back)) == 2 * 64 * 4 * 4 * 2 * 4
    assert work_bytes(grad) > work_bytes(original)
    assert not any(p.name == "mhc.pre.project" for p in original)
    assert sum(p.kernel.operations for p in original if p.kernel.unit == "bf16") == 2 * 4 * 64 * 128 * 4 * 24


def test_engram_keeps_projections_and_charges_only_one_local_table_clear():
    def stages(back, rows=1000, materialize=True):
        projections = mm(inputs=384, repeat=5, direction="backward" if back else "forward")
        parts = engram_parts(projections, table_rows=rows, streams=4, heads=24, materialize=materialize)
        assert [p for p in parts if isinstance(p.kernel, Gemm)] == projections
        return parts

    f, b = stages(False), stages(True)
    assert work_bytes(f) == work_bytes(stages(False, rows=2048))
    assert work_bytes(b) - work_bytes(stages(True, rows=999)) == 384 // 24 * 2
    (clear,) = (p for p in b if p.name == "engram.table_zero")
    assert clear.kernel.read_bytes == 0 and clear.kernel.write_bytes == 1000 * 16 * 2
    assert work_bytes(b) > work_bytes(stages(True, materialize=False))
    assert not any(p.name == "engram.table_zero" for p in f)
    (add,) = (p for p in b if p.name == "engram.accumulate_input_grad")
    assert add.kernel.operations * add.repeat == 4 * 128 * 384


def test_chunked_head_projection_ce_and_backward_cover_each_logit_once():
    projection = mm()
    base = head_parts(projection, accumulate=False)
    later = head_parts(projection, accumulate=True)
    assert later[:-1] == base
    assert work_bytes(later) - work_bytes(base) == 12 * 128 * 256
    assert [p for p in base if isinstance(p.kernel, Gemm)] == projection
    assert base == head_parts(projection[:1], accumulate=False) + head_parts(projection[1:], accumulate=False)
    assert (
        work_bytes(head_parts(projection, accumulate=False, softcap=True)) - work_bytes(base)
        == 10 * 128 * 256
    )
    assert 2 * work_bytes(head_parts(mm(rows=64), accumulate=False)) == work_bytes(base)


@pytest.mark.parametrize("back", [False, True])
def test_router_topk_conservation_and_split_projection(back):
    projs = mm(direction="backward" if back else "forward")
    fused = router_parts(128, 128, 256, 8, backward=back, projections=projs)
    stats = router_parts(128, 128, 256, 8, backward=back)
    assert [p for p in fused if isinstance(p.kernel, Work)] == stats
    assert [p for p in fused if isinstance(p.kernel, Gemm)] == projs
    assert work_bytes(stats) > work_bytes(router_parts(128, 128, 256, 1, backward=back))
    if back:
        (zero,) = (p for p in stats if p.name == "router.scores_zero")
        assert zero.kernel.write_bytes == 128 * 256 * 4
    else:
        (pick,) = (p for p in stats if p.name == "router.topk")
        assert pick.kernel.write_bytes == 128 * 8 * 8


@pytest.mark.parametrize("level", range(5))
def test_phase_budgets_feed_shared_memory_ledger(level):
    parts = head_parts(mm(), accumulate=True)
    graph = Graph.model_validate(
        dict(
            source={},
            cards=8,
            rank=0,
            positions=128,
            groups={},
            recipes={"loss": Compute(parts=parts)},
            nodes=[dict(id=0, op="loss", phase="forward", stream="calc", recipe="loss")],
        )
    )
    study = load_fidelity_study(Path(__file__).resolve().parents[1] / "examples/training_dag_study.yaml")
    c = Compiler(study, graph, level, Mechanisms.detailed())
    summary, events = c.run()
    expected = work_bytes(parts) + sum(
        d["result"]["hbm_bytes"] for d in c.detail["loss"] if d["kernel"]["kind"] == "gemm"
    )
    assert summary["work"]["HBM"] == pytest.approx(expected)
    assert summary["work"]["flops"] == sum(
        p.kernel.operations if isinstance(p.kernel, Work) else 2 * p.kernel.m * p.kernel.n * p.kernel.k
        for p in parts
    )
    if level:
        (event,) = events
        assert [leg["step"] for leg in event["legs"]] == [p.name for p in parts]
        assert summary["step_s"] == pytest.approx(sum(leg["solo_s"] for leg in event["legs"]))


def test_pangu_adapter_does_not_mutate_shared_recipes_or_graph_edges():
    projection = mm()
    nodes = [
        dict(
            id=i,
            op="lm_head",
            phase="F1" if i < 2 else "F2",
            stream="core",
            deps=[i - 1] if i else [],
            recipe="shared",
        )
        for i in range(3)
    ]
    graph = Graph.model_validate(
        dict(
            source={},
            cards=8,
            rank=0,
            positions=128,
            groups={},
            recipes={"shared": Compute(parts=projection)},
            nodes=nodes,
        )
    )
    before = graph.model_dump()
    apply_local(graph, True, router_only=True)
    assert graph.model_dump() == before
    apply_local(graph, True)
    assert graph.recipes["shared"].model_dump() == before["recipes"]["shared"]
    for ref, node in zip(before["nodes"], graph.nodes, strict=True):
        assert node.model_dump() == {**ref, "recipe": node.recipe}
        assert graph.recipes[node.recipe].parts == projection
        stages = graph.recipes[node.recipe].refined
        assert sum(p.name == "head.accumulate_wgrad" for p in stages) == int(node.id == 1)


@pytest.mark.parametrize(
    "bad",
    [
        lambda: mhc_parts(-1, 512, streams=4, iterations=20, backward=False),
        lambda: mhc_parts(32, 512, streams=1, iterations=20, backward=True),
        lambda: router_parts(16, 128, 4, 5, backward=False),
        lambda: router_parts(32, 128, 4, 2, backward=True, projections=mm(direction="forward")),
        lambda: engram_parts(mm(repeat=5, direction="forward"), table_rows=10, heads=3, streams=4),
        lambda: engram_parts(mm(), table_rows=10, heads=1, streams=4),
        lambda: head_parts(mm()[:2], accumulate=True),
        lambda: head_parts(mm()[:1] + mm(rows=64)[1:], accumulate=False),
        lambda: head_parts(mm() + mm(), accumulate=True),
    ],
)
def test_invalid_structure_rejected(bad):
    with pytest.raises(ValueError):
        bad()
