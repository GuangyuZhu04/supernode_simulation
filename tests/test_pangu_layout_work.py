"""Historical layout interpretation is an optional byte-ledger change only."""

import pytest

from scripts.pangu_layout_work import _refine, _scatter, apply_layout
from supernode_sim.fidelity_dag import Compute, Graph, Part, Work
from supernode_sim.fidelity_kernels import Auxiliary, Gemm


def move(name, count, copies=1):
    return Part(
        name=name, repeat=copies, kernel=Work(operations=0, read_bytes=2 * count, write_bytes=2 * count)
    )


def gemm(m, n, k, phase="forward"):
    return Part(name="projection", kernel=Gemm(implementation="MLA", dtype="fp8", m=m, n=n, k=k, phase=phase))


def copied(parts):
    return sum(p.kernel.write_bytes * p.repeat for p in parts if isinstance(p.kernel, Work))


@pytest.mark.parametrize("n", [4092, 4096, 4060])
def test_kv_unpack_charges_selected_columns_not_backing_extent(n):
    heads = n * 64
    projection = gemm(n, 28672, 512)
    parts = [projection, move("分段复制", heads * 448), move("AsStrided", 4096 * 64 * 448 - 192)]
    result = _refine(parts, "MLA QKV", "F", frozenset(["全局注意力"]))
    assert result[0] == projection
    assert [p.kernel.write_bytes for p in result[1:]] == [2 * heads * 192, 2 * heads * 256]
    assert copied(result) == heads * 448 * 2


def test_rope_q_suffix_concat_and_dkv_width():
    heads = 4096 * 64
    q = gemm(4096, 16384, 1280)
    src = [q, move("分段复制", heads * 256), move("ConcatD", heads * 320)]
    f = _refine(src, "MLA QKV", "F", frozenset(["全局注意力"]))
    assert copied(f) == heads * (64 + 256) * 2
    g = gemm(4096, 3584, 1856, "dgrad")
    src = [g, move("分段复制", heads * 256), move("ConcatD", heads * 320), move("ConcatD", heads * 512)]
    b = _refine(src, "MLA QKV", "B", frozenset(["全局注意力"]))
    assert copied(b) == heads * (2 * 64 + 256 + 448) * 2


def test_swa_and_cla_separate_k_v_and_halo():
    n = 4096
    heads = n * 64
    q = gemm(n, 16384, 1280)
    kv = gemm(n, 28672, 512)
    out = gemm(n, 3584, 16384)
    local = frozenset(["滑窗注意力"])
    dual = frozenset(["滑窗注意力", "全局注意力"])
    a = _refine([kv, move("分段复制", heads * 448)], "MLA QKV", "F", local)
    b = _refine([q, move("分段复制", heads * 448)], "MLA QKV", "F", local)
    assert copied(a + b) == (heads * 448 + 127 * 64 * 256) * 2
    c = _refine(
        [kv, move("分段复制", heads * 448, 2), move("AsStrided", heads * 448 - 192)], "MLA QKV", "F", dual
    )
    d = _refine([out, move("分段复制", heads * 448)], "MLA 输出投影", "F", dual)
    assert copied(c + d) == (heads * 448 * 2 + 127 * 64 * 256) * 2
    sub = _refine([q, move("分段复制", n * 576, 2)], "MLA QKV", "F", dual)
    assert copied(sub) == n * (512 + 64) * 2


def test_gradient_reduction_outputs_one_64_vector_per_token():
    n = 4096
    reduce = Part(
        name="ReduceSum",
        repeat=2,
        kernel=Work(
            operations=n * 64 * 256, read_bytes=n * 64 * 256 * 2, write_bytes=n * 64 * 256 // 3584 * 4
        ),
    )
    src = [gemm(n, 16384, 3584, "dgrad"), reduce]
    _, new = _refine(src, "MLA 输出投影", "B", frozenset(["滑窗注意力", "全局注意力"]))
    assert new.kernel.write_bytes == n * 64 * 4
    assert new.kernel.read_bytes == reduce.kernel.read_bytes
    assert new.kernel.operations == reduce.kernel.operations and new.repeat == 2


def test_indices_are_per_dispatch_row_and_explicit_work_is_never_adjusted():
    items = 4096 * 8 * 3584
    scatter = Part(name="专家 Scatter", kernel=Auxiliary(kind="scatter", elements=items))
    corrected = _scatter(scatter)
    assert corrected.kernel.bytes_moved == 4 * items + 4 * 4096 * 8
    assert corrected.kernel.elements == items
    assert scatter.kernel.bytes_moved is None
    assert _scatter(corrected) == corrected
    with pytest.raises(ValueError, match="whole"):
        _scatter(Part(name="专家 Scatter", kernel=Auxiliary(kind="scatter", elements=items - 1)))


def test_shared_recipes_graph_edges_and_real_copies_are_preserved():
    x = gemm(4096, 28672, 512)
    clone = move("TensorMove", 4096 * 64 * 448)
    recipe = Compute(
        parts=[x],
        refined=[x, clone, move("分段复制", 4096 * 64 * 448), move("AsStrided", 4096 * 64 * 448 - 192)],
    )
    graph = Graph.model_validate(
        dict(
            cards=8,
            rank=0,
            positions=4096,
            groups={"remote": [0, 7]},
            source={},
            recipes={
                "source": recipe,
                "fa": Compute(parts=[move("copy", 1)]),
                "rs": dict(kind="reducescatter", group="remote", buckets=[1024]),
            },
            nodes=[
                dict(id=i, op=op, layer=7, phase="F2", stream="core", recipe=key, deps=[i - 1] if i else [])
                for i, (op, key) in enumerate(
                    [("MLA QKV", "source"), ("全局注意力", "fa"), ("other", "source"), ("sync", "rs")]
                )
            ],
        )
    )
    before = graph.model_copy(deep=True)
    assert apply_layout(graph, True) == before
    changed = apply_layout(graph, False)
    assert changed.recipes["rs"] == before.recipes["rs"]
    assert changed.nodes[1:] == before.nodes[1:]
    assert changed.recipes["source"] == before.recipes["source"]
    n = changed.nodes[0]
    assert n.model_copy(update={"recipe": "source"}) == before.nodes[0]
    assert n.recipe != "source"
    assert changed.recipes[n.recipe].refined[:2] == [x, clone]
    assert apply_layout(changed.model_copy(deep=True), False) == changed
    Graph.model_validate(changed.model_dump())
