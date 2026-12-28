"""The accuracy audit must preserve disjoint exposure and avoid double-counting fusion."""

from math import isclose

from scripts.assess_pangu_schedule import fusion, split_error
from scripts.pangu_schedule_cases import visual_hooks
from scripts.study_pangu_schedule import emit_weight_signals, extend_lifetimes
from supernode_sim.fidelity_dag import Graph


def test_moe_overlap_counts_each_fused_window_once_even_with_holes():
    def event(kind, s, a, b):
        return dict(
            kind=kind,
            phase='B2',
            layer=3,
            stream=s,
            start_s=a / 1000,
            end_s=b / 1000,
            op='共享专家' if kind == 'compute' else kind,
        )

    items = [
        event('compute', 's61', 0, 2),
        event('ep', 's70', 1, 3),
        event('ep', 's70', 4, 5),
        event('hccl', 's56', 0, 2),
        event('hccl', 's46', 1, 5),
        event('hccl', 's47', 3, 4),
    ]
    q = fusion(items)
    assert q['body_ms'] == 4 and q['windows'] == q['hccl_hits'] == 1
    assert isclose(q['hccl_ms'], 4) and isclose(q['s46_ms'], 3)
    assert q['s56_ms'] == 2 and q['s47_ms'] == 0


def test_partition_error_is_not_hidden_by_signed_cancellation():
    truth = {'9': dict(device=10, compute=7, overlap=4, one=2, multi_exposed=1)}
    predicted = dict(device_ms=10, compute_ms=8, overlap_ms=5, one_ms=1, multi_exposed_ms=1)
    assert split_error(predicted, truth, '9') == 20


def test_structural_milestone_and_lifetime_do_not_import_any_software_time():
    def node(i, op, stream, recipe, deps):
        return dict(id=i, phase='B1', layer=4, op=op, stream=stream, recipe=recipe, deps=deps)

    def part(name):
        return dict(name=name, kernel=dict(kind='work', operations=1, write_bytes=0, read_bytes=0))

    g = Graph(
        source={},
        cards=2,
        positions=1,
        rank=0,
        groups={'two': [0, 1]},
        recipes={
            'ag': dict(kind='allgather', group='two', buckets=[128]),
            'slice': dict(parts=[part('pack'), part('pack'), part('DynamicBlockMxQuant')]),
            'x_attention_grad': dict(parts=[part('grad')]),
            'x_residual_grad': dict(parts=[part('residual')]),
        },
        nodes=[
            node(1, '专家 Scatter', 's61', 'slice', []),
            node(2, '稠密 AG', 's56', 'ag', []),
            node(3, 'grad', 's61', 'x_attention_grad', [2]),
            node(4, 'residual', 's61', 'x_residual_grad', [3]),
        ],
    )
    p = dict(
        source=dict(description='test'),
        prefetch=[dict(units=[dict(gather=2, consume=3, release=3)])],
        signals=[],
    )
    assert emit_weight_signals(g, p) == 1
    assert p['signals'][0]['occurrence'] == 2
    assert p['signals'][0]['after_part'] == 'pack'
    assert extend_lifetimes(g, p) == {'release': 1}
    assert p['prefetch'][0]['units'][0]['release'] == 4


def test_twenty_four_gradient_buckets_follow_individual_visual_layers():
    graph = Graph(
        source={},
        cards=2,
        positions=1,
        rank=0,
        groups={'v': [0, 1]},
        recipes={
            'tp': dict(kind='allreduce', group='v', buckets=[8]),
            'ar': dict(kind='allreduce', group='v', buckets=list(range(1, 25))),
        },
        nodes=[
            dict(
                id=i,
                phase='vision_backward',
                layer=23 - i,
                op='vision_tp_ar',
                stream='tp',
                recipe='tp',
                deps=[i - 1] if i else [],
            )
            for i in range(24)
        ]
        + [dict(id=24, phase='vision_backward', op='vision_grad_ar', stream='ar', recipe='ar', deps=[23])],
    )
    assert visual_hooks(graph, True) == 24
    calls = [x for x in graph.nodes if x.op == 'vision_grad_ar']
    assert [n.deps[0] for n in calls] == list(range(24))
    assert calls[-1].id == 24 and [graph.recipes[x.recipe].buckets[0] for x in calls] == list(range(1, 25))
