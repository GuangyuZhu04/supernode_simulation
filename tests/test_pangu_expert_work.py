"""Direct AIV packing may remove one staging tensor, never an EP leg."""

from pathlib import Path

import pytest

from scripts.pangu_expert_work import fuse_scatter
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_schedule import DagSchedule
from supernode_sim.training_fidelity import load_fidelity_study


ROWS = 8 * 32
ELEMENTS = ROWS * 3584


def graph(fraction=1.0):
    scatter = dict(kind='scatter', elements=ELEMENTS, dtype='bf16', bytes_moved=4 * (ELEMENTS + ROWS))
    layout = dict(name='keep', kernel=dict(kind='work', operations=16, read_bytes=256, write_bytes=128))
    part = dict(name='专家 Scatter', kernel=scatter, fraction=fraction)
    nodes = []
    for phase in ('F1', 'B1'):
        idx = len(nodes)
        nodes.append(dict(id=idx, op='专家 Scatter', recipe='s', phase=phase, layer=3, stream='compute'))
        nodes.append(dict(id=idx + 1, op='exchange', recipe='ep', phase=phase, layer=3,
                          stream='ep', deps=[idx]))
    return Graph(
        source={}, rank=0, cards=8, positions=1, groups={'g': [0, 1, 4, 5]}, nodes=nodes,
        recipes={
            's': dict(parts=[part], refined=[layout, part]),
            'ep': dict(kind='alltoallv', fused=True, buckets=[8192, 8192], group='g'),
        },
    )


def run(g):
    path = Path(__file__).resolve().parents[1] / 'examples/training_dag_study.yaml'
    c = Compiler(load_fidelity_study(path), g, 4, Mechanisms.detailed(),
                 schedule=DagSchedule(source={}, board=dict(ep=dict(path='mte'))))
    q, events = c.run(audit=False)
    return q['work'], q['board']['resources'], events


@pytest.mark.parametrize('fraction', [1.0, 0.25])
def test_direct_pack_preserves_scatter_math_indices_other_parts_and_exchange(fraction):
    g = graph(fraction)
    original = g.model_copy(deep=True)
    diff = fuse_scatter(g)
    assert diff == dict(nodes=2, recipes=1, saved_hbm_bytes=8 * ELEMENTS * fraction,
                        index_bytes=8 * ROWS * fraction, vector_ops=2 * ELEMENTS * fraction)
    assert g.nodes == original.nodes and g.recipes['ep'] == original.recipes['ep']
    assert g.recipes['s'].parts == original.recipes['s'].parts
    assert g.recipes['s'].refined[0] == original.recipes['s'].refined[0]
    k = g.recipes['s'].refined[1].kernel
    assert (k.read_bytes, k.write_bytes, k.operations) == (4 * ROWS, 0, ELEMENTS)
    before, old_board, old_events = run(original)
    after, new_board, new_events = run(Graph.model_validate(g.model_dump()))
    for name in ('flops', 'SU', 'SO'):
        assert before[name] == after[name] > 0
    assert before['HBM'] - after['HBM'] == diff['saved_hbm_bytes']
    for die in (0, 1):
        aiv = f'board:d{die}.AIV'
        assert old_board[aiv]['demand'] == new_board[aiv]['demand'] > 0
    for old, new in zip(old_events, new_events, strict=True):
        assert old['kind'] == new['kind']
        if old['kind'] == 'ep':
            assert old['solo_s'] == new['solo_s']
            assert [t['size'] for t in old['legs']] == [t['size'] for t in new['legs']]


@pytest.mark.parametrize('change', ['unfused', 'unrelated', 'extra_bytes', 'alias', 'fraction'])
def test_unknown_materialization_or_consumer_is_rejected_without_mutation(change):
    g = graph()
    if change == 'unfused':
        g.recipes['ep'].fused = False
    elif change == 'unrelated':
        g.nodes[-1].layer = 4
    elif change == 'extra_bytes':
        g.recipes['s'].refined[-1].kernel.bytes_moved += 32
    elif change == 'alias':
        g.nodes[0].op = 'other'
    else:
        g.recipes['s'].refined[-1].fraction = 0.3
    original = g.model_copy(deep=True)
    with pytest.raises(ValueError):
        fuse_scatter(g)
    assert g == original
