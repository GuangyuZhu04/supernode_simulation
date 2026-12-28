"""Tagged memory pressure is bounded and never double-counted as service."""

from pathlib import Path

import pytest

from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_schedule import DagSchedule
from supernode_sim.fidelity_dag_export import write_dag_report
from supernode_sim.training_fidelity import load_fidelity_study

EX = Path(__file__).resolve().parents[1] / 'examples'


def scenario(level, capacity, *, fifo=True, primary=0, invalid=None):
    def tensor(name, origin, reads):
        return dict(name=name, writer=dict(node=origin), readers=[dict(node=n) for n in reads], size=4096)

    pool = dict(stream='x', capacity_bytes=capacity, tensors=[tensor('a', 9, [4, 1]), tensor('b', 3, [2])])
    if invalid:
        invalid(pool)
    recipes = {}
    for key, r, w in [('writer', 0, 4096), ('reader', 4096, 0)]:
        recipes[key] = dict(
            parts=[dict(name=key, kernel=dict(kind='work', operations=0, read_bytes=r, write_bytes=w))]
        )
    nodes = [
        dict(id=i, phase='F', stream='x', recipe=role, op=role)
        for i, role in [(9, 'writer'), (4, 'reader'), (3, 'writer'), (1, 'reader'), (2, 'reader')]
    ]
    g = Graph(source={}, rank=primary, cards=8, groups={}, positions=1, recipes=recipes, nodes=nodes)
    s = load_fidelity_study(EX / 'training_dag_precision.yaml')
    plan = DagSchedule(
        source={},
        ranks=dict(mode='full'),
        fifo_streams=['x'] if fifo else [],
        board=dict(residency=[pool] if capacity else []),
    )
    return Compiler(s, g, level, Mechanisms.detailed(), schedule=plan)


@pytest.mark.parametrize('level', range(5))
def test_named_write_through_preserves_l2_and_compute_ledger(level, tmp_path):
    cold = scenario(level, 0).run()[0]
    c = scenario(level, 8192, primary=3)
    hot, events = c.run()
    reused = level in (0, 3, 4)
    assert hot['work']['HBM'] == 4096 * (2 if reused else 5)
    assert hot['work']['flops'] == cold['work']['flops']
    assert len(hot['board']['residency']) == 8
    for row in hot['board']['residency']:
        assert row['peak_bytes'] == 8192 and row['candidate_hits'] == 3
        assert row['hbm_read_saved_bytes'] == (12288 if reused else 0)
    assert (
        hot['board']['resources']['board:d0.L2']['demand']
        == cold['board']['resources']['board:d0.L2']['demand']
    )
    if reused:
        assert hot['step_s'] < cold['step_s']
    else:
        assert hot['step_s'] == cold['step_s']
    write_dag_report(tmp_path, [(c, hot, events)])
    assert (tmp_path / f'L{level}/l2_reuse.csv').is_file()
    assert c.run()[0] == hot


def test_eviction_is_ordered_by_program_not_graph_id():
    c = scenario(4, 4096)
    r, ev = c.run()
    assert r['work']['HBM'] == 4 * 4096
    row = r['board']['residency'][0]
    assert row['evictions'] == 3 and row['misses'] == 2
    assert [x['node'] for x in ev if 'cache_hit_bytes' in x] == [4]


@pytest.mark.parametrize(
    'options',
    [
        dict(capacity=1023),
        dict(capacity=1 << 40),
        dict(capacity=4096, fifo=False),
        dict(capacity=4096, invalid=lambda p: p['tensors'][0].update(size=9999)),
        dict(capacity=4096, invalid=lambda p: p['tensors'][1].update(readers=[dict(node=4)])),
    ],
)
def test_invalid_cache_metadata(options):
    with pytest.raises(ValueError):
        scenario(4, **options).run()
