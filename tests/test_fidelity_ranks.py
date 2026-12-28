"""Compressed and fully expanded schedules must agree for every device event."""

from pathlib import Path
import csv
import json
import math
import random
import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_schedule import DagSchedule
from supernode_sim.fidelity_ports import PortModel
from supernode_sim.fidelity_dag_export import write_dag_report
from supernode_sim.training_fidelity import load_fidelity_study

EX = Path(__file__).resolve().parents[1] / 'examples'


def inputs(num=8, *, root=0):
    g = read_data(EX / 'training_dag_synthetic.yaml')
    s = load_fidelity_study(EX / 'training_dag_precision.yaml').model_copy(update={'cards': [num]})
    g.update(cards=num, rank=root, groups={'near': [root, root ^ 1], 'far': [root, root ^ 2]})

    def work(units):
        return dict(
            parts=[
                dict(
                    name='v',
                    kernel=dict(kind='work', read_bytes=0, write_bytes=0, operations=13000000 * units),
                )
            ]
        )

    g['recipes'] = dict(
        basic=work(1),
        heavy=work(5),
        one=dict(kind='allreduce', group='near', buckets=[128, 512]),
        two=dict(kind='allgather', group='far', buckets=[16384]),
    )
    g['nodes'] = [
        dict(id=i, op=name, phase='F', stream=lane, recipe=rec, deps=[i - 1] if i else [])
        for i, (name, lane, rec) in enumerate(
            [
                ('work', 'core', 'basic'),
                ('AR', 's', 'one'),
                ('work', 'core', 'basic'),
                ('AG', 't', 'two'),
                ('tail', 'core', 'basic'),
            ]
        )
    ]
    return s, Graph.model_validate(g)


def run(s, g, config, mode, level=4, ports=True):
    schedule = DagSchedule(source=g.source, ranks=dict(mode=mode, **config), fifo_streams=['*'])
    c = Compiler(
        s, g, level, Mechanisms.detailed(), ports=PortModel() if ports else None, schedule=schedule
    )
    result, ev = c.run()
    return c, result, ev


def compare(ca, cf):
    c, a, primary = ca
    f, b, _ = cf
    assert a['global_step_s'] == pytest.approx(b['global_step_s'], abs=1e-12)
    assert sum(a['rank_partition']['populations'].values()) == c.graph.cards
    index = {(e['rank'], e['node'], e['bucket']): e for e in c.rank_events}
    for e in f.rank_events:
        representative = a['rank_partition']['labels'][e['rank']]
        other = index[representative, e['node'], e['bucket']]
        for field in ('ready_s', 'start_s', 'active_s', 'end_s', 'rendezvous_wait_s', 'solo_s'):
            assert other.get(field, 0) == pytest.approx(e.get(field, 0), abs=1e-11)
        if 'cohort' in other:
            assert other['last_arrival_rank'] in other['ranks']
    assert math.isclose(sum(x['service_s'] for x in c.critical_path), a['global_step_s'])
    assert len(primary) * len(a['rank_classes']) == len(c.rank_events)


@pytest.mark.parametrize('level', [1, 2, 3, 4])
@pytest.mark.parametrize('size', [4, 8, 32])
def test_refinement_propagates_work_skew_through_two_overlapping_groups(size, level):
    s, g = inputs(size)
    args = dict(sync_ops=['AR', 'AG'], variants=[dict(rank=1, by_node={'0': 'heavy'})])
    compact = run(s, g, args, 'adaptive', level)
    compare(compact, run(s, g, args, 'full', level))
    c, info, ev = compact
    assert info['rank_partition']['refinements'] > 0
    assert ev[1]['rendezvous_wait_s'] == pytest.approx(4e-6)
    assert info['rank_partition']['labels'][0] != info['rank_partition']['labels'][2]
    assert ev[3]['recipe'] == 'basic'


@pytest.mark.parametrize('level', [1, 4])
def test_arbitrary_group_partitions_and_primary_not_zero(level, tmp_path):
    s, g = inputs(6, root=2)
    teams = {'near': [[2, 3], [0, 4], [5, 1]], 'far': [[2, 0], [1, 5], [3, 4]]}
    args = dict(
        sync_ops=['AR', 'AG'], communicators=teams, variants=[dict(rank=4, replace={'basic': 'heavy'})]
    )
    compact = run(s, g, args, 'adaptive', level)
    compare(compact, run(s, g, args, 'full', level))
    c, res, ev = compact
    assert res['rank_classes'][0] == 2 and res['rank_partition']['labels'][2] == 2
    assert {
        leg['lane'] for e in c.rank_events if e['rank'] == 4 and e['op'] == 'AR' for leg in e['legs']
    } == {'SO'}
    assert {leg['lane'] for leg in ev[1]['legs']} == {'SU'}
    write_dag_report(tmp_path, [compact])
    with (tmp_path / f'L{level}' / 'group_coverage.csv').open(encoding='utf-8-sig') as file:
        assert len(list(csv.DictReader(file))) == 2
    assert (
        json.loads((tmp_path / 'summary.json').read_bytes())['cases'][0]['rank_partition']
        == res['rank_partition']
    )


def test_collapsed_groups_are_unobserved_not_zero_wait():
    s, g = inputs(32)
    c, r, _ = run(s, g, dict(sync_ops=['AR', 'AG']), 'adaptive')
    assert r['rank_classes'] == [0] and r['rank_partition']['populations'] == {'0': 32}
    assert all(row['rank_wait_s'] is None and row['mode'] == 'one_class' for row in c.group_coverage)
    with pytest.raises(ValueError, match='max_events'):
        run(s, g, dict(sync_ops=['AR', 'AG'], max_events=50), 'full')


@pytest.mark.parametrize(
    'bad',
    [
        dict(communicators={'near': [[0, 1], [2, 3]]}),
        dict(communicators={'bad': []}),
        dict(communicators={'near': [[0, 1], [1, 3], [4, 5], [6, 7]]}),
        dict(communicators={'near': [[1, 0], [2, 3], [4, 5], [6, 7]]}),
        dict(class_keys=['x']),
        dict(variants=[dict(rank=1, by_node={1: 'heavy'})]),
        dict(variants=[dict(rank=1, replace={'basic': 'heavy'}, by_node={0: 'heavy'})]),
        dict(max_partition_ranks=7),
        dict(mask=1),
    ],
)
def test_invalid_layout_even_at_resource_bound(bad):
    s, g = inputs()
    with pytest.raises(ValueError):
        run(s, g, dict(sync_ops=['AR'], **bad), 'adaptive', 0)


def test_real_stage_shapes_match_the_fully_expanded_example():
    s = load_fidelity_study(EX / 'training_dag_precision.yaml')
    g = Graph.model_validate(read_data(EX / 'training_dag_synthetic.yaml'))
    args = read_data(EX / 'training_dag_adaptive.yaml')['ranks']
    args.pop('mode')
    compare(run(s, g, args, 'adaptive'), run(s, g, args, 'full'))


def test_irregular_partitions_at_multiple_scales():
    rng = random.Random(545)
    for size in [4, 8, 16, 32]:
        s, g = inputs(size)
        for _ in range(4):
            comm = {}
            for label, pair in g.groups.items():
                others = sorted(set(range(size)) - set(pair))
                rng.shuffle(others)
                comm[label] = [pair] + [others[i : i + 2] for i in range(0, len(others), 2)]
            args = dict(
                sync_ops=['AG', 'AR'],
                communicators=comm,
                variants=[dict(rank=size - 1, replace={'basic': 'heavy'})],
            )
            compare(run(s, g, args, 'adaptive', ports=False), run(s, g, args, 'full', ports=False))
