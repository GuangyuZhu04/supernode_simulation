"""Mid-recipe record/wait and FSDP hook lifecycle tests."""

from pathlib import Path
import csv
import json
import math
import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_export import write_dag_report
from supernode_sim.fidelity_dag_schedule import DagSchedule
from supernode_sim.fidelity_ports import PortModel
from supernode_sim.training_fidelity import load_fidelity_study


EX = Path(__file__).resolve().parents[1] / 'examples'


def make(nodes, level=4, **schedule):
    raw = read_data(EX / 'training_dag_synthetic.yaml')

    def piece(name, units):
        return dict(
            name=name, kernel=dict(kind='work', operations=units * 13000000, read_bytes=0, write_bytes=0)
        )

    raw['recipes'] = dict(
        producer=dict(parts=[piece('pack', 1), piece('pack', 2), piece('quant', 4)]),
        short=dict(parts=[piece('pack', 2)]),
        long=dict(parts=[piece('grad', 50)]),
        ag=dict(kind='allgather', group='cp', buckets=[8, 8000]),
        rs=dict(kind='reducescatter', group='cp', buckets=[16, 32]),
    )
    raw['nodes'] = [
        dict(id=i, op=recipe, recipe=recipe, phase='B', stream=stream, deps=deps)
        for i, (recipe, stream, deps) in enumerate(nodes)
    ]
    return Compiler(
        load_fidelity_study(EX / 'training_dag_precision.yaml'),
        Graph.model_validate(raw),
        level,
        Mechanisms.detailed(),
        ports=PortModel(),
        schedule=DagSchedule(source={}, **schedule),
    )


@pytest.mark.parametrize('level', range(1, 5))
def test_mid_recipe_signal_keeps_stream_and_later_consumer(level):
    c = make(
        [('producer', 'c', []), ('ag', 'n', []), ('short', 'c', [0])],
        level,
        signals=[dict(producer=0, after_part='pack', occurrence=2, consumer=1, notify_cycles=50)],
    )
    summary, (p, start, finish, consumer) = c.run()
    assert start['start_s'] == pytest.approx(3e-6 + 50 / c.study.compute.clock_hz)
    assert start['start_s'] < p['end_s'] == consumer['start_s']
    assert summary['mgraph_max_error_s'] < 1e-12
    assert len(c.critical_path) and sum(row['service_s'] for row in c.critical_path) == pytest.approx(
        summary['step_s']
    )
    assert json.dumps(p)
    assert finish['end_s'] > consumer['start_s']


@pytest.mark.parametrize(
    'extra',
    [
        dict(after_part='unknown'),
        dict(after_part='pack', occurrence=3),
        dict(after_part='pack', producer_bucket=0),
        dict(after_part='pack', at='start'),
        dict(occurrence=2),
    ],
)
def test_bad_part_even_at_l0(extra):
    with pytest.raises(ValueError):
        make(
            [('producer', 'c', []), ('ag', 'n', [])], 0, signals=[dict(producer=0, consumer=1, **extra)]
        ).run()


def test_rank_cannot_publish_a_new_milestone_at_old_index():
    c = make(
        [('producer', 'c', []), ('ag', 'n', [])],
        signals=[dict(producer=0, after_part='pack', occurrence=2, consumer=1)],
        ranks=dict(mode='full', sync_ops=['ag'], variants=[dict(rank=1, replace={'producer': 'short'})]),
    )
    with pytest.raises(ValueError, match='milestone'):
        c.run()


def test_partial_gather_and_implicit_last_reader_hold_buffer():
    c = make(
        [('ag', 'a', []), ('short', 'c', []), ('long', 'grad', []), ('ag', 'a', []), ('short', 'c', [1])],
        prefetch=[
            dict(
                name='weights',
                slots=1,
                units=[
                    dict(
                        gather=0, consume=1, release=1, reads=[dict(node=1, through_bucket=0), dict(node=2)]
                    ),
                    dict(gather=3, consume=4, release=4),
                ],
            )
        ],
    )
    summary, ev = c.run()
    a, b, first, last, second = ev[:5]
    assert first['start_s'] == a['end_s'] < b['end_s'] == last['start_s']
    assert second['start_s'] == last['end_s'] > first['end_s']
    assert summary['fsdp_buffers']['weights']['peak_units'] == 1


def test_gradient_accumulation_waits_on_all_local_microbatches():
    c = make(
        [('short', 'a', []), ('producer', 'b', []), ('long', 'c', [1]), ('rs', 'rs', [])],
        reductions=[dict(name='grad', units=[dict(reduce=3, contributions=[[0, 1], [0, 2]])])],
    )
    summary, (x, y, z, first, second) = c.run()
    assert first['start_s'] == max(x['end_s'], y['end_s'])
    assert second['start_s'] == max(first['end_s'], z['end_s'])
    assert first['gradient_sources'] == 2 and summary['events'] == 5


@pytest.mark.parametrize('level', range(5))
def test_joint_host_board_fabric_clock_and_ledgers(level, tmp_path):
    raw = read_data(EX / 'training_dag_physical.yaml')
    host = read_data(EX / 'training_dag_host.yaml')
    raw.update(host=host['host'], board=read_data(EX / 'training_dag_board.yaml')['board'])
    for rule in raw['control']['rules']:
        rule['prepare_commands'] = 1
    raw['signals'] = [dict(producer=3, consumer=4, after_part='project', notify_cycles=40)]
    s = load_fidelity_study(EX / 'training_dag_precision.yaml')
    g = Graph.model_validate(read_data(EX / 'training_dag_synthetic.yaml'))
    c = Compiler(
        s,
        g,
        level,
        Mechanisms.detailed(),
        ports=PortModel.model_validate(read_data(EX / 'training_dag_ports.yaml')),
        schedule=DagSchedule.model_validate(raw),
    )
    result, events = c.run()
    export = write_dag_report(tmp_path, [(c, result, events)])
    d = tmp_path / f'L{level}'
    assert (d / 'board.csv').is_file() and (d / 'group_coverage.csv').is_file()
    assert result['board']['bound_s'] <= result.get('global_step_s', result['step_s']) + 1e-13
    assert result['physical']['payload_bytes'] == 41308672
    if level:
        assert result['port_scope'] == 'all_physical_ranks'
        assert result['port_summary']['payload_bytes'] == pytest.approx(result['physical']['payload_bytes'])
        assert math.isclose(result['physical']['hbm_bytes'], 2 * 41308672)
        assert result['host']['prepared_calls'] > 0 and result['mgraph_max_error_s'] < 1e-12
        assert any(x['protocol_stage'] is not None for x in c.critical_path)
        assert sum(p['service_s'] for p in c.critical_path) == pytest.approx(result['global_step_s'])
        with (d / 'rank_events.csv').open(encoding='utf-8-sig') as f:
            by_rank = list(csv.DictReader(f))
        for rank, x in result['physical']['rank_work'].items():
            assert sum(float(e['hbm_bytes']) for e in by_rank if e['rank'] == rank) == pytest.approx(
                x['total_hbm_bytes']
            )
        assert (d / 'rank_legs.csv').is_file()
        assert (d / 'host.json').is_file()
    assert export['cases'][0]['events'] == len(events)


def test_milestone_csv_has_one_timestamp_column_and_imports(tmp_path):
    from supernode_sim.mgraph_import import from_dag

    c = make(
        [('producer', 'c', []), ('ag', 'n', [])],
        signals=[dict(producer=0, after_part='pack', occurrence=2, consumer=1)],
    )
    summary, events = c.run()
    write_dag_report(tmp_path, [(c, summary, events)])
    path = tmp_path / 'L4' / 'events.csv'
    with path.open(encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames.count('part_record_s') == 1
        marker = json.loads(next(reader)['part_record_s'])
        assert marker['1'] == events[1]['start_s']
    assert len(from_dag(path, 0)['nodes']) == len(events)
