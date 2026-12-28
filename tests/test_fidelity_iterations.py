"""Unrolled updates preserve program order while the next input may be staged."""

from __future__ import annotations

import csv
import gzip
from pathlib import Path
from math import fsum
import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_schedule import DagSchedule
from supernode_sim.fidelity_dag_export import write_dag_report
from supernode_sim.fidelity_ports import PortModel
from supernode_sim.training_fidelity import load_fidelity_study

EX = Path(__file__).resolve().parents[1] / 'examples'


def raw(name):
    return read_data(EX / f'training_dag_{name}.yaml')


def iteration(lookahead=0, **options):
    g = Graph.model_validate(
        dict(
            cards=8,
            rank=3,
            positions=100,
            source={},
            groups={},
            recipes={
                'one': dict(
                    parts=[
                        dict(
                            name='x',
                            kernel=dict(kind='work', operations=130000000, read_bytes=0, write_bytes=0),
                        )
                    ]
                )
            },
            nodes=[dict(id=1, op='compute', recipe='one', phase='F', stream='c')],
        )
    )
    steps = dict(
        source={},
        input_lookahead=lookahead,
        host_links=dict(h2d_Bps=1e9, d2h_Bps=1e9, dram_Bps=4e9),
        updates=[
            dict(name=f's{i}', input_bytes=5000, checkpoint_bytes=8000 if i == 1 else 0) for i in range(3)
        ],
    )
    steps.update(options)
    c = Compiler(
        load_fidelity_study(EX / 'training_dag_precision.yaml'),
        g,
        4,
        Mechanisms.detailed(),
        schedule=DagSchedule(source={}, iterations=steps),
    )
    return c.run()


@pytest.mark.parametrize('lookahead,expected', [(0, 53), (1, 43)])
def test_update_time_is_global_endpoint_delta_not_sum_of_tasks(lookahead, expected):
    s, ev = iteration(lookahead)
    durations = s['iterations']
    rows = durations['updates']
    assert s['positions'] == 300
    assert [x['last_rank'] for x in rows] == [3] * 3
    assert s['step_s'] == pytest.approx(expected * 1e-6)
    assert sum(x['elapsed_s'] for x in rows) == pytest.approx(s['step_s'])
    assert durations['p50_s'] == pytest.approx(15e-6)
    assert durations['max_s'] == rows[1]['elapsed_s'] and durations['first_s'] == rows[0]['elapsed_s']
    assert s['work']['HBM'] == 23000
    assert s['io']['d2h_bytes'] == 8000 and s['io']['h2d_bytes'] == 15000
    assert all(e['end_s'] > e['start_s'] for e in ev)
    upload = next(e for e in ev if e['iteration'] == 's1' and e.get('io_purpose') == 'input')
    assert (upload['start_s'] < rows[0]['end_s']) == bool(lookahead)


@pytest.mark.parametrize('level', range(5))
def test_multi_rank_joint_schedule_roundtrip(tmp_path, level):
    study = load_fidelity_study(EX / 'training_dag_precision.yaml')
    g = Graph.model_validate(raw('synthetic'))
    pt = PortModel.model_validate(raw('ports'))
    config = raw('physical')
    config.update(
        host=raw('host')['host'],
        board=raw('board')['board'],
        iterations=raw('iterations'),
        workload=raw('workload'),
        prefetch=raw('schedule')['prefetch'],
        reductions=raw('schedule')['reductions'],
        signals=[dict(producer=3, after_part='project', consumer=4)],
    )
    config['host']['order'] = [n.id for n in g.nodes]
    schedule = DagSchedule.model_validate(config)
    c = Compiler(study, g, level, Mechanisms.detailed(), ports=pt, schedule=schedule)
    s, ev = c.run()
    assert s['positions'] == g.positions * 3 and s['physical']['payload_bytes'] == 3 * 41308672
    assert c.schedule.iterations is None and c.schedule.workload is None
    write_dag_report(tmp_path, [(c, s, ev)])
    if not level:
        assert not ev and 'iterations' not in s
        return
    with (tmp_path / f'L{level}/updates.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 and float(rows[1]['checkpoint_bytes']) == 8 * 2097152
    assert fsum(float(r['elapsed_s']) for r in rows) == pytest.approx(s['global_step_s'])
    assert s['mgraph_max_error_s'] < 1e-11
    assert len(s['io']['buffers']) == 24
    g2 = Graph.model_validate_json(gzip.decompress((tmp_path / 'graph.resolved.json.gz').read_bytes()))
    plan2 = DagSchedule.model_validate_json((tmp_path / 'schedule.resolved.json').read_bytes())
    other = Compiler(study, g2, level, Mechanisms.detailed(), ports=pt, schedule=plan2)
    again, events = other.run()
    assert again == s
    assert [x['start_s'] for x in events] == [x['start_s'] for x in ev]


def test_per_step_packing_and_rank_variants_do_not_leak():
    cfg = raw('adaptive')
    cfg['iterations'] = dict(
        source={},
        updates=[
            dict(name='a'),
            dict(
                name='b',
                workload=dict(
                    source={}, packing=[dict(nodes=[5, 25], cp_group='cp', ranks=[4, 5], lengths=[1024])]
                ),
            ),
        ],
    )
    g = Graph.model_validate(raw('synthetic'))
    c = Compiler(
        load_fidelity_study(EX / 'training_dag_precision.yaml'),
        g,
        4,
        Mechanisms.detailed(),
        schedule=DagSchedule.model_validate(cfg),
    )
    result, _ = c.run()
    labels = result['rank_partition']['labels']
    calls = [e for e in c.rank_events if e['op'] == 'Flash' and e['rank'] == labels[4]]
    assert len(calls) == 2
    assert calls[1]['flops'] > calls[0]['flops']


@pytest.mark.parametrize(
    'kwargs',
    [
        dict(max_nodes=2),
        dict(host_links=None),
        dict(updates=[]),
        dict(updates=[dict(name='A'), dict(name='A')]),
    ],
)
def test_invalid_sequence(kwargs):
    with pytest.raises(ValueError):
        iteration(**kwargs)
