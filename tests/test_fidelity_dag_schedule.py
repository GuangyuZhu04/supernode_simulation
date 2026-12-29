"""Hand-computed dependencies for the structural MGraph/port scheduler."""

import csv
import json
from math import fsum
from pathlib import Path

import pytest
from pydantic import ValidationError

from supernode_sim.config import read_data
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_export import write_dag_report
from supernode_sim.fidelity_dag_schedule import DagSchedule
from supernode_sim.fidelity_ports import PortModel
from supernode_sim.training_fidelity import load_fidelity_study


EX = Path(__file__).resolve().parents[1] / 'examples'


def node(i, stream='calc', deps=(), recipe='one', **kw):
    return dict(id=i, stream=stream, deps=list(deps), op=f'n{i}', phase='F', recipe=recipe, **kw)


def make(nodes, *, level=4, ports=False, recipes=None, **config):
    study = load_fidelity_study(EX / 'training_dag_study.yaml')

    # Each unit of vector work takes one microsecond in the study.
    def vector(n):
        return dict(
            parts=[
                dict(
                    name='v',
                    kernel=dict(kind='work', operations=n * 13_000_000, read_bytes=0, write_bytes=0),
                )
            ]
        )

    raw = read_data(EX / 'training_dag_synthetic.yaml')
    raw.update(nodes=nodes, groups={'pair': [0, 1]})
    raw['recipes'] = dict(
        one=vector(1),
        three=vector(3),
        five=vector(5),
        ag=dict(kind='allgather', group='pair', buckets=[8, 8192]),
        ar=dict(kind='allreduce', group='pair', buckets=[16]),
    )
    raw['recipes'].update(recipes or {})
    plan = DagSchedule(source=study.source, **config)
    return Compiler(
        study,
        Graph.model_validate(raw),
        level,
        Mechanisms.detailed(),
        ports=PortModel() if ports else None,
        schedule=plan,
    )


@pytest.mark.parametrize('level', range(1, 5))
def test_fifo_follows_submission_not_id_and_verifies_full_path(level):
    # 2 is ready at time zero but submitted after 8, which depends on 7.
    nodes = [node(7, 'producer', recipe='three'), node(8, deps=[7]), node(2)]
    c = make(nodes, level=level, fifo_streams=['calc'])
    result, (short, producer, first) = c.run()
    assert short['start_s'] == first['end_s']
    assert first['start_s'] == producer['end_s'] == pytest.approx(3e-6)
    assert result['fifo_edges'] == 1 and result['idle_s'] == 0
    assert result['mgraph_max_error_s'] < 1e-15
    assert fsum(row['service_s'] for row in c.critical_path) == pytest.approx(5e-6)
    assert make(nodes, level=level).run()[1][0]['start_s'] == 0


@pytest.mark.parametrize('ports', [True, False])
def test_launch_signal_uses_clock_and_keeps_hard_edges(tmp_path, ports):
    nodes = [node(4, 'a', recipe='three'), node(6, 'b', recipe='ag'), node(8, 'c', [4])]
    edges = [
        dict(producer=4, consumer=6, at='start', notify_cycles=1000),
        dict(producer=6, producer_bucket=0, consumer=8),
    ]
    c = make(nodes, signals=edges, ports=ports)
    summary, events = c.run()
    a, b1, b2, d = events
    delay = 1000 / c.study.compute.clock_hz
    assert b1['start_s'] == pytest.approx(delay) and b1['start_s'] < a['end_s']
    assert d['start_s'] == max(a['end_s'], b1['end_s']) < b2['end_s']
    assert summary['signal_edges'] == 2
    write_dag_report(tmp_path, [(c, summary, events)])
    assert json.loads((tmp_path / 'schedule.resolved.json').read_text(encoding='utf-8'))['signals'][0]['at'] == 'start'
    with (tmp_path / 'L4' / 'mgraph_path.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert sum(float(x['service_s']) for x in rows) == pytest.approx(summary['step_s'])


def test_uncovered_notification_delay_is_idle_and_does_not_double_count(tmp_path):
    c = make([node(0), node(1, 'other', [0])], signals=[dict(producer=0, consumer=1, notify_cycles=1200)])
    summary, ev = c.run()
    delay = 1200 / c.study.compute.clock_hz
    assert summary['idle_s'] == pytest.approx(delay)
    assert summary['device_s'] == pytest.approx(2e-6)
    assert summary['step_s'] == pytest.approx(2e-6 + delay)
    write_dag_report(tmp_path, [(c, summary, ev)])
    spans = json.loads((tmp_path / 'timeline.json').read_text(encoding='utf8'))['traceEvents']
    assert sum(x['dur'] for x in spans if x['name'] == 'idle') == pytest.approx(delay * 1e6)


@pytest.mark.parametrize(
    'cfg',
    [
        dict(fifo_streams=['absent']),
        dict(fifo_streams=['*', 'calc']),
        dict(signals=[dict(producer=0, consumer=1, producer_bucket=2)]),
        dict(signals=[dict(producer=1, consumer=1)]),
        dict(signals=[dict(producer=2, consumer=1)]),
        dict(signals=[dict(producer=1, consumer=0, at='start')]),
        dict(signals=[dict(producer=0, consumer=1)] * 2),
    ],
)
def test_bad_edges_rejected_even_at_l0(cfg):
    with pytest.raises(ValueError):
        make([node(0), node(1, deps=[0])], level=0, **cfg).run()


def test_no_timestamp_in_schedule():
    with pytest.raises(ValidationError):
        make([node(0), node(1)], signals=[dict(producer=0, consumer=1, offset_us=10)])


@pytest.mark.parametrize('ports', [False, True])
@pytest.mark.parametrize('level', range(1, 5))
def test_real_rendezvous_holds_stream_and_moves_no_bytes_before_last_arrival(level, ports):
    nodes = [node(0), node(1, 'net', [0], 'ag'), node(2, 'calc', [1])]
    ranks = dict(mask=1, sync_ops=['n1'], variants=[dict(rank=1, replace={'one': 'five'})])
    c = make(nodes, level=level, ports=ports, ranks=ranks)
    summary, events = c.run()
    _, early, second, consumer = events
    late = c.rank_events[len(events) + 1]
    assert early['start_s'] == pytest.approx(1e-6)
    assert early['body_start_s'] == late['start_s'] == pytest.approx(5e-6)
    assert early['last_arrival_rank'] == 1 and late['rendezvous_wait_s'] == 0
    assert early['end_s'] == late['end_s'] == second['start_s']
    assert early['active_s'] >= early['body_start_s']
    assert early['end_s'] - early['body_start_s'] == pytest.approx(early['solo_s'])
    assert consumer['start_s'] == second['end_s']
    assert summary['rendezvous_calls'] == 2
    for key in ('waiting_s', 'rank_wait_sum_s', 'exposed_wait_s', 'wait_only_s'):
        assert summary[key] == pytest.approx(4e-6)
    assert summary['global_step_s'] - summary['step_s'] == pytest.approx(4e-6)
    assert summary['finishing_rank'] == 1 and summary['rank_classes'] == [0, 1]
    path = c.critical_path
    assert path[0]['rank'] == 1 and sum(x['service_s'] for x in path) == pytest.approx(
        summary['global_step_s']
    )
    if ports:
        op = c.port_audit.result['operations'][0]
        assert op['contention_s'] == pytest.approx(0, abs=1e-14)
        assert op['rendezvous_wait_s'] == pytest.approx(4e-6)


def test_parallel_wait_is_a_union_with_partially_hidden_compute():
    nodes = [node(0), node(1, 'net', [0], 'ag'), node(2, 'net2', [0], 'ar'), node(3, 'calc', [0], 'three')]
    ranks = dict(mask=1, sync_ops=['n1', 'n2'], variants=[dict(rank=1, replace={'one': 'five'})])
    c = make(nodes, ranks=ranks)
    summary, _ = c.run()
    assert summary['rank_wait_sum_s'] == pytest.approx(8e-6)
    assert summary['waiting_s'] == pytest.approx(4e-6)
    assert summary['exposed_wait_s'] == summary['wait_only_s'] == pytest.approx(1e-6)


def test_peer_classes_do_not_synchronize_disjoint_communicators(tmp_path):
    nodes = [node(0), node(1, 'net', [0], 'ar')]
    ranks = dict(mask=3, sync_ops=['n1'], variants=[dict(rank=3, replace={'one': 'five'})])
    c = make(nodes, ranks=ranks)
    summary, ev = c.run()
    assert summary['rank_classes'] == [0, 1, 2, 3]
    assert summary['waiting_s'] == 0
    assert c.rank_events[5]['rendezvous_wait_s'] == pytest.approx(4e-6)
    write_dag_report(tmp_path, [(c, summary, ev)])
    with (tmp_path / 'L4' / 'rank_events.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8 and float(rows[7]['hbm_bytes']) == 32


def test_rank_class_is_not_necessarily_a_member_of_the_local_communicator():
    c = make(
        [node(0), node(1, 'net', [0], 'ar')],
        ranks=dict(mask=1, sync_ops=['n1'], variants=[dict(rank=1, replace={'one': 'five'})]),
    )
    c.graph.groups['pair'] = [0, 3]
    _, events = c.run()
    assert events[1]['last_arrival_class'] == 1
    assert events[1]['last_arrival_rank'] == 3
    assert c.rank_events[3]['ranks'] == [1, 2]


@pytest.mark.parametrize(
    'opts',
    [
        dict(mask=2),
        dict(mask=8),
        dict(max_events=2),
        dict(max_legs=1),
        dict(sync_ops=['n0']),
        dict(sync_ops=['bad']),
        dict(sync_ops=['n1', 'n1']),
        dict(variants=[dict(rank=0, replace={'one': 'five'})]),
        dict(variants=[dict(rank=1, replace={'one': 'ar'})]),
        dict(variants=[dict(rank=1, replace={'three': 'five'})]),
    ],
)
def test_invalid_rank_mesh(opts):
    with pytest.raises(ValueError):
        make([node(0), node(1, 'net', [0], 'ar')], ranks=dict(mask=1, sync_ops=['n1']) | opts).run()


def gather_test(**kw):
    nodes = [
        node(0, 'net', recipe='ag'),
        node(1, recipe='five'),
        node(2, 'net', recipe='ag'),
        node(3, deps=[1], recipe='three'),
    ]
    units = [dict(gather=0, consume=1, release=1), dict(gather=2, consume=3, release=3)]
    return make(nodes, prefetch=[dict(name='q', units=units, **kw)], ports=True)


def test_prefetch_admission_is_distinct_from_consumption_and_buffer_release():
    # Pair AG sends 8200 B and materializes 16400 B including the local half.
    a, rows = gather_test(distance=1, slots=2, buffer_bytes=32800).run()
    assert rows[3]['start_s'] == rows[2]['start_s'] == rows[1]['end_s']
    assert rows[-1]['start_s'] == max(rows[4]['end_s'], rows[2]['end_s'])
    assert a['fsdp_buffers']['q'] == dict(peak_units=2, units=2, peak_gathered_bytes=32800)
    for cfg in [dict(distance=0), dict(slots=1), dict(buffer_bytes=32799)]:
        b, other = gather_test(**cfg).run()
        assert other[3]['start_s'] == other[2]['end_s']
        assert b['fsdp_buffers']['q']['peak_gathered_bytes'] == 16400
        assert b['step_s'] > a['step_s'] and b['work'] == a['work']
    with pytest.raises(ValueError, match='cannot fit'):
        gather_test(buffer_bytes=16399).run()


def test_gradient_bucket_ready_depth_replica_and_final_drain():
    nodes = [
        node(0),
        node(1, deps=[0], recipe='five'),
        node(2, 'rs1', recipe='rs'),
        node(3, 'rs2', recipe='rs'),
        node(4, 'ar', recipe='ar'),
        node(5, 'next'),
        node(6, 'optimizer'),
    ]
    recipe = dict(kind='reducescatter', group='pair', buckets=[8, 16])
    queue = dict(
        name='q',
        units=[dict(reduce=2, ready=[0, 1], replica=4), dict(reduce=3, ready=[1, 1], continuation=5)],
        depth=1,
        replica_lag=1,
        drain_to=[6],
    )
    _, events = make(nodes, recipes=dict(rs=recipe), reductions=[queue]).run()
    a, b, r1, r2, r3, r4, replica, compute, opt = events
    assert r1['start_s'] == a['end_s'] < b['end_s']
    assert r2['start_s'] == max(r1['end_s'], b['end_s'])
    assert r3['start_s'] == compute['start_s'] == r2['end_s']
    assert replica['start_s'] == r3['start_s']
    assert opt['start_s'] == max(r4['end_s'], replica['end_s'])
    with pytest.raises(ValueError, match='one producer'):
        bad = dict(queue, units=[dict(reduce=2, ready=[0], replica=4)])
        make(nodes, recipes=dict(rs=recipe), reductions=[bad]).compile()


@pytest.mark.parametrize(
    'queue',
    [
        dict(units=[dict(reduce=0)]),
        dict(units=[dict(reduce=1)], replica_lag=1),
        dict(units=[dict(reduce=1), dict(reduce=1)]),
        dict(units=[dict(reduce=1, continuation=5)]),
        dict(units=[dict(reduce=1, ready=[3])]),
        dict(units=[dict(reduce=1)], drain_to=[0]),
    ],
)
def test_bad_queue_cannot_silently_remove_data_dependencies(queue):
    with pytest.raises(ValueError):
        make(
            [node(0), node(1, 'rs', [0], 'rs')],
            recipes=dict(rs=dict(kind='reducescatter', group='pair', buckets=[1])),
            reductions=[dict(name='q', **queue)],
        ).compile()


def control(engines=1, **rule):
    return dict(clock_hz=1e9, cycles_per_command=1000, engines=engines, rules=[rule])


@pytest.mark.parametrize('level', range(5))
@pytest.mark.parametrize('ports', [False, True])
def test_small_endpoint_command_batch_is_queued_separately(level, ports):
    nodes = [node(0, 'a', recipe='ag'), node(1, 'b', recipe='ar')]
    ctl = control(per_call=1, per_peer_batch=3, per_round=2, max_bytes=16)
    a, ev = make(nodes, level=level, control=ctl, ports=ports).run()
    b, _ = make(nodes, level=level, ports=ports).run()
    assert a['work'] == b['work']
    if level == 0:
        assert a == b
        return
    first, big, second = ev
    assert 'control_s' not in big
    assert first['commands'] == 6 and second['commands'] == 8
    assert a['control_calls'] == 2 and a['commands'] == 14
    assert first['control_s'] == pytest.approx(6e-6)
    assert second['start_s'] == first['start_s'] == 0
    assert second['control_start_s'] == first['control_end_s']
    assert second['control_queue_s'] == first['control_s']
    assert second['active_s'] == pytest.approx(14e-6 + second['startup_s'])
    assert a['control_queue_sum_s'] == pytest.approx(6e-6)
    assert a['mgraph_max_error_s'] < 1e-15
    independent = make(nodes, level=level, ports=ports, control=dict(ctl, engines=2)).run()[0]
    assert independent['control_queue_sum_s'] == 0


def test_command_processors_are_rank_local_and_start_after_arrival(tmp_path):
    c = make(
        [node(0), node(1, 'x', [0], 'ar')],
        ports=True,
        control=control(per_call=2, ops=['n1']),
        ranks=dict(mask=1, sync_ops=['n1'], variants=[dict(rank=1, replace={'one': 'three'})]),
    )
    summary, events = c.run()
    early, late = c.rank_events[1], c.rank_events[3]
    assert early['control_start_s'] == early['body_start_s'] == late['start_s']
    assert early['control_end_s'] == late['control_end_s']
    assert early['end_s'] - early['start_s'] == pytest.approx(early['solo_s'] + 2e-6)
    assert summary['waiting_s'] == pytest.approx(2e-6)
    assert summary['control_sum_s'] == pytest.approx(2e-6)
    write_dag_report(tmp_path, [(c, summary, events)])
    spans = json.loads((tmp_path / 'timeline.json').read_text(encoding='utf8'))['traceEvents']
    for category in ('training.control', 'training.rendezvous'):
        assert sum(x['dur'] for x in spans if x.get('cat') == category) == pytest.approx(2.0)


def test_control_rules_must_match_unambiguously():
    for rules in [[dict(ops=['typo'], per_call=1)], [dict(per_call=1)] * 2, [dict(per_call=0)]]:
        with pytest.raises(ValueError):
            make([node(0, recipe='ag')], control=dict(control(), rules=rules)).compile()
