"""Forward scheduling and aligned trace replay share the same timing rules."""

from dataclasses import replace
from pathlib import Path

import pytest

from supernode_sim.mgraph import Edit, Execution, Operation, Replay, _compile_prediction, schedule


def test_forward_schedule_uses_the_last_arrival_and_each_participants_own_service():
    ops = [
        Operation('a', 0, 'core', 'Expert', 'compute', 20),
        Operation('b', 1, 'core', 'Expert', 'compute', 12),
        Operation('x', 0, 'net', 'Combine', 'communication', 4, ('a',), 'group', gap=1),
        Operation('y', 1, 'net', 'Combine', 'communication', 5, ('b',), 'group', gap=1),
        Operation('shared', 1, 'core', 'Shared', 'compute', 7),
        Operation('out', 1, 'core', 'Add', 'compute', 4, ('y',)),
    ]
    base = schedule(iter(ops))
    assert base.step == 30
    assert base.events['shared']['start'] == 12
    assert base.events['out']['deps'] == ('y', 'shared')
    assert base.events['y']['wait'] == 8
    assert base.events['x']['end'] == 25
    assert base.events['y']['end'] == 26
    assert [p['id'] for p in base.critical_path] == ['a', 'y', 'out']
    assert base.critical_path[1]['arrival_id'] == 'x'
    assert base.critical_path[1]['delay'] == 1
    assert sum(p['delay'] + p['service'] for p in base.critical_path) == base.step

    # Speeding up the last rank hands off first to the peer, then to Shared.
    fast = schedule([replace(ops[0], service=10), *ops[1:]])
    assert fast.events['x']['last_arrival_id'] == 'y'
    assert fast.events['x']['wait'] == 2
    assert fast.step == 23
    assert [p['id'] for p in fast.critical_path] == ['b', 'shared', 'out']

    trace = Execution.model_validate(dict(
        source={}, collectives={'group': [0, 1]},
        nodes=[dict(id=n.id, rank=n.rank, op=n.op, stream=n.stream, kind=n.kind,
                    collective=n.collective, deps=n.deps,
                    start_us=base.events[n.id]['start'], end_us=base.events[n.id]['end']) for n in ops],
    ))
    candidate = Replay(trace).candidate([Edit(ids=['a'], duration_scale=.5)])
    assert candidate.summary['step_us'] == fast.step
    for key, row in fast.events.items():
        actual = {k.removesuffix('_us'): v for k, v in candidate.events[key].items()}
        assert actual == row


def test_representative_rank_release_and_forward_reference_in_seconds():
    barrier = Operation('sync', 7, 'net', 'Barrier', 'communication', 0,
                        ('work',), 'sync', gap=1e-6, release=5e-6)
    work = Operation('work', 7, 'core', 'Compute', 'compute', 2e-6)
    short = schedule([barrier, work])
    assert short.events['sync']['ready'] == 2e-6
    assert short.events['sync']['gap'] == pytest.approx(3e-6)
    assert short.events['sync']['wait'] == 0
    assert short.step == short.critical_path[0]['delay'] == 5e-6
    long = schedule([barrier, replace(work, service=6e-6)])
    assert long.step == 6e-6 + 1e-6
    assert long.events['sync']['blocker_id'] == 'work'


def test_repricing_rechecks_service_and_keeps_previous_results_independent():
    node = Operation('work', 0, 'core', 'Compute', 'compute', 1)
    prediction = _compile_prediction([node])
    previous = prediction.run()
    for invalid in (True, -1, float('inf'), float('nan')):
        with pytest.raises(ValueError, match='finite nonnegative'):
            prediction.run({'work': invalid})
    assert prediction.run({'work': 3}) == schedule([replace(node, service=3)])
    assert previous == prediction.run() == schedule([node])


def test_training_levels_reuse_graphs_but_match_independent_schedules(monkeypatch):
    from supernode_sim import fidelity_mgraph
    from supernode_sim.training_fidelity import load_fidelity_study, run_case, run_training_fidelity

    profile = dict(trace_ranks=[0, 4, 5], compute_to_comm_cycles=16, comm_to_compute_cycles=64,
                   adjustments=[dict(op='routed_experts', ranks=[4], phase='forward', chunk=3,
                                     service_scale=2.5, gap_us=28),
                                dict(op='dispatch', ranks=[5], phase='forward', chunk=1, release_us=120)])
    manifest = Path(__file__).resolve().parents[1] / 'examples' / 'training_fidelity_operators.yaml'
    study = load_fidelity_study(manifest, mgraph=profile)
    levels = ['L3', 'L1', 'L4', 'L2']
    reference = [run_case(study, 'example', 8, level) for level in levels]
    compiled = []

    def count_build(operations):
        prediction = _compile_prediction(operations)
        compiled.append(len(prediction.graph.nodes))
        return prediction

    monkeypatch.setattr(fidelity_mgraph, '_compile_prediction', count_build)
    cases = run_training_fidelity(study, levels)['cases']
    assert cases == reference
    graph = cases[0]['mgraph']
    assert compiled == [graph['materialized_nodes'], graph['template_nodes']]
    assert graph['finish_windows'] is not cases[0]['operator_trace']['activity']['windows']


def test_replay_new_root_stays_anchored_and_signal_release_replaces_gap():
    nodes = [
        dict(id='host', stream='host', start_us=0, end_us=3),
        dict(id='a', stream='core', start_us=0, end_us=6),
        dict(id='b', stream='aux', start_us=8, end_us=9, deps=['a']),
        dict(id='c', stream='copy', start_us=6, end_us=7, deps=['a'],
             release=dict(signal='host', offset_us=2)),
    ]
    trace = Execution.model_validate(dict(
        source={}, nodes=[dict(rank=0, op='work', kind='compute', **node) for node in nodes],
    ))
    replay = Replay(trace)
    result = replay.candidate([Edit(ids=[key], deps=[]) for key in ('b', 'c')])
    assert result.events['b']['start_us'] == 8
    assert result.events['c']['start_us'] == 5
    assert replay.baseline.events['c']['start_us'] == 6


def test_stream_order_and_rendezvous_both_participate_in_cycle_detection():
    x = Operation('x', 0, 'net', 'Reduce', 'communication', 1, collective='group')
    y = replace(x, id='y', rank=1, deps=('tail',))
    tail = Operation('tail', 0, 'net', 'Final', 'compute', 1)
    with pytest.raises(ValueError, match='cycle'):
        schedule([x, y, tail])
    with pytest.raises(ValueError, match='Duplicate rank'):
        schedule([x, replace(x, id='y', stream='other')])
    with pytest.raises(ValueError, match='Duplicate node'):
        schedule([x, x])


@pytest.mark.parametrize('change', [
    dict(service=float('inf')), dict(service=True), dict(gap=float('nan')),
    dict(release=-1), dict(deps=('missing',)), dict(collective='g'), dict(rank=-1),
])
def test_invalid_prediction(change):
    node = Operation('x', 0, 'core', 'Matmul', 'compute', 1)
    with pytest.raises(ValueError):
        schedule([replace(node, **change)])


def test_deep_stream_avoids_recursive_graph_traversal():
    result = schedule(Operation(str(i), 9, 'core', 'Add', 'compute', 1) for i in range(10_000))
    assert result.step == len(result.critical_path) == 10_000


def test_record_wait_delivery_competes_with_local_fifo_and_absolute_release():
    x = Operation('x', 0, 'compute', 'x', 'compute', 3)
    y = Operation('y', 0, 'comm', 'y', 'communication', 5)
    z = Operation('z', 0, 'comm', 'z', 'communication', 2, ('x', 'y'), notify=4)
    a = schedule([x, y, z])
    assert a.events['z']['ready'] == 5 and a.events['z']['start'] == 7
    assert a.events['z']['blocker_id'] == 'x' and a.critical_path[-1]['delay'] == 4
    assert a.step == 9
    assert schedule([x, replace(y, service=8), z]).step == 10
    assert schedule([x, y, replace(z, release=10)]).step == 12
    with pytest.raises(ValueError):
        schedule([x, y, replace(z, notify=-1)])
