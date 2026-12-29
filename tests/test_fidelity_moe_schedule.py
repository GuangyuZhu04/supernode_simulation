"""A fused invocation has one host entry and chunk-level device work."""

from math import fsum
from pathlib import Path

import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_schedule import DagSchedule
from supernode_sim.fidelity_ports import PortModel
from supernode_sim.training_fidelity import load_fidelity_study


EX = Path(__file__).resolve().parents[1] / 'examples'


def example():
    graph = read_data(EX / 'training_dag_synthetic.yaml')
    graph['nodes'][19]['op'] = 'Shared'
    plan = read_data(EX / 'training_dag_host.yaml')
    plan['host']['rules'] = []
    plan['board'] = dict(ep=dict(path='mte'))
    plan['moe_dispatch'] = dict(entry_op='Shared', routed_ops=['ExpertA', 'ExpertB', 'ExpertGrad'])
    return graph, plan


def compiler(graph, plan, level=4):
    return Compiler(
        load_fidelity_study(EX / 'training_dag_precision.yaml'),
        Graph.model_validate(graph),
        level,
        Mechanisms.detailed(),
        ports=PortModel(staged=True),
        schedule=DagSchedule.model_validate(plan),
    )


@pytest.mark.parametrize('level', range(5))
def test_admission_and_descriptors_stay_rank_local(level):
    graph, plan = example()
    c = compiler(graph, plan, level)
    q, events = c.run()
    if not level:
        assert not events and 'moe_dispatch' not in q
        return
    assert q['mgraph_max_error_s'] < 1e-12
    assert q['host']['submissions'] == 26
    summary = q['moe_dispatch']
    assert summary['ep_blocks'] == 6 and summary['routed_blocks'] == 3
    assert summary['commands'] == 9
    assert summary['control_sum_s'] == pytest.approx(9 * 512e-9)
    assert q['commands'] == 9 + sum(e.get('commands', 0) for e in events if e['kind'] == 'hccl')
    assert len(c.rank_events) == 2 * len(events)
    for rank in q['rank_classes']:
        local = [e for e in c.rank_events if e['rank'] == rank]
        entries = {e['phase']: e for e in local if e['op'] == 'Shared'}
        assert len(entries) == 2 and all('host_order' in e for e in entries.values())
        for task in (e for e in local if e.get('moe_subtask')):
            assert task['commands'] == 1
            assert 'host_order' not in task
            assert task['start_s'] >= entries[task['phase']]['start_s']
            assert task['active_s'] == pytest.approx(task['control_end_s'] + task['startup_s'])
            assert all(c.rank_events[src]['rank'] == rank for src, _, _ in task.get('signals', ()))
    # The launch gate is the start of Shared, not a wait for its output.
    shared_grad = next(e for e in events if e['node'] == 19)
    combine_grad = next(e for e in events if e['node'] == 18)
    assert combine_grad['start_s'] == shared_grad['start_s'] >= shared_grad['host_ready_s']


def test_ep_moves_on_aiv_and_mte_without_adding_bytes_or_serial_service():
    graph, plan = example()
    c = compiler(graph, plan)
    q, events = c.run()
    plan.pop('moe_dispatch')
    old = compiler(graph, plan)
    ref, prior = old.run()
    assert 'moe_dispatch' not in old.schedule.model_dump()
    assert ref['work'] == q['work']
    assert 'moe_dispatch' not in ref
    chip = c.study.compute
    vector = c.study.ascend.vector
    speed = chip.clock_hz * chip.active_cores * vector.aiv_per_core * vector.simd_write_bytes_per_cycle
    for e, before in zip(events, prior, strict=True):
        if e['kind'] != 'ep':
            continue
        assert 'commands' not in before
        assert e['solo_s'] == pytest.approx(before['solo_s'] + e['control_s'])
        for leg in e['legs']:
            def work(key):
                return fsum(leg['work'].get(f'board:d{d}.{key}', 0) for d in range(chip.dies))

            assert work('AIV') == pytest.approx(leg['size'] / speed, abs=1e-15)
            assert work('SDMA') == 0
            assert work('MTE2') == work('MTE3') == leg['size']
            assert work('HBM') == work('L2') == 2 * leg['size']


def test_full_physical_ep_preserves_bidirectional_aiv_service():
    graph, plan = example()
    compact = compiler(graph, plan)
    _, reference = compact.run()
    fabric = read_data(EX / 'training_dag_physical.yaml')
    plan.update(ranks=fabric['ranks'], physical=fabric['physical'])
    expanded = compiler(graph, plan)
    summary, events = expanded.run()
    assert summary['mgraph_max_error_s'] < 1e-10
    assert summary['board']['resources']['board:d0.AIV.R']['unit'] == 'chip_s'
    for e, ref in zip(events, reference, strict=True):
        if e['kind'] != 'ep':
            continue
        def local_work(items, res):
            return fsum(l['work'].get(f'board:d{d}.{res}', 0)
                        for event in items for l in event['legs'] for d in range(2))

        peers = [j for j in expanded.rank_events if j['node'] == e['node'] and j['bucket'] == e['bucket']]
        r = local_work(peers, 'AIV.R')
        w = local_work(peers, 'AIV.W')
        assert r > 0 and w > 0
        assert max(r, w) == pytest.approx(local_work([ref], 'AIV'), abs=1e-15)


def test_routed_part_notice_follows_controller_and_keeps_queue_predecessors():
    graph, plan = example()
    plan['control']['engines'] = 1
    plan['signals'] = [dict(producer=12, after_part='grouped_ffn', consumer=15)]
    c = compiler(graph, plan)
    summary, events = c.run()
    assert summary['mgraph_max_error_s'] < 1e-12
    tasks = [e for e in events if e.get('moe_subtask')]
    assert summary['moe_dispatch']['control_queue_sum_s'] > 0
    for e in tasks:
        after = e['controller_after']
        if after is not None:
            assert events[after]['control_end_s'] <= e['control_start_s']
    route = next(e for e in events if e['node'] == 12)
    combine = next(e for e in events if e['node'] == 15)
    assert combine['start_s'] >= route['end_s'] > route['control_end_s']


@pytest.mark.parametrize(
    'damage, pattern',
    [
        (lambda g, p: p['board']['ep'].update(path='sdma'), 'MTE path'),
        (lambda g, p: p['host'].update(skip_ops=['Shared']), 'entry submission'),
        (lambda g, p: p['moe_dispatch'].update(entry_op='ExpertB'), 'distinct'),
        (lambda g, p: p['moe_dispatch']['routed_ops'].append('Absent'), 'Unknown MoE'),
        (lambda g, p: g['nodes'][19].update(layer=1), 'single MoE'),
        (lambda g, p: g['nodes'][10].update(deps=[11]), 'Cyclic training'),
        (lambda g, p: p['moe_dispatch'].update(duration_ms=1), 'Extra inputs'),
    ],
)
def test_invalid_dispatch_plan_is_rejected_even_at_l0(damage, pattern):
    graph, plan = example()
    damage(graph, plan)
    with pytest.raises(ValueError, match=pattern):
        compiler(graph, plan, 0).run()
