"""Analytical multi-rank checks for directed links, phase barriers and payload accounting."""

from __future__ import annotations

import csv
from dataclasses import replace
import json
from math import fsum
from pathlib import Path
import subprocess
import sys

import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_contention import replay
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_export import write_dag_report
from supernode_sim.fidelity_dag_schedule import DagSchedule
from supernode_sim.fidelity_physical import PhysicalPlan, matrix_row
from supernode_sim.fidelity_ports import PortModel
from supernode_sim.training_fidelity import load_fidelity_study

EX = Path(__file__).resolve().parents[1] / 'examples'


def placement():
    return [dict(rank=r, host=f'h{r // 2}', rack=f'r{r // 2}', plane=f'p{r // 2}') for r in range(4)]


def scenario(
    *,
    level=1,
    rank=0,
    kind='allgather',
    amount=1_000,
    teams=None,
    policy=None,
    board=None,
    control=None,
    ports=None,
    peer_bytes=None,
    **kwargs,
):
    raw = read_data(EX / 'training_dag_precision.yaml')
    raw.update(cards=[4], fsdp=4)
    study = load_fidelity_study(raw)
    teams = teams or [[0, 1, 2, 3]]
    group = next(team for team in teams if rank in team)
    graph = Graph.model_validate(
        dict(
            source={},
            cards=4,
            rank=rank,
            positions=1024,
            groups={'g': group},
            recipes={'x': dict(kind=kind, group='g', buckets=[amount], peer_bytes=peer_bytes)},
            nodes=[dict(id=5, stream='net', phase='F', op='X', recipe='x')],
        )
    )
    plan = dict(
        source={},
        placement=placement(),
        endpoint_Bps=1e9,
        host_Bps=1e10,
        rack_Bps=1e10,
        plane_Bps=1e10,
        intra_host_us=0.0,
        intra_rack_us=0.0,
        intra_plane_us=0.0,
        inter_plane_us=0.0,
        collectives={'X': policy or {}},
    )
    plan.update(kwargs)
    schedule = DagSchedule(
        source={},
        physical=plan,
        board=board,
        control=control,
        ranks=dict(mode='full', communicators={'g': teams}, sync_ops=['X'] if kind != 'p2p' else []),
    )
    return Compiler(
        study,
        graph,
        level,
        replace(Mechanisms.detailed(), rendezvous=False),
        ports=ports or PortModel(),
        schedule=schedule,
    )


def test_disjoint_groups_compete_on_a_single_physical_tx_not_the_reverse_direction():
    fast = scenario(teams=[[0, 2], [1, 3]])
    slow = scenario(teams=[[0, 2], [1, 3]], host_Bps=1e9)
    a, b = fast.run()[0], slow.run()[0]
    assert a['global_step_s'] == pytest.approx(1e-6)
    assert b['global_step_s'] == pytest.approx(2e-6)
    assert b['physical']['payload_bytes'] == 4000
    assert b['physical']['cross_rack_bytes'] == 4000
    assert b['physical']['link_bytes'] == 8 * 4000
    assert b['physical']['hbm_bytes'] == 8000
    assert b['physical']['max_port_bound_s'] == pytest.approx(2e-6)
    assert all('port:SU' not in k and 'port:SO' not in k for k in b['capacities'])
    assert 'SU' not in b['resource_bounds_s']
    stats = {r['port']: r for r in slow.port_audit.result['ports']}
    for direction in ['tx', 'rx']:
        port = stats[f'port:physical.host.h0.{direction}']
        assert port['bytes'] == pytest.approx(2000)
        assert port['saturated_port_s'] == pytest.approx(2e-6)
    assert b['port_summary']['integrated_payload_bytes'] == pytest.approx(4000)


def test_directed_derating_does_not_slow_the_reverse_serializer():
    c = scenario(teams=[[0, 2], [1, 3]], capacity_overrides={'host.h0.tx': 5e8})
    summary, _ = c.run()
    rows = {e['rank']: e for e in c.rank_events}
    assert rows[0]['legs'][0]['end_s'] == pytest.approx(4e-6)
    assert rows[2]['legs'][0]['end_s'] == pytest.approx(1e-6)
    assert rows[2]['phase_wait_s'] == pytest.approx(3e-6)
    assert summary['global_step_s'] == pytest.approx(4e-6)
    assert summary['physical']['unused_overrides'] == []


def test_directed_channel_weights_apply_to_two_distinct_collectives():
    c = scenario(teams=[[0, 1], [2, 3]], policy=dict(weight=3.0))
    (original,) = c.graph.nodes
    c.graph.nodes.append(original.model_copy(update=dict(id=6, stream='slow', op='Y')))
    s, (fast, slow) = c.run()
    assert fast['end_s'] == pytest.approx(4 / 3 * 1e-6)
    assert slow['end_s'] == pytest.approx(2e-6)
    assert s['physical']['payload_bytes'] == 8000
    assert s['mgraph_max_error_s'] < 1e-12


@pytest.mark.parametrize('level,wire', [(0, 4097), (1, 4097), (2, 4225), (3, 4225), (4, 4608)])
def test_endpoint_and_link_ledger_counts_each_packet_tail_exactly_once(level, wire):
    c = scenario(level=level, amount=4097, teams=[[0, 1], [2, 3]])
    summary, events = c.run()
    stats = summary['physical']
    assert stats['wire_bytes'] == wire * 4
    assert stats['link_bytes'] == 2 * wire * 4
    assert stats['payload_bytes'] == 4097 * 4
    assert stats['hbm_bytes'] == 4097 * 8
    assert summary['work']['HBM'] == 8194
    assert summary['step_s'] >= stats['max_port_bound_s']
    assert bool(events) == bool(level)
    if level:
        assert summary['port_summary']['integrated_payload_bytes'] == pytest.approx(4097 * 4)
        assert summary['mgraph_max_error_s'] < 1e-12


@pytest.mark.parametrize(
    'kind,amount,rounds', [('allreduce', 6000, 4), ('allgather', 3000, 2), ('reducescatter', 3000, 2)]
)
def test_hierarchical_shard_exchange_preserves_tensor_size_and_changes_domain_volume(kind, amount, rounds):
    order = [0, 2, 1, 3]
    c = scenario(kind=kind, amount=amount, policy=dict(algorithm='hierarchical', order=order))
    summary, (call,) = c.run()
    stats = summary['physical']
    assert stats['payload_bytes'] == amount * 4
    assert stats['cross_plane_bytes'] == 4 * amount / 3
    assert stats['rank_work']['0']['rx_bytes'] == amount
    assert call['rounds'] == rounds
    sizes = [x['size'] for x in call['legs']]
    if kind == 'allreduce':
        assert sizes == [2000, 1000, 1000, 2000]
        assert [x['dst'] for x in call['legs']] == [1, 2, 2, 1]
    assert summary['step_s'] == pytest.approx(amount / 1e9)
    # Same bytes, now every send crosses the plane boundary.
    flat = scenario(kind=kind, amount=amount, policy=dict(algorithm='ring', order=order)).run()[0]
    assert flat['physical']['cross_plane_bytes'] == 4 * amount
    assert flat['physical']['payload_bytes'] == stats['payload_bytes']


def test_ring_permutation_multichannel_tail_and_selective_override():
    c = scenario(
        amount=3003,
        policy=dict(rings=[[0, 1, 2, 3], [0, 3, 2, 1]]),
        links={'slow': dict(rate_Bps=1e8, latency_us=0.3), 'other': dict(rate_Bps=3e8)},
        routes=[dict(src=0, dst=3, path=['slow'], op='X', channel=1), dict(src=0, dst=3, path=['other'])],
    )
    summary, (ev,) = c.run()
    assert ev['algorithm'] == 'ring' and ev['rounds'] == 3
    assert [(leg['channel'], leg['dst'], leg['size']) for leg in ev['legs'][:2]] == [
        (0, 1, 501),
        (1, 3, 500),
    ]
    assert all('port:physical.link.slow' in x['work'] for x in ev['legs'] if x['channel'] == 1)
    assert 'port:physical.link.other' not in summary['capacities']
    assert summary['physical']['unused_links'] == ['other']
    assert summary['physical']['unused_routes'] == 1
    # After 1 us the 501 B leg has one byte left and shares TX with the
    # 100 MB/s channel in the ratio 10:1. Finishing that byte takes 1.1 ns
    # rather than 1 ns, costing the slow channel a further 0.1 ns.
    assert summary['step_s'] == pytest.approx(3 * (0.3e-6 + 500 / 1e8 + 0.1e-9))
    # All channels and all senders wait at each forwarding boundary.
    for i in (0, 1):
        finished = max(x['end_s'] for e in c.rank_events for x in e['legs'] if x['stage'] == i)
        next_start = min(x['start_s'] for e in c.rank_events for x in e['legs'] if x['stage'] == i + 1)
        assert next_start == pytest.approx(finished + 0.3e-6)


@pytest.mark.parametrize('kind,amount,elapsed', [('broadcast', 3000, 12), ('allreduce', 6000, 24)])
def test_true_tree_root_and_receivers_do_not_send_an_average(kind, amount, elapsed):
    c = scenario(kind=kind, amount=amount, rank=3, policy=dict(algorithm='tree', root=3))
    s, (event,) = c.run()
    r = s['physical']['rank_work']
    assert s['global_step_s'] == pytest.approx(elapsed * 1e-6)
    assert all(e['end_s'] == event['end_s'] for e in c.rank_events)
    assert r['3']['tx_bytes'] == 8000
    assert s['physical']['payload_bytes'] == 4 * amount
    if kind == 'broadcast':
        assert r['3']['rx_bytes'] == 0
        assert r['1']['tx_bytes'] == 0 and r['1']['rx_bytes'] == 4000
        assert s['work']['HBM'] == 8000
        assert c.rank_events[2]['phase_wait_s'] == pytest.approx(12e-6)
    assert s['mgraph_max_error_s'] < 1e-12


def test_broadcast_hierarchy_delivers_to_remote_leader_before_local_members():
    c = scenario(kind='broadcast', amount=3000, rank=1, policy=dict(algorithm='hierarchical', root=1))
    summary, events = c.run()
    assert [x['step'] for x in events[0]['legs']] == ['global.broadcast', 'host.broadcast']
    assert summary['physical']['cross_plane_bytes'] == 4000
    assert summary['global_step_s'] == pytest.approx(8e-6)


def test_asymmetric_alltoallv_incast_charges_receiver_hbm_and_rx_once():
    matrix = [[0, 0, 0, 2000], [0, 0, 0, 1000], [0, 0, 0, 1000], [0, 0, 0, 0]]
    c = scenario(kind='alltoallv', policy=dict(matrices=[matrix]), rank=3)
    s, (ev,) = c.run()
    assert len(ev['legs']) == 0 and ev['phase_wait_s'] == pytest.approx(4e-6)
    assert s['step_s'] == pytest.approx(4e-6)
    assert s['work']['SU'] == s['work']['SO'] == 0
    assert s['work']['HBM'] == 4000
    assert s['physical']['rank_work']['0']['tx_bytes'] == 2000
    assert s['physical']['rank_work']['3']['rx_bytes'] == 4000
    assert s['physical']['payload_bytes'] == 4000
    assert s['port_summary']['integrated_payload_bytes'] == pytest.approx(4000)
    for e in c.rank_events[1:]:
        (leg,) = e['legs']
        assert leg['work']['HBM'] == leg['work'][e['resource_prefix'] + 'HBM'] == leg['size']
    assert matrix_row(c.schedule.physical, 'X', 0, [0, 1, 2, 3], 3) == (matrix[-1], [2000, 1000, 1000, 0])
    assert matrix_row(c.schedule.physical, 'unlisted', 0, [0, 1, 2, 3], 3) is None


def test_physical_board_calculates_source_reads_and_destination_writes():
    matrix = [[0, 0, 0, 2000], [0, 0, 0, 1000], [0, 0, 0, 1000], [0, 0, 0, 0]]
    c = scenario(kind='alltoallv', policy=dict(matrices=[matrix]), rank=3, board=dict(hbm_write_Bps=5e8))
    s, _ = c.run()
    assert s['step_s'] == pytest.approx(8e-6)
    assert s['physical']['hbm_bytes'] == 8000


def test_matrices_follow_explicit_group_order_and_bucket_boundaries():
    first = [[0, 750], [1250, 0]]
    second = [[0, 200], [3800, 0]]
    c = scenario(
        kind='alltoallv',
        rank=2,
        teams=[[3, 2], [1, 0]],
        policy=dict(matrices=[first, second]),
    )
    c.graph.recipes['x'].buckets = [1000.0, 2000.0]
    s, events = c.run()
    assert [x['legs'][0]['dst'] for x in events] == [3, 3]
    assert [x['legs'][0]['size'] for x in events] == [1250, 3800]
    assert [x['received_bytes'] for x in events] == [750, 200]
    assert events[1]['start_s'] == events[0]['end_s']
    assert s['physical']['payload_bytes'] == 12000
    assert s['physical']['collectives'] == 4
    assert s['physical']['transport']['X']['SO'] == 0
    assert s['global_step_s'] == pytest.approx(5050 / 1e9)


def test_explicit_primary_peer_row_must_match_directional_input():
    c = scenario(
        kind='alltoallv',
        teams=[[0, 1], [2, 3]],
        peer_bytes=[[0, 1000]],
        policy=dict(matrices=[[[0, 999], [1001, 0]]]),
    )
    with pytest.raises(ValueError, match='Primary peer_bytes'):
        c.run()


def test_recursive_doubling_and_halving_exchange_real_peers():
    c = scenario(kind='allreduce', amount=6000, policy=dict(algorithm='recursive'))
    _, (event,) = c.run()
    assert [x['size'] for x in event['legs']] == [2000, 1000, 1000, 2000]
    assert [x['dst'] for x in event['legs']] == [2, 1, 1, 2]
    assert [x['step'] for x in event['legs']] == ['reducescatter'] * 2 + ['allgather'] * 2


def test_late_receiver_does_not_force_a_barrier_before_direct_sends(tmp_path):
    m = [[0, 0, 0, 0], [2000, 0, 0, 0], [1000, 0, 0, 0], [1000, 0, 0, 0]]
    c = scenario(kind='alltoallv', policy=dict(matrices=[m]))
    raw = c.graph.model_dump()
    raw['nodes'][0]['deps'] = [0]
    raw['nodes'].insert(0, dict(id=0, op='Prep', stream='calc', phase='F', recipe='slow'))
    for name, micros in [('slow', 10), ('fast', 1)]:
        raw['recipes'][name] = dict(
            parts=[
                dict(
                    name='work',
                    kernel=dict(
                        kind='work',
                        unit='vector',
                        operations=micros * 13000000,
                        read_bytes=0,
                        write_bytes=0,
                    ),
                )
            ]
        )
    cfg = c.schedule.model_dump()
    cfg['ranks']['sync_ops'] = []
    cfg['ranks']['variants'] = [dict(rank=rank, replace={'slow': 'fast'}) for rank in (1, 2, 3)]
    c = Compiler(
        c.study,
        Graph.model_validate(raw),
        1,
        c.policy,
        ports=c.ports,
        schedule=DagSchedule.model_validate(cfg),
    )
    s, ev = c.run()
    assert ev[-1]['start_s'] == ev[-1]['end_s'] == pytest.approx(1e-5)
    assert max(
        x['end_s'] for e in c.rank_events if e['kind'] == 'hccl' for x in e['legs']
    ) == pytest.approx(5e-6)
    assert s['mgraph_max_error_s'] < 1e-12 and s['rendezvous_calls'] == 0
    assert s['port_summary']['integrated_payload_bytes'] == pytest.approx(4000)
    write_dag_report(tmp_path, [(c, s, ev)])


def test_recomputed_round_count_reaches_command_model():
    c = scenario(
        kind='allreduce',
        amount=6000,
        policy=dict(algorithm='ring'),
        control=dict(clock_hz=1e9, cycles_per_command=100, rules=[dict(per_round=1)]),
    )
    s, (ev,) = c.run()
    assert ev['algorithm'] == 'ring' and ev['commands'] == ev['rounds'] == 6
    assert s['step_s'] == pytest.approx(6.6e-6)


def test_p2p_uses_actual_neighbor_not_uniform_peer_counts():
    c = scenario(kind='p2p', rank=0, policy=dict(shift=-1))
    _, (ev,) = c.run()
    assert len(ev['legs']) == 1 and ev['legs'][0]['dst'] == 3


def test_weighted_water_filling_preserves_private_limits_and_reallocates_spare_capacity():
    port = 'port:physical.host.h0.tx'

    def event(i, weight):
        return dict(
            id=i,
            stream=str(i),
            deps=[],
            startup_s=0.0,
            legs=[dict(weight=weight, duration_s=1.0, work={port: 1.0})],
        )

    s, p = replay([event(0, 1), event(1, 3)], {port: 1.0})
    assert p['end_s'] == pytest.approx(4 / 3)
    assert s['end_s'] == pytest.approx(2.0)
    assert replay([event(1, 3)], {port: 1.0})[0]['end_s'] == 1.0
    with pytest.raises(ValueError):
        replay([event(0, 0)], {port: 1.0})


@pytest.mark.parametrize('capacity,network_bound', [(10.0, False), (1.0, True)])
def test_qos_cannot_buy_memory_from_compute(capacity, network_bound):
    port = 'port:physical.plane.p1.tx'

    def run(weight):
        jobs = [
            dict(
                id=i,
                stream=str(i),
                deps=[],
                startup_s=0.0,
                legs=[dict(duration_s=1.0, weight=weight if i == 0 else 1.0, work=work)],
            )
            for i, work in enumerate(({port: 1.0, 'HBM': 1.4}, {port: 1.0, 'HBM': 0.6}, {'HBM': 1.0}))
        ]
        intervals = []
        replay(jobs, {port: capacity, 'HBM': 1.6}, on_interval=lambda a, b, rates: intervals.append(rates))
        return intervals[0]

    base, weighted = run(1.0), run(3.0)
    if not network_bound:
        assert base == weighted
    else:
        assert weighted[0, 0] > base[0, 0] and weighted[1, 0] < base[1, 0]
        assert weighted[0, 0] / weighted[1, 0] == pytest.approx(3)
        assert weighted[0, 0] * 1.4 + weighted[1, 0] * 0.6 + weighted[2, 0] == pytest.approx(1.6)
    assert weighted[2, 0] == base[2, 0]


def test_stages_hold_only_stream_and_advance_across_empty_phases():
    def member(rank, stages):
        return dict(
            id=rank,
            rank=rank,
            stream=str(rank),
            deps=[],
            startup_s=0.0,
            phase_group='joint',
            phase_delays_s=[0.0, 0.0],
            legs=[dict(stage=s, duration_s=1.0, work={'p': 1.0}) for s in stages],
        )

    a, b = replay([member(0, [0, 2]), member(1, [1])], {'p': 1.0})
    assert a['end_s'] == b['end_s'] == 3
    assert a['phase_wait_s'] == 1 and b['phase_wait_s'] == 2
    with pytest.raises(ValueError, match='Empty physical phase'):
        replay([member(0, [0, 2]), member(1, [])], {'p': 1.0})
    with pytest.raises(ValueError, match='Inconsistent physical phase count'):
        replay([member(0, [0, 2]), dict(member(1, [1]), phase_delays_s=[0.0])], {'p': 1.0})


def test_reusable_example_all_levels_without_dependency_on_measurements():
    g = Graph.model_validate(read_data(EX / 'training_dag_synthetic.yaml'))
    s = load_fidelity_study(EX / 'training_dag_precision.yaml')
    schedule = DagSchedule.model_validate(read_data(EX / 'training_dag_physical.yaml'))
    ports = PortModel.model_validate(read_data(EX / 'training_dag_ports.yaml'))
    for level in range(5):
        c = Compiler(s, g, level, Mechanisms.detailed(), ports=ports, schedule=schedule)
        out, events = c.run()
        p = out['physical']
        assert p['ranks'] == 8 and p['payload_bytes'] == 41308672
        assert (
            p['cross_plane_bytes'] <= p['cross_rack_bytes'] <= p['cross_host_bytes'] <= p['payload_bytes']
        )
        assert p['wire_bytes'] >= p['payload_bytes'] and p['link_bytes'] >= 2 * p['wire_bytes']
        assert out.get('global_step_s', out['step_s']) >= p['max_port_bound_s']
        if events:
            assert out['mgraph_max_error_s'] < 1e-12
            assert out['port_summary']['payload_bytes'] == p['payload_bytes']
            assert fsum(e.get('phase_wait_s', 0) for e in c.rank_events) > 0


@pytest.mark.parametrize(
    'changes',
    [
        dict(placement=placement()[:-1]),
        dict(placement=[*placement(), placement()[0]]),
        dict(placement=[*placement()[:-1], dict(placement()[-1], rack='bad')]),
        dict(plane_Bps=None),
        dict(strict_routes=True),
        dict(capacity_overrides={'host.h0.typo': 1e9}),
        dict(routes=[dict(src=1, dst=0, path=['bad'])]),
        dict(links={'z': dict(rate_Bps=1e9)}, routes=[dict(src=1, dst=0, path=['z'], op='X', channel=1)]),
        dict(links={'z': dict(rate_Bps=1e9)}, routes=[dict(src=1, dst=0, path=['z', 'z'])]),
        dict(links={'z': dict(rate_Bps=1e9)}, routes=[dict(src=1, dst=0, path=['z'])], strict_routes=True),
        dict(policy=dict(order=[2, 3, 1])),
        dict(policy=dict(order=[0, 1, 1])),
        dict(policy=dict(rings=[[2, 1], [1, 0]])),
        dict(policy=dict(root=0)),
        dict(policy=dict(algorithm='tree')),
        dict(policy=dict(algorithm='direct')),
        dict(kind='p2p', policy=dict(shift=4)),
        dict(policy=dict(shift=-1)),
        dict(policy=dict(algorithm='hierarchical', levels=['plane', 'rack'])),
        dict(
            policy=dict(algorithm='hierarchical'),
            placement=[placement()[0]]
            + [dict(placement()[i], host='extra', rack='r0', plane='p0') for i in (1, 2, 3)],
        ),
        dict(collectives={'typo': dict(weight=2)}),
        dict(kind='alltoallv', policy=dict(matrices=[[[0, 1], [1, 0]]])),
        dict(kind='alltoallv', policy=dict(matrices=[[[0, 1], [2, 1]]])),
        dict(kind='alltoallv', policy=dict(matrices=[[[0, 1, 2, 3]] * 4])),
        dict(kind='alltoallv', policy=dict(matrices=[[[0] * 4] * 4])),
        dict(kind='alltoallv', peer_bytes=[[0, 0, 0, 1000]]),
        dict(max_legs=1),
        dict(max_stage_slots=1),
        dict(ports=PortModel(isolate='fabric')),
    ],
)
def test_invalid_topology_or_unconserved_work(changes):
    with pytest.raises(ValueError):
        scenario(**changes).run()


def test_schema_forbids_hidden_service_overrides():
    with pytest.raises(ValueError):
        PhysicalPlan(source={}, placement=placement(), latency_override_s=1000)


def test_32_physical_cards_share_uplinks_without_oversubscribing_single_group_bytes():
    raw = read_data(EX / 'training_dag_precision.yaml')
    raw.update(cards=[32], fsdp=32)
    study = load_fidelity_study(raw)
    team = list(range(0, 32, 16))
    g = Graph.model_validate(
        dict(
            cards=32,
            rank=0,
            positions=32,
            source={},
            groups={'g': team},
            recipes={'x': dict(kind='p2p', group='g', buckets=[4096])},
            nodes=[dict(id=0, op='Halo', recipe='x', phase='F', stream='h')],
        )
    )
    ranks = dict(mode='full', communicators={'g': [[r, r + 16] for r in range(16)]})
    loc = [dict(rank=r, host=f'h{r // 4}', rack=f'r{r // 8}', plane=f'p{r // 16}') for r in range(32)]
    physical = dict(
        source={},
        placement=loc,
        endpoint_Bps=1e9,
        host_Bps=4e9,
        rack_Bps=8e9,
        plane_Bps=4e9,
        inter_plane_us=0.0,
    )
    c = Compiler(
        study,
        g,
        1,
        Mechanisms.detailed(),
        ports=PortModel(keep_intervals=False),
        schedule=DagSchedule(source={}, physical=physical, ranks=ranks),
    )
    s, _ = c.run()
    assert s['global_step_s'] == pytest.approx(16 * 4096 / 4e9)
    assert s['physical']['payload_bytes'] == s['physical']['cross_plane_bytes'] == 32 * 4096
    assert s['physical']['resource_bounds_s']['port:physical.plane.p0.tx'] == pytest.approx(
        s['global_step_s']
    )
    assert s['port_summary']['integrated_payload_bytes'] == pytest.approx(32 * 4096)
    assert s['mgraph_max_error_s'] < 1e-12


def test_asynchronous_sends_do_not_complete_their_stream_before_the_last_peer():
    def member(i, delay, work):
        return dict(
            id=i,
            stream=str(i),
            deps=[],
            startup_s=delay,
            phase_group='halo',
            phase_delays_s=[],
            legs=[dict(duration_s=work, work={'p': work})],
        )

    events = [
        member(0, 0.0, 1.0),
        member(1, 2.0, 3.0),
        dict(id=2, stream='out', deps=[0], startup_s=0.5, legs=[]),
    ]
    x, y, z = replay(events, {'p': 1.0})
    assert x['legs'][0]['end_s'] == 1.0
    assert y['legs'][0]['start_s'] == 2.0
    assert x['phase_wait_s'] == 4.0 and y['phase_wait_s'] == 0.0
    assert z['start_s'] == y['end_s'] == x['end_s'] == 5.0


def test_physical_cli_preserves_all_rank_and_port_evidence(tmp_path):
    runner = EX.parent / 'skills/supernode-modeling/scripts/run_training_dag.py'
    subprocess.run(
        [
            sys.executable,
            '-B',
            '-X',
            'utf8',
            runner,
            EX / 'training_dag_precision.yaml',
            '--graph',
            EX / 'training_dag_synthetic.yaml',
            '--ports',
            EX / 'training_dag_ports.yaml',
            '--schedule',
            EX / 'training_dag_physical.yaml',
            '--levels',
            'L0',
            'L4',
            '-o',
            tmp_path,
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    summary = json.loads((tmp_path / 'summary.json').read_bytes())
    assert [r['physical']['payload_bytes'] for r in summary['cases']] == [41308672] * 2
    d = tmp_path / 'L4'
    with (d / 'rank_events.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len({r['rank'] for r in rows}) == 8
    assert len(rows) == 8 * summary['cases'][-1]['events']
    with (d / 'ports/ports.csv').open(encoding='utf-8-sig') as f:
        stats = list(csv.DictReader(f))
    assert all(x['port'].startswith('port:physical.') for x in stats)
    assert fsum(float(x['bytes']) for x in stats) == pytest.approx(
        summary['cases'][-1]['physical']['link_bytes']
    )
