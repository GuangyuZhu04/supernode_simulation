"""End-to-end directed communication tests, independent of measured service times."""

from pathlib import Path
import math
import csv
import subprocess
import json
import sys

import pytest
from pydantic import ValidationError

from supernode_sim.fidelity_collectives import collective_probe
from supernode_sim.fidelity_contention import replay
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_ports import PortModel
from supernode_sim.training_fidelity import load_fidelity_study

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'examples/training_dag_study.yaml'
EXAMPLE = ROOT / 'examples/training_dag_synthetic.yaml'
PROFILE = ROOT / 'examples/training_dag_ports.yaml'
CLI = ROOT / 'skills/supernode-modeling/scripts/run_training_dag.py'


def compiler(
    *,
    kind='reducescatter',
    level=4,
    amount=4096,
    isolated='none',
    group=(0, 1),
    endpoint=320e9,
    tx=0,
    rx=0,
    lanes=1,
    only=False,
    staged=True,
    algorithm='auto',
):
    group = list(group)
    role = {'allgather': 'ag', 'reducescatter': 'rs', 'allreduce': 'ar', 'broadcast': 'other'}[kind]
    transfers = {
        'weight': dict(kind=kind, buckets=[amount], group='ranks', algorithm=algorithm),
        'activation': dict(kind='alltoallv', buckets=[amount], group='ranks', fused=True),
    }
    nodes = [dict(id=i, op=tag, phase='F', stream=tag, recipe=tag) for i, tag in enumerate(transfers)]
    graph = Graph(
        cards=8,
        positions=1,
        rank=0,
        source=dict(status='assumed', description='Synthetic port pair'),
        groups=dict(ranks=group),
        recipes=transfers,
        nodes=nodes[:1] if only else nodes,
        endpoint_Bps=endpoint,
    )
    routes = dict(weight=dict(family=role, tx={'SU': [0]}, rx={'SU': [0]}))
    if not only:
        routes['activation'] = dict(family='combine', tx={'SU': [tx]}, rx={'SU': [rx]})
    model = PortModel(lanes={'SU': lanes}, routes=routes, isolate=isolated, staged=staged)
    return Compiler(
        load_fidelity_study(STUDY), graph, level, Mechanisms(buckets=True, protocols=True), ports=model
    )


def test_balanced_port_wire_work_and_endpoint_throughput():
    c = compiler()
    out, events = c.run()
    # Each direction is 160 GB/s. 4096 B + 64 B pads to 17 flits.
    one = 4352 / 160e9
    assert out['work']['HBM'] == 4 * 4096
    for e in events:
        assert e['end_s'] - e['active_s'] == pytest.approx(2 * one, abs=1e-15)
        assert e['end_s'] - e['solo_s'] == pytest.approx(one, abs=1e-15)
        (leg,) = e['legs']
        assert leg['work']['port:SU.tx.0'] == leg['work']['port:SU.rx.0'] == 4352
        assert leg['work']['port:access.tx.0'] == leg['work']['port:access.rx.0'] == 4352
        assert 'SU' not in leg['work'] and 'inject' not in leg['work']
    (pair,) = c.port_audit.result['pairs']
    assert pair['saturated_port_s'] == pytest.approx(2 * one)
    assert pair['mean_a_Bps'] == pytest.approx(80e9 * 4096 / 4352)
    assert pair['mean_b_Bps'] == pytest.approx(pair['mean_a_Bps'])


def test_constrained_receive_still_serializes_disjoint_transmit_lanes():
    tx = compiler(lanes=2, tx=1, rx=0)
    both = compiler(lanes=2, tx=1, rx=1)
    a, x = tx.run()
    b, y = both.run()
    assert x[0]['solo_s'] == pytest.approx(y[0]['solo_s'])
    assert a['step_s'] - b['step_s'] == pytest.approx(4352 / 80e9, abs=1e-14)
    assert b['port_summary']['weight_activation_saturated_port_s'] == 0
    row = [v for v in tx.port_audit.result['ports'] if v['saturated_port_s']]
    assert [x['port'] for x in row] == ['port:SU.rx.0']


def test_separate_upper_links_do_not_duplicate_common_endpoint():
    a, x = compiler(endpoint=80e9, isolated='fabric').run()
    b, y = compiler(endpoint=80e9, isolated='both').run()
    assert a['step_s'] - b['step_s'] == pytest.approx(4352 / 80e9)
    assert x[0]['solo_s'] == pytest.approx(y[0]['solo_s'])
    assert a['work'] == b['work']
    assert b['port_summary']['weight_activation_shared_port_s'] == 0
    assert b['port_summary']['weight_activation_tx_overlap_s'] > 0


@pytest.mark.parametrize('level', [1, 2, 3, 4])
@pytest.mark.parametrize(
    'kind,algorithm',
    [
        ('allgather', 'recursive'),
        ('reducescatter', 'ring'),
        ('allreduce', 'recursive'),
        ('allreduce', 'ring'),
        ('broadcast', 'tree'),
    ],
)
def test_phase_leg_payload_and_private_time(level, kind, algorithm):
    c = compiler(
        group=(0, 1, 4, 5), only=True, kind=kind, algorithm=algorithm, amount=3 * 1024, level=level
    )
    result, (e,) = c.run()
    q = c.detail['weight'][0]
    assert e['end_s'] == pytest.approx(q['service_s'], abs=1e-13)
    assert float(e['solo_s']) == pytest.approx(e['end_s'])
    assert sum(x['size'] for x in e['legs']) == pytest.approx(3072)
    assert result['work']['SU'] == 1024 and result['work']['SO'] == 2048
    assert result['work']['HBM'] == 6144
    if kind == 'allreduce':
        legs = e['legs']
        labels = [x['step'] for x in legs]
        assert 'reducescatter' in labels and 'allgather' in labels
        assert min(x['start_s'] for x in legs if x['step'] == 'allgather') >= max(
            x['end_s'] for x in legs if x['step'] == 'reducescatter'
        )
        for phase in set(labels):
            assert sum(x['size'] for x in legs if x['step'] == phase) == pytest.approx(1536)


def test_l0_port_capacity_and_single_operation_dual_plane():
    lower = compiler(level=0, group=(0, 1, 4), endpoint=10e9, only=True)
    out, _ = lower.run()
    assert out['step_s'] == pytest.approx(4096 / 10e9)
    model = compiler(level=4, group=(0, 1, 4), endpoint=10e9, only=True)
    y, (ev,) = model.run()
    assert y['step_s'] == pytest.approx(ev['solo_s'])
    assert y['port_summary']['shared_port_s'] == 0
    assert model.port_audit.result['operations'][0]['contention_s'] < 1e-13


def test_round_delays_release_ports_but_hold_stream():
    def leg(stage):
        return dict(stage=stage, duration_s=1.0, work={'p': 1.0})

    j = dict(id=2, legs=[leg(0), leg(1)], stream='s', deps=[], startup_s=0.0, phase_delays_s=[3.0])
    second = dict(id=1, legs=[leg(0)], stream='s', deps=[0], startup_s=0.0)
    other = dict(id=0, legs=[leg(0)], stream='t', deps=[], startup_s=2.0)
    a, b, c = replay([j, second, other], {'p': 1})
    assert [a['end_s'], b['start_s'], c['end_s']] == [5.0, 5.0, 3.0]
    assert [x['start_s'] for x in a['legs']] == [0.0, 4.0]
    for delays in [[], [1, 1], [-1], [math.inf]]:
        with pytest.raises(ValueError):
            replay([dict(j, phase_delays_s=delays)], {'p': 1})
    del j['phase_delays_s']
    with pytest.raises(ValueError):
        replay([j], {'p': 1})


@pytest.mark.parametrize('bad', [[], [0, 0], [-1], [1], [0.5]])
def test_lane_mask_validation(bad):
    with pytest.raises(ValidationError):
        PortModel(routes={'a': dict(family='ar', tx={'SO': bad})})


def test_rail_split_and_unequal_alltoallv_tail_packets():
    c = compiler(group=(0, 1, 2, 4))
    doc = c.graph.model_dump()
    v = doc['recipes']['activation']
    v.update(buckets=[4097], peer_bytes=[[0, 4095, 1, 1]])
    c = Compiler(c.study, Graph.model_validate(doc), 4, c.policy, ports=c.ports)
    _, events = c.run()
    a, b = events[-1]['legs']
    assert (a['size'], b['size']) == (4096, 1)
    assert a['wire_bytes'] == 4352 + 256 and b['wire_bytes'] == 256
    for vec in [[1, 4095, 1, 0], [0, 4096, 0, 0], [0, 4097]]:
        v['peer_bytes'] = [vec]
        with pytest.raises(ValueError):
            Graph.model_validate(doc)
    with pytest.raises(ValueError, match='per-peer'):
        collective_probe(
            c.study.network,
            level=4,
            kind='alltoallv',
            ranks=[0, 1],
            rank=0,
            su_size=4,
            payload_bytes={'SU': 34},
            bandwidth_Bps={'SU': 160e9},
            latency_s=1e-6,
            direct_peers={'SU': [30]},
        )


def test_invalid_masks_algorithm_and_resource_budget():
    c = compiler()
    with pytest.raises(ValueError, match='max_legs'):
        Compiler(c.study, c.graph, 4, c.policy, ports=PortModel(max_legs=1)).run()
    with pytest.raises(ValueError, match='match'):
        Compiler(c.study, c.graph, 4, c.policy, ports=PortModel(routes={'unknown': {'family': 'ar'}}))
    with pytest.raises(ValueError, match='family'):
        Compiler(c.study, c.graph, 4, c.policy, ports=PortModel(routes={'weight': {'family': 'ar'}})).run()
    with pytest.raises(ValueError, match='require'):
        Compiler(c.study, c.graph, 4, Mechanisms(), ports=PortModel())
    with pytest.raises(ValueError, match='floor'):
        c.run(bind=lambda x, y: x)


def test_cli_keeps_stage_windows_and_port_ledger(tmp_path):
    cmd = [
        sys.executable,
        '-B',
        '-X',
        'utf8',
        CLI,
        STUDY,
        '--graph',
        EXAMPLE,
        '--ports',
        PROFILE,
        '--levels',
        'L0',
        'L4',
        '-o',
        tmp_path,
    ]
    subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True)
    result = json.loads((tmp_path / 'summary.json').read_text(encoding='utf8'))
    assert len(result['cases']) == 2 and 'port_summary' not in result['cases'][0]
    case = result['cases'][1]
    with (tmp_path / 'L4' / 'legs.csv').open(encoding='utf-8-sig') as f:
        legs = list(csv.DictReader(f))
    assert any(int(row['stage']) > 0 for row in legs if row['stage'])
    assert any(row['port_work_B'] for row in legs)
    assert (tmp_path / 'L4/ports/pairs.csv').exists()
    assert case['port_summary']['max_integral_error_bytes'] < 0.1


def test_mixed_ring_rounds_reuse_only_geometry(monkeypatch):
    from supernode_sim.fidelity_ports import PortMap

    c = compiler(kind='allreduce', group=range(8), amount=7 * 4096, algorithm='ring', only=True)
    seen = []
    make = PortMap._leg

    def count(self, job, route, lane, *args):
        seen.append(lane)
        return make(self, job, route, lane, *args)

    monkeypatch.setattr(PortMap, '_leg', count)
    first_summary, (event,) = c.run()
    assert sorted(seen) == ['SO', 'SU']
    legs = event['legs']
    assert len(legs) == len({id(leg['work']) for leg in legs}) == 28
    assert [leg['stage'] for leg in legs] == [i // 2 for i in range(28)]
    assert [leg['step'] for leg in legs] == ['reducescatter'] * 14 + ['allgather'] * 14
    baseline = legs[2]['work']['HBM']
    legs[0]['work']['HBM'] = -1
    assert legs[2]['work']['HBM'] == baseline
    second_summary, (other,) = c.run()
    assert second_summary == first_summary
    assert other['legs'][0]['work']['HBM'] == baseline
    assert other['legs'][0] is not legs[0]
