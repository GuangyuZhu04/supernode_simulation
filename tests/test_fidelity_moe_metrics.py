"""Fused expert diagnostics use wall-time unions and whole-group work fractions."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_schedule import DagSchedule
from supernode_sim.fidelity_moe_metrics import measure_moe
from supernode_sim.fidelity_ports import PortModel
from supernode_sim.training_fidelity import load_fidelity_study


EX = Path(__file__).resolve().parents[1] / 'examples'


def test_interval_union_excludes_scatter_holes_and_hccl_duplicates():
    part = dict(result=dict(kind='megamoe', phase='forward'), fraction=1, repeat=1)
    scatter = dict(result=dict(kind='scatter'))
    compiler = SimpleNamespace(graph=SimpleNamespace(rank=2),
                               detail=dict(a=[part], mixed=[scatter, part], prep=[scatter]))

    def interval(kind, start, end, recipe='a', iteration='s0', rank=2):
        return dict(phase='slice', layer=0, iteration=iteration, rank=rank, recipe=recipe, kind=kind,
                    start_s=start / 1000, end_s=end / 1000, flops=256, legs=[])

    events = [
        interval('compute', 0, 3), interval('compute', 2, 4),
        interval('ep', 1, 5), interval('ep', 4, 6), interval('ep', 8, 10),
        interval('compute', 6, 8, 'mixed'), interval('compute', 5, 9, 'prep'),
        interval('hccl', 3, 7), interval('hccl', 4, 9, iteration='s1'),
        interval('hccl', 0, 10, rank=3), interval('compute', 0, 10, rank=3),
        interval('compute', 11, 13, iteration='s1'), interval('ep', 14, 15, iteration='s2'),
    ]
    row, local, transfer = measure_moe(compiler, reversed(events))
    assert (row['scope'], row['rank'], row['iteration']) == ('fused', 2, 's0')
    assert (row['compute_events'], row['ep_events'], row['flops']) == (2, 3, 512)
    assert row['compute_ms'] == pytest.approx(4)
    assert row['ep_ms'] == pytest.approx(7)
    assert row['overlap_ms'] == pytest.approx(3)
    assert row['ep_hidden_pct'] == pytest.approx(300 / 7)
    assert row['ep_only_ms'] == pytest.approx(4)
    assert row['fused_ms'] == pytest.approx(8)
    assert row['span_ms'] == pytest.approx(10)
    assert row['gap_ms'] == pytest.approx(2)
    assert row['hccl_overlap_ms'] == pytest.approx(4)
    assert local['scope'] == 'compute_only' and local['ep_hidden_pct'] is None
    assert local['paired'] is None and local['l2_read_bytes'] is None
    assert transfer['scope'] == 'ep_only' and transfer['direction'] == 'unknown'
    assert transfer['ep_hidden_pct'] == 0
    assert not measure_moe(compiler, [])


def test_paired_geometry_and_explicit_peer_receive_traffic():
    stages = [dict(matrix_tile=[128, 256, 64], l2_read_bytes=800, l2_write_bytes=20)]
    part = dict(result=dict(kind='megamoe', phase='recompute', stages=stages), repeat=3, fraction=.25)
    compiler = SimpleNamespace(graph=SimpleNamespace(rank=0), detail=dict(q=[part]),
                               est=SimpleNamespace(compute=SimpleNamespace(tile_n=128)))
    events = [
        dict(phase='x', layer=3, kind='compute', start_s=0, end_s=1, recipe='q', flops=256,
             legs=[dict(work={'HBM': 18})]),
        dict(phase='x', layer=3, kind='ep', start_s=1, end_s=2, received_bytes=64,
             legs=[dict(size=32, work={'HBM': 32, 'peer1/HBM': 32})]),
    ]
    row, = measure_moe(compiler, events)
    assert row['direction'] == 'recompute' and row['paired'] is True
    assert (row['l2_read_bytes'], row['l2_write_bytes']) == (600, 15)
    assert (row['compute_hbm_bytes'], row['ep_payload_bytes'], row['ep_hbm_bytes']) == (18, 32, 96)


def test_real_compiler_dispatch_does_not_charge_controls_or_backward_phases_twice():
    graph = read_data(EX / 'training_dag_synthetic.yaml')
    graph['nodes'][19]['op'] = 'Shared'
    plan = read_data(EX / 'training_dag_host.yaml')
    plan['host']['rules'] = []
    plan['board'] = dict(ep=dict(path='mte'))
    plan['moe_dispatch'] = dict(entry_op='Shared', routed_ops=['ExpertA', 'ExpertB', 'ExpertGrad'])
    c = Compiler(load_fidelity_study(EX / 'training_dag_precision.yaml'), Graph.model_validate(graph),
                 4, Mechanisms.detailed(), ports=PortModel(staged=True), schedule=DagSchedule.model_validate(plan))
    summary, events = c.run()
    rows = measure_moe(c, events)
    assert rows == measure_moe(c, c.rank_events)
    assert json.loads(json.dumps(rows, allow_nan=False)) == rows
    assert [r['direction'] for r in rows] == ['forward', 'backward']
    assert sum(r['aicpu_commands'] for r in rows) == summary['moe_dispatch']['commands'] == 9
    for field in ('service', 'queue'):
        expected = summary['moe_dispatch']['control_' + ('sum_s' if field == 'service' else 'queue_sum_s')]
        assert sum(r[f'aicpu_{field}_ms'] for r in rows) == pytest.approx(expected * 1000)
    for row, names in zip(rows, [('shared', 'expert_half'), ('shared_grad', 'expert_grad')], strict=True):
        # Both half chunks make one full expert group. Replaying gradient
        # stages as separate scheduler legs must not multiply the weights.
        parts = [c.detail[name][0]['result'] for name in names]
        assert row['compute_hbm_bytes'] == sum(p['hbm_bytes'] for p in parts)
        assert row['flops'] == sum(p['flops'] for p in parts)
        assert row['l2_read_bytes'] + row['l2_write_bytes'] == sum(p['l2_bytes'] for p in parts)
        assert row['fused_ms'] == pytest.approx(row['compute_ms'] + row['ep_ms'] - row['overlap_ms'])
        assert row['ep_hbm_bytes'] == 2 * row['ep_payload_bytes']
