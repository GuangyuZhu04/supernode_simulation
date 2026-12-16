import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

from supernode_sim.analysis import run
from supernode_sim.collective_calibration import collective_applicability_signature
from supernode_sim.config import Config, load_config, read_data
from supernode_sim.core import Event, Graph
from supernode_sim.engine import simulate
from supernode_sim.report import write_report
from supernode_sim.streaming import run_streaming
from supernode_sim.tile_pipeline import operator_document, simulate_tile_pipeline
from supernode_sim.topology import Topology
from supernode_sim.web_streaming import should_stream


SKILL = Path(__file__).resolve().parents[1] / 'skills/supernode-modeling'
TRAINING = SKILL / 'assets/packet-training.synthetic.yaml'


def network(*edges, latency=0, shared=False, **options):
    # A full 100 B payload plus its header occupies one link for exactly 1 s.
    links = [dict(id=name, src=src, dst=dst, bandwidth_Bps=110, latency_s=latency,
                  domain="SU", **({"shared_group": "bus", "shared_Bps": 110} if shared else {}))
             for name, src, dst in edges]
    topology = Topology({
        "npu_count": 2, "su_size": 2, "topology": "explicit", "explicit_links": links,
        "packet_simulation": {"payload_bytes": 100, "header_bytes": 10,
                              "max_packet_hops": 1000, "trace_limit": 100, **options},
    }, {})
    graph = Graph()
    topology.populate(graph)
    return topology, graph


def test_short_tail_and_store_forward_pipeline_keep_one_parent():
    topo, graph = network(("in", "npu0", "sw"), ("out", "sw", "npu1"), latency=.25)
    graph.events = [topo.transfer("send", "npu0", "npu1", 250),
                    Event("consumer", deps=("send",), startup_s=1)]
    result = simulate(graph)
    assert result["status"] == "feasible"
    send, consumer = result["trace"]
    assert send["metadata"]["packet_count"] == 3
    stats = result["packet_simulation"]
    assert (stats["packet_count"], stats["packet_hops"], stats["wire_bytes"]) == (3, 6, 560)
    for key in ("link:in", "link:out"):
        assert result["resource_work"][key] == pytest.approx(280)
    for key in ("npu0.hbm", "npu1.hbm", "npu0.SU.tx", "npu1.SU.rx"):
        assert result["resource_work"][key] == pytest.approx(250)

    hops = {(h["packet_index"], h["hop_index"]): h for h in stats["hops"]}
    assert hops[2, 0]["payload_bytes"] == 50
    assert hops[2, 0]["wire_bytes"] == 60
    for i in range(3):
        assert hops[i, 1]["arrival_s"] == pytest.approx(hops[i, 0]["end_s"] + .25)
    assert hops[0, 1]["start_s"] == pytest.approx(1.25)
    # The tail arrives at the switch before packet 1 finishes serialization.
    assert hops[2, 1]["queue_wait_s"] == pytest.approx(1 - 60 / 110)
    assert hops[2, 1]["delivery_s"] == pytest.approx(3.5 + 60 / 110)
    assert send["end_s"] == consumer["start_s"] == pytest.approx(3.5 + 60 / 110)


def test_fifo_ties_interleave_packets_and_late_arrivals_wait():
    topo, graph = network(("tx", "npu0", "npu1"))
    graph.events = [topo.transfer(name, "npu0", "npu1", 200) for name in ("b", "a")]
    graph.events += [Event("release", startup_s=.5),
                     topo.transfer("late", "npu0", "npu1", 100, deps=("release",))]
    stats = simulate(graph)["packet_simulation"]
    ordered = sorted(stats["hops"], key=lambda h: h["start_s"])
    assert [(h["event_id"], h["packet_index"]) for h in ordered] == [
        ("a", 0), ("b", 0), ("a", 1), ("b", 1), ("late", 0)]
    assert stats["queue_wait_s"] == pytest.approx(0 + 1 + 2 + 3 + 3.5)
    assert stats["links"]["link:tx"]["peak_backlog_packets"] == 5


@pytest.mark.parametrize("shared", [False, True])
def test_directed_links_share_only_declared_capacity(shared):
    topo, graph = network(("tx", "npu0", "npu1"), ("rx", "npu1", "npu0"),
                          shared=shared, trace_limit=1)
    graph.events = [topo.transfer("a", "npu0", "npu1", 100),
                    topo.transfer("b", "npu1", "npu0", 100),
                    topo.transfer("empty", "npu0", "npu1", 0)]
    result = simulate(graph)
    assert result["duration_s"] == pytest.approx(2 if shared else 1)
    if shared:
        assert result["resource_work"]["shared:bus"] == pytest.approx(220)
    stats = result["packet_simulation"]
    assert stats["packet_count"] == 2
    assert stats["wire_bytes"] == 220
    assert len(stats["hops"]) == 1


def test_packet_hop_budget_counts_all_transfers_and_hops():
    with pytest.raises(ValueError, match="max_packet_hops"):
        topo, graph = network(("in", "npu0", "sw"), ("out", "sw", "npu1"), max_packet_hops=3)
        graph.events = [topo.transfer(name, "npu0", "npu1", 100) for name in ("a", "b")]
        simulate(graph)


def test_sender_hbm_competes_with_a_kernel_in_the_same_clock():
    topo, graph = network(("tx", "npu0", "npu1"))
    graph.resources["npu0.hbm"].capacity = 100
    graph.events = [topo.transfer("send", "npu0", "npu1", 100),
                    Event("kernel", work={"npu0.hbm": 100})]
    result = simulate(graph)
    assert result["resource_work"]["npu0.hbm"] == pytest.approx(200)
    assert {r["id"]: r["end_s"] for r in result["trace"]} == pytest.approx({"send": 2, "kernel": 2})


def test_plan_is_available_before_enforcing_budget_and_default_stays_fluid():
    config = read_data(TRAINING)
    config['hardware']['packet_simulation']['max_packet_hops'] = 223
    estimate = run(config, 'estimate')['estimate']
    assert estimate['packet_plan'] == {'packet_count': 56, 'packet_hops': 224}
    with pytest.raises(ValueError, match='max_packet_hops'):
        run(config)
    del config['hardware']['packet_simulation']
    result = run(config)
    assert 'packet_simulation' not in result['config']['hardware']
    assert 'packet_simulation' not in result['simulation']
    assert result['estimate']['communication']['physical_bytes_by_domain'] == {'SU': 13504 * 4}


def test_export_bound_pipeline_and_packet_graph(tmp_path):
    tile = simulate_tile_pipeline(read_data(SKILL / 'assets/tile-pipeline.synthetic.json'))
    ops = tmp_path / 'ops.json'
    ops.write_text(json.dumps(operator_document(tile, kernel='output.gemm', trace_id='tile')), encoding='utf8')
    path = tmp_path / 'joint.json'
    subprocess.run([sys.executable, str(SKILL / 'scripts/build_operator_trace.py'), str(TRAINING),
                    '--event-id', 'train.s0.p0.forward.m0.l0.npu0.Output', '--operators', str(ops),
                    '--resolved', '-o', str(path)], check=True)
    config = load_config(path)
    result = run(config)
    sim = result['simulation']
    assert result['status'] == 'feasible'
    assert result['model_metadata']['operator_trace']['resource_modeled_operations'] == 2
    assert sim['packet_simulation']['wire_bytes'] == (13504 + 56 * 16) * 4
    assert result['metrics']['step_time_s'] == pytest.approx(776.096e-6)
    for key, amount in result['estimate']['resource_work'].items():
        assert sim['resource_work'][key] == pytest.approx(amount)
    write_report(result, tmp_path)
    with (tmp_path / 'packet_hops.csv').open(encoding='utf-8-sig', newline='') as f:
        hops = list(csv.DictReader(f))
    assert len(hops) == 224
    parents = {row['id']: row for row in sim['trace'] if 'packet_count' in row['metadata']}
    for eid, parent in parents.items():
        deliveries = [float(h['delivery_s']) for h in hops if h['event_id'] == eid]
        assert max(deliveries) == pytest.approx(parent['end_s'])
    config.hardware.packet_simulation.trace_limit = 0
    compact = run(config)
    assert compact['simulation']['packet_simulation']['trace_truncated']
    assert compact['simulation']['packet_simulation']['hops'] == []
    assert compact['simulation']['packet_simulation']['links'] == sim['packet_simulation']['links']
    assert compact['metrics'] == result['metrics']


def test_inference_attributes_whole_transfer_and_skips_streaming():
    data = read_data(TRAINING)
    data['workload'] = dict(scenario='inference', batch_size=1, input_length=8, output_length=2)
    data['execution'].update(tp=2, dp=1)
    config = Config.model_validate(data)
    assert not should_stream(config, 'simulate', memory_limit=1)
    with pytest.raises(ValueError, match='packet_simulation'):
        run_streaming(config)
    result = run(config)
    assert result['simulation']['packet_simulation']['packet_hops'] == 64
    for metric in ('ttft', 'tpot'):
        parts = result['metrics']['latency_breakdown'][metric]['components_s']
        assert parts['communication_scaleup_s'] > 0
        assert parts['resource_contention_s'] == pytest.approx(0)
        assert sum(parts.values()) == pytest.approx(result['metrics'][metric + '_s'])


def test_collective_signature_uses_packet_geometry_and_ignores_reporting_limits():
    hardware = read_data(TRAINING)['hardware']
    packet = hardware['packet_simulation']

    def signature():
        return collective_applicability_signature(hardware, ['npu0', 'npu1'], 'all_reduce', 1024)

    original = signature()
    packet.update(trace_limit=0, max_packet_hops=20000)
    assert signature() == original
    packet['header_bytes'] += 1
    assert signature() != original
    del hardware['packet_simulation']
    assert signature() != original


@pytest.mark.parametrize('bad', [dict(payload_bytes=0), dict(header_bytes=-1), dict(trace_limit=True),
                                 dict(max_packet_hops=1.2), dict(mtu=8)])
def test_packet_configuration_is_strict(bad):
    data = read_data(TRAINING)
    data['hardware']['packet_simulation'].update(bad)
    with pytest.raises(ValueError, match='packet_simulation'):
        Config.model_validate(data)
