"""Local checkpoint traffic against the native training graph and link scheduler."""
from pathlib import Path

import pytest

from supernode_sim.analysis import compile_graph
from supernode_sim.config import Config, load_config
from supernode_sim.core import Allocation, Graph
from supernode_sim.engine import simulate
from supernode_sim.recovery_transfers import RecoveryTransfers


EXAMPLE = Path(__file__).resolve().parents[1] / 'examples' / 'training_reliability_atlas950.yaml'


def config(*, optimizer='adam', rail=False, checkpoint=None):
    data = load_config(EXAMPLE).model_dump()
    data['execution']['optimizer']['kind'] = optimizer
    data['workload']['training_steps'] = 1
    data['workload']['training']['pretrain']['reliability'] = dict(
        horizon_s=10, host_checkpoint=checkpoint, operator_recovery={})
    if rail:
        data['hardware'].update(npu_count=8, su_size=8, npus_per_host=8, topology='rail_clos')
        data['hardware']['scale_out'].update(rail_count=8, rail_connectivity='same_number')
        data['execution'].update(dp=4, rank_order=[])
    return Config.model_validate(data)


@pytest.mark.parametrize(('optimizer', 'size'), [('adam', 719488), ('muon', 645760)])
def test_automatic_shards_and_shared_host_port(optimizer, size):
    spec = config(optimizer=optimizer)
    transfers = RecoveryTransfers(spec, compile_graph(spec))
    assert transfers.shard_bytes == (size,) * 4
    single = simulate(transfers.graph_for((2,), write=False))
    both = simulate(transfers.graph_for((2, 3), write=False))
    separate = simulate(transfers.graph_for((0, 2), write=False))
    assert single['duration_s'] == pytest.approx(2e-6 + size / 54.4e9)
    assert both['duration_s'] == pytest.approx(2e-6 + 2 * size / 54.4e9)
    assert separate['duration_s'] == pytest.approx(single['duration_s'])
    assert both['resource_work']['cpu1.host.tx'] == both['resource_work']['cpu1.dram'] == 2 * size
    assert both['resource_work']['npu2.hbm'] == both['resource_work']['npu3.hbm'] == size


def test_automatic_shards_preserve_precision_and_padding_without_gradients():
    graph = Graph(initial_allocations=[
        Allocation('scale', 'npu2.hbm', 7, 'quantization_metadata'),
        Allocation('pad', 'npu2.hbm', 8, 'fsdp_flat_padding', metadata={'padding_for': 'weight'}),
        Allocation('copy', 'npu0.hbm', 10, 'extra_weight_copy'),
        Allocation('m', 'npu2.hbm', 12, 'fsdp_flat_padding', metadata={'padding_for': 'muon_momentum'}),
        Allocation('g', 'npu2.hbm', 15, 'fsdp_flat_padding', metadata={'padding_for': 'gradient'}),
        Allocation('grad', 'npu2.hbm', 23, 'gradient'),
        Allocation('w', 'npu2.hbm', 25, 'workspace'),
        Allocation('cpu', 'cpu0.dram', 20, 'weight'),
    ])
    transfers = RecoveryTransfers(config(), graph)
    assert transfers.shard_bytes == (10, 0, 27, 0)
    assert simulate(transfers.graph_for((1,), write=True))['duration_s'] == 0
    with pytest.raises(ValueError, match='host_checkpoint'):
        RecoveryTransfers(config(), Graph())
    for ranks in ((-1,), (4,), (0, 0)):
        with pytest.raises(ValueError, match='physical NPU'):
            transfers.graph_for(ranks, write=False)


def test_explicit_checkpoint_rates_are_concurrent_limits_on_routed_payload():
    checkpoint = dict(weight_shard_bytes=8, other_state_shard_bytes=2,
                      h2d_Bps=10, aggregate_h2d_Bps=15, d2h_Bps=40, aggregate_d2h_Bps=20)
    transfers = RecoveryTransfers(config(checkpoint=checkpoint), Graph())
    assert transfers.shard_bytes == (10,) * 4
    single = simulate(transfers.graph_for((0,), write=False))
    loads = simulate(transfers.graph_for((0, 2), write=False))
    saves = simulate(transfers.graph_for((0, 2), write=True))
    assert single['duration_s'] == pytest.approx(2e-6 + 10 / 10)
    assert loads['duration_s'] == pytest.approx(2e-6 + 20 / 15)
    assert saves['duration_s'] == pytest.approx(2e-6 + 20 / 20)
    assert saves['resource_work']['cpu1.host.rx'] == saves['resource_work']['npu2.host.tx'] == 10
    assert sum(row['metadata']['physical_bytes'] for row in loads['trace']) == 20


def test_faster_manual_cap_still_obeys_physical_and_scheduled_bandwidth():
    checkpoint = dict(weight_shard_bytes=100_000, h2d_Bps=1e12, d2h_Bps=1e12)
    transfers = RecoveryTransfers(config(checkpoint=checkpoint), Graph())
    load = transfers.graph_for((1,), write=False)
    load.resources['cpu0.host.tx'].capacity_schedule = ((2e-6, 1e9),)
    assert simulate(load)['duration_s'] == pytest.approx(2e-6 + 100_000 / 1e9)
    saved = transfers.graph_for((1,), write=True)
    assert simulate(saved)['duration_s'] == pytest.approx(2e-6 + 100_000 / 54.4e9)


@pytest.mark.parametrize(('write', 'phase', 'direction', 'edge'), [
    (True, 'checkpoint', 'D2H', 'npu6>cpu0:D2H'), (False, 'restore', 'H2D', 'cpu0>npu6:H2D')])
def test_rail_clos_materializes_host_links_without_mutating_training(write, phase, direction, edge):
    spec = config(rail=True)
    training = compile_graph(spec)
    transfers = RecoveryTransfers(spec, training)
    graph = transfers.graph_for((6,), write=write)
    event, = graph.events
    assert (event.metadata['phase'], event.metadata['rank'], event.metadata['operation']) == (phase, 6, direction)
    assert event.metadata['path'] == [edge]
    key = 'link:' + edge
    assert key not in training.resources and event.work[key] == 719488
    assert simulate(graph)['status'] == 'feasible'
    graph.resources[key].capacity = 1
    assert transfers.graph_for((6,), write=write).resources[key].capacity == 54.4e9
