"""State ownership and real transfer resources for live replica restarts."""
from pathlib import Path

import pytest

from supernode_sim.analysis import compile_graph
from supernode_sim.config import Config, read_data
from supernode_sim.engine import simulate
from supernode_sim.recovery_transfers import _resident_shards
from supernode_sim.replica_transfers import ReplicaTransfers


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


def scenario(name='training_reliability_hsdp_peer'):
    config = read_data(EXAMPLES / (name + '.yaml'))
    config['workload']['training']['pretrain'].pop('reliability')
    return config


def build(config):
    spec = Config.model_validate(config)
    graph = compile_graph(spec)
    return ReplicaTransfers(spec, graph), graph


def test_different_dense_and_expert_owners_copy_matching_shards_in_parallel():
    transfers, base = build(scenario())
    migration, donors = transfers.plan(0, set())
    assert donors == {'dense': 5, 'expert': 4}
    assert transfers.plan(0, {4}) is None
    assert transfers.plan(0, {5}) is None
    assert transfers.plan(0, {0, 1, 2, 3})[1] == donors
    events = {e.metadata['state_family']: e for e in migration.events}
    for family, weights in [('dense', 1448), ('expert', 3072)]:
        meta = events[family].metadata
        assert meta['replica_stage'] == 'state_copy'
        assert meta['src'] == f'npu{donors[family]}' and meta['dst'] == meta['rank'] == 'npu0'
        assert meta['weight_bytes'] == weights and meta['optimizer_bytes'] == 6 * weights
        assert meta['payload_bytes'] == 7 * weights
        assert meta['physical_bytes_by_domain'] == {'SO': 4 * meta['payload_bytes']}
    result = simulate(migration)
    assert result['status'] == 'feasible'
    assert all(row['start_s'] == 0 for row in result['trace'])
    assert result['duration_s'] == pytest.approx(4 * 5e-6 + 31640 / (50e9 * .85))
    assert _resident_shards(base, 8)[0] == 31640
    for key in ('npu0.hbm', 'cpu0.nic.rx', 'cpu1.nic.tx'):
        assert result['resource_work'][key] == pytest.approx(31640)
    assert result['resource_work']['npu4.hbm'] == pytest.approx(21504)
    assert result['resource_work']['npu5.hbm'] == pytest.approx(10136)


def test_other_lanes_of_the_same_shard_group_are_not_donors():
    config = scenario()
    config['execution']['fsdp_domain']['expert_degree'] = 2
    transfers, base = build(config)
    expert = base.metadata['fsdp_domains']['expert']['stages'][0]
    assert ['npu0', 'npu4'] in expert['shard_groups']
    assert ['npu0'] in expert['replica_groups']
    assert transfers.plan(0, set()) is None


def test_independent_attention_and_expert_orders_without_explicit_fsdp():
    config = scenario()
    config['execution'].pop('fsdp_domain')
    config['execution']['expert_rank_order'] = [0, 1, 2, 3, 6, 7, 4, 5]
    transfers, _ = build(config)
    assert transfers.plan(0, set())[1] == {'dense': 1, 'expert': 6}
    assert transfers.plan(0, {1, 2})[1] == {'dense': 3, 'expert': 6}
    assert transfers.plan(0, {6}) is None


@pytest.mark.parametrize('dtype,optimizer', [('fp16', 'adam'), ('fp8', 'muon')])
def test_legacy_mixed_router_and_experts_are_split_without_inventing_a_copy(dtype, optimizer):
    config = scenario()
    config['execution'] = dict(dp=2, ep=4, precision=dict(weight=dtype), optimizer=dict(kind=optimizer))
    transfers, base = build(config)
    migration, donors = transfers.plan(0, set())
    assert donors == {'dense': 4, 'expert': 4}
    assert transfers.plan(0, {4}) is None
    assert sum(e.metadata['payload_bytes'] for e in migration.events) == _resident_shards(base, 8)[0]
    experts, = [e for e in migration.events if e.metadata['state_family'] == 'expert']
    # Two layers, two routed experts per NPU, three 16x8 matrices. The
    # router is dense. FP8 adds separate quantization scales per matrix.
    assert experts.metadata['weight_bytes'] == (3072 if dtype == 'fp16' else 1584)


def test_flat_padding_belongs_to_its_tensor_family_and_gradients_are_not_restored():
    config = scenario()
    config['model'].update(hidden_dim=15)
    config['model']['architecture']['vocab_size'] = 33
    config['execution']['fsdp_domain']['implementation'] = 'fsdp'
    transfers, base = build(config)
    assert any(a.pool == 'npu3.hbm' and a.category == 'fsdp_flat_padding' for a in base.initial_allocations)
    migration, donors = transfers.plan(3, set())
    assert donors == {'dense': 6, 'expert': 7}
    assert sum(e.metadata['payload_bytes'] for e in migration.events) == _resident_shards(base, 8)[3]


def test_scalar_fsdp_matches_shard_position_after_rank_permutation():
    config = scenario('training_reliability_operators')
    config['execution'] = dict(dp=4, fsdp=2, rank_order=[1, 0, 2, 3])
    transfers, _ = build(config)
    graph, donors = transfers.plan(0, set())
    assert donors == {'dense': 3}
    assert graph.events[0].metadata['payload_bytes'] == 718144
    assert transfers.plan(0, {3}) is None


def test_prefer_local_live_ranks_then_skip_an_unreachable_source():
    config = scenario('training_reliability_operators')
    config['execution'] = dict(dp=4)
    transfers, base = build(config)
    assert transfers.plan(2, set())[1] == {'dense': 3}
    assert transfers.plan(2, {3})[1] == {'dense': 0}
    config['hardware'].update(topology='explicit', explicit_links=[
        dict(id='remote', src='npu1', dst='npu2', domain='SO', bandwidth_Bps=1e8, latency_s=1e-6)])
    transfers = ReplicaTransfers(Config.model_validate(config), base)
    assert transfers.plan(2, set())[1] == {'dense': 1}
    assert transfers.plan(2, {1}) is None
    with pytest.raises(ValueError, match='target'):
        transfers.plan(-1, set())


def test_reject_optimizer_offload_instead_of_copying_only_weights():
    config = scenario('training_reliability_operators')
    config['execution']['features'] = dict(optimizer_offload=True)
    with pytest.raises(ValueError, match='optimizer state'):
        build(config)
