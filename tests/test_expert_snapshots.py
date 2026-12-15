"""Forward expert mirrors preserve dispatch inputs and retained activations only."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from supernode_sim.analysis import compile_graph
from supernode_sim.config import Config, read_data
from supernode_sim.engine import simulate
from supernode_sim.expert_snapshots import protect_experts
from supernode_sim.replica_transfers import ReplicaTransfers


EXAMPLE = Path(__file__).resolve().parents[1] / 'examples' / 'training_reliability_experts.yaml'


def build(data):
    config = Config.model_validate(data)
    graph = compile_graph(config)
    return config, graph, ReplicaTransfers(config, graph)


def stage(graph, name, layer):
    return [e for e in graph.events if e.metadata.get('replica_stage') == name and e.metadata['layer'] == layer]


def test_dispatch_mirrors_preserve_live_activation_history_until_all_experts_finish():
    config, original, peers = build(read_data(EXAMPLE))
    untouched = deepcopy(original)
    graph = protect_experts(config, original, peers)
    assert original == untouched
    healthy, protected = simulate(original), simulate(graph)
    assert healthy['status'] == protected['status'] == 'feasible'
    assert healthy['duration_s'] == pytest.approx(56.1082282667e-6)
    assert protected['duration_s'] == pytest.approx(141.1130282667e-6)
    assert healthy['memory_final_bytes'] == protected['memory_final_bytes']
    original_by_id = {e.id: e for e in original.events}
    for layer, size in enumerate((1_064_960, 2_785_280)):
        mirrors = stage(graph, 'expert_mirror', layer)
        kernels = stage(graph, 'expert_kernel', layer)
        commit, = stage(graph, 'expert_commit', layer)
        assert len(mirrors) == len(kernels) == 4
        ready, = [e for e in graph.events if e.id == kernels[0].deps[0]]
        assert ready.deps == tuple(e.id for e in mirrors)
        assert commit.deps == tuple(e.id for e in kernels)
        assert not commit.startup_s and not commit.work
        assert commit.releases == tuple(e.allocs[0].id for e in mirrors)
        assert all(set(e.deps).isdisjoint(commit.deps) for e in graph.events if e != commit)
        assert any(commit.id in e.deps for e in graph.events)
        for mirror, kernel in zip(mirrors, kernels):
            m = mirror.metadata
            assert m['rank'] == m['src'] == kernel.metadata['rank']
            assert m['donor'] == m['dst'] == kernel.metadata['donor']
            assert m['expert_input_bytes'] == 262_144
            assert m['mirror_bytes'] == m['payload_bytes'] == kernel.metadata['mirror_bytes'] == size
            assert m['physical_bytes_by_domain'] == {'SO': size * 4}
            buffer, = mirror.allocs
            assert buffer.size_bytes == size and buffer.pool == m['donor'] + '.hbm'
            assert kernel.deps == (ready.id,)
            assert kernel.allocs == original_by_id[kernel.id].allocs
            assert sum(a.size_bytes for a in kernel.allocs) == 1_048_576
            actions = [(a['action'], a['time_s']) for a in protected['memory_log'] if a['allocation_id'] == buffer.id]
            assert [action for action, _ in actions] == ['allocate', 'release']
            assert actions[-1][1] == next(r['end_s'] for r in protected['trace'] if r['id'] == commit.id)
        # Independent check against the event engine at the unprotected kernel entry.
        start = next(r['start_s'] for r in healthy['trace'] if r['id'] == kernels[0].id)
        before = simulate(original, stop_at_s=start)
        for rank in range(4):
            pool = f'npu{rank}.hbm'
            assert before['memory_final_bytes'][pool] - healthy['memory_final_bytes'][pool] == size
    for resource, work in healthy['resource_work'].items():
        if resource.endswith('.hbm'):
            assert protected['resource_work'][resource] == pytest.approx(work + 2 * (1_064_960 + 2_785_280))
        if resource.endswith('.compute'):
            assert protected['resource_work'][resource] == work


def test_fault_in_example_hits_forward_expert_service_after_mirrors():
    config, original, peers = build(read_data(EXAMPLE))
    fault, = config.workload.training.pretrain.reliability.trace
    prefix = simulate(protect_experts(config, original, peers), stop_at_s=fault.at_s)
    assert prefix['status'] == 'interrupted'
    live = [r for r in prefix['trace'] if r.get('interrupted')]
    assert len(live) == 4 and all(r['metadata']['replica_stage'] == 'expert_kernel' for r in live)
    row, = [r for r in live if r['metadata']['rank'] == f'npu{fault.target}']
    assert row['metadata']['donor'] == 'npu2'
    assert row['work']['npu0.hbm'] == pytest.approx(1_058_192)
    assert row['work']['npu0.compute'] == pytest.approx(48_518_892.8955)
    assert not any(r['metadata'].get('operation') == 'combine' for r in prefix['trace'])


def test_physical_and_expert_rank_orders_select_matching_expert_copies():
    data = read_data(EXAMPLE)
    data['execution'].update(rank_order=[0, 2, 3, 1], expert_rank_order=[1, 0])
    graph = protect_experts(*build(data))
    assert {m.metadata['src']: m.metadata['dst'] for m in stage(graph, 'expert_mirror', 0)} == {
        'npu0': 'npu3', 'npu1': 'npu2', 'npu2': 'npu1', 'npu3': 'npu0'}
    assert simulate(graph)['status'] == 'feasible'


def test_mirrors_are_real_hbm_consumers_and_cannot_be_installed_twice():
    config, original, peers = build(read_data(EXAMPLE))
    graph = protect_experts(config, original, peers)
    with pytest.raises(ValueError, match='already installed'):
        protect_experts(config, graph, peers)
    cap = simulate(original)['memory_peaks_bytes']
    assert simulate(replace(graph, memory_caps=cap))['status'] == 'infeasible'


@pytest.mark.parametrize('changes', [
    {'prefetch': True},
    {'prefetch_layers': 1},
    {'features': {'activation_checkpointing': True}},
    {'fsdp': 2},
    {'fsdp_domain': {'implementation': 'fsdp2', 'expert_degree': 2, 'dense_degree': 2}},
])
def test_reject_unsupported_state_lifetimes(changes):
    data = read_data(EXAMPLE)
    data['execution'].update(changes)
    with pytest.raises(ValueError, match='expert_replay'):
        protect_experts(*build(data))


def test_reject_non_grouped_kernels_or_missing_expert_replica():
    data = read_data(EXAMPLE)
    data['execution'] = dict(dp=2, ep=2, tp=1)
    with pytest.raises(ValueError, match='grouped MoE'):
        protect_experts(*build(data))
    data = read_data(EXAMPLE)
    data['execution']['dp'] = 1
    data['hardware']['npu_count'] = 2
    with pytest.raises(ValueError, match='matching live expert replica'):
        protect_experts(*build(data))
