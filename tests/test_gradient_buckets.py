"""Snapshot lifetime and ordering on native DP gradient rings."""
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

from supernode_sim.analysis import compile_graph
from supernode_sim.config import read_data
from supernode_sim.engine import simulate
from supernode_sim.gradient_buckets import protect_buckets


EXAMPLE = Path(__file__).resolve().parents[1] / 'examples' / 'training_reliability_buckets.yaml'


def stage(graph, name):
    return [e for e in graph.events if e.metadata.get('bucket_stage') == name]


def test_protection_adds_per_rank_hbm_copies_and_one_commit_per_ring():
    original = compile_graph(read_data(EXAMPLE))
    unchanged = deepcopy(original)
    protected = protect_buckets(original)
    assert original == unchanged
    assert len(stage(protected, 'snapshot')) == 8
    assert len(stage(protected, 'reduce')) == 48
    assert len(stage(protected, 'commit')) == 2
    for commit in stage(protected, 'commit'):
        name = commit.metadata['gradient_bucket']
        size = [139520, 139648][commit.metadata['layer']]
        members = [e for e in protected.events if e.metadata.get('gradient_bucket') == name]
        assert all(e.metadata['bucket_bytes'] == size and e.metadata['bucket_generation'] == 0
                   and e.metadata['communicator'] == ['npu0', 'npu1', 'npu2', 'npu3'] for e in members)
        snapshots = [e for e in members if e.metadata['bucket_stage'] == 'snapshot']
        for event in snapshots:
            buffer, = event.allocs
            assert buffer.size_bytes == size and buffer.category == 'gradient_snapshot'
            assert buffer.pool == event.metadata['rank'] + '.hbm'
            assert event.work == {buffer.pool: 2 * size}
        sends = [e for e in members if e.metadata['bucket_stage'] == 'reduce']
        assert all(e.deps == tuple(s.id for s in snapshots) for e in sends[:4])
        assert commit.deps == tuple(e.id for e in sends[-4:])
        assert not commit.work and not commit.startup_s
        assert commit.releases == tuple(e.allocs[0].id for e in snapshots)
        assert all(not set(e.deps).intersection(commit.deps) for e in protected.events if e != commit)
        assert any(commit.id in e.deps for e in protected.events)

    baseline, saved = simulate(original), simulate(protected)
    assert baseline['status'] == saved['status'] == 'feasible'
    assert baseline['memory_final_bytes'] == saved['memory_final_bytes']
    for resource, used in baseline['resource_work'].items():
        overhead = 2 * (139648 + 139520) if resource.endswith('.hbm') else 0
        assert saved['resource_work'][resource] == pytest.approx(used + overhead)
    assert saved['duration_s'] == pytest.approx(45.206915028e-6)


def test_snapshot_is_live_during_all_gather_alongside_independent_backward_kernels():
    graph = protect_buckets(compile_graph(read_data(EXAMPLE)))
    cut = simulate(graph, stop_at_s=32.3e-6)
    assert cut['status'] == 'interrupted'
    active = [r for r in cut['trace'] if r.get('interrupted')]
    transfers = [r for r in active if r['metadata'].get('bucket_stage') == 'reduce']
    assert len(transfers) == 4
    assert all(r['metadata']['layer'] == 1 and r['metadata']['collective_phase'] == 'all_gather'
               and r['metadata']['round'] == 0 for r in transfers)
    assert sum('backward.m0.l0.npu' in r['id'] and r['id'].endswith('.GQA') for r in active) == 4
    assert not any(r['metadata'].get('phase') == 'optimizer' for r in cut['trace'])
    assert [r['action'] for r in cut['memory_log'] if '.snapshot.' in r['allocation_id']] == ['allocate'] * 4
    assert sum(v for k, v in cut['resource_work'].items() if k.startswith('link:')) == pytest.approx(493456.504)


def test_distinct_physical_dp_groups_and_microbatches_exclude_tp_collectives():
    config = read_data(EXAMPLE)
    config['execution'].update(dp=2, tp=2, rank_order=[0, 2, 1, 3], sync_each_microbatch=True)
    config['workload']['gradient_accumulation'] = 2
    graph = protect_buckets(compile_graph(config))
    commits = stage(graph, 'commit')
    assert len({e.metadata['gradient_bucket'] for e in commits}) == 8
    assert Counter(tuple(e.metadata['communicator']) for e in commits) == {
        ('npu0', 'npu1'): 4, ('npu2', 'npu3'): 4}
    tp = [e for e in graph.events if e.metadata.get('traffic_class') == 'tp']
    assert tp and all('gradient_bucket' not in e.metadata for e in tp)
    assert simulate(graph)['status'] == 'feasible'


def test_fsdp_replica_snapshots_are_post_scatter_shard_sized():
    config = read_data(EXAMPLE)
    config['execution'].update(fsdp=2, overlap_gradient_sync=False)
    graph = protect_buckets(compile_graph(config))
    events = {e.id: e for e in graph.events}
    for event in stage(graph, 'snapshot'):
        assert event.metadata['bucket_bytes'] == [69760, 69824][event.metadata['layer']]
        assert all(events[d].metadata['collective'] == 'reduce_scatter' for d in event.deps)
    assert len(stage(graph, 'commit')) == 4
    assert simulate(graph)['status'] == 'feasible'


@pytest.mark.parametrize('execution', [{'dp': 1, 'tp': 4}, {'dp': 4, 'dp_domain_size': 2}])
def test_tp_only_or_hierarchical_dp_is_not_a_flat_gradient_ring(execution):
    config = read_data(EXAMPLE)
    config['execution'] = execution
    with pytest.raises(ValueError, match='flat DP'):
        protect_buckets(compile_graph(config))


def test_reject_protecting_a_partial_or_already_protected_ring():
    graph = compile_graph(read_data(EXAMPLE))
    with pytest.raises(ValueError, match='already installed'):
        protect_buckets(protect_buckets(graph))
    graph.events.remove(next(e for e in graph.events if e.metadata.get('parallel_axis') == 'dp_replica'))
    with pytest.raises(ValueError, match='Incomplete gradient bucket'):
        protect_buckets(graph)


def test_reject_independent_collective_timer_on_protected_ring():
    config = read_data(EXAMPLE)
    config['hardware']['collective_profiles'] = [dict(
        id='dp', source='synthetic', hardware_name=config['hardware']['name'], duration_s=1e-4,
        collective='all_reduce', semantic='all_reduce', phase='backward', world_size=4, dtype='fp16',
        algorithm='ring', total_payload_bytes=837888, send_payload_bytes=[209472] * 4,
        recv_payload_bytes=[209472] * 4)]
    graph = compile_graph(config)
    assert any(e.id.endswith('.calibration_timer') for e in graph.events)
    with pytest.raises(ValueError, match='collective profile'):
        protect_buckets(graph)
