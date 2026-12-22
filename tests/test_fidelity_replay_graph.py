"""Graph contracts for local rank readiness, partial collectives and work conservation."""
from collections import Counter

import pytest

from supernode_sim.fidelity_replay_graph import GraphSpec, compile_graph


def graph(*ops, **settings):
    return GraphSpec(source={'status': 'assumed'}, operations=list(ops), **settings)


def op(kind, **values):
    return {**dict(kind=kind, name=kind, stream=kind, ranks=[6, 0, 4, 1]), **values}


def test_rank_local_stream_event_and_join_dependencies():
    spec = graph(
        op('compute', name='producer', duration_us=5, hbm_bytes=50),
        op('allgather', after=['producer'], shard_bytes=1, ready_us={'4': 20}),
        op('compute', name='other', duration_us=7),
        op('compute', name='consumer', ranks=[4], duration_us=2, after=['allgather', 'other']),
    )
    assert GraphSpec.model_validate_json(spec.model_dump_json()) == spec
    tasks = compile_graph(spec, {'cards': 8})
    ids = {(t.kind, t.op, t.rank): i for i, t in enumerate(tasks)}
    assert all(all(dep < i for dep in t.deps) for i, t in enumerate(tasks))
    assert len(tasks) == sum(o.node_count(spec.chunk_bytes) for o in spec.operations)
    for rank in spec.operations[0].ranks:
        compute = tasks[ids['compute', 'producer', rank]]
        assert compute.duration_s == pytest.approx(5e-6)
        assert compute.hbm_bytes == 50
        ag = tasks[ids['gate', 'allgather', rank]]
        assert ag.stream_dep is None
        assert ag.deps == (ids['done', 'producer', rank],)
        assert ag.ready_s == pytest.approx(20e-6 if rank == 4 else 0)
        other = tasks[ids['gate', 'other', rank]]
        assert other.stream_dep == ids['done', 'producer', rank]
        assert other.deps == (other.stream_dep,)
    consumer = tasks[ids['gate', 'consumer', 4]]
    assert consumer.stream_dep == ids['done', 'other', 4]
    assert sorted(consumer.deps) == [ids['done', 'allgather', 4], ids['done', 'other', 4]]


@pytest.mark.parametrize('kind,rounds', [('allgather', 3), ('reducescatter', 3), ('allreduce', 6)])
def test_ring_shard_and_round_dependencies_are_chunk_local(kind, rounds):
    spec = graph(op(kind, shard_bytes=10, sl=3), chunk_bytes=4)
    tasks = compile_graph(spec, {'cards': 8})
    sends = {(t.rank, t.chunk, t.round): i for i, t in enumerate(tasks) if t.kind == 'send'}
    gates = {t.rank: i for i, t in enumerate(tasks) if t.kind == 'gate'}
    ranks = spec.operations[0].ranks
    assert len(sends) == rounds * len(ranks) * 3
    for pos, rank in enumerate(ranks):
        sent = [tasks[i] for (r, _, _), i in sends.items() if r == rank]
        assert sum(t.payload_bytes for t in sent) == 10 * rounds
        assert all(t.dst == ranks[(pos + 1) % len(ranks)] and t.sl == 3 for t in sent)
        done = next(t for t in tasks if t.kind == 'done' and t.rank == rank)
        assert set(done.deps) == {i for i in sends.values() if rank in (tasks[i].rank, tasks[i].dst)}
        for t in sent:
            assert t.payload_bytes == (2 if t.chunk == 2 else 4)
            expected = {gates[rank], gates[t.dst]}
            if t.round:
                # Only the local send and receive for this chunk advance its round,
                # including the RS→AG transition in an AllReduce.
                expected.update([sends[rank, t.chunk, t.round - 1],
                                 sends[ranks[pos - 1], t.chunk, t.round - 1]])
            assert set(t.deps) == expected


def test_sparse_alltoallv_local_diagonal_and_idle_rank():
    spec = graph(op('alltoallv', matrix_bytes=[[99, 0, 0, 0], [5, 2, 0, 0],
                                               [0, 0, 3, 0], [1, 3, 0, 0]]),
                 chunk_bytes=3, max_nodes=12)
    tasks = compile_graph(spec, {'cards': 10**12})
    assert len(tasks) == 12
    traffic = Counter()
    gates = {t.rank: i for i, t in enumerate(tasks) if t.kind == 'gate'}
    for t in tasks:
        if t.kind == 'send':
            traffic[t.rank, t.dst] += t.payload_bytes
            assert 0 < t.payload_bytes <= 3
            assert t.deps == (gates[t.rank], gates[t.dst])
    assert traffic == {(0, 6): 5, (1, 6): 1, (1, 0): 3}
    idle = next(t for t in tasks if t.kind == 'done' and t.rank == 4)
    assert idle.deps == (gates[4],)


def test_family_fraction_preserves_probed_hbm_bytes():
    spec = graph(op('compute', ranks=[0], family='causal_attention', fraction=.125))
    case = dict(cards=8, operator_service_s={'causal_attention': .002},
                operator_work_per_rank={'causal_attention': {'hbm_bytes': 4e9}})
    compute = compile_graph(spec, case)[1]
    assert compute.duration_s == pytest.approx(.00025)
    assert compute.hbm_bytes == 5e8


@pytest.mark.parametrize('bad', [
    op('compute', duration_us=10, ranks=[1, 1]),
    op('compute', duration_us='5'),
    op('compute', duration_us=10, ready_us={1: True}),
    op('compute', duration_us=10, ready_us={1: 2, '1': 3}),
    op('compute', duration_us=10, ready_us={3: 1}),
    op('compute', hbm_bytes=5),
    op('compute', family='adam', fraction=1, hbm_bytes=1),
    op('compute', family='routed_experts', fraction=1.2),
    op('compute', family='causal_attention'),
    op('compute', duration_us=1, fraction=.2),
    op('allgather', shard_bytes=True),
    op('allgather', shard_bytes=3, ranks=[0]),
    op('allreduce', shard_bytes=10, fraction=.3),
    op('reducescatter', shard_bytes=1, matrix_bytes=[[1]]),
    op('alltoallv', ranks=[1, 0], matrix_bytes=[[0, -1], [1, 0]]),
    op('alltoallv', matrix_bytes=[[0, 1], [1, 0]]),
])
def test_invalid_operations_fail_before_replay(bad):
    with pytest.raises(ValueError):
        graph(bad)


def test_dag_and_fleet_checks():
    first = op('compute', name='local', ranks=[0, 1], duration_us=1)
    with pytest.raises(ValueError, match='Duplicate'):
        graph(first, first)
    with pytest.raises(ValueError, match='earlier'):
        graph(op('allgather', ranks=[0, 1], after=['local'], shard_bytes=1), first)
    with pytest.raises(ValueError, match='every local rank'):
        graph(first, op('allgather', after=['local'], shard_bytes=1))
    with pytest.raises(ValueError, match='fleet'):
        compile_graph(graph(first), {'cards': 1})


def test_node_budget_checked_before_message_expansion():
    with pytest.raises(ValueError, match='max_nodes'):
        graph(op('alltoallv', ranks=[0, 1], matrix_bytes=[[0, 10**18], [0, 0]]), chunk_bytes=1)
    with pytest.raises(ValueError, match='max_nodes'):
        graph(op('allreduce', shard_bytes=10**18), chunk_bytes=1)
    # Four gates, four done, 4 x 3 x 2 x 3 sends.
    spec = graph(op('allreduce', shard_bytes=10), chunk_bytes=4, max_nodes=80)
    assert len(compile_graph(spec, {'cards': 8})) == 80
    with pytest.raises(ValueError, match='max_nodes'):
        compile_graph(spec.model_copy(update={'chunk_bytes': 1}), {'cards': 8})
    with pytest.raises(ValueError, match='max_nodes'):
        graph(op('allreduce', shard_bytes=10), chunk_bytes=4, max_nodes=79)
