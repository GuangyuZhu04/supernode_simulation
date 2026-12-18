"""Count communication groups and distinct peers using active slot IDs."""
from pathlib import Path

import pytest

from supernode_sim.analysis import compile_graph
from supernode_sim.config import load_config
from supernode_sim.control_groups import CommunicationGroups
from supernode_sim.core import Event, Graph


def native(name, *, track_transports=False):
    path = Path(__file__).parents[1] / 'examples' / f'training_reliability_{name}.yaml'
    config = load_config(path)
    return CommunicationGroups.from_graph(compile_graph(config), config.hardware.npu_count,
                                          track_transports=track_transports)


def test_graph_uses_physical_rank_order_and_counts_each_group_once():
    # TP groups (0,2) and (1,3), DP groups (0,1) and (2,3).
    groups = native('operators')
    assert groups.source == 'graph'
    assert groups.histogram() == {2: 4}
    assert groups.histogram([2]) == {2: 2}
    assert groups.histogram([0, 2]) == {2: 3}
    assert groups.histogram([0, 3]) == {2: 4}
    assert groups.participants([2]) == 3
    assert groups.participants([0, 2]) == 4


def test_hccl_tracks_only_affected_physical_links_in_the_training_graph():
    groups = native('operators', track_transports=True)
    assert groups.hccl_scope() == dict(world_size=4, subcomm_count=4, max_subcomms=2,
                                       transport_pairs=4, max_peers=2, recovering_ranks=4)
    assert groups.hccl_scope(iter([0, 2, 0])) == dict(world_size=4, subcomm_count=3, max_subcomms=2,
                                                      transport_pairs=3, max_peers=2, recovering_ranks=2)
    with pytest.raises(ValueError, match='track_transports'):
        native('operators').hccl_scope()


def test_hccl_deduplicates_reversed_transfers_within_each_ordered_domain():
    world = ['npu0', 'npu1', 'npu2', 'npu3']
    second = world[::-1]
    events = [Event(str(i), metadata=dict(communicator=group, src=world[src], dst=world[dst]))
              for i, (group, src, dst) in enumerate([
                  (world, 0, 1), (world, 1, 0), (world, 0, 1), (world, 2, 1),
                  (second, 0, 1), (world[:2], 0, 1), (world, 3, 3)])]
    events += [Event('empty', metadata=dict(communicator=world, src='npu0', dst='npu3', payload_bytes=0)),
               Event('join', metadata=dict(communicator=world)),
               Event('p2p', metadata=dict(src='npu0', dst='npu3'))]
    groups = CommunicationGroups.from_graph(Graph(events=events), 4, track_transports=True)
    assert groups.hccl_scope() == dict(world_size=4, subcomm_count=2, max_subcomms=2,
                                       transport_pairs=4, max_peers=4, recovering_ranks=4)
    assert groups.hccl_scope([0, 3]) == dict(world_size=4, subcomm_count=2, max_subcomms=2,
                                             transport_pairs=3, max_peers=3, recovering_ranks=2)
    assert groups.hccl_scope([3]) == dict(world_size=4, subcomm_count=1, max_subcomms=1,
                                          transport_pairs=0, max_peers=0, recovering_ranks=1)
    assert groups.hccl_scope([]) == dict(world_size=4, subcomm_count=0, max_subcomms=0,
                                         transport_pairs=0, max_peers=0, recovering_ranks=0)


def test_hccl_contiguous_rings_share_recovering_edges_but_not_domains():
    groups = CommunicationGroups.from_sizes([2, 4, 4, 8], 8)
    assert groups.hccl_scope() == groups.hccl_scope(range(8)) == dict(
        world_size=8, subcomm_count=8, max_subcomms=3, transport_pairs=28, max_peers=7, recovering_ranks=8)
    # 0 and 3 are neighbors only in the repeated four-slot rings.
    assert groups.hccl_scope([0, 3]) == dict(world_size=8, subcomm_count=4, max_subcomms=3,
                                             transport_pairs=12, max_peers=7, recovering_ranks=2)
    assert groups.hccl_scope([3, 4])['transport_pairs'] == 13
    assert groups.hccl_scope([])['max_peers'] == 0
    assert CommunicationGroups.from_sizes([], 1).hccl_scope() == dict(
        world_size=1, subcomm_count=0, max_subcomms=0, transport_pairs=0, max_peers=0, recovering_ranks=1)
    world = CommunicationGroups.from_sizes([], 10**9)
    assert world.hccl_scope()['transport_pairs'] == 10**9
    assert world.hccl_scope([0, 10**9 - 1])['transport_pairs'] == 3


def test_hsdp_and_expert_meshes_preserve_different_orders_of_the_same_peers():
    groups = native('hsdp_peer')
    # [4,5,6,7] and [5,4,7,6] specify different orderings.
    assert groups.histogram() == {2: 12, 4: 3}
    assert groups.histogram([0]) == {2: 3, 4: 1}
    assert groups.histogram([4]) == {2: 3, 4: 2}
    assert groups.participants([0]) == groups.participants([4]) == 6


def test_missing_collectives_do_not_create_a_world_group():
    graph = Graph(events=[Event('copy', metadata={'src': 'npu0', 'dst': 'npu1'}),
                          Event('singleton', metadata={'communicator': ['npu1']})])
    groups = CommunicationGroups.from_graph(graph, 4)
    assert groups.source == 'graph' and groups.histogram() == {}
    assert groups.histogram([1]) == {}
    assert groups.participants([1, 1, 2]) == 2
    assert groups.participants(None) == 4


def test_contiguous_families_can_have_partial_overlap_and_repeated_sizes():
    groups = CommunicationGroups.from_sizes([1, 4, 6, 4], 24)
    assert groups.source == 'contiguous'
    assert groups.histogram() == {4: 12, 6: 4}
    # Slot 5 touches [4,8) and [0,6). Slot 13 touches [12,16) and [12,18).
    assert groups.histogram(iter([5, 13, 5])) == {4: 4, 6: 2}
    assert groups.participants([5, 13, 5]) == 14
    assert groups.histogram([4, 5]) == {4: 2, 6: 1}
    assert groups.participants([4, 5]) == 8
    assert groups.histogram([]) == {} and groups.participants([]) == 0


def test_large_studies_and_singletons():
    world = CommunicationGroups.from_sizes([], 200_000)
    assert world.source == 'world'
    assert world.histogram([199_999]) == world.histogram() == {200_000: 1}
    assert world.participants([0]) == 200_000 and world.participants([]) == 0
    groups = CommunicationGroups.from_sizes([8, 64, 10_000], 200_000)
    assert groups.histogram([0, 1, 199_999]) == {8: 2, 64: 2, 10_000: 2}
    assert groups.participants([0, 1, 199_999]) == 20_000
    assert CommunicationGroups.from_sizes([], 1).histogram() == {}
    assert CommunicationGroups.from_sizes([1], 4).participants([1, 2]) == 2


@pytest.mark.parametrize('size', [0, -1, 2.5, 3, 8, True])
def test_invalid_group_sizes(size):
    with pytest.raises(ValueError, match='dividing'):
        CommunicationGroups.from_sizes([size], 4)


@pytest.mark.parametrize('ranks', [['npu0', 'npu0'], ['npu0', 'npu4'], ['cpu0', 'npu0']])
def test_invalid_native_group(ranks):
    with pytest.raises(ValueError):
        CommunicationGroups.from_graph(Graph(events=[Event('bad', metadata={'communicator': ranks})]), 4)


@pytest.mark.parametrize('slot', [-1, 4])
def test_group_queries_require_active_slots(slot):
    groups = CommunicationGroups.from_sizes([], 4)
    with pytest.raises(ValueError):
        groups.histogram([slot])
    with pytest.raises(ValueError):
        groups.participants([slot])
    with pytest.raises(ValueError):
        groups.hccl_scope([slot])
