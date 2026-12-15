"""Count communication groups and distinct peers using active slot IDs."""
from pathlib import Path

import pytest

from supernode_sim.analysis import compile_graph
from supernode_sim.config import load_config
from supernode_sim.control_groups import CommunicationGroups
from supernode_sim.core import Event, Graph


def native(name):
    path = Path(__file__).parents[1] / 'examples' / f'training_reliability_{name}.yaml'
    config = load_config(path)
    return CommunicationGroups.from_graph(compile_graph(config), config.hardware.npu_count)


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
