"""A physical reroute must remain one logical send to the operator scheduler."""
from copy import deepcopy
from dataclasses import replace

import pytest

from supernode_sim.core import Allocation, Event, Graph, Resource
from supernode_sim.engine import simulate
from supernode_sim.route_schedule import RouteWindow


def transfer_graph():
    send = Event('a', work={'main': 100}, slots=('tx',),
                 allocs=(Allocation('buffer', 'hbm', 100, 'communication_buffer'),),
                 releases=('buffer',),
                 metadata={'payload_bytes': 100, 'physical_bytes': 100,
                           'physical_bytes_by_domain': {'SO': 100}, 'path': ['main']})
    graph = Graph(resources={'main': Resource('main', 10, 'byte/s'), 'backup': Resource('backup', 10, 'byte/s'),
                             'compute': Resource('compute', 1, 'FLOP/s')},
                  memory_caps={'hbm': 100}, events=[
                      send, Event('b', work={'main': 10}, slots=('tx',)),
                      Event('consumer', deps=('a',), work={'compute': 1})])
    alt = replace(send, work={'backup': 100}, startup_s=1,
                  metadata={**send.metadata, 'path': ['backup']})
    return graph, RouteWindow('cut', 3., 5., 50., 20, {'a': alt})


def test_reroute_holds_slot_buffer_and_successors_until_all_chunks_arrive():
    graph, window = transfer_graph()
    before = deepcopy(graph)
    result = simulate(graph, reroutes=(window,))
    assert graph == before
    assert result['status'] == 'feasible'
    assert result['completed_events'] == result['total_events'] == 3
    # At 3 seconds: 30 sent, 20 confirmed. Wait 2, startup 1, send 80 in 8 s.
    first, retry, blocked, consumer = result['trace']
    assert first['id'] == retry['id'] == 'a'
    assert first['work'] == pytest.approx({'main': 30}) and retry['work'] == pytest.approx({'backup': 80})
    assert len(first['allocations']) == 1 and first['releases'] == []
    assert retry['allocations'] == [] and retry['releases'] == ['buffer']
    assert retry['end_s'] == blocked['start_s'] == consumer['start_s'] == 14
    assert [(r['action'], r['time_s']) for r in result['memory_log']] == [('allocate', 0), ('release', 14)]
    assert result['resource_work'] == pytest.approx({'main': 40, 'backup': 80, 'compute': 1})
    assert simulate(graph)['duration_s'] == 11


def test_timed_backup_bandwidth_is_used_even_if_no_primary_event_needs_it():
    graph, window = transfer_graph()
    graph.resources['backup'].capacity_schedule = ((7., 5.),)
    # At 7 seconds the first 10 B on the new path have arrived. The 70 B
    # still due now take 14 seconds, followed by the one-second consumer.
    assert simulate(graph, reroutes=(window,))['duration_s'] == pytest.approx(22.)
    prefix = simulate(graph, reroutes=(window,), stop_at_s=9.)
    assert prefix['status'] == 'interrupted' and prefix['completed_events'] == 0
    assert len(prefix['trace']) == 2
    assert prefix['trace'][1]['work']['backup'] == pytest.approx(20.)
    assert prefix['memory_final_bytes']['hbm'] == 100
    assert prefix['resource_work']['compute'] == 0
