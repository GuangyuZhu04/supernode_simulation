from copy import deepcopy

import pytest

from supernode_sim.core import Allocation, Event, Graph, Resource
from supernode_sim.engine import simulate


def test_cut_integrates_shared_service_across_rate_and_contention_changes():
    graph = Graph(resources={
        "link": Resource("link", 8, "byte/s", capacity_schedule=((1, 4), (3, 12))),
        "hbm": Resource("hbm", 100, "byte/s"),
    }, events=[
        Event("long", work={"link": 24, "hbm": 48}, metadata={"payload_bytes": 24}),
        Event("short", work={"link": 6}),
        Event("next", deps=("long",), work={"link": 1}),
    ])
    original = deepcopy(graph)
    prefix = simulate(graph, stop_at_s=3.5)
    # Each sender gets 4 + 2 bytes by t=2. Only the long flow then gets 4 + 6.
    assert prefix["status"] == "interrupted"
    assert prefix["duration_s"] == 3.5
    assert prefix["completed_events"] == 1
    assert prefix["total_events"] == 3
    long, short = prefix["trace"]
    assert short["id"] == "short" and short["end_s"] == pytest.approx(2)
    assert long["interrupted"] and long["progress"] == pytest.approx(16 / 24)
    assert long["work"] == pytest.approx({"link": 16, "hbm": 32})
    assert long["metadata"]["payload_bytes"] == 24
    assert prefix["resource_work"] == pytest.approx({"link": 22, "hbm": 32})
    assert prefix["resource_busy_s"] == pytest.approx({"link": 3.5, "hbm": 3.5})
    assert prefix["resources"]["link"]["utilization"] == pytest.approx(1)
    compact = simulate(graph, stop_at_s=3.5, retain_event_payload=False)
    assert compact["resources"] == prefix["resources"]
    assert compact["trace"][0]["progress"] == long["progress"]
    assert all("work" not in row for row in compact["trace"])
    assert graph == original
    full = simulate(graph)
    assert simulate(graph, stop_at_s=full["duration_s"]) == full


@pytest.mark.parametrize("cut,startup,done", [(1, 1, 0), (2, 2, 0), (2.5, 2, 5)])
def test_cut_during_startup_or_compute_keeps_live_memory(cut, startup, done):
    graph = Graph(resources={"npu": Resource("npu", 10, "FLOP/s")}, memory_caps={"mem": 16},
                  events=[Event("a", work={"npu": 20}, startup_s=2, slots=("stream",),
                                allocs=(Allocation("scratch", "mem", 12),), releases=("scratch",)),
                          Event("b", work={"npu": 10}, slots=("stream",))])
    result = simulate(graph, stop_at_s=cut)
    row, = result["trace"]
    assert result["status"] == "interrupted"
    assert row["id"] == "a" and row["end_s"] == row["duration_s"] == cut
    assert row["startup_s"] == startup
    assert row["progress"] == done / 20
    assert row["work"]["npu"] == result["resource_work"]["npu"] == done
    assert result["resource_busy_s"]["npu"] == cut - startup
    assert row["releases"] == []
    assert result["memory_final_bytes"] == {"mem": 12}
    assert [entry["action"] for entry in result["memory_log"]] == ["allocate"]


def test_cut_at_commit_drains_markers_without_starting_the_next_step():
    graph = Graph(resources={"npu": Resource("npu", 10, "FLOP/s")}, memory_caps={"mem": 16},
                  events=[Event("start"), Event("a", deps=("start",), work={"npu": 10}),
                          Event("commit", deps=("a",)), Event("end", deps=("commit",)),
                          Event("b", deps=("end",), startup_s=1, allocs=(Allocation("b", "mem", 4),))])
    start = simulate(graph, stop_at_s=0)
    assert start["status"] == "interrupted"
    assert [row["id"] for row in start["trace"]] == ["start"]
    cut = simulate(graph, stop_at_s=1)
    assert cut["status"] == "interrupted"
    assert cut["completed_events"] == len(cut["trace"]) == 4
    assert cut["memory_log"] == []
    assert simulate(graph, stop_at_s=2) == simulate(graph, stop_at_s=3) == simulate(graph)
    assert simulate(Graph(events=[Event("marker")]), stop_at_s=0)["status"] == "feasible"
    assert simulate(Graph(), stop_at_s=0)["status"] == "feasible"


def test_cut_honors_both_tiny_progress_and_tiny_residual():
    graph = Graph(resources={"link": Resource("link", 1, "byte/s")}, events=[Event("a", work={"link": 1})])
    for cut in (2**-60, 1 - 2**-36):
        prefix = simulate(graph, stop_at_s=cut)
        assert prefix["status"] == "interrupted"
        assert prefix["trace"][0]["progress"] == prefix["trace"][0]["work"]["link"] == cut


@pytest.mark.parametrize("stop", [-1, float("inf"), float("nan"), True, "1"])
def test_invalid_stop_time(stop):
    result = simulate(Graph(), stop_at_s=stop)
    assert result["status"] == "error"
    assert result["diagnostics"][0]["code"] == "invalid_stop_at_s"
