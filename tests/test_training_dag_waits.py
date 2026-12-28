"""Protect the distinction between zero, uncovered and overlapping waits."""

from pathlib import Path
import runpy

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "skills/supernode-modeling/scripts/summarize_training_waits.py"
summarize = runpy.run_path(str(SCRIPT))["summarize"]


def collect(name, mode, n, lag):
    return dict(
        op=name,
        group="dp",
        kind="allreduce",
        window="",
        mode=mode,
        physical_ranks="8",
        primary_classes="1" if mode == "one_class" else "2",
        calls=str(n),
        rank_wait_s=str(lag),
    )


def item(idx, name, first, start, last):
    shared = dict(cohort=f"{idx}@0", op=name, group="dp", node=str(idx), bucket="1", phase="B3", layer="7")
    event = dict(
        **shared,
        kind="hccl",
        collective="allreduce",
        calls="1",
        window="",
        start_s=str(start),
        body_start_s=str(last),
        end_s=str(last + 1),
        rendezvous_wait_s=str(last - start),
    )
    arrivals = dict(
        **shared,
        classes="2",
        physical_ranks="8",
        first_s=str(first),
        last_s=str(last),
        arrival_span_s=str(last - first),
        last_arrival_class="2",
        witness_rank="6",
    )
    return event, arrivals


def test_join_measures_bucket_quantiles_and_deduplicates_overlapping_waits():
    coverage = [collect("a", "rendezvous", 2, 2), collect("b", "rendezvous", 1, 3)]
    events, arrivals = map(list, zip(item(0, "a", 0, 1, 3), item(1, "b", 1, 2, 5), item(2, "a", 7, 8, 8)))
    events.extend(
        [dict(kind="compute", start_s="0", end_s="1.5"), dict(kind="ep", start_s="1.3", end_s="2.5")]
    )
    # A disjoint group for the same bucket does not enter primary statistics.
    arrivals.append(dict(arrivals[0], cohort="0@3", witness_rank="7"))
    result = summarize(coverage, reversed(arrivals), events)
    assert result["samples"] == 3
    assert result["wait_union_ms"] == 4000
    assert result["exposed_wait_ms"] == 2500
    a, b = result["operations"]
    assert a["positive"] == 1 and a["wait_p50_us"] == 1e6 and a["span_p50_us"] == 2e6
    assert a["wait_p95_us"] == pytest.approx(1.9e6)
    assert a["wait_union_ms"] == 2000 and a["exposed_wait_ms"] == 500
    assert a["peak_node"] == 0 and a["peak_bucket"] == 1 and a["witness_rank"] == 6
    assert b["exposed_wait_ms"] == 2500


def test_zero_wait_requires_distinct_modeled_members():
    event, arrivals = item(1, "a", 0, 0, 0)
    a = summarize([collect("a", "rendezvous", 1, 0)], [arrivals], [event])["operations"][0]
    assert a["wait_p95_us"] == 0 and a["witness_rank"] is None
    result = summarize(
        [collect("a", "one_class", 1, "")], [dict(arrivals, classes="1", arrival_span_s="")], [event]
    )
    assert result["wait_union_ms"] is None
    row = result["operations"][0]
    assert row["samples"] == 0 and row["wait_p95_us"] is None


@pytest.mark.parametrize(
    "damage",
    [
        {"node": "9"},
        {"bucket": "0"},
        {"arrival_span_s": "0"},
        {"classes": "1"},
        {"classes": "10"},
        {"witness_rank": ""},
        {"first_s": "3"},
    ],
)
def test_reject_mismatched_or_incomplete_cohort(damage):
    event, arrivals = item(1, "a", 1, 2, 3)
    with pytest.raises(ValueError):
        summarize([collect("a", "rendezvous", 1, 1)], [dict(arrivals, **damage)], [event])


def test_reject_missing_group_record():
    event, arrivals = item(1, "a", 1, 2, 3)
    with pytest.raises(ValueError, match="duplicate"):
        summarize([collect("a", "rendezvous", 1, 1)], [arrivals, arrivals], [event])
    with pytest.raises(ValueError, match="Unmatched"):
        summarize([collect("a", "rendezvous", 1, 1)], [], [event])
