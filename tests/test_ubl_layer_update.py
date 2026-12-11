"""Causality, exposure and resource ledgers of the one-layer-lag update."""
import pytest

from scripts.run_ubl_rail_study import REFERENCE, make_runner
from supernode_sim.case_studies.weak_scaling.ubl_layer_update import _layer_buckets
from supernode_sim.case_studies.weak_scaling.ubl_rails import grouped_scale_out


def test_layer_bucketing_preserves_gradient_bytes_and_counts_startups():
    sample = dict(calls=1, sent_bytes=150., su_bytes=70., so_bytes=80., su_startup_s=0., so_startup_s=.5,
                  startup_s=.5, phases=2)
    traffic = {"dp_outer_ar_dense": sample, "fsdp_rs_expert": {**sample, "calls": 3}}
    out, extra = _layer_buckets(traffic, 3)
    assert out["dp_outer_ar_dense"] == {**sample, "calls": 3, "so_startup_s": 1.5, "startup_s": 1.5}
    assert out["fsdp_rs_expert"] == traffic["fsdp_rs_expert"]
    assert traffic["dp_outer_ar_dense"]["calls"] == 1 and extra == 1.


def run_candidate(*, layerwise, cards=102400, layers=61, overlap=True, so_fraction=1., bucket_index=0, local=4096):
    archive, runner = make_runner(None, grouped_scale_out(), layerwise_update=layerwise, phase_consistent=True)
    p = archive.Point(model="10T", target=cards, su=128)
    hw, assumptions, model, settings = runner.settings(p)
    model = model.model_copy(update={"layers": layers})
    hw = hw.model_copy(update={"so_Bps": hw.so_Bps * so_fraction})
    settings["allow_comm_overlap"] = overlap
    work = runner.ds.buckets[bucket_index].workload(local, cards)
    return archive.performance_model.evaluate(
        model, hw, assumptions, runner.study.schedules["tiled_prefetch1"], work,
        cards=cards, hsdp=2048, su=128, impaired_so_fraction=.75, **settings)


requires_archive = pytest.mark.skipif(not (REFERENCE / "reproduce.py").is_file(),
                                      reason="requires the December 8 UBL inputs")


@requires_archive
@pytest.mark.parametrize("cards", [8192, 102400])
def test_layerwise_dependency_windows_and_ledgers(cards):
    row = run_candidate(layerwise=True, cards=cards)
    ref = run_candidate(layerwise=False, cards=cards)
    assert row["status"] == "feasible"
    for key in ("operator_resources", "hbm_components_bytes", "su_sent_bytes", "so_sent_bytes",
                "training_flops_per_step", "su_transfer_s", "so_transfer_s"):
        assert row[key] == ref[key]
    assert row["step_time_s"] == pytest.approx(ref["step_time_s"] + row["dp_extra_startup_s"]
                                               - row["gradient_comm_hidden_s"] - row["optimizer_hidden_s"])
    assert row["raw_service_sum_s"] - row["total_overlap_s"] == pytest.approx(row["step_time_s"])
    assert sum(row[k] for k in ("compute_only_s", "hbm_only_s", "compute_hbm_overlap_s",
                                "ddr_transfer_s", "su_exposed_s", "so_exposed_s")) == pytest.approx(row["step_time_s"])
    assert sum(v["exposed_s"] for v in row["traffic_by_axis"].values()) == pytest.approx(row["comm_exposed_s"])
    assert row["comm_service_s"] == pytest.approx(row["comm_exposed_s"] + row["comm_hidden_s"])
    assert sum(row["overlap_s"].values()) == pytest.approx(row["comm_hidden_s"])
    assert row["optimizer_hidden_s"] > 0
    assert row["phase_schedule"] == ref["phase_schedule"]

    trace = row["layer_update_trace"]
    assert [rec["layer"] for rec in trace] == list(reversed(range(61)))
    assert trace[-1]["update_drained_s"] == pytest.approx(row["step_time_s"])
    assert trace[-1]["gradient_comm_hidden_s"] == trace[-1]["optimizer_hidden_s"] == 0.
    for rec in trace:
        assert rec["gradient_ready_s"] <= rec["sync_start_s"] < rec["sync_end_s"]
        assert rec["sync_end_s"] <= rec["adam_start_s"] <= rec["update_done_s"]
        assert rec["update_done_s"]-rec["adam_start_s"] == pytest.approx(row["optimizer_service_s"]/61)
        assert sum(b-a for a,b in rec["backward_compute_intervals_s"]) == pytest.approx(
            .5 * (row["compute_service_s"]-row["optimizer_service_s"]) / 61)
    for prev, current in zip(trace, trace[1:]):
        def during(start, end):
            return sum(max(0., min(end,b)-max(start,a)) for a,b in current["backward_compute_intervals_s"])
        assert during(prev["sync_start_s"], prev["sync_end_s"]) == pytest.approx(prev["gradient_comm_hidden_s"])
        assert during(prev["adam_start_s"], prev["update_done_s"]) == pytest.approx(prev["optimizer_hidden_s"])
        assert prev["update_drained_s"] <= current["gradient_ready_s"]
        for start, end in current["backward_foreground_network_intervals_s"]:
            assert start >= prev["sync_end_s"]
            assert during(start, end) == pytest.approx(end - start)
    degraded = run_candidate(layerwise=True, cards=cards, so_fraction=.75)
    assert row["degraded_step_time_s"] == pytest.approx(degraded["step_time_s"])


@requires_archive
@pytest.mark.parametrize("layers,overlap", [(1, True), (61, False)])
def test_no_successor_or_disabled_overlap(layers, overlap):
    row = run_candidate(layerwise=True, layers=layers, overlap=overlap)
    ref = run_candidate(layerwise=False, layers=layers, overlap=overlap)
    assert row["gradient_comm_hidden_s"] == row["optimizer_hidden_s"] == 0.
    assert row["step_time_s"] == pytest.approx(ref["step_time_s"] + row["dp_extra_startup_s"])
    assert row["dp_extra_startup_s"] == 0 if layers == 1 else row["dp_extra_startup_s"] > 0


@requires_archive
def test_first_gradient_waits_for_actual_forward_replay_and_backward_traffic():
    # The old aggregate allocation put this 1Mi gradient on the timeline
    # before even the full forward pass's serialized network work could finish.
    row = run_candidate(layerwise=True, bucket_index=1, local=8192)
    service = row["comm_service_by_collective_s"]
    cp, ep = service["cp_kv_and_dkv"], service["ep_dispatch_combine"]
    ag = sum(v for k, v in service.items() if k.startswith("fsdp_ag_"))
    phases = row["phase_schedule"]
    assert phases["forward"]["foreground_service_s"] == pytest.approx(cp / 4 + ep / 3 + ag / 2)
    for phase in phases.values():
        assert phase["duration_s"] >= phase["foreground_service_s"] - 1e-10
        assert phase["foreground_hidden_s"] <= phase["compute_s"] + 1e-10
    assert sum(p["foreground_service_s"] for p in phases.values()) == pytest.approx(cp + ep + ag)
    first = row["layer_update_trace"][0]
    cold_layer_traffic = (.75 * cp + 2 * ep / 3 + ag / 2) / row["gradient_bucket_count"]
    assert first["gradient_ready_s"] >= phases["forward"]["duration_s"] + cold_layer_traffic - 1e-10
    for name in ("compute_raw_s", "hbm_raw_s"):
        assert row["step_time_s"] >= row[name]
