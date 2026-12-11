from types import SimpleNamespace
import sys

import pytest

from scripts.run_ubl_rail_study import REFERENCE, evaluate_point, make_runner
from supernode_sim.case_studies.weak_scaling.inputs import Bucket
from supernode_sim.case_studies.weak_scaling.ubl_group_timing import group_bandwidths, group_traffic
from supernode_sim.case_studies.weak_scaling.ubl_rails import (
    balanced_scale_out, byte_rail_scale_out, grouped_scale_out, switch_rail_scale_out,
)
from supernode_sim.topology import Topology


@pytest.mark.parametrize("cards, nominal_su, topology, cp, feasible", [
    (8192, 1024, "ubl", 512, True),
    (16384, 1024, "ubl", 512, True),
    (102400, 1024, "ubl", 128, True),
    (102400, 1024, "ubl", 256, False),
    (204800, 1024, "ubl", 512, False),
    (204800, 1024, "expanded_su", 512, True),
    (204800, 256, "expanded_su", 512, False),
])
def test_timing_requires_reachable_reference_placement(cards, nominal_su, topology, cp, feasible):
    bucket = Bucket(name="1Mi", sequence_length=1048576)
    point = SimpleNamespace(target=cards, su=nominal_su, model="10T", hardware="950DT", variant="wired")

    def time_placement(*args, **kwargs):
        assert feasible, "an unreachable collective was submitted for timing"
        return {"status": "feasible", "step_time_s": 10.0}

    hardware = SimpleNamespace(so_Bps=40e9, su_Bps=320e9)
    runner = SimpleNamespace(module={"ubl": 128}, ds=SimpleNamespace(max_documents_per_step=4096),
                             group_rates_for=lambda n: group_bandwidths(balanced_scale_out(), cards=n),
                             settings=lambda p: (hardware, None, None, {"topology": topology}),
                             point=time_placement)
    result = evaluate_point(runner, point, bucket, bucket.sequence_length // cp)
    assert result["rail_count"] == (8 if cards <= 16384 else 16)
    if feasible:
        assert result["step_time_s"] == 10.0
    else:
        assert result["status"] == "infeasible"
        assert result["blocked_collective"] == "cp_kv_and_dkv"
        assert "step_time_s" not in result


def test_group_fraction_and_startup_follow_physical_group_not_module():
    rates = group_bandwidths(grouped_scale_out())
    assert rates["so_links_per_card"] == 8
    assert rates["card_so_ports_per_attachment"] == 4
    assert rates["so_line_effective_Bps"] == rates["group_rail_effective_Bps"] == 40e9
    assert rates["card_lines_nominal_Bps"] == 400e9 and rates["card_lines_effective_Bps"] == 320e9
    assert rates["effective_so_Bps"] == rates["leaf_down_port_effective_Bps"] == 80e9
    assert rates["cross_group_effective_Bps_per_card"] == 0.625e9
    common = dict(stride=128, so_bytes=150., sent_bytes=150., su_bytes=0.,
                  startup_s=5e-6, so_startup_s=5e-6, su_startup_s=0.)
    rows = {"within": dict(common, group=8), "mixed": dict(common, group=16)}
    group_traffic(rows, cards=102400, su=128, rates=rates, rtt_us=2, so_rtt_us=5)
    assert rows["within"]["cross_group_so_bytes"] == 0
    assert rows["within"]["so_startup_s"] == 2.5e-6
    assert rows["mixed"]["cross_group_so_bytes"] == pytest.approx(80)
    assert rows["mixed"]["within_group_so_bytes"] == pytest.approx(70)
    assert rows["mixed"]["so_startup_s"] == 5e-6


def test_legacy_group_timing_uses_native_slot_and_uplink_overrides():
    so = dict(rail_count=16, rail_connectivity="same_number", bandwidth_Bps=10e9, injection_Bps=50e9,
              host_injection_Bps=50e9, efficiency=.8, uplink_Bps=5e9, group_clos={})
    rates = group_bandwidths(so)
    topology = Topology(dict(npu_count=2048, su_size=128, npus_per_host=16, topology="rail_clos",
                             scale_out=so), {})
    edges = [topology.links[e] for e in topology.path("npu0", "npu1024")]
    assert rates["slot_effective_Bps"] == edges[0]["bandwidth_Bps"] == 8e9
    assert rates["group_rail_effective_Bps"] == edges[1]["bandwidth_Bps"] == 4e9
    assert rates["effective_so_Bps"] == 8e9 / 16
    assert rates["cross_group_effective_Bps_per_card"] == 4e9 / 64


def test_pc16_native_and_representative_access_share_the_dedicated_port_rate():
    so = grouped_scale_out()
    rates = group_bandwidths(so)
    topology = Topology(dict(npu_count=2048, su_size=128, npus_per_host=16, topology="rail_clos",
                             scale_out=so), {})
    local = [topology.links[e] for e in topology.path("npu0", "npu128")]
    remote = [topology.links[e] for e in topology.path("npu0", "npu1024")]
    assert len(local) == 2 and len(remote) == 4
    assert local[0]["bandwidth_Bps"] == rates["effective_so_Bps"] == 80e9
    assert remote[1]["bandwidth_Bps"] == 64 * rates["cross_group_effective_Bps_per_card"] == 40e9


@pytest.mark.skipif(not (REFERENCE / "reproduce.py").is_file(), reason="requires the December 8 UBL study")
def test_complete_grouped_schedule_replays_shared_so_and_hsdp_faults():
    prior_path = sys.path.copy()
    archive, runner = make_runner(None, grouped_scale_out())
    assert sys.path == prior_path
    runner.study = runner.study.model_copy(update={"schedules": {"serial": runner.study.schedules["serial"]}})
    point = archive.Point(model="10T", target=102400, su=128, variant="wired")
    row = evaluate_point(runner, point, runner.ds.buckets[0], 4096)
    assert row["status"] == "feasible"
    assert {candidate["hsdp"] for candidate in row["by_domain"] if candidate["status"] == "feasible"} == {2048, 4096}
    assert row["so_efficiency"] == 0.8
    assert sum(x["so_bytes"] for x in row["comm_by_collective"].values()) == pytest.approx(row["so_sent_bytes"])
    transfers = []
    for name, entry in row["comm_by_collective"].items():
        transfer = max(entry["so_bytes"] / 80e9, entry["cross_group_so_bytes"] / 0.625e9)
        transfers.append(transfer)
        std_su = entry["su_bytes"] / row["effective_su_Bps"]
        assert row["comm_service_by_collective_s"][name] == pytest.approx(std_su + transfer + entry["startup_s"])
    assert row["so_transfer_s"] == pytest.approx(sum(transfers))
    fault_delta = sum(transfers) * (1 / row["impaired_so_fraction"] - 1)
    assert row["degraded_step_time_s"] - row["step_time_s"] == pytest.approx(fault_delta)
    assert row["effective_mfu"] == pytest.approx(row["mfu"] * row["ttr"])


@pytest.mark.parametrize("profile,cards,access,rail_Bps,rail_share", [
    (balanced_scale_out, 102400, 5e9, 10.24e12, 1.6e9),
    (balanced_scale_out, 204800, 5e9, 10.24e12, .8e9),
    (switch_rail_scale_out, 102400, 5e9, 64e12, 10e9),
    (switch_rail_scale_out, 204800, 5e9, 64e12, 5e9),
    (byte_rail_scale_out, 102400, 40e9, 512e12, 80e9),
    (byte_rail_scale_out, 204800, 40e9, 512e12, 40e9),
])
def test_fleet_wide_upper_rail_rate_matches_native_resources(profile, cards, access, rail_Bps, rail_share):
    so = profile()
    rates = group_bandwidths(so, cards=cards)
    topology = Topology(dict(npu_count=cards, su_size=128, npus_per_host=16, topology="rail_clos",
                             scale_out=so), {})
    event = topology.transfer("cross", "npu0", f"npu{cards - 16}", 1e9)
    edges = [topology.links[e] for e in event.metadata["path"]]
    bundle = 64 * access
    assert [e["bandwidth_Bps"] for e in edges] == [access, bundle, bundle, access]
    rail = edges[1]["shared_resource"]
    assert event.work[rail] == 1e9
    assert rates["effective_so_Bps"] == rates["group_uplink_share_Bps_per_card"] == access
    assert rates["group_rail_effective_Bps"] == edges[1]["bandwidth_Bps"]
    assert rates["global_rail_effective_Bps"] == topology.resources[rail].capacity == rail_Bps
    assert rates["global_rail_share_Bps_per_card"] == rail_share
    assert rates["cross_group_effective_Bps_per_card"] == min(access, rail_share)


@pytest.mark.skipif(not (REFERENCE / "reproduce.py").is_file(), reason="requires the December 8 UBL study")
@pytest.mark.parametrize("profile,access,caps", [
    (None, 40e9, [40e9, 40e9]),
    (switch_rail_scale_out, 5e9, [5e9, 5e9]),
    (balanced_scale_out, 5e9, [1.6e9, .8e9]),
])
def test_single_runner_applies_actual_fleet_cap_to_health_and_degraded_service(profile, access, caps):
    archive, runner = make_runner(None, profile() if profile else None, layerwise_update=True)
    # Serialize overlapping work to compare the impaired step delta directly
    # against the retained bandwidth on each individual collective.
    schedule = runner.study.schedules["serial"].model_copy(update={"overlap_efficiency": 0.})
    runner.study = runner.study.model_copy(update={"schedules": {"serial": schedule}})
    for cards, cap in zip((102400, 204800), caps):
        row = evaluate_point(runner, archive.Point(model="10T", target=cards, su=128), runner.ds.buckets[0], 4096)
        assert row["status"] == "feasible"
        assert row["effective_so_Bps"] == access and row["cross_group_effective_Bps_per_card"] == cap
        times = []
        for name, entry in row["comm_by_collective"].items():
            assert entry["upper_rail_fleet_cards"] == cards
            transfer = max(entry["so_bytes"] / access, entry["cross_group_so_bytes"] / cap)
            times.append(transfer)
            assert row["comm_service_by_collective_s"][name] == pytest.approx(
                entry["su_bytes"] / row["effective_su_Bps"] + transfer + entry["startup_s"])
        assert row["so_transfer_s"] == pytest.approx(sum(times))
        assert row["group_uplink_extra_serialization_s"] == 0.
        if cap < row["effective_so_Bps"]:
            assert row["upper_rail_extra_serialization_s"] > 0.
        else:
            assert row["upper_rail_extra_serialization_s"] == 0.
        assert row["upper_rail_extra_serialization_s"] + row["so_sent_bytes"] / access == pytest.approx(sum(times))
        expected_delta = sum(times) * (1 / row["impaired_so_fraction"] - 1)
        assert row["degraded_step_time_s"] - row["step_time_s"] == pytest.approx(expected_delta)
