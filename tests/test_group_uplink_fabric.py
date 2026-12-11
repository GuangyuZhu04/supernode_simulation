"""Group port bundles and the fleet-wide ingress budget of an upper SO rail."""
from copy import deepcopy

import pytest

from supernode_sim.case_studies.weak_scaling.ubl_rails import (
    balanced_fleet_layout, byte_rail_scale_out, switch_rail_scale_out,
)
from supernode_sim.collective_calibration import collective_applicability_signature
from supernode_sim.config import HardwareSpec
from supernode_sim.core import Graph
from supernode_sim.engine import simulate
from supernode_sim.topology import Topology


def hardware(groups=100):
    return {
        "npu_count": groups * 1024, "su_size": 128, "npus_per_host": 16, "topology": "rail_clos",
        "scale_out": {
            "rail_count": 16, "rail_connectivity": "same_number", "efficiency": .8, "latency_s": 0,
            "bandwidth_Bps": 6.25e9, "injection_Bps": 6.25e9,
            "group_clos": {
                "ubls_per_group": 8, "leaf_down_ports": 128, "leaf_down_port_Bps": 6.25e9,
                "leaf_up_ports": 64, "leaf_up_port_Bps": 100e9, "spine_port_Bps": 100e9,
                "uplink_fabric": {"group_access_units": 8, "switches_per_rail": 128,
                                  "rail_capacity_ports": 128},
            },
        },
    }


@pytest.mark.parametrize("groups", [100, 200])
def test_two_positions_per_unit_and_distinct_upper_rails(groups):
    hw = HardwareSpec.model_validate(hardware(groups)).model_dump()
    assert "spine_ports_per_side" not in hw["scale_out"]["group_clos"]
    topo = Topology(hw, {})
    last = groups - 1
    for position in range(16):
        src = 1008 + position
        dst = last * 1024 + position
        unit = position // 2
        same_group = topo.path(f"npu{src}", f"npu{position}")
        assert len(same_group) == 2
        event = topo.transfer("cross", f"npu{src}", f"npu{dst}", 1e9)
        links = [topo.links[e] for e in event.metadata["path"]]
        assert [e["dst"] for e in links] == [
            f"so.group0.unit{unit}", f"so.rail{position}.fabric", f"so.group{last}.unit{unit}", f"npu{dst}"]
        assert [e["bandwidth_Bps"] for e in links] == [5e9, 320e9, 320e9, 5e9]
        assert (links[0]["leaf_down_port"], links[3]["leaf_down_port"]) == (126 + position % 2, position % 2)
        fabric_resource = f"shared:so.rail{position}.ingress"
        assert topo.resources[fabric_resource].capacity == 10.24e12
        assert event.work[fabric_resource] == 1e9
        assert event.metadata["physical_bytes_by_domain"] == {"SO": 4e9}
        assert not any(".nic." in key for key in event.work)
        with pytest.raises(ValueError, match="No directed SO route"):
            topo.path(f"npu{src}", f"npu{last * 1024 + (position ^ 1)}")
    assert [topo.links[e]["domain"] for e in topo.path("npu0", "npu1")] == ["SU", "SU"]


def test_crossing_groups_charge_global_budget_once_for_all_senders():
    hw = hardware(2)
    # Shrink only the shared rail budget to exercise saturation with 32 concurrent messages.
    hw["scale_out"]["group_clos"]["uplink_fabric"]["rail_capacity_ports"] = 1
    topo = Topology(hw, {})
    events = []
    for src_group in range(2):
        for slot in range(16):
            src = src_group * 1024 + slot * 16
            dst = (1 - src_group) * 1024 + slot * 16
            events.append(topo.transfer(f"{src}-{dst}", f"npu{src}", f"npu{dst}", 5e9))
    assert simulate(Graph(resources=topo.resources, events=events))["duration_s"] == pytest.approx(2)
    # Within-group traffic does not traverse, or reserve service at, the upper fabric.
    local = topo.transfer("local", "npu0", "npu128", 5e9)
    assert "shared:so.rail0.ingress" not in local.work
    assert simulate(Graph(resources=topo.resources, events=[local]))["duration_s"] == pytest.approx(1)


def test_actual_bundle_limit_and_signature_cover_the_fleet_wide_cut():
    hw = hardware()
    hw["scale_out"]["uplink_Bps"] = 250e9
    topo = Topology(hw, {})
    edge = topo.path("npu0", "npu1024")[1]
    assert topo.links[edge]["bandwidth_Bps"] == 200e9
    changed = deepcopy(hw)
    changed["scale_out"]["group_clos"]["uplink_fabric"]["rail_capacity_ports"] = 64
    ranks = ["npu0", "npu1024"]
    assert (collective_applicability_signature(hw, ranks, "all_gather", 1024)
            != collective_applicability_signature(changed, ranks, "all_gather", 1024))


@pytest.mark.parametrize("field,value", [("leaf_up_ports", 63), ("leaf_down_ports", 127)])
def test_invalid_physical_fanout_is_rejected(field, value):
    hw = hardware()
    hw["scale_out"]["group_clos"][field] = value
    with pytest.raises(ValueError, match="uplink_fabric"):
        HardwareSpec.model_validate(hw)


def physical_inventory(groups, switches=128, active_ports=100):
    hw = hardware(groups)
    grouped = hw["scale_out"]["group_clos"]
    grouped["spine_port_Bps"] = 50e9 / 8
    grouped["uplink_fabric"] = dict(group_access_units=8, switches_per_rail=switches,
                                   ports_per_switch=128, active_ports_per_switch=active_ports)
    return hw


@pytest.mark.parametrize("groups", [100, 200])
def test_upper_rail_uses_enabled_switch_ports_and_separate_group_trunk_rate(groups):
    hw = HardwareSpec.model_validate(physical_inventory(groups)).model_dump()
    spec = HardwareSpec.model_validate(hw).scale_out.group_clos
    assert spec.uplink_fabric.active_ports_per_rail() == 12_800
    assert spec.rail_capacity_Bps() == 128 * 100 * 6.25e9
    assert spec.bundle_Bps(16) == 4 * 100e9
    topology = Topology(hw, {})
    event = topology.transfer("cross", "npu15", f"npu{(groups-1)*1024+15}", 1e9)
    assert [topology.links[e]["bandwidth_Bps"] for e in event.metadata["path"]] == [5e9, 320e9, 320e9, 5e9]
    rail = "shared:so.rail15.ingress"
    assert topology.resources[rail].capacity == 64e12
    assert event.work[rail] == 1e9
    assert 16 * topology.resources[rail].capacity == 200 * 1024 * 5e9


@pytest.mark.parametrize("active_ports,expected_s", [(100, .256), (128, .2)])
def test_native_cross_group_simulation_saturates_only_enabled_50g_ports(active_ports, expected_s):
    # Two groups send in both directions on one rail. Reduce the rail to one
    # switch to distinguish the bandwidth of 100 enabled ports from all 128.
    hw = physical_inventory(groups=2, switches=1, active_ports=active_ports)
    topo = Topology(hw, {})
    events = []
    for group in range(2):
        for pc16 in range(64):
            src = group * 1024 + pc16 * 16
            dst = (1 - group) * 1024 + pc16 * 16
            events.append(topo.transfer(str(src), f"npu{src}", f"npu{dst}", 1e9))
    assert simulate(Graph(resources=topo.resources, events=events))["duration_s"] == pytest.approx(expected_s)


def test_new_and_legacy_upper_inventory_round_trip_and_signature():
    legacy_hw = hardware()
    new_hw = physical_inventory(100)
    def signature(hw):
        return collective_applicability_signature(hw, ["npu0", "npu1024"], "all_gather", 1024)
    for hw in (legacy_hw, new_hw):
        grouped = hw["scale_out"]["group_clos"]
        assert HardwareSpec.model_validate(hw).scale_out.group_clos.uplink_fabric.model_dump() == grouped["uplink_fabric"]
    assert signature(legacy_hw) != signature(new_hw)
    changed = deepcopy(new_hw)
    changed["scale_out"]["group_clos"]["uplink_fabric"]["active_ports_per_switch"] -= 1
    assert signature(changed) != signature(new_hw)


@pytest.mark.parametrize("patch", [
    {"active_ports_per_switch": 129}, {"active_ports_per_switch": None},
    {"ports_per_switch": None}, {"rail_capacity_ports": 128},
])
def test_upper_switch_inventory_requires_consistent_counts(patch):
    hw = physical_inventory(200)
    hw["scale_out"]["group_clos"]["uplink_fabric"].update(patch)
    with pytest.raises(ValueError, match="ports_per_switch|per-switch"):
        HardwareSpec.model_validate(hw)


@pytest.mark.parametrize("groups,group_total,oversubscription", [
    (100, 4.096e15, 0.5),
    (200, 8.192e15, 1.0),
])
def test_byte_port_inventory_and_native_resources(groups, group_total, oversubscription):
    hw = hardware(groups)
    hw["scale_out"].update(byte_rail_scale_out())
    legacy = deepcopy(hw)
    legacy["scale_out"].update(switch_rail_scale_out())

    layout = balanced_fleet_layout(groups, hw["scale_out"])
    assert balanced_fleet_layout(groups) == layout
    group = layout["level1_per_group"]
    upper = layout["level2"]
    assert layout["npu_port_nominal_Bps"] == 50e9
    assert layout["npu_port_effective_Bps"] == 40e9
    assert group["port_Bps"] == 800e9
    assert group["effective_access_Bps"] == group["effective_egress_Bps"] == 40.96e12
    assert (upper["installed_switches"], upper["fleet_active_ports"]) == (2048, 204800)
    assert upper["port_Bps"] == 50e9
    assert upper["effective_Bps_per_rail"] == 512e12
    assert upper["total_nominal_Bps"] == 10.24e15
    assert upper["total_effective_Bps"] == 8.192e15
    assert layout["all_group_egress_effective_Bps"] == group_total
    assert layout["group_to_upper_oversubscription"] == oversubscription

    topology = Topology(hw, {})
    peers = ["npu7", "npu1031"]
    event = topology.transfer("same_position", *peers, size_bytes=1e9)
    rates = [topology.links[e]["bandwidth_Bps"] for e in event.metadata["path"]]
    assert rates == [40e9, 2.56e12, 2.56e12, 40e9]
    assert topology.resources["shared:so.rail7.ingress"].capacity == 512e12
    assert event.work["shared:so.rail7.ingress"] == 1e9
    assert simulate(Graph(resources=topology.resources, events=[event]))["duration_s"] == pytest.approx(.025)
    assert collective_applicability_signature(hw, peers, "all_gather", 1024) != collective_applicability_signature(
        legacy, peers, "all_gather", 1024)


@pytest.mark.parametrize("cards", [8192, 16384])
def test_small_fleet_byte_port_rate(cards):
    hw = hardware(cards // 1024)
    hw["scale_out"] = byte_rail_scale_out(cards)
    so = hw["scale_out"]
    assert so["rail_count"] == 8 and so["rail_connectivity"] == "all_cards"
    assert so["bandwidth_Bps"] == so["injection_Bps"] == 50e9
    assert so["host_injection_Bps"] == 16 * 50e9
    topo = Topology(hw, {})
    transfer = topo.transfer("off-ubl", "npu0", "npu129", 1e9)
    assert topo.resources["npu0.SO.tx"].capacity == 40e9
    elapsed = simulate(Graph(resources=topo.resources, events=[transfer]))["duration_s"]
    assert elapsed - transfer.startup_s == pytest.approx(.025)
