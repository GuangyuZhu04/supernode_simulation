"""Physical downlink assignment and service rates for the 16-leaf UBL group."""

import pytest

from supernode_sim.collective_calibration import collective_applicability_signature
from supernode_sim.config import GroupClosSpec, HardwareSpec
from supernode_sim.core import Graph
from supernode_sim.engine import simulate
from supernode_sim.topology import Topology


def hardware():
    return {
        "npu_count": 2048, "su_size": 128, "npus_per_host": 16, "topology": "rail_clos",
        "scale_out": {
            "rail_count": 16, "rail_connectivity": "same_number", "bandwidth_Bps": 100e9,
            "injection_Bps": 100e9, "efficiency": .8, "latency_s": 0,
            "group_clos": {
                "card_links_per_npu": 8, "card_line_Bps": 50e9,
                "card_so_ports_per_attachment": 4, "leaf_down_lanes_per_port": 4,
                "leaf_down_port_Bps": 100e9, "leaf_down_ports": 64,
                "leaf_up_port_Bps": 50e9, "leaf_up_ports": 128,
            },
        },
    }


def test_every_l1_x4_port_serves_one_same_position_card():
    topo = Topology(HardwareSpec.model_validate(hardware()).model_dump(), {})
    for position in range(16):
        leaf = f"so.group0.rail{position}.leaf"
        for down_port in range(64):
            rank = 16 * down_port + position
            path = topo.path(f"npu{rank}", f"npu{rank + 1024}")
            links = [topo.links[edge] for edge in path]
            assert [edge["dst"] for edge in links] == [
                leaf, f"so.rail{position}.spine", f"so.group1.rail{position}.leaf", f"npu{rank + 1024}",
            ]
            assert links[0]["leaf_down_port"] == links[-1]["leaf_down_port"] == down_port
            assert links[0]["bandwidth_Bps"] == links[-1]["bandwidth_Bps"] == 80e9
            assert links[1]["bandwidth_Bps"] == links[2]["bandwidth_Bps"] == 40e9
            assert topo.links[f"{leaf}>npu{rank}:SO"]["leaf_down_port"] == down_port
        with pytest.raises(ValueError, match="No directed SO route"):
            topo.path(f"npu{position}", f"npu{128 + (position + 1) % 16}")


@pytest.mark.parametrize("stride,seconds", [(128, .5), (1024, 1)])
def test_simultaneous_slot_uses_dedicated_ports(stride, seconds):
    topo = Topology(hardware(), {})
    graph = Graph()
    topo.populate(graph)
    for n in range(16):
        event = topo.transfer(str(n), f"npu{n}", f"npu{n + stride}", 40e9)
        assert not any(".nic." in key for key in event.work)
        graph.events.append(event)
    assert simulate(graph)["duration_s"] == pytest.approx(seconds)


def test_switch_rejects_insufficient_ports_or_a_partial_mode():
    hw = hardware()
    fabric = hw["scale_out"]["group_clos"]
    fabric["leaf_down_ports"] = 63
    with pytest.raises(ValueError, match="one dedicated downlink"):
        HardwareSpec.model_validate(hw)
    del fabric["leaf_down_lanes_per_port"]
    with pytest.raises(ValueError, match="together"):
        HardwareSpec.model_validate(hw)


def test_dedicated_calibration_identifies_card_attachment_without_slot_nic():
    hw = hardware()

    def signature():
        return collective_applicability_signature(hw, ["npu0", "npu128"], "all_gather", 1024)

    original = signature()
    hw["scale_out"]["host_injection_Bps"] = 1e9
    assert signature() == original
    hw["scale_out"]["group_clos"]["leaf_down_port_Bps"] /= 2
    assert signature() != original
    assert "card_links_per_npu" not in GroupClosSpec().model_dump()
