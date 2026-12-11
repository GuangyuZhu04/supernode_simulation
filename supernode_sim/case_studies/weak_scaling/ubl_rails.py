"""SO fabric selection for the UBL study, keyed by installed cards."""

from ...config import GroupClosSpec


CARDS_PER_UBL = 128
UBLS_PER_GROUP = 8
CARDS_PER_GROUP = CARDS_PER_UBL * UBLS_PER_GROUP
CARDS_PER_SLOT = 16
MODULE_CARDS = 8192
GROUPED_FLEETS = (100 * CARDS_PER_GROUP, 200 * CARDS_PER_GROUP)
STUDY_FLEETS = (MODULE_CARDS, 2 * MODULE_CARDS, *GROUPED_FLEETS)
SO_EFFICIENCY = 0.80
SO_LINKS_PER_CARD = 8
SO_LINE_BPS = 50_000_000_000  # Nameplate bytes/s per physical line.


def card_so_inventory(groups: int) -> dict:
    """Keep physical lines, aggregated NPU ports and occupied switch ports distinct."""
    if type(groups) is not int or groups < 1:
        raise ValueError("group count must be a positive integer")
    cards = groups * CARDS_PER_GROUP
    so = grouped_scale_out()
    wiring = so["group_clos"]
    port = wiring["leaf_down_port_Bps"]
    return {
        "groups": groups, "cards": cards, "ubls_per_group": UBLS_PER_GROUP,
        "cards_per_ubl": CARDS_PER_UBL, "cards_per_group": CARDS_PER_GROUP,
        "so_links_per_card": SO_LINKS_PER_CARD, "line_nominal_Bps": SO_LINE_BPS,
        "card_line_nameplate_sum_Bps": SO_LINKS_PER_CARD * SO_LINE_BPS,
        "so_ports_aggregated_per_card": wiring["card_so_ports_per_attachment"],
        "l1_attachments_per_card": 1, "lanes_per_l1_down_port": wiring["leaf_down_lanes_per_port"],
        "so_efficiency": so["efficiency"], "l1_port_nominal_Bps_per_direction": port,
        "card_l1_effective_Bps_per_direction": port * so["efficiency"],
        "so_links_per_ubl": CARDS_PER_UBL * SO_LINKS_PER_CARD,
        "so_links_per_group": CARDS_PER_GROUP * SO_LINKS_PER_CARD,
        "fleet_endpoint_links": cards * SO_LINKS_PER_CARD,
        "fleet_l1_downlinks": cards,
    }


def grouped_scale_out() -> dict:
    """Previous PC16 design: one dedicated x4 port per NPU and one 400G uplink per rail."""
    x4_port = 4 * 200e9 / 8
    fabric = GroupClosSpec(
        ubls_per_group=UBLS_PER_GROUP, card_links_per_npu=SO_LINKS_PER_CARD, card_line_Bps=SO_LINE_BPS,
        card_so_ports_per_attachment=4, leaf_down_lanes_per_port=4,
        leaf_down_ports=64, leaf_down_port_Bps=x4_port, leaf_up_ports=128,
        leaf_up_port_Bps=400e9 / 8, spine_port_Bps=400e9 / 8,
    )
    return {
        "rail_count": CARDS_PER_SLOT, "rail_connectivity": "same_number",
        "bandwidth_Bps": x4_port, "injection_Bps": x4_port,
        "host_injection_Bps": None, "uplink_Bps": None, "efficiency": SO_EFFICIENCY,
        "group_clos": fabric.model_dump(),
    }


def _shared_rail_profile(npu_port, uplink, spine_port_Bps, upper_ports) -> dict:
    fabric = GroupClosSpec(
        ubls_per_group=UBLS_PER_GROUP, leaf_down_ports=128, leaf_down_port_Bps=npu_port,
        leaf_up_ports=64, leaf_up_port_Bps=uplink, spine_port_Bps=spine_port_Bps,
        uplink_fabric={"group_access_units": 8, "switches_per_rail": 128, **upper_ports},
    )
    return {
        "rail_count": CARDS_PER_SLOT, "rail_connectivity": "same_number",
        "bandwidth_Bps": npu_port, "injection_Bps": npu_port,
        "host_injection_Bps": None, "uplink_Bps": None, "efficiency": SO_EFFICIENCY,
        "group_clos": fabric.model_dump(),
    }


def switch_rail_scale_out() -> dict:
    """Historical 50 Gb/s NPU and upper ports with 800 Gb/s group uplinks."""
    return _shared_rail_profile(50e9 / 8, 800e9 / 8, 50e9 / 8,
                                {"ports_per_switch": 128, "active_ports_per_switch": 100})


def byte_rail_scale_out(cards: int = GROUPED_FLEETS[0]) -> dict:
    """Nominal bytes/s: 50 GB/s at both ends, 800 GB/s on a group uplink."""
    rails = rail_settings(cards)
    if rails["rail_connectivity"] == "all_cards":
        return {**rails, "bandwidth_Bps": 50e9, "injection_Bps": 50e9,
                "host_injection_Bps": CARDS_PER_SLOT * 50e9, "efficiency": SO_EFFICIENCY}
    return _shared_rail_profile(50e9, 800e9, 50e9,
                                {"ports_per_switch": 128, "active_ports_per_switch": 100})


def balanced_scale_out() -> dict:
    """Historical profile with one 128 x 800G budget for a whole upper rail."""
    return _shared_rail_profile(50e9 / 8, 800e9 / 8, 800e9 / 8, {"rail_capacity_ports": 128})


def balanced_fleet_layout(groups: int, scale_out=None) -> dict:
    """Distinguish installed line rates, group-side demand and the upper rail port budget."""
    if type(groups) is not int or groups < 1:
        raise ValueError("group count must be a positive integer")
    so = byte_rail_scale_out() if scale_out is None else scale_out
    rails, efficiency = so["rail_count"], so["efficiency"]
    fabric = GroupClosSpec.model_validate(so["group_clos"])
    upper = fabric.uplink_fabric
    group_access = CARDS_PER_GROUP * so["bandwidth_Bps"]
    group_up = fabric.leaf_up_ports * fabric.leaf_up_port_Bps
    rail_cut = fabric.rail_capacity_Bps()
    cards = groups * CARDS_PER_GROUP
    if group_access != group_up:
        raise ValueError("Group access and group uplink banks must have equal nominal capacities")
    if upper.active_ports_per_switch is not None:
        enabled = upper.active_ports_per_rail()
        installed = upper.switches_per_rail * upper.ports_per_switch
        upper_inventory = {
            "switches_per_rail": upper.switches_per_rail, "installed_switches": rails * upper.switches_per_rail,
            "ports_per_switch": upper.ports_per_switch, "active_ports_per_switch": upper.active_ports_per_switch,
            "installed_ports_per_rail": installed, "active_ports_per_rail": enabled,
            "fleet_installed_ports": rails * installed, "fleet_active_ports": rails * enabled,
            "nominal_active_Bps_per_switch": upper.active_ports_per_switch * fabric.spine_port_Bps,
        }
        port_comparison = {
            "upper_active_physical_ports": rails * enabled,
            "upper_capacity_in_group_uplink_equivalents": rails * rail_cut / fabric.leaf_up_port_Bps,
            "required_upper_port_equivalents_at_full_group_load": groups * group_up / fabric.spine_port_Bps,
            "upper_capacity_sufficient_for_all_group_uplinks": groups * group_up <= rails * rail_cut,
        }
        if fabric.spine_port_Bps == 50e9 / 8 and fabric.leaf_up_port_Bps == 800e9 / 8:
            port_comparison.update(upper_active_50G_ports=rails * enabled,
                                   upper_capacity_in_800G_equivalents=rails * rail_cut / fabric.leaf_up_port_Bps,
                                   required_50G_port_equivalents_at_full_group_load=groups * group_up / fabric.spine_port_Bps)
    else:
        upper_inventory = {
            "switch_positions_per_rail": upper.switches_per_rail,
            "max_switch_positions": rails * upper.switches_per_rail, "occupied_upper_switches": None,
            "total_800G_ports_per_rail": upper.rail_capacity_ports,
        }
        port_comparison = {
            "upper_side_800G_ports": rails * upper.rail_capacity_ports,
            "dedicated_full_width_cabling_possible": groups * fabric.leaf_up_ports <= rails * upper.rail_capacity_ports,
        }
    return {
        "groups": groups, "cards": cards, "ubls_per_group": UBLS_PER_GROUP,
        "cards_per_ubl": CARDS_PER_UBL, "cards_per_group": CARDS_PER_GROUP,
        "ubls": groups * UBLS_PER_GROUP, "pc16s_per_group": CARDS_PER_GROUP // CARDS_PER_SLOT,
        "so_efficiency": efficiency, "so_links_per_card": 1,
        "npu_port_nominal_Bps": so["bandwidth_Bps"], "npu_port_effective_Bps": so["bandwidth_Bps"] * efficiency,
        "level1_per_group": {
            "access_units": upper.group_access_units, "npus_per_unit": CARDS_PER_GROUP // upper.group_access_units,
            "upper_rails_per_unit": rails // upper.group_access_units, "uplinks": fabric.leaf_up_ports,
            "uplinks_per_unit": fabric.leaf_up_ports // upper.group_access_units,
            "uplinks_per_upper_rail": fabric.leaf_up_ports // rails, "port_Bps": fabric.leaf_up_port_Bps,
            "nominal_access_Bps": group_access, "nominal_egress_Bps": group_up,
            "effective_access_Bps": group_access * efficiency, "effective_egress_Bps": group_up * efficiency,
        },
        "level2": {
            "common_rails": rails, **upper_inventory, "port_Bps": fabric.spine_port_Bps,
            "nominal_Bps_per_rail": rail_cut, "effective_Bps_per_rail": rail_cut * efficiency,
            "total_nominal_Bps": rails * rail_cut, "total_effective_Bps": rails * rail_cut * efficiency,
        },
        "lower_access_units": groups * upper.group_access_units, "group_side_uplink_ports": groups * fabric.leaf_up_ports,
        **({"group_side_800G_ports": groups * fabric.leaf_up_ports} if fabric.leaf_up_port_Bps == 800e9 / 8 else {}),
        **port_comparison,
        "all_group_egress_effective_Bps": groups * group_up * efficiency,
        "group_to_upper_oversubscription": groups * group_up / (rails * rail_cut),
        "balanced_cross_group_Bps_per_card": efficiency * min(group_access / CARDS_PER_GROUP,
                                                              rails * rail_cut / cards),
        "routing_model": "Shared upper-rail capacity; each group accesses the same rails. "
                         "Adjacent logical positions share a lower access unit and remain isolated. "
                         "The group-side and upper-side port counts describe separate cuts.",
    }


def grouped_fleet_layout(groups: int) -> dict:
    """Installed ports and active wiring, counted per UBL, group and rail."""
    if type(groups) is not int or groups < 1:
        raise ValueError("group count must be a positive integer")
    so = grouped_scale_out()
    fabric, rails = so["group_clos"], so["rail_count"]
    if groups > 2 * fabric["spine_ports_per_side"]:
        raise ValueError("The fleet needs more group ports than a rail spine provides")
    pc16s = CARDS_PER_GROUP // CARDS_PER_SLOT
    access = fabric["leaf_down_port_Bps"] * so["efficiency"]
    rail_effective = fabric["spine_port_Bps"] * so["efficiency"]
    return {
        **card_so_inventory(groups), "ubls": groups * UBLS_PER_GROUP,
        "pc16s_per_ubl": CARDS_PER_UBL // CARDS_PER_SLOT, "pc16s_per_group": pc16s,
        "l1_switches": groups * rails,
        "ubl": {"cards": CARDS_PER_UBL, "effective_l1_access_Bps": CARDS_PER_UBL * access},
        "level1_per_group": {"switches": rails, "x4_down_ports_per_switch": fabric["leaf_down_ports"],
                             "down_port_Bps": fabric["leaf_down_port_Bps"], "pc16s_per_switch": pc16s,
                             "up_ports_per_switch": fabric["leaf_up_ports"], "up_port_Bps": fabric["leaf_up_port_Bps"],
                             "active_downlinks": CARDS_PER_GROUP, "active_rail_links": rails,
                             "effective_access_Bps": CARDS_PER_GROUP * access,
                             "effective_rail_egress_Bps": rails * rail_effective},
        "level2": {"rails": rails, "full_duplex": True, "group_links_per_rail": groups,
                   "ports_per_side_per_rail": fabric["spine_ports_per_side"],
                   "active_ports_per_side_per_rail": [(groups + 1) // 2, groups // 2],
                   "card_members_per_rail": groups * CARDS_PER_GROUP // rails,
                   "group_port_Bps_per_direction": fabric["spine_port_Bps"],
                   "effective_group_port_Bps_per_direction": rail_effective},
    }


def rail_settings(cards: int) -> dict:
    """Logical rail membership by physical position within a PC16."""
    if type(cards) is not int or cards < 1:
        raise ValueError("installed cards must be a positive integer")
    if cards <= 2 * MODULE_CARDS:
        return {"rail_count": 8, "rail_connectivity": "all_cards"}
    return {"rail_count": 16, "rail_connectivity": "same_number"}
