"""Shared SO service in the representative-rank UBL training model."""
from ...config import GroupClosSpec
from .performance import local_peer_fraction
from .ubl_rails import CARDS_PER_SLOT, CARDS_PER_UBL


def group_bandwidths(scale_out, *, cards=None):
    """Per-direction raw and effective shares under balanced full-fleet traffic."""
    fabric = GroupClosSpec.model_validate(scale_out["group_clos"])
    group_cards = fabric.ubls_per_group * CARDS_PER_UBL
    rail_cards = group_cards // scale_out["rail_count"]
    efficiency = scale_out["efficiency"]
    injection = scale_out.get("injection_Bps") or scale_out["bandwidth_Bps"]
    if fabric.uplink_fabric is not None:
        if type(cards) is not int or cards <= 0 or cards % group_cards:
            raise ValueError("Upper-rail sharing requires an installed fleet of complete groups")
        fabric.validate_wiring(cards, CARDS_PER_UBL, CARDS_PER_SLOT, scale_out["rail_count"])
        # One NPU has its own 50G SO line. The group has a fixed bank of 800G
        # uplinks, and the full fleet shares a fixed capacity on each upper rail.
        local_share = min(injection, scale_out["bandwidth_Bps"], fabric.leaf_down_port_Bps)
        uplink = fabric.bundle_Bps(scale_out["rail_count"], scale_out.get("uplink_Bps"))
        rail_capacity = fabric.rail_capacity_Bps() * efficiency
        global_share = rail_capacity / (cards // scale_out["rail_count"])
        group_share = uplink * efficiency / rail_cards
        return dict(
            cards_per_group=group_cards, so_links_per_card=1,
            so_line_effective_Bps=local_share * efficiency,
            so_Bps=local_share, so_efficiency=efficiency, effective_so_Bps=local_share * efficiency,
            group_rail_effective_Bps=uplink * efficiency, group_uplink_share_Bps_per_card=group_share,
            global_rail_effective_Bps=rail_capacity, global_rail_share_Bps_per_card=global_share,
            cross_group_effective_Bps_per_card=min(group_share, global_share),
        )
    uplink = fabric.uplink_Bps(scale_out.get("uplink_Bps"))
    if fabric.card_links_per_npu is not None:
        # Each same-number NPU owns its L1 downlink. Its physical cables, its
        # injection limit, and its switch port all constrain the same payload.
        local_share = min(injection, scale_out["bandwidth_Bps"], fabric.card_attachment_Bps())
        line_rate = fabric.card_line_Bps * efficiency
        access = dict(so_links_per_card=fabric.card_links_per_npu,
                      card_so_ports_per_attachment=fabric.card_so_ports_per_attachment,
                      so_line_effective_Bps=line_rate,
                      card_lines_nominal_Bps=fabric.card_links_per_npu * fabric.card_line_Bps,
                      card_lines_effective_Bps=fabric.card_links_per_npu * line_rate,
                      leaf_down_port_effective_Bps=fabric.leaf_down_port_Bps * efficiency)
    else:
        # Earlier group profiles attach a whole slot to one L1 port.
        slot = min(scale_out["bandwidth_Bps"], scale_out.get("host_injection_Bps") or injection,
                   fabric.leaf_down_port_Bps)
        local_share = min(injection, slot / CARDS_PER_SLOT)
        access = dict(slot_effective_Bps=slot * efficiency)
    return dict(**access, cards_per_group=group_cards, group_rail_effective_Bps=uplink * efficiency,
                so_Bps=local_share, so_efficiency=efficiency, effective_so_Bps=local_share * efficiency,
                cross_group_effective_Bps_per_card=uplink * efficiency / rail_cards)


def group_traffic(traffic, *, cards, su, rates, rtt_us, so_rtt_us):
    """Split the actual sent bytes by physical group, excluding SU bypass traffic."""
    width = rates["cards_per_group"]
    # All of the supported physical SU counterfactuals are nested in a group or
    # contain complete groups. The smaller nonlocal set is their intersection.
    if su % width and width % su:
        raise ValueError("Grouped UBL timing needs nested physical SU and SO group boundaries")
    for entry in traffic.values():
        inside = local_peer_fraction(entry["group"], entry["stride"], width, cards)
        cross = min(entry["so_bytes"], entry["sent_bytes"] * (1 - inside))
        entry["cross_group_so_bytes"] = cross
        entry["within_group_so_bytes"] = entry["so_bytes"] - cross
        if "global_rail_effective_Bps" in rates:
            entry["upper_rail_fleet_cards"] = cards
        # The reference charges four SO hops for a collective with any off-SU
        # peer. SO transfers wholly inside a physical group traverse two hops.
        if entry["so_bytes"] > 0 and cross == 0:
            old_rtt = max(rtt_us, so_rtt_us)
            new_rtt = max(rtt_us if entry["su_bytes"] else 0., so_rtt_us / 2)
            entry["so_startup_s"] *= new_rtt / old_rtt
            entry["startup_s"] = entry["su_startup_s"] + entry["so_startup_s"]


def group_timing(reference_timing, rates, traffic, operator, schedule, layers, tiles, chunks,
                 su_rate, so_rate, host_time, inter_module_fraction, allow_comm_overlap):
    """Feed the reference overlap schedule the maximum simultaneously occupied resource time."""
    if inter_module_fraction != 1:
        raise ValueError("Grouped UBL timing uses physical group ports for off-group service")
    # The archived evaluator runs this twice, at healthy and fault-retained SO
    # rates. The same retained fraction applies to every SO resource once.
    retained = so_rate / rates["effective_so_Bps"]
    group_rate = rates.get("group_uplink_share_Bps_per_card", rates["cross_group_effective_Bps_per_card"]) * retained
    global_rate = rates.get("global_rail_share_Bps_per_card")
    schedule_rows = {}
    group_wait = global_wait = 0.
    for name, entry in traffic.items():
        access_time = entry["so_bytes"] / so_rate
        uplink_time = entry["cross_group_so_bytes"] / group_rate
        group_service = max(access_time, uplink_time)
        extra = group_service - access_time
        group_wait += extra
        if global_rate is not None:
            global_time = entry["cross_group_so_bytes"] / (global_rate * retained)
            upper_extra = max(0., global_time - group_service)
            global_wait += upper_extra
            extra += upper_extra
        # The frozen scheduler accepts byte service plus an additive SO time.
        # Its private input includes the residual serialization there; the
        # published startup and byte ledgers keep their physical meanings.
        schedule_rows[name] = {**entry, "so_startup_s": entry["so_startup_s"] + extra}
    times = reference_timing(schedule_rows, operator, schedule, layers, tiles, chunks,
                             su_rate, so_rate, host_time, inter_module_fraction, allow_comm_overlap)
    times["so_transfer_s"] += group_wait + global_wait
    times["group_uplink_extra_serialization_s"] = group_wait
    if global_rate is not None:
        times["upper_rail_extra_serialization_s"] = global_wait
    for axis, summary in times["traffic_by_axis"].items():
        summary["cross_group_so_bytes"] = sum(row["cross_group_so_bytes"] for name, row in traffic.items()
                                              if name.startswith(axis + "_"))
    times["cross_group_so_bytes"] = sum(row["cross_group_so_bytes"] for row in traffic.values())
    return times
