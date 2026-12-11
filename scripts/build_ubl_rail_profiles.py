"""Export the UBL hardware profiles or the per-card SO endpoint inventory."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from supernode_sim.case_studies.weak_scaling.ubl_rails import (
    CARDS_PER_GROUP, GROUPED_FLEETS, MODULE_CARDS, STUDY_FLEETS,
    balanced_fleet_layout, balanced_scale_out, card_so_inventory, grouped_fleet_layout, grouped_scale_out,
    rail_settings, switch_rail_scale_out, byte_rail_scale_out,
)
from supernode_sim.config import HardwareSpec, read_data
from supernode_sim.topology import Topology


def check_route(topology, src, dst, domain, allowed):
    probe = {"src": src, "dst": dst, "fabric": domain or "auto"}
    try:
        path = topology.path(f"npu{src}", f"npu{dst}", domain=domain)
    except ValueError as exc:
        if allowed or not str(exc).startswith("No directed SO route"):
            raise
        return {**probe, "reachable": False, "reason": str(exc)}
    if not allowed:
        raise ValueError(f"Cross-rail route found for {probe}")
    fabric = domain or ("SU" if src // topology.su_size == dst // topology.su_size else "SO")
    if (not path and src != dst) or any(topology.links[edge]["domain"] != fabric for edge in path):
        raise ValueError(f"Route left its expected fabric for {probe}")
    return {**probe, "reachable": True, "path": path}


def verify_all_cards(hw):
    """Check each member against its SO component and every distinct component pair."""
    cards, su_size = hw["npu_count"], hw["su_size"]
    isolated = hw["scale_out"]["rail_connectivity"] == "same_number"
    count = hw["scale_out"]["rail_count"] if isolated else 1
    component_cards = [0] * count
    rejected_cards = 0
    fabric = hw["scale_out"].get("group_clos") or {}
    dedicated = fabric.get("card_links_per_npu") is not None
    pooled = fabric.get("uplink_fabric")
    for start in range(0, cards, su_size):
        # Release the previous UBL's materialized endpoint resources and links.
        topology = Topology(hw, {"compute": "fp8"})
        for rank in range(start, start + su_size):
            number = rank % count
            peer = number if rank != number else su_size + number
            probe = check_route(topology, rank, peer, "SO", True)
            if dedicated:
                group, offset = divmod(rank, CARDS_PER_GROUP)
                pc16, position = divmod(offset, hw["npus_per_host"])
                edge = topology.links[probe["path"][0]]
                if (edge["dst"], edge["leaf_down_port"]) != (f"so.group{group}.rail{position}.leaf", pc16):
                    raise ValueError(f"Wrong PC16-to-x4 attachment for rank {rank}: {edge['id']}")
            if pooled:
                # The anchor for the representative rank may be in the same group.
                group, local = divmod(rank, CARDS_PER_GROUP)
                rails_per_unit = count // pooled["group_access_units"]
                unit = local % count // rails_per_unit
                edge = topology.links[probe["path"][0]]
                if edge["dst"] != f"so.group{group}.unit{unit}":
                    raise ValueError(f"Wrong single-port SO attachment for rank {rank}: {edge['id']}")
            check_route(topology, peer, rank, "SO", True)
            component_cards[number] += 1
            if isolated:
                other = (number + 1) % count
                check_route(topology, rank, other, "SO", False)
                check_route(topology, other, rank, "SO", False)
                rejected_cards += 1
    # No pair of the component representatives may have a directed SO route.
    topology = Topology(hw, {"compute": "fp8"})
    rejected_pairs = 0
    for a, b in combinations(range(count), 2):
        check_route(topology, a, b, "SO", False)
        check_route(topology, b, a, "SO", False)
        rejected_pairs += 1
    audit = {"component_card_counts": component_cards, "cards_verified_bidirectionally": sum(component_cards),
             "cards_blocked_to_adjacent_number_bidirectionally": rejected_cards,
             "component_pairs_blocked_bidirectionally": rejected_pairs}
    if dedicated:
        audit["pc16_to_l1_x4_attachments_verified"] = sum(component_cards)
    if pooled:
        audit["single_port_npu_attachments_verified"] = sum(component_cards)
    return audit


def check_routes(hw, verify_all=False):
    topology = Topology(hw, {"compute": "fp8"})
    cards, su_size, slot = hw["npu_count"], hw["su_size"], hw["npus_per_host"]
    isolated = hw["scale_out"]["rail_connectivity"] == "same_number"
    probes = []
    # Exercise both the automatic SU/SO decision and the pure SO fabric.
    for src, dst, domain, allowed in (
        (0, slot - 1, None, True), (0, su_size - 1, None, True),
        (0, 2048, None, True), (0, su_size + 1, None, not isolated),
        (0, cards - slot, "SO", True), (cards - 1, slot - 1, "SO", True),
        (cards - 1, 0, "SO", not isolated), (0, 1, "SO", not isolated),
    ):
        probes.append(check_route(topology, src, dst, domain, allowed))
    result = {"cards": cards, **rail_settings(cards), "probes": probes}
    if hw["scale_out"].get("group_clos"):
        result["groups"] = cards // CARDS_PER_GROUP
        # Same rail: two UBLs on one leaf, two adjacent groups, then opposite ends of the fabric.
        for dst, hops in ((su_size, 2), (CARDS_PER_GROUP, 4), (cards - CARDS_PER_GROUP, 4)):
            probe = check_route(topology, 0, dst, "SO", True)
            if len(probe["path"]) != hops:
                raise ValueError(f"Unexpected number of SO hops from rank 0 to {dst}")
            probes.append(probe)
        if verify_all:
            ports = {}
            for rail in range(hw["scale_out"]["rail_count"]):
                used = set()
                for group in range(result["groups"]):
                    src = group * CARDS_PER_GROUP + rail
                    dst = CARDS_PER_GROUP + rail if group == 0 else rail
                    path = topology.path(f"npu{src}", f"npu{dst}", domain="SO")
                    uplink = topology.links[path[1]]
                    if hw["scale_out"]["group_clos"].get("uplink_fabric"):
                        if uplink["dst"] != f"so.rail{rail}.fabric" or uplink["shared_resource"] != f"shared:so.rail{rail}.ingress":
                            raise ValueError(f"Invalid shared upper rail {rail} from group {group}")
                        used.add(group)
                    else:
                        if uplink["dst"] != f"so.rail{rail}.spine" or uplink["spine_port"] in used:
                            raise ValueError(f"Invalid group {group} connection to rail {rail}")
                        used.add(uplink["spine_port"])
                ports[rail] = len(used)
            pooled = hw["scale_out"]["group_clos"].get("uplink_fabric")
            result["verified_group_memberships_per_rail" if pooled else "verified_group_ports_per_rail"] = ports
    else:
        result["modules"] = cards // MODULE_CARDS
    if verify_all:
        result["all_cards_audit"] = verify_all_cards(hw)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Override the output directory for the selected mode.")
    parser.add_argument("--fabric", choices=("byte-ports", "switch-50g", "balanced", "pc16"), default="byte-ports",
                        help="50 GB/s NPU and upper ports (default), or a previous hardware profile.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify-all", action="store_true", help="Check every card in both directions on SO.")
    modes.add_argument("--endpoint-inventory", action="store_true",
                       help="Export the 100- and 200-group port inventory.")
    args = parser.parse_args()
    directory = {"byte-ports": "ascend-ubl-16rail-GBps-clos", "switch-50g": "ascend-ubl-16rail-50g-clos", "balanced": "ascend-ubl-balanced-clos",
                 "pc16": "ascend-ubl-per-card-so" if args.endpoint_inventory else "ascend-ubl-pc16-clos"}[args.fabric]
    factories = {"byte-ports": byte_rail_scale_out, "switch-50g": switch_rail_scale_out,
                 "balanced": balanced_scale_out, "pc16": grouped_scale_out}
    so = factories[args.fabric]()
    out = args.output or ROOT / "outputs" / directory
    out.mkdir(parents=True, exist_ok=True)
    if args.endpoint_inventory:
        fleets = [card_so_inventory(cards // CARDS_PER_GROUP) if args.fabric == "pc16"
                  else balanced_fleet_layout(cards // CARDS_PER_GROUP, so) for cards in GROUPED_FLEETS]
        path = out / "endpoint-inventory.json"
        path.write_text(json.dumps({"fleets": fleets}, indent=2) + "\n", encoding="utf-8")
        print(f"Exported per-card SO endpoint inventory to {path}")
        return

    template = read_data(ROOT / "profiles/hardware/ascend_ubl_8192_rail_clos.yaml")
    checks = []
    inventories = []
    for cards in STUDY_FLEETS:
        base = template["hardware"]
        source = template["source"]
        if cards in GROUPED_FLEETS and args.fabric != "pc16":
            inventories.append(balanced_fleet_layout(cards // CARDS_PER_GROUP, so))
            fabric = so["group_clos"]
            upper_port = fabric["spine_port_Bps"] / 1e9
            if args.fabric == "balanced":
                upper_description = f"Each rail has an aggregate budget of 128 x {upper_port:g} GB/s. "
            else:
                upper_description = (
                    f"Each upper rail has 128 switches with 128 physical {upper_port:g} GB/s ports "
                    "per switch and 100 enabled ports on every switch. "
                )
            source = {**source, "status": "user", "description": (
                f"One {so['bandwidth_Bps']/1e9:g} GB/s SO link per NPU. Each group has eight 128-card UBLs and "
                f"64 x {fabric['leaf_up_port_Bps']/1e9:g} GB/s of group-side uplinks. Eight modeled lower access units each "
                "serve two same-position rail classes. Every group accesses the same 16 upper rails. "
                + upper_description + "Aggregate ingress service is charged once per cross-group send. "
                "Full-duplex per-direction rates at 80% SO efficiency; individual cable assignments unspecified."
            )}
        elif cards in GROUPED_FLEETS:
            inventories.append(grouped_fleet_layout(cards // CARDS_PER_GROUP))
            source = {**source, "status": "user", "description": (
                "Each 128-NPU UBL has eight PC16s. Each NPU has eight 50 GB/s physical lines "
                "and aggregates four SO ports into one logical x4 attachment. Eight UBLs and "
                "16 L1 switches form a group. L1 j downlink p attaches to position j in PC16 p "
                "(p=0..63). Each x4 port uses the study's 4 x 200 Gb/s specification. Each L1 "
                "connects to its own rail spine by one 400 Gb/s full-duplex uplink. Groups occupy "
                "alternating banks of 100 ports on each spine. SO efficiency is 80% and the "
                "four-hop RTT is 5 us."
            )}
        selected_so = so
        if cards not in GROUPED_FLEETS:
            selected_so = byte_rail_scale_out(cards) if args.fabric == "byte-ports" else rail_settings(cards)
        hw = {**base, "name": f"Ascend 950DT UBL {cards}", "npu_count": cards,
              "scale_out": {**base["scale_out"], **selected_so}}
        HardwareSpec.model_validate(hw)
        checks.append(check_routes(hw, args.verify_all))
        profile = {"source": source, "hardware": hw}
        (out / f"ubl-{cards}.yaml").write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    (out / "route-checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    (out / "group-layout.json").write_text(json.dumps({"fleets": inventories}, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(checks)} UBL hardware profiles in {out}")


if __name__ == "__main__":
    main()
