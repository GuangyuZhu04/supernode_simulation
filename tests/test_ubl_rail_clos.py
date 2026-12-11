"""SO reachability and bandwidth at the physical sizes of the UBL study."""
from pathlib import Path

import pytest

from supernode_sim.case_studies.weak_scaling.ubl_rails import (
    CARDS_PER_GROUP, GROUPED_FLEETS, card_so_inventory, grouped_fleet_layout, grouped_scale_out, rail_settings,
)
from supernode_sim.collective_calibration import collective_applicability_signature
from supernode_sim.config import HardwareSpec, read_data
from supernode_sim.core import Graph
from supernode_sim.engine import simulate
from supernode_sim.topology import Topology


@pytest.mark.parametrize("groups,ports", [(100, 819_200), (200, 1_638_400)])
def test_dedicated_card_so_cables(groups, ports):
    inventory = card_so_inventory(groups)
    assert inventory["fleet_endpoint_links"] == ports
    assert inventory["so_links_per_card"] == 8
    assert inventory["so_links_per_ubl"] == 1024
    assert inventory["so_links_per_group"] == 8192
    assert inventory["line_nominal_Bps"] == 50e9
    assert inventory["so_ports_aggregated_per_card"] == 4
    assert inventory["l1_attachments_per_card"] == 1
    assert inventory["lanes_per_l1_down_port"] == 4
    assert inventory["card_l1_effective_Bps_per_direction"] == 80e9
    assert inventory["fleet_l1_downlinks"] == 1024 * groups


def hardware(cards, algorithm='shortest_hop'):
    profile = Path(__file__).resolve().parents[1] / 'profiles/hardware/ascend_ubl_8192_rail_clos.yaml'
    hw = read_data(profile)['hardware']
    hw.update(npu_count=cards, routing_algorithm=algorithm)
    hw['scale_out'].update(grouped_scale_out() if cards in GROUPED_FLEETS else rail_settings(cards))
    return hw


@pytest.mark.parametrize('algorithm', ['shortest_hop', 'ecmp_hash'])
@pytest.mark.parametrize('cards,rails,all_cards', [
    (8192, 8, True), (16384, 8, True), (98304, 16, False), (196608, 16, False),
])
def test_so_reachability_between_first_and_last_ubl(cards, rails, all_cards, algorithm):
    spec = HardwareSpec.model_validate(hardware(cards, algorithm))
    assert spec.scale_out.rail_count == rails
    assert spec.scale_out.rail_connectivity == ('all_cards' if all_cards else 'same_number')
    topology = Topology(spec.model_dump(), {})
    last_slot = cards - 16
    first_ubl_leaves = {}
    last_ubl_leaves = {}
    for source_number in range(16):
        for destination_number in range(16):
            source = f'npu{source_number}'
            destination = f'npu{last_slot + destination_number}'
            for src, dst in [(source, destination), (destination, source)]:
                if not all_cards and source_number != destination_number:
                    with pytest.raises(ValueError):
                        topology.path(src, dst)
                    continue
                path = topology.path(src, dst)
                edges = [topology.links[link] for link in path]
                assert [edge['domain'] for edge in edges] == ['SO'] * 4
                nodes = [edges[0]['src'], *(edge['dst'] for edge in edges)]
                assert nodes[0] == src and nodes[-1] == dst
                assert '.leaf' in nodes[1] and '.spine' in nodes[2] and '.leaf' in nodes[3]
                assert nodes[1] != nodes[3]
                assert all(left['dst'] == right['src'] for left, right in zip(edges, edges[1:]))
                assert [edge['bandwidth_Bps'] for edge in edges] == [
                    40e9, 128 // rails * 40e9, 128 // rails * 40e9, 40e9,
                ]
                if src == source:
                    assert first_ubl_leaves.setdefault(source_number % rails, nodes[1]) == nodes[1]
                    assert last_ubl_leaves.setdefault(destination_number % rails, nodes[3]) == nodes[3]
    assert len(set(first_ubl_leaves.values())) == len(set(last_ubl_leaves.values())) == rails


def test_within_ubl_su_is_preserved_and_does_not_bridge_isolated_so_rails():
    topology = Topology(hardware(98304), {})
    local = topology.transfer('local', 'npu0', 'npu127', 1024)
    assert local.metadata['domains'] == ['SU']
    assert local.metadata['physical_bytes_by_domain'] == {'SU': 4 * 1024}
    assert topology.resources['npu0.SU.tx'].capacity == 320e9
    for src, dst in [('npu0', 'npu127'), ('npu127', 'npu0')]:
        with pytest.raises(ValueError):
            topology.transfer('so-only', src, dst, 1024, domain='SO')
    # Even in one UBL, a forced SO route reaches a different slot's same-number card.
    so = topology.transfer('same-number', 'npu0', 'npu16', 1024, domain='SO')
    assert so.metadata['domains'] == ['SO']
    assert topology.transfer('su-again', 'npu0', 'npu16', 1024).metadata['domains'] == ['SU']


def test_cross_number_traffic_cannot_override_so_isolation_with_a_local_su_hop():
    params = hardware(98304, 'ecmp_hash')
    topology = Topology(params, {})
    so_path = topology.path('npu0', 'npu128')
    su_path = topology.path('npu128', 'npu129')
    params['routes'] = {'npu0->npu129': list(so_path + su_path)}
    with pytest.raises(ValueError):
        Topology(params, {}).path('npu0', 'npu129')


def test_so_transfer_accounts_for_each_hop_and_one_per_card_injection():
    # Two UBLs suffice to time concurrent sends over distinct destination rails.
    params = hardware(8192)
    params['npu_count'] = 256
    topology = Topology(params, {})
    graph = Graph()
    topology.populate(graph)
    for dst in ('npu128', 'npu129'):
        transfer = topology.transfer(f'send-{dst}', 'npu0', dst, 40e9)
        graph.events.append(transfer)
        assert transfer.metadata['physical_bytes_by_domain'] == {'SO': 4 * 40e9}
        assert transfer.work['npu0.SO.tx'] == transfer.work[f'{dst}.SO.rx'] == 40e9
        assert transfer.work['cpu0.nic.tx'] == transfer.work['cpu8.nic.rx'] == 40e9
    assert graph.resources['npu0.SO.tx'].capacity == 40e9
    assert graph.resources['cpu0.nic.tx'].capacity == 16 * 40e9
    assert simulate(graph)['duration_s'] == pytest.approx(2 + 4 * params['scale_out']['latency_s'], abs=1e-10)


def test_guarded_collective_signature_distinguishes_rail_layouts():
    params = hardware(8192)
    params['npu_count'] = 256

    def signature():
        return collective_applicability_signature(params, ['npu0', 'npu128'], 'all_gather', 1024)

    signatures = [signature()]
    params['scale_out']['rail_count'] = 16
    signatures.append(signature())
    params['scale_out']['rail_connectivity'] = 'same_number'
    signatures.append(signature())
    params['leaf_size'] = 8
    signatures.append(signature())
    assert len(set(signatures)) == 4


@pytest.mark.parametrize('cards', GROUPED_FLEETS)
def test_grouped_wiring_matches_slots_leaves_and_rail_ports(cards):
    hw = HardwareSpec.model_validate(hardware(cards)).model_dump()
    topology = Topology(hw, {})
    groups = cards // CARDS_PER_GROUP
    layout = grouped_fleet_layout(groups)
    assert layout['pc16s_per_ubl'] == 8 and layout['pc16s_per_group'] == 64
    assert layout['ubl']['effective_l1_access_Bps'] == 10.24e12
    assert layout['level1_per_group']['active_downlinks'] == 16 * 64
    assert layout['level1_per_group']['effective_access_Bps'] == 81.92e12
    assert layout['level1_per_group']['effective_rail_egress_Bps'] == 640e9
    assert layout['level2']['active_ports_per_side_per_rail'] == [groups // 2] * 2

    # Position j of every PC16 connects to L1 j. Group crossings additionally use its spine.
    for rail in range(16):
        src = f'npu{rail}'
        for ubl in range(1, 8):
            path = topology.path(src, f'npu{ubl * 128 + rail}')
            assert len(path) == 2 and topology.links[path[0]]['dst'] == f'so.group0.rail{rail}.leaf'
            assert topology.links[path[-1]]['leaf_down_port'] == ubl * 8
        for group in (1, 2, groups - 1):
            dst = f'npu{group * CARDS_PER_GROUP + rail}'
            path = topology.path(src, dst)
            edges = [topology.links[eid] for eid in path]
            assert [edge['dst'] for edge in edges] == [
                f'so.group0.rail{rail}.leaf', f'so.rail{rail}.spine', f'so.group{group}.rail{rail}.leaf', dst,
            ]
            assert edges[1]['spine_port'] == 'A0'
            assert edges[2]['spine_port'] == ('B' if group % 2 else 'A') + str(group // 2)
            assert [edge['bandwidth_Bps'] for edge in edges] == [80e9, 40e9, 40e9, 80e9]
        for offset in (128, 1024):
            with pytest.raises(ValueError, match='No directed SO route'):
                topology.path(src, f'npu{offset + (rail + 1) % 16}')


@pytest.mark.parametrize('pairs,seconds,hops', [
    ([(i, 1024 + i) for i in range(16)], 1, 4),   # All 16 PC16 positions use different rails.
    ([(0, 1024), (16, 1040)], 2, 4),              # Distinct slots share one rail port.
    ([(0, 1024), (17, 1041)], 1, 4),              # Distinct slots and rail ports.
    ([(0, 1024), (1024, 0)], 1, 4),               # Full-duplex port.
    ([(0, 128), (16, 144)], 0.5, 2),              # Same L1, distinct dedicated x4 ports.
    ([(i, i ^ 128) for i in range(1024)], 0.5, 2),  # All NPUs transmit to peer UBLs within the group.
    ([(i, 1024 + i) for i in range(1024)], 64, 4), # The same payload traverses all 16 rail ports.
])
def test_grouped_concurrent_40GB_transfers(pairs, seconds, hops):
    hw = hardware(GROUPED_FLEETS[0])
    hw['npu_count'] = 2 * CARDS_PER_GROUP
    topology = Topology(hw, {})
    graph = Graph()
    topology.populate(graph)
    for src, dst in pairs:
        event = topology.transfer(f'{src}-{dst}', f'npu{src}', f'npu{dst}', 40e9)
        assert event.metadata['physical_bytes_by_domain'] == {'SO': hops * 40e9}
        graph.events.append(event)
    assert simulate(graph)['duration_s'] == pytest.approx(seconds + hops * hw['scale_out']['latency_s'],
                                                          rel=0, abs=1e-9)


def test_grouped_clos_rejects_incomplete_group_or_exhausted_spine_ports():
    hw = hardware(GROUPED_FLEETS[1])
    for cards, reason in [(204_800 - 128, 'complete groups'), (201 * CARDS_PER_GROUP, 'ports')]:
        with pytest.raises(ValueError, match=reason):
            HardwareSpec.model_validate({**hw, 'npu_count': cards})
