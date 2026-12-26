"""Analytical invariants for the representative-rank protocol templates."""

import math

import pytest

from supernode_sim.fidelity_collectives import collective_probe
from supernode_sim.fidelity_contention import replay
from supernode_sim.fidelity_network import NetworkSpec, network_probe


def probe(kind='allgather', size=3, *, spec=None, **options):
    kw = dict(
        level=1,
        ranks=[0, 1, 2, 3],
        rank=0,
        su_size=4,
        bandwidth_Bps={'SU': 100, 'SO': 50},
        latency_s=1,
        payload_bytes={'SU': size},
    )
    kw.update(options)
    return collective_probe(spec or NetworkSpec(), kind=kind, **kw)


@pytest.mark.parametrize('level', range(5))
@pytest.mark.parametrize(
    'kind', ('allreduce', 'reducescatter', 'allgather', 'broadcast', 'alltoallv', 'p2p')
)
def test_per_rail_conservation_and_replay_contract(level, kind):
    sent = {'SU': 196608, 'SO': 393216}
    result = probe(
        kind,
        ranks=[4, 5, 8, 9],
        rank=5,
        level=level,
        payload_bytes=sent,
        latency_s={'SU': 1e-6, 'SO': 2e-6},
        calls=2,
        rendezvous=True,
    )
    legs = []
    for d, leg in result['legs'].items():
        assert leg['payload_bytes'] == sent[d]
        assert leg['duration_s'] >= sent[d] / (100 if d == 'SU' else 50) - 1e-9
        if level >= 2:
            samples = [s for s in result['samples'] if s['domain'] == d]
            assert sum(s['repeats'] * s['payload_bytes'] for s in samples) == pytest.approx(sent[d])
            assert sum(s['repeats'] * s['probe']['packet_count'] for s in samples) == pytest.approx(
                leg['packet_count']
            )
            assert sum(s['repeats'] * s['probe']['wire_bytes'] for s in samples) == pytest.approx(
                leg['wire_bytes']
            )
        legs.append(dict(duration_s=leg['duration_s'], work={d: leg['duration_s']}))
    event = dict(id=1, stream='s', deps=[], startup_s=result['startup_s'], legs=legs)
    (scheduled,) = replay([event], {'SU': 1.0, 'SO': 1.0})
    assert scheduled['end_s'] == pytest.approx(result['service_s'])
    if not level:
        assert not result['samples'] and result['startup_s'] == 0
        assert result['service_s'] == pytest.approx(393216 / 50)


def test_recursive_order_doubling_two_domains_and_phase_counts():
    kw = dict(
        level=2,
        ranks=[0, 1, 4, 5],
        payload_bytes={'SU': 64, 'SO': 128},
        latency_s={'SU': 1.0, 'SO': 3.0},
        spec=NetworkSpec(su_hops=1, so_hops=1, header_bytes=0),
    )
    ag = probe('allgather', **kw)
    rs = probe('reducescatter', **kw)
    ar = probe('allreduce', **(kw | dict(payload_bytes={'SU': 128, 'SO': 256})))
    assert ag['algorithm'] == rs['algorithm'] == ar['algorithm'] == 'recursive'
    assert [x['domain'] for x in ag['samples']] == ['SU', 'SO']
    assert [x['domain'] for x in rs['samples']] == ['SO', 'SU']
    assert ag['service_s'] == rs['service_s'] == pytest.approx(1 + 64 / 100 + 3 + 128 / 50)
    assert ar['service_s'] == pytest.approx(2 * ag['service_s'])
    assert ar['rounds'] == 4
    assert sum(x['repeats'] for x in ar['samples']) == 4
    assert ag['startup_s'] == pytest.approx(4 + 64 / 100)


def test_rendezvous_no_payload_and_unsupported_xor_layout():
    kw = dict(
        level=4, ranks=[0, 4, 1, 5], payload_bytes={'SU': 64, 'SO': 128}, latency_s={'SU': 1.0, 'SO': 3.0}
    )
    normal = probe(**kw)
    sync = probe(**kw, rendezvous=True, calls=2)
    assert normal['algorithm'] == sync['algorithm'] == 'ring'
    assert normal['rendezvous_s'] == 0
    assert sync['rendezvous_s'] == 2 * (1.0 + 3.0)
    with pytest.raises(ValueError, match='matching rail'):
        probe(**kw, algorithm='recursive')
    single = probe(**kw, rendezvous=True)
    assert single['legs'] == normal['legs']
    assert single['service_s'] == pytest.approx(normal['service_s'] + 4)


def test_ring_chunk_forwarding_hides_only_overlapping_propagation():
    # Each of three rounds sends a 250 B shard. 1.5 s from chunk launch
    # to its dependent forwarding does not hold the link when it has a
    # different chunk ready. All three rounds must still serialize 250 B.
    result = probe('allgather', 750, chunk_bytes=50)
    assert result['algorithm'] == 'ring'
    assert result['service_s'] == pytest.approx(1 + 750 / 100)
    assert result['legs']['SU']['messages'] == 15
    assert result['startup_s'] == pytest.approx(1)
    # With a single chunk, each of the three forwards pays latency.
    single = probe('allgather', 750, chunk_bytes=250)
    assert single['service_s'] == pytest.approx(3 * (1 + 250 / 100))
    partial = probe('allgather', 375, chunk_bytes=100)
    assert partial['service_s'] == pytest.approx(1.25 + 1 + 2 * 2)
    assert probe('allreduce', 1500, chunk_bytes=50)['rounds'] == 6


@pytest.mark.parametrize('level', (2, 3, 4))
def test_direct_matches_network_probe_and_calls_have_separate_tails(level):
    spec = NetworkSpec(su_hops=4, payload_bytes=256, header_bytes=64, flit_bytes=32)
    p = network_probe(
        spec, level=level, domain='SU', payload_bytes=257, bandwidth_Bps=100, latency_s=1, peers=1
    )
    q = probe('p2p', 257 * 3, spec=spec, calls=3, level=level)
    assert q['service_s'] == pytest.approx(3 * p['service_s'])
    assert q['legs']['SU']['packet_count'] == 6
    assert q['legs']['SU']['wire_bytes'] == 3 * p['wire_bytes']
    q['samples'][0]['probe']['wire_bytes'] = -1
    assert probe('p2p', 257, spec=spec, level=level)['legs']['SU']['wire_bytes'] == p['wire_bytes']
    direct = probe('alltoallv', 257 * 3, spec=spec, level=level)
    assert direct['legs']['SU']['packet_count'] == 6
    assert direct['rounds'] == 1
    if level > 2:
        assert direct['samples'][0]['probe']['ingress_sources'] == 2


def test_broadcast_critical_path_distinct_from_mean_traffic():
    # 8 ranks, two frames of 4. First transfer to frame leader, then a
    # breadth-first binary tree: two serial stages reach local rank 3.
    q = probe('broadcast', ranks=list(range(8)), payload_bytes={'SU': 30, 'SO': 40})
    assert q['rounds'] == 3
    assert q['service_s'] == pytest.approx((1 + 80 / 50) + 2 * (1 + 80 / 100))
    assert q['legs']['SO']['duration_s'] == pytest.approx(40 / 50)
    # Equal chunks pipeline across tree levels. The root still sends both
    # children. Total critical 2*1 s propagation and 4 chunk serializations.
    chunks = probe('broadcast', size=150, chunk_bytes=100)
    assert chunks['service_s'] == pytest.approx(6)


def test_sampling_budget_bounded_and_network_errors_preserved():
    many = probe(
        'allreduce',
        size=700000000001,
        level=4,
        chunk_bytes=65536,
        ranks=[0, 1, 2],
        spec=NetworkSpec(sample_packets=2),
    )
    assert many['algorithm'] == 'ring'
    assert len(many['samples']) == 2
    assert all(s['probe']['sampled_packets'] <= 2 for s in many['samples'])
    assert many['legs']['SU']['messages'] > 1_000_000
    with pytest.raises(ValueError, match='max_sample_events'):
        probe('p2p', 4096, level=4, spec=NetworkSpec(max_sample_events=1))


def test_empty_and_input_guards():
    assert probe(size=0, ranks=[0], rendezvous=True)['service_s'] == 0.0
    for kw in [
        dict(rank=4),
        dict(rank=True),
        dict(ranks=[0, 0]),
        dict(ranks=[0]),
        dict(ranks=[0, 4]),
        dict(su_size=0),
        dict(level=5),
        dict(level=True),
        dict(size=-1),
        dict(size=math.nan),
        dict(latency_s=-2),
        dict(algorithm='tree'),
        dict(rendezvous=1),
        dict(calls=True),
        dict(chunk_bytes=0),
        dict(payload_bytes={'other': 1}),
        dict(bandwidth_Bps={'SU': 0}),
    ]:
        with pytest.raises(ValueError):
            probe(**kw)


@pytest.mark.parametrize('domain,peer', [('SU', 1), ('SO', 64)])
@pytest.mark.parametrize('size', [1, 4097, (1 << 20) + 1])
def test_turbo2_two_card_exchange_matches_one_four_hop_train(domain, peer, size):
    rate, latency = 400e9 * 0.8 / 2, 2.1e-6
    spec = NetworkSpec(su_hops=4, so_hops=4, sample_packets=128, credit_flits=512)
    raw = network_probe(
        spec, level=4, domain=domain, payload_bytes=size, bandwidth_Bps=rate, latency_s=latency, peers=1
    )
    q = collective_probe(
        spec,
        level=4,
        kind='allgather',
        ranks=[0, peer],
        rank=0,
        su_size=64,
        payload_bytes={domain: size},
        bandwidth_Bps={domain: rate},
        latency_s=latency,
    )
    # The one-byte tail and its 64-byte header occupy one full flit.
    per_hop = ((size // 4096) * 17 + 1) * 256
    assert q['rounds'] == 1
    assert q['legs'][domain]['wire_bytes'] == raw['wire_bytes'] == 4 * per_hop
    assert q['service_s'] == pytest.approx(raw['service_s'], abs=1e-15)
    assert q['service_s'] == pytest.approx(latency + (per_hop + 3 * 256) / rate, abs=1e-15)


def test_turbo2_small_allreduce_pays_every_dependency_even_below_one_packet():
    spec = NetworkSpec(su_hops=4, so_hops=4, credit_flits=512)
    rate, latency = 160e9, 2.1e-6
    # 256 ranks share a 2048-byte tensor. At each recursive round a
    # single packet carries 8, 16, ..., 1024 bytes, then in reverse order.
    q = collective_probe(
        spec,
        level=4,
        kind='allreduce',
        ranks=list(range(256)),
        rank=0,
        su_size=64,
        payload_bytes={'SU': 2 * 63 * 8, 'SO': 2 * 192 * 8},
        bandwidth_Bps={'SU': rate, 'SO': rate},
        latency_s=latency,
        rendezvous=True,
    )
    assert q['algorithm'] == 'recursive' and q['rounds'] == 16
    assert q['rendezvous_s'] == pytest.approx(8 * latency)
    assert [q['legs'][d]['packet_count'] for d in ('SU', 'SO')] == [12, 4]
    wire = 2 * sum(math.ceil((8 * 2**i + 64) / 256) * 256 for i in range(8))
    assert sum(leg['wire_bytes'] for leg in q['legs'].values()) == wire * 4
    expected = (8 + 16) * latency + (wire + 16 * 3 * 256) / rate
    assert q['service_s'] == pytest.approx(expected, abs=1e-15)
