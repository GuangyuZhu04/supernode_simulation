"""Small analytical checks and input-size-independent replay budgets."""
import pytest

from supernode_sim.fidelity_network import NetworkSpec, network_probe


def probe(level, payload=3200, *, peers=4, latency=0, domain='SU', **options):
    defaults = dict(payload_bytes=100, header_bytes=0, flit_bytes=10,
                    buffer_bytes=300, xon_bytes=100, xoff_bytes=200, ecn_bytes=200,
                    feedback_s=1, credit_return_s=2)
    return network_probe(NetworkSpec(**(defaults | options)), level=level, domain=domain,
                         payload_bytes=payload, bandwidth_Bps=100, latency_s=latency, peers=peers)


@pytest.mark.parametrize('level', [2, 3, 4])
def test_bounded_window_and_conservation(level):
    empty = probe(level, 0, latency=5, peers=0)
    assert empty['service_s'] == empty['wire_bytes'] == empty['sampled_events'] == 0
    sample = probe(level, 3200, peers=100_000)
    projected = probe(level, 20_000_000_000_000, peers=200_000)
    assert projected['projected'] and not sample['projected']
    assert projected['packet_count'] == 200_000_000_000
    assert projected['wire_bytes'] == 40_000_000_000_000
    assert projected['service_s'] >= projected['wire_bytes']/2/100
    assert sample['sampled_packets'] == projected['sampled_packets'] == 32
    assert sample['sampled_events'] == projected['sampled_events'] <= 65536
    assert projected['ingress_sources'] <= 2
    with pytest.raises(ValueError, match='max_sample_events'):
        probe(level, max_sample_events=1)


def test_l2_four_hops_charge_header_tail_fill_and_latency_once():
    # Sent packets 110, 110, 60.5 B. Additional pipeline fill is 3 x 110 B.
    for budget in (2, 32):
        r = probe(2, 250.5, domain='SO', header_bytes=10, latency=7, sample_packets=budget)
        assert r['packet_count'] == 3
        assert r['wire_bytes'] == 4 * 280.5
        assert r['service_s'] == pytest.approx(7 + (280.5 + 3*110)/100)
        assert r['sampled_packets'] == min(3, budget)
    assert probe(2, 12, latency=1)['service_s'] == pytest.approx(1.24)


@pytest.mark.parametrize('bad', [dict(peers=-2), dict(payload=-1), dict(latency=float('inf')),
                                 dict(domain='other'), dict(payload=float('nan'))])
def test_invalid_inputs(bad):
    with pytest.raises(ValueError):
        probe(2, **bad)


def test_l3_finite_fifo_defers_without_losing_payload():
    r = probe(3, pfc_enabled=False, ecn_enabled=False)
    assert r['peak_buffer_bytes'] == 300 and r['upstream_holds'] > 0
    assert r['queue_wait_s'] > 0
    assert r['wire_bytes'] == 6400
    assert r['service_s'] == pytest.approx(33)
    with pytest.raises(ValueError, match='buffer_bytes'):
        probe(3, buffer_bytes=99, pfc_enabled=False, ecn_enabled=False)


def test_l3_delayed_pause_and_rate_feedback_affect_injection():
    baseline = probe(3, pfc_enabled=False, ecn_enabled=False)
    pfc = probe(3, ecn_enabled=False)
    ecn = probe(3, pfc_enabled=False)
    assert pfc['pfc_pauses'] > 0 and not pfc['ecn_marks']
    assert ecn['ecn_marks'] > 0 and not ecn['pfc_pauses']
    assert ecn['min_rate_fraction'] < 1
    assert min(pfc['service_s'], ecn['service_s']) > baseline['service_s']
    # A late notification cannot change packets that have already departed.
    late = probe(3, feedback_s=100)
    assert late['service_s'] == pytest.approx(baseline['service_s'])
    with pytest.raises(ValueError, match='xon_bytes'):
        probe(3, xon_bytes=200)


def test_l3_line_rate_drain_precedes_simultaneous_arrival():
    spec = NetworkSpec(xon_bytes=4096, xoff_bytes=8320, ecn_bytes=8320, max_incast=1)
    r = network_probe(spec, level=3, domain='SO', payload_bytes=32*4096,
                      bandwidth_Bps=70e9, latency_s=2.5e-6, peers=100_000)
    assert r['pfc_pauses'] == r['ecn_marks'] == r['queue_wait_s'] == 0
    assert r['peak_buffer_bytes'] == 4160


def test_l4_credit_return_time_and_flit_padding():
    # 25 B fits three 10 B flits. With a single slot each waits for the
    # previous flit to clear the two-hop route and a 2 s credit return.
    r = probe(4, 25, credit_flits=1)
    assert r['wire_bytes'] == 60
    assert r['sampled_flits'] == r['credit_returns'] == 3
    assert r['service_s'] == pytest.approx(3*.2 + 2*2)
    assert r['peak_buffer_bytes'] <= 10
    assert probe(4, 25, credit_flits=3)['service_s'] == pytest.approx(.4)
    assert probe(4, 25, su_hops=1)['service_s'] == pytest.approx(.3)
    with pytest.raises(ValueError, match='max_sample_events'):
        probe(4, 10**15, payload_bytes=10**10, flit_bytes=1)
