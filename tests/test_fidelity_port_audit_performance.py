"""Shared-port fast paths must preserve the distinction between payload and wire work."""

import pytest

from supernode_sim.fidelity_port_audit import PortAudit


def run(legs_by_operation):
    jobs = []
    rates = {}
    for i, (family, label, legs) in enumerate(legs_by_operation):
        jobs.append(
            dict(
                id=i,
                stream=label,
                family=family,
                port_class=label,
                legs=[dict(size=size, lane='SU', work=work) for size, work in legs],
                ready_s=0,
                start_s=0,
                end_s=1,
                solo_s=1,
                startup_s=0,
            )
        )
        for j in range(len(legs)):
            rates[i, j] = 1.0
    audit = PortAudit(jobs, {'port:x': 100, 'port:y': 72, 'port:z': 50})
    audit.interval(0, 0.25, rates)
    audit.interval(0.25, 1, rates)
    return audit.finish(jobs), list(audit.intervals)


@pytest.mark.parametrize('count', [1, 2])
def test_two_operations_share_several_ports_but_payload_is_charged_once(count):
    # A second leg on the first job selects the general attribution path.
    parts = [(10 / count, {'port:x': 11 / count, 'port:y': 24 / count})] * count
    result, (item,) = run(
        [
            ('ag', 'zeta', parts),
            ('ag', 'alpha', [(20, {'port:x': 22, 'port:y': 48, 'port:z': 50})]),
        ]
    )
    assert item.shared == ('port:x', 'port:y')
    assert item.saturated == ('port:y',)
    assert item.family == {'ag': 30}
    assert result['summary']['weight_weight_saturated_port_s'] == 1
    (family,) = result['pairs']
    assert family['shared_a_bytes'] == 30 and family['shared_b_bytes'] is None
    (classes,) = result['class_pairs']
    assert (classes['class_a'], classes['shared_a_bytes'], classes['shared_b_bytes']) == ('alpha', 20, 10)
    assert [row['shared_a_bytes'] for row in result['pair_ports']] == [33, 72]


def test_identical_port_membership_uses_independent_wire_rates_and_saturation():
    result, (item,) = run(
        [
            ('ag', 'a', [(10, {'port:x': 11, 'port:y': 12, 'port:z': 10})]),
            ('ag', 'b', [(20, {'port:x': 22, 'port:y': 24})]),
            ('combine', 'c', [(30, {'port:x': 33, 'port:y': 36, 'port:z': 30})]),
        ]
    )
    assert item.saturated == ('port:y',)
    assert result['summary']['weight_activation_shared_port_s'] == 1
    ports = [
        (p['port'], p['shared_a_bytes'], p['shared_b_bytes'], p['saturated_port_s'])
        for p in result['pair_ports']
        if p['family_b'] == 'combine'
    ]
    assert ports == [('port:x', 33, 33, 0), ('port:y', 36, 36, 1), ('port:z', 10, 30, 0)]
    assert len(result['class_pairs']) == 3
