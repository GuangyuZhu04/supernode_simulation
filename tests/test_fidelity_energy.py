"""Synthetic joule and one-node thermal checks for an L4 step."""
import json
import math

import pytest

from supernode_sim.fidelity_energy import EnergySpec, project_energy


def params(**overrides):
    data = dict(source={'status': 'assumed', 'description': 'Synthetic arithmetic check'},
                fp8_pj_per_flop=2, adam_pj_per_flop=5, hbm_pj_per_byte=3,
                fabric_pj_per_byte_hop=4, static_board_w=10)
    return EnergySpec.model_validate({**data, **overrides})


def case(cards=100_000):
    return dict(status='feasible', level='L4', cards=cards, step_time_s=2,
                workload={'effective_tokens': cards * 20},
                operator_work_per_rank={'gemm': {'flops': 3e12}, 'adam': {'flops': 1e12}},
                compute_probes={'gemm': {'executed_flops': 2e12, 'equivalent_calls': 2.5}},
                projected_wire_bytes=5e12, hbm_access_bytes=1e12)


def test_padded_work_board_and_external_energy_scale_once():
    single = project_energy(params(), case())
    assert single['components_j_per_card'] == dict(fp8=10, adam=5, hbm=3, static_board=20)
    assert single['board_energy_j_per_card'] == 38
    assert single['board_power_w'] == 19
    assert single['fabric_energy_j_per_card'] == 20
    assert single['cluster_energy_j_per_step'] == 58 * 100_000
    assert single['thermal'] is None
    double = project_energy(params(), case(200_000))
    assert double['cluster_power_w'] == 2 * single['cluster_power_w']
    assert double['joules_per_token'] == single['joules_per_token'] == 58 / 20
    assert json.loads(json.dumps(double, allow_nan=False)) == double


def test_step_rc_uses_board_only_and_distinguishes_threshold_from_asymptote():
    node = dict(ambient_c=20, initial_c=20, resistance_k_per_w=1,
                capacitance_j_per_k=2, threshold_c=35)
    t = project_energy(params(thermal=node), case())['thermal']
    assert t['steady_state_c'] == 39
    assert t['end_of_step_c'] == pytest.approx(39 - 19 / math.e)
    assert not t['threshold_reached'] and t['steady_state_above_threshold']
    assert project_energy(params(thermal=node, fabric_pj_per_byte_hop=0), case())['thermal'] == t
    cooling = dict(node, initial_c=60, threshold_c=55)
    t = project_energy(params(thermal=cooling), case())['thermal']
    assert t['threshold_reached'] and t['end_of_step_c'] < 55
    del node['threshold_c']
    assert project_energy(params(thermal=node), case())['thermal']['threshold_reached'] is None


@pytest.mark.parametrize('bad', [dict(source={}), dict(source=dict(status='assumed', description=' ')),
                                 dict(fp8_pj_per_flop=-1), dict(hbm_pj_per_byte=True),
                                 dict(static_board_w=float('inf')), dict(thermal={'ambient_c': 10})])
def test_coefficients_and_source_must_be_explicit(bad):
    with pytest.raises(ValueError):
        params(**bad)


def test_reject_incomplete_work_ledger():
    for invalid in (dict(status='infeasible'), dict(level='L3'), dict(step_time_s=0),
                    dict(compute_probes={}), dict(projected_wire_bytes=-1)):
        with pytest.raises(ValueError):
            project_energy(params(), {**case(), **invalid})
