"""Scaling invariants use structural bounds, never CI wall-time thresholds."""
import json
from pathlib import Path

import pytest

from supernode_sim.config import read_data
from supernode_sim.training_fidelity import FidelityStudy, LEVELS, run_training_fidelity, write_fidelity_report


EXAMPLE = Path(__file__).resolve().parents[1] / 'examples/training_fidelity.yaml'


def test_exact_matrix_and_bounds(tmp_path):
    result = run_training_fidelity(EXAMPLE)
    assert result['status'] == 'complete'
    cases = result['cases']
    assert len(cases) == 4 * len(LEVELS)
    for c in cases:
        assert c['cards'] in (100_000, 200_000)
        assert c['workload']['effective_tokens'] == c['cards'] * 2048
        assert c['workload']['global_batch_size'] == c['cards'] // 4
        assert c['expansion']['layer_templates'] == 3
        assert c['expansion']['rank_templates'] == 1
        assert c['hbm_peak_bytes'] == pytest.approx(sum(c['hbm_components_bytes'].values()))
        assert c['mfu'] == pytest.approx(c['training_flops_per_step'] / c['cards'] / 2e15 / c['step_time_s'])
        if c['level'] == 'L0':
            assert c['step_time_s'] == max(c['resource_bounds_s'].values())
    write_fidelity_report(result, tmp_path)
    assert json.loads((tmp_path/'result.json').read_text(encoding='utf8'))['cases'] == cases
    assert len((tmp_path/'cases.csv').read_text(encoding='utf-8-sig').splitlines()) == len(cases) + 1


def test_capacity_and_exact_layout_are_not_silently_relaxed():
    data = read_data(EXAMPLE)
    data['hardware']['hbm_bytes'] = 100e9
    result = run_training_fidelity(data)
    assert result['status'] == 'partial'
    for c in result['cases']:
        if c['model'] == '20T':
            assert c['reason'] == 'HBM capacity' and 'step_time_s' not in c
    data['cards'] = [100001]
    with pytest.raises(ValueError, match='exact multiples'):
        FidelityStudy.model_validate(data)


def test_no_rank_or_layer_materialization_in_extreme_study():
    data = read_data(EXAMPLE)
    data['cards'] = [10**12]
    data['models']['10T']['layers'] = 10**8
    data['hardware']['hbm_bytes'] = 1e25
    for c in run_training_fidelity(data)['cases']:
        assert c['status'] == 'feasible'
        assert c['expansion']['rank_templates'] == 1
        assert c['expansion']['layer_templates'] == 3
        assert c['step_time_s'] > 0


def test_repeated_schedule_and_traffic_agree_with_resource_accounting():
    rows = run_training_fidelity(EXAMPLE)['cases']
    for c in rows:
        if c['level'] == 'L0':
            continue
        base = next(b for b in rows if (b['model'], b['cards'], b['level']) == (c['model'], c['cards'], 'L0'))
        for field in ('training_flops_per_step', 'hbm_peak_bytes', 'su_sent_bytes', 'so_sent_bytes'):
            assert c[field] == base[field]
        assert c['step_time_s'] >= base['step_time_s']
        assert c['compute_service_s'] + c['comm_exposed_s'] == pytest.approx(c['step_time_s'])
        dag = c['phase_graph']
        assert len(dag) <= 20
        assert dag['adam']['end_s'] == pytest.approx(c['step_time_s'])
        for stage in dag.values():
            assert stage['duration_s'] >= 0
            assert stage['start_s'] == max((dag[p]['end_s'] for p in stage['deps']), default=0.)
        assert sum(node['duration_s'] for node in dag.values()) == pytest.approx(
            c['compute_service_s'] + c['comm_service_s'])
        dp = c['comm_by_collective']['dp_gradient_ar']
        assert dp['group'] == c['cards'] // 4000
        assert dp['su_bytes'] == 0 and dp['so_bytes'] > 0


def test_disabling_overlap_exposes_all_communication():
    data = read_data(EXAMPLE)
    data['schedule']['overlap_efficiency'] = 0
    for c in run_training_fidelity(data, ['L1'])['cases']:
        assert c['comm_exposed_s'] == c['comm_service_s']
        assert not any(c['overlap_s'].values())


def test_packet_and_tile_windows_conserve_work_with_bounded_expansion():
    result = run_training_fidelity(EXAMPLE, list(LEVELS)[2:])
    budget = result['config']['network']
    for c in result['cases']:
        assert len(c['compute_probes']) == 3
        for name, probe in c['compute_probes'].items():
            work = c['operator_work_per_rank'][name]
            assert probe['logical_flops']*probe['equivalent_calls'] == pytest.approx(work['flops'])
            assert probe['pipeline_k_slices'] <= 2
            assert c['operator_service_s'][name] >= probe['service_s']*probe['equivalent_calls']
        paths = c['network_probes'].values()
        assert len(paths) <= 14
        assert c['expansion']['sampled_packets'] <= len(paths)*budget['sample_packets']
        assert c['expansion']['sampled_events'] <= len(paths)*budget['max_sample_events']
        assert c['projected_packets'] > c['expansion']['sampled_packets']
        for domain in ('SU', 'SO'):
            payload = sum(p['payload_bytes']*p['rounds'] for p in paths if p['domain'] == domain)
            assert payload == pytest.approx(c[domain.lower()+'_sent_bytes'])
        assert c['projected_wire_bytes'] >= c['su_sent_bytes'] + c['so_sent_bytes']


def test_projection_changes_timing_without_repricing_startup_or_payload():
    data = read_data(EXAMPLE)
    base = run_training_fidelity(data, ['L1'])['cases'][0]
    data['network'] = dict(su_hops=1, so_hops=1, header_bytes=0)
    direct = run_training_fidelity(data, ['L2'])['cases'][0]
    assert direct['comm_service_s'] == pytest.approx(base['comm_service_s'])
    data['network']['header_bytes'] = 128
    data['compute'] = dict(input_buffers=1)
    slower = run_training_fidelity(data, ['L2'])['cases'][0]
    assert slower['comm_service_s'] > direct['comm_service_s']
    assert slower['compute_service_s'] > direct['compute_service_s']
    assert slower['comm_by_collective'] == direct['comm_by_collective']
    assert slower['step_time_s'] > direct['step_time_s']


def test_routed_expert_gemm_receives_a_chunk_from_the_entire_ep_group():
    data = read_data(EXAMPLE)
    for ep in (8, 32):
        data['ep'] = ep
        for c in run_training_fidelity(data, ['L2', 'L3'])['cases']:
            model = data['models'][c['model']]
            m = c['compute_probes']['routed_experts']['shape']['m']
            partitions = (model['experts']//ep)*data['schedule']['moe_chunks']
            tokens = data['local_sequence_length']*model['top_k']
            assert (m-1)*partitions < tokens <= m*partitions


def test_l3_local_mechanisms_feed_the_step_and_retain_logical_flops():
    data = read_data(EXAMPLE)
    data['cards'] = [100000]
    data['models'].pop('20T')

    def case(**changes):
        return run_training_fidelity({**data, **changes}, ['L3'])['cases'][0]

    base = case()
    stats = base['sample_metrics']
    assert 0 < stats['l2_hit_fraction'] < 1
    assert stats['pfc_pauses'] and stats['ecn_marks']
    single_set = case(compute=dict(l2_sets=1, l2_ways=1))
    conflict = case(compute=dict(ub_stride_bytes=512))
    assert single_set['hbm_access_bytes'] > base['hbm_access_bytes']
    assert conflict['sample_metrics']['bank_conflict_cycles'] > stats['bank_conflict_cycles']
    assert conflict['step_time_s'] > base['step_time_s']
    assert base['training_flops_per_step'] == conflict['training_flops_per_step']
    no_feedback = case(network=dict(sample_packets=128, ecn_enabled=False, pfc_enabled=False))
    assert no_feedback['comm_service_s'] < base['comm_service_s']
    assert no_feedback['projected_wire_bytes'] == base['projected_wire_bytes']
