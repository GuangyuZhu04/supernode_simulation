import json
from itertools import product
from pathlib import Path

import pytest
from pydantic import ValidationError

from supernode_sim.case_studies.weak_scaling.inputs import Bucket, Dataset, Study, installation
from supernode_sim.case_studies.weak_scaling.performance import local_peer_fraction
from supernode_sim.case_studies.weak_scaling.recovery import Policy, Replay
from supernode_sim.case_studies.weak_scaling.report import _dataset_totals, run_bundle
from supernode_sim.case_studies.weak_scaling.study import Experiment, Point, design
from supernode_sim.config import read_data
from supernode_sim.reliability import Incident


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
MANIFEST = EXAMPLES / 'training_weak_scaling_10t.yaml'
DATA = EXAMPLES / 'training_weak_scaling_dataset_example.yaml'


@pytest.mark.parametrize(('cards','expected'), [(10000, (2500,5000)), (100000, (25000,50000)), (200000, (50000,100000))])
def test_example_counts_distinct_attention_tokens_once(cards, expected):
    b = Bucket(name='8K', sequence_length=8192)
    for local, batch in zip((2048, 4096), expected):
        w = b.workload(local, cards)
        assert w['global_batch_size'] == batch
        assert w['reserved_tokens'] == w['effective_tokens'] == cards*local == 8192*batch
    with pytest.raises(ValidationError):
        Bucket(name='8K', sequence_length=8192, global_batch_size=1)


def test_packing_keeps_document_boundaries_and_convergence_counts():
    packed = Bucket(name='packed', sequence_length=8192, batching='packed', document_lengths=[4000,3000])
    padded = Bucket(name='padded', sequence_length=8192, document_lengths=[7000])
    a, b = (bucket.workload(2048, 100000, 30000) for bucket in (packed,padded))
    assert a['effective_tokens'] == b['effective_tokens'] == 25000*7000
    assert a['processed_tokens'] < b['processed_tokens'] == 25000*8192
    assert a['processed_pairs'] == a['useful_pairs'] == 25000*(4000*4001+3000*3001)//2
    assert b['processed_pairs'] > b['useful_pairs'] > a['useful_pairs']
    assert a['convergence'] == 'exceeds_limit' and b['convergence'] == 'within_supplied_limit'
    for local, n in [(3000, 100000), (2048, 100001), (16384, 100000)]:
        with pytest.raises(ValueError):
            packed.workload(local, n)


def test_uniform_peer_traffic_matches_explicit_members_even_at_partial_su():
    for size,stride,su,groups in product((1,2,5), (1,3,8), (4,8,12), (2,7)):
        cards = size*stride*groups
        pairs = [(start+lane+i*stride,start+lane+j*stride)
                 for start in range(0,cards,size*stride) for lane in range(stride)
                 for i in range(size) for j in range(size) if i != j]
        expected = sum(a//su == b//su for a,b in pairs)/len(pairs) if pairs else 0.
        assert local_peer_fraction(size,stride,su,cards) == pytest.approx(expected)


def test_matrix_membership_feasible_rounding_and_effective_mfu():
    study = Study.model_validate(read_data(MANIFEST))
    dataset = Dataset.model_validate(read_data(DATA))
    matrix = design(study)
    assert set(matrix[Point()]) == {1,2,3,4,5}
    assert sum(3 in cases for cases in matrix.values())*len(study.local_sequence_lengths) == 18
    assert {p.model for p in matrix} == {'2T','10T','20T'}
    assert installation(100000,1024,4,2048,'nearest') == 100352
    assert installation(100000,1024,4,2048,'at_most') == 98304
    assert installation(3072,1024,4,2048,'nearest') == 2048
    emitted = []
    experiment = Experiment(study,dataset,emitted.append)
    row = experiment.evaluate(Point(), dataset.buckets[0], 2048, study.fsdp_sizes)
    candidates = [c for c in emitted if c['status']=='feasible']
    distance = min(abs(c['installed']-100000) for c in candidates)
    assert row['effective_mfu'] == max(c['effective_mfu'] for c in candidates if abs(c['installed']-100000)==distance)
    assert row['active'] == row['outer_dp']*row['fsdp']
    assert row['expert_fsdp']*row['ep'] == row['fsdp']
    assert row['effective_mfu'] == pytest.approx(row['mfu']*row['ttr'])
    assert row['net_tokens_s'] == pytest.approx(row['active']*row['effective_per_card_tokens_s'])
    assert row['per_card_tokens_s'] == pytest.approx(2048/row['step_time_s'])
    inventory = experiment.inventory['10T']
    assert row['training_flops_per_step'] == pytest.approx(
        6*inventory['active_params']*row['effective_tokens'] + 12*7168*61*row['useful_pairs'])
    assert row['executed_model_flops_per_step'] == pytest.approx(4/3*row['training_flops_per_step'])
    assert sum(row['hbm_components_bytes'].values()) == pytest.approx(row['hbm_peak_bytes'])
    assert sum(v['exposed_s'] for v in row['traffic_by_axis'].values()) == pytest.approx(row['comm_exposed_s'])
    assert sum(row['recovery_wall_fractions'].values()) == pytest.approx(1)
    assert row['observed_global_batch_sizes'] == [row['global_batch_size']]
    assert experiment.baseline('20T', dataset.buckets[0],2048)['active'] > 1024


def test_three_outer_dp_policies_share_the_fault_and_charge_the_reassigned_work(monkeypatch):
    study = Study.model_validate(read_data(MANIFEST))
    recovery = study.recovery.model_copy(update={'horizon_s': 1200, 'trials': 1, 'checkpoint_write_s': 0})
    replay = Replay(recovery)
    def one_failure(campaign, layout, trial):
        device = campaign.faults['device']
        return [Incident(10, 'device', 0, device.detect_s, device.repair_s, 'trace')]
    monkeypatch.setattr('supernode_sim.case_studies.weak_scaling.recovery.fault_trace', one_failure)
    row = dict(step_time_s=5, effective_tokens=1200, mfu=.6, global_batch_size=12,
               gradient_accumulation=1, redistributable_step_fraction=.5)
    policies = {p.policy.batch_policy: p.policy for p in design(study) if p.policy.mode == 'replica_isolation'}
    results = {name: replay.evaluate((8, 4, 8, 2), policy, row, 6, detail=True) for name, policy in policies.items()}
    wait, fixed, shrink = (results[k] for k in ('wait_for_all', 'fixed_reshuffle', 'shrink'))
    assert wait['trace_sha256'] == fixed['trace_sha256'] == shrink['trace_sha256']
    assert wait['observed_global_batch_sizes'] == fixed['observed_global_batch_sizes'] == [12]
    assert shrink['observed_global_batch_sizes'] == [9, 12]
    assert shrink['first_commit_latency_s']['p50'] == 35
    assert fixed['first_commit_latency_s']['p50'] == 37.5
    assert wait['first_commit_latency_s']['p50'] == wait['full_capacity_latency_s']['p50'] + 5 == 725
    assert fixed['full_throughput_latency_s']['p50'] >= fixed['full_capacity_latency_s']['p50']
    assert fixed['degraded_window_fraction'] > wait['degraded_window_fraction'] == 0
    spare = replay.evaluate((8, 4, 6, 2), Policy(mode='local_spare', spares=1), row, 6, detail=True)
    assert spare['first_trial_incidents'][0]['state_loaded_at_s'] - 10 == spare['single_card_state_ready_budget_s'] == 180
    assert spare['first_trial_incidents'][0]['physical_repaired_at_s'] - 10 == 615


def test_dataset_distribution_uses_time_weighting_and_complete_coverage():
    data = Dataset(name='two buckets', source={}, buckets=[dict(name='a',sequence_length=8,count=400),
                   dict(name='b',sequence_length=8,count=200,document_lengths=[4])])
    base = dict(model='10T', hardware='950DT', target=8, su=4, variant='reference', local_sequence_length=4,
                status='feasible', global_batch_size=4, active=8)
    rows = [dict(base, id='a', bucket='a', step_time_s=2, ttr=.5),dict(base, id='b', bucket='b', step_time_s=4, ttr=1)]
    aggregate, = _dataset_totals(data,rows)
    assert aggregate['throughput_tokens_s'] == 4000/400
    assert aggregate['net_tokens_s'] == 4000/600
    rows[1]['status'] = 'infeasible'
    assert _dataset_totals(data,rows)[0]['status'] == 'incomplete'


def test_unbound_plan_and_snapshot_replay(tmp_path):
    run_bundle(MANIFEST,None,tmp_path)
    result = json.loads((tmp_path/'study.json').read_bytes())
    assert result['status'] == 'awaiting_dataset' and result['dataset'] is None and not result['results']
    assert set(result['model_validation']) == {'2T','10T','20T'}
    assert {r['model'] for r in result['trend_projections']} == {'50T','100T'}
    assert not result['nominal_workloads']
    settings = Study.model_validate(json.loads((tmp_path/'manifest.json').read_bytes()))
    assert settings.hardware['970DT'].su_rtt_us[12288] == 2
    assert (tmp_path/'report.html').is_file() and (tmp_path/'reproduce.py').is_file()


def test_nonintegral_cp_produces_explicit_infeasible_results(tmp_path):
    path = tmp_path/'incompatible.json'
    path.write_text(json.dumps({'name':'odd', 'source':{}, 'buckets':[{'name':'odd','sequence_length':3001}]}))
    output = tmp_path/'run'
    summary = run_bundle(MANIFEST,path,output)
    assert summary['status'] == 'no_feasible_cases'
    bundle = json.loads((output/'study.json').read_bytes())
    assert all(r['status']=='infeasible' and r['reason'] and 'mfu' not in r for r in bundle['results'])
    assert all(r['status']=='incomplete' for r in bundle['dataset_totals'])
