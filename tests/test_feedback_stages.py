"""Verify screening, baseline safeguards, workload invariance and decision scope."""
import csv
import json
from pathlib import Path

import pytest

from supernode_sim.analysis import run
from supernode_sim.cli import main
from supernode_sim.config import Config, load_config, read_data
from supernode_sim.feedback import FeedbackSpec, feedback
from supernode_sim.shortlist import estimate_candidate
from supernode_sim.training_search import TrainingFeedbackSpec
from tests.test_feedback import feedback_module, inference_configuration, single_search, synthetic_result
from tests.test_structured import configuration


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


def test_estimates_choose_only_what_to_run_and_audit_quantifies_regret(monkeypatch):
    calls = []

    def execute(spec, *args, **kwargs):
        calls.append(spec.workload.batch_size)
        return synthetic_result(spec, *args, **kwargs)

    def misleading(spec, _method):
        batch = spec.workload.batch_size
        return {'decode_throughput_tokens_s': 100 * batch, 'pressure': 0.5, 'hbm_bytes': batch}

    monkeypatch.setattr(feedback_module, 'run', execute)
    monkeypatch.setattr(feedback_module, 'estimate_candidate', misleading)
    base = inference_configuration()
    axes = single_search(ttft_s=100, tpot_s=100, decode_batch_sizes=[1, 2, 4], top_k=1,
                         diverse=False, include_baseline=False)
    limited = feedback(base, axes)
    assert calls == [4]
    assert not limited['search_complete']
    assert limited['best']['metrics']['decode_throughput_tokens_s'] == 4
    assert limited['best']['parameters']['decode_batch_size'] == 4
    assert limited['counts']['screened_out'] == 2
    assert limited['pareto_frontier'] == [2]
    assert limited['feasible_boundaries'][0]['candidate_ids'] == [2]
    for row in limited['candidates'][:2]:
        assert not row['metrics'] and row['status'] == 'screened_out'

    calls.clear()
    audit = feedback(base, dict(axes, audit=True))
    assert calls == [1, 2, 4]
    assert audit['search_complete'] and audit['best']['id'] == 1
    assert audit['audit']['grid_best_id'] == 1 and audit['audit']['shortlist_best_id'] == 2
    assert audit['audit']['relative_gap'] == pytest.approx(0.6)
    assert audit['audit']['extra_checks'] == 2
    calls.clear()
    reference = feedback(base, dict(axes, include_baseline=True))
    assert calls == [2, 4]
    assert reference['best']['selection'] == ['baseline']


@pytest.mark.parametrize('engine', ['simulate', 'streaming'])
@pytest.mark.parametrize('screening', ['roofline', 'graph'])
def test_full_audit_preserves_exhaustive_ranking_and_invalid_rows(engine, screening):
    config = inference_configuration()
    axes = single_search(prefill_lengths=[4, 6], decode_batch_sizes=[1, 2], tp_sizes=[1, 2], engine=engine)
    expected = feedback(config, axes)
    result = feedback(config, dict(axes, top_k=1, screening=screening, audit=True))
    assert result['best']['config'] == expected['best']['config']
    assert result['best']['metrics'] == expected['best']['metrics']
    assert result['search_complete'] and result['counts']['invalid_config'] == 4
    assert result['pareto_frontier'] == expected['pareto_frontier']
    assert result['feasible_boundaries'] == expected['feasible_boundaries']
    assert all(r['estimate']['method'] == screening for r in result['candidates'] if 'estimate' in r)
    assert result['audit']['shortlisted'] <= 3


def test_unverified_rows_are_not_no_solution_and_never_get_an_export(tmp_path, capsys):
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(inference_configuration().model_dump()), encoding='utf-8')
    out = tmp_path / 'output'
    args = ['feedback', str(config), '--ttft-s', '1e-30', '--tpot-s', '1', '--top-k', '1',
            '--prefill-lengths', '1', '2', '3', '4', '5', '--decode-batch-sizes', '1', '-o', str(out)]
    assert main(args) == 3
    assert json.loads(capsys.readouterr().out)['status'] == 'no_verified_candidate'
    result = read_data(out / 'result.json')
    assert result['best'] is None and not result['search_complete']
    assert not (out / 'best.config.json').exists()
    assert main([*args, '--audit']) == 3
    assert json.loads(capsys.readouterr().out)['status'] == 'no_feasible_candidate'
    result = read_data(out / 'result.json')
    assert result['audit']['relative_gap'] is None and result['search_complete']


def test_stage_limit_and_options_are_explicit(monkeypatch):
    for data in ({'top_k': True}, {'top_k': 0}, {'audit': True}, {'screening': 'graph'},
                 {'top_k': 1, 'diverse': 1}, {'top_k': 1, 'screening': 'unsafe'}):
        with pytest.raises(ValueError):
            FeedbackSpec(**data)
    monkeypatch.setattr(feedback_module, 'estimate_candidate', lambda *a: pytest.fail('screen already started'))
    with pytest.raises(ValueError, match='max_candidates'):
        feedback(inference_configuration(), single_search(top_k=1, max_candidates=1, prefill_lengths=[1, 2]))


def test_native_training_preserves_global_batch_and_replays_winner():
    base = load_config(EXAMPLES / 'demo_training.yaml')
    snapshot = base.model_dump()
    spec = TrainingFeedbackSpec(top_k=3, pp_sizes=[1, 2], dp_sizes=[2, 1],
                                fsdp_sizes=[1, 2], objective='mfu')
    result = feedback(base, spec)
    assert base.model_dump() == snapshot
    assert result['counts']['invalid_config'] == 2
    assert result['global_batch_size'] == 12
    assert result['best']['metrics']['mfu'] == max(
        row['metrics']['mfu'] for row in result['candidates'] if row['status'] == 'feasible')
    for row in result['candidates']:
        if row['status'] != 'invalid_config':
            assert row['parameters']['dp'] * row['gradient_accumulation'] * 2 == 12
    verified = run(Config.model_validate(result['best']['config']), full_detail=False)
    assert verified['metrics']['step_time_s'] == result['best']['metrics']['step_time_s']
    assert verified['metrics']['training_accounting']['model_mfu'] == result['best']['metrics']['mfu']
    assert verified['metrics']['training_hbm']['peak_bytes_per_npu_max'] == result['best']['metrics']['peak_hbm_bytes']


def test_external_reference_is_checked_but_cannot_win_and_counts_toward_limit():
    config = configuration()
    axes = dict(top_k=1, tp_sizes=[3], ep_sizes=[1])
    with pytest.raises(ValueError, match='max_candidates'):
        feedback(config, dict(axes, max_candidates=1))
    result = feedback(config, axes)
    assert result['candidates'][1]['reference_only']
    assert result['candidates'][1]['status'] == 'feasible'
    assert result['best'] is None and result['status'] == 'no_feasible_candidate'
    assert result['candidates'][0]['status'] == 'invalid_config'


def test_explicit_fsdp_membership_selects_fabric_even_for_same_shard_degree():
    base = load_config(EXAMPLES / 'training_cp_ep_fsdp.yaml')
    local = estimate_candidate(base)
    data = base.model_dump()
    data['execution'].update(tp=2, attention_dp=2)
    cross = estimate_candidate(Config.model_validate(data))
    assert local['network_domain_by_class']['dense_weight_ag'] == 'SU'
    assert cross['network_domain_by_class']['dense_weight_ag'] == 'SO'
    assert local['network_domain_by_class']['expert_grad_rs'] == 'SO'


def test_native_reliability_and_effective_mfu_require_the_actual_campaign():
    with pytest.raises(ValueError, match='reliability'):
        feedback(configuration(), dict(top_k=1, objective='effective_mfu'))
    base = load_config(EXAMPLES / 'training_reliability_experts.yaml')
    result = feedback(base, dict(top_k=2, layout_search='independent', objective='effective_mfu'))
    assert result['counts']['invalid_config'] == 2
    assert result['counts']['feasible'] == 2
    assert result['search_complete']
    for candidate in result['candidates']:
        if candidate['status'] == 'feasible':
            m = candidate['metrics']
            assert m['effective_mfu'] == pytest.approx(m['mfu'] * m['recovery']['effective_training_fraction_p50'])
    assert result['best']['metrics']['effective_mfu'] == max(r['metrics']['effective_mfu']
        for r in result['candidates'] if r['status'] == 'feasible')


def test_training_cli_round_trip_and_exported_schedule(tmp_path, capsys):
    config = EXAMPLES / 'training_overlap_qos.yaml'
    args = ['feedback', str(config), '--search', str(EXAMPLES / 'feedback_training.yaml'),
            '--top-k', '1', '--screening', 'graph', '-o', str(tmp_path)]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary['objective'] == 'step_time_s'
    assert not summary['search_complete']
    result = read_data(tmp_path / 'result.json')
    assert result['best']['config'] == read_data(tmp_path / 'best.config.json')
    assert result['best']['config']['execution']['features']['training_qos']['enabled']
    assert read_data(tmp_path / 'search.resolved.json')['top_k'] == 1
    with (tmp_path / 'candidates.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    best = rows[result['best']['id']]
    assert float(best['step_time_s']) == result['best']['metrics']['step_time_s']
    assert int(best['verified_rank']) == 1
    assert json.loads(best['estimate'])['method'] == 'graph'
    assert not (tmp_path / 'latency_breakdown.csv').exists()


def test_native_training_parallel_workers_agree_with_serial():
    config = configuration()
    spec = dict(top_k=2, activation_checkpointing=[True, False], overlap_gradient_sync=[True, False])
    assert feedback(config, spec, workers=2) == feedback(config, spec)


def test_inference_outside_layout_is_a_reference_only():
    config = inference_configuration()
    axes = single_search(tp_sizes=[3], top_k=1)
    result = feedback(config, axes)
    assert result['best'] is None and not result['pareto_frontier'] and not result['feasible_boundaries']
    ref = result['candidates'][-1]
    assert ref['reference_only'] and ref['status'] == 'feasible' and ref['selection'] == ['baseline']
    assert feedback(config, dict(axes, include_baseline=False))['counts']['total'] == 1
    with pytest.raises(ValueError, match='max_candidates'):
        feedback(config, dict(axes, max_candidates=1))
