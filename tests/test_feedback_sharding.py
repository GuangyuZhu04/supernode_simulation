"""Independent attention and expert meshes over a fixed inference deployment."""
from pathlib import Path

import pytest

from supernode_sim.analysis import run
from supernode_sim.config import Config, load_config
from supernode_sim.feedback import FeedbackSpec, feedback
from tests.test_feedback import (decode_throughput, feedback_module, inference_configuration,
                                 single_search, synthetic_result)


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


def test_eight_cards_rederive_inner_replicas_and_replay_joint_best():
    base = load_config(EXAMPLES / 'independent_parallel_groups.yaml')
    snapshot = base.model_dump()
    axes = dict(ttft_s=1, tpot_s=1, output_length=3, prefill_lengths=[8], decode_batch_sizes=[2])
    configured = feedback(base, axes)
    assert configured['search_space']['layout_search'] == 'configured'
    assert configured['counts']['invalid_config'] == 18
    assert configured['counts']['feasible'] == 2
    assert 'attention_dp' not in configured['best']['parameters']

    result = feedback(base, dict(axes, layout_search='independent'))
    assert base.model_dump() == result['config'] == snapshot
    assert result['search_space']['layout_search'] == 'independent'
    assert result['counts']['total'] == result['counts']['feasible'] == 20
    assert len(result['feasible_boundaries']) == 20
    for layout, row, boundary in zip(result['search_space']['layouts'], result['candidates'],
                                    result['feasible_boundaries'], strict=True):
        assert layout.items() <= row['parameters'].items()
        assert layout.items() <= boundary.items()
        assert boundary['candidate_ids'] == [row['id']]
        assert layout['cp'] == 2 and layout['expert_tp'] == 1
        assert layout['tp'] * layout['cp'] * layout['attention_dp'] == 8
        assert layout['expert_tp'] * layout['ep'] * layout['expert_dp'] == 8
    best = result['best']
    assert best['engine'] == 'streaming'
    for field in ('tp', 'ep', 'cp', 'expert_tp', 'attention_dp', 'expert_dp'):
        assert best['config']['execution'][field] == best['parameters'][field]
    replay = run(Config.model_validate(best['config']), full_detail=False)
    assert replay['status'] == 'feasible'
    assert best['metrics']['decode_throughput_tokens_s'] == pytest.approx(decode_throughput(replay['metrics']))
    for metric in ('ttft_s', 'tpot_s'):
        assert best['metrics'][metric] == pytest.approx(replay['metrics'][metric], rel=1e-10, abs=0)


@pytest.mark.parametrize('field', ['cp_sizes', 'expert_tp_sizes'])
def test_independent_only_axes_are_strict_and_canonical(field):
    with pytest.raises(ValueError, match='independent'):
        FeedbackSpec(**{field: [2]})
    for invalid in ([], [0], [-1], [1.5], [True], ['2']):
        with pytest.raises(ValueError):
            FeedbackSpec(layout_search='independent', **{field: invalid})
    spec = FeedbackSpec(layout_search='independent', **{field: [2, 1, 2]})
    assert getattr(spec, field) == [1, 2]


def test_independent_requires_structured_moe():
    dense = inference_configuration({'model': {'architecture': {
        'ffn_by_layer': ['Dense', 'Dense'], 'moe': None}}})
    for base in (dense, load_config(EXAMPLES / 'demo_inference.yaml')):
        with pytest.raises(ValueError, match='structured MoE'):
            feedback(base, single_search(layout_search='independent'))


def test_separate_axes_and_ties_preserve_expert_order_and_group_boundaries(monkeypatch):
    monkeypatch.setattr(feedback_module, 'run', synthetic_result)
    base = inference_configuration({'hardware': {'npu_count': 4, 'su_size': 4},
                                    'execution': {'tp': 2, 'ep': 2, 'expert_rank_order': [3, 1, 0, 2]}})
    axes = single_search(layout_search='independent', cp_sizes=[2, 1], expert_tp_sizes=[2, 1],
                         prefill_lengths=[4, 8], decode_batch_sizes=[1, 2], ttft_s=100)
    result = feedback(base, axes)
    assert result == feedback(base, dict(axes, cp_sizes=[1, 2], expert_tp_sizes=[1, 2]))
    assert result['counts']['feasible'] == 16
    assert len(result['feasible_boundaries']) == 4
    for i, boundary in enumerate(result['feasible_boundaries']):
        assert boundary['candidate_ids'] == list(range(4 * i, 4 * i + 4))
        assert boundary['max_prefill_length'] == 8
        assert boundary['max_decode_batch_size'] == 2
    best = result['best']
    assert best['config']['execution']['expert_rank_order'] == [3, 1, 0, 2]
    assert best['parameters']['cp'] == best['parameters']['expert_tp'] == 1


@pytest.mark.parametrize('execution,width', [
    ({'tp': 2, 'pp': 2, 'dp': 2, 'rank_order': list(reversed(range(8)))}, 2),
    ({'tp': 2, 'ep': 2, 'features': {'prefill_decode_disaggregation': {
        'enabled': True, 'prefill_ranks': [0, 2, 4, 6], 'decode_ranks': [1, 3, 5, 7]}}}, 4),
])
def test_stage_width_and_physical_mappings_are_fixed(execution, width):
    base = inference_configuration({'hardware': {'npu_count': 8, 'su_size': 4}, 'execution': execution})
    result = feedback(base, single_search(layout_search='independent', engine='auto'))
    best = result['best']
    assert best['engine'] == 'simulate'
    assert best['parameters']['attention_dp'] == best['parameters']['expert_dp'] == width
    for key in ('dp', 'pp', 'features', 'rank_order'):
        assert best['config']['execution'][key] == base.model_dump()['execution'][key]


def test_invalid_degrees_stay_visible_even_with_implicit_partner():
    result = feedback(inference_configuration(), single_search(
        layout_search='independent', tp_sizes=None, ep_sizes=None, cp_sizes=[1, 3], expert_tp_sizes=[1, 3]))
    assert result['counts']['invalid_config'] == 3
    assert result['counts']['feasible'] == 1
    assert result['search_complete']
    for row in result['candidates'][1:]:
        params = row['parameters']
        assert row['diagnostics']
        assert (params['attention_dp'] is None) == (params['cp'] == 3)
        assert (params['expert_dp'] is None) == (params['expert_tp'] == 3)


def test_large_mesh_product_rejected_before_simulation(monkeypatch):
    monkeypatch.setattr(feedback_module, 'run', lambda *a, **kw: pytest.fail('unexpected simulation'))
    axis = list(range(1, 101))
    with pytest.raises(ValueError, match='max_candidates'):
        feedback(inference_configuration(), single_search(
            layout_search='independent', tp_sizes=axis, ep_sizes=axis, cp_sizes=axis,
            expert_tp_sizes=axis, max_candidates=3, decode_batch_sizes=[1, 2]))
