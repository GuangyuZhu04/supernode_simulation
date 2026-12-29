"""Large MoE groups retain their own workload, layouts and verification levels."""
from pathlib import Path

import pytest

from supernode_sim.cli import main
from supernode_sim.config import read_data
from supernode_sim.fidelity_search import search_fidelity
from supernode_sim.training_fidelity import run_training_fidelity


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
BASE = EXAMPLES / 'training_fidelity.yaml'


def single():
    base = read_data(BASE)
    base['cards'] = [100000]
    base['models'].pop('20T')
    return base


def test_fleet_search_keeps_model_and_device_comparisons_separate():
    result = search_fidelity(BASE, read_data(EXAMPLES / 'feedback_fidelity.yaml'), 'L1')
    assert len(result['groups']) == 4
    assert not result['search_complete']
    assert sum(g['counts']['total'] for g in result['groups']) == 192
    assert sum(g['counts'].get('infeasible', 0) for g in result['groups']) == 8
    assert sum(g['counts'].get('invalid_config', 0) for g in result['groups']) == 80
    for group in result['groups']:
        best = group['best']
        assert best and best['config']['cards'] == [group['cards']]
        assert list(best['config']['models']) == [group['model']]
        assert 'baseline' in group['candidates'][group['baseline_id']]['selection']
        assert best['metrics']['mgraph']['mode'] == 'bounded'
        assert group['counts']['feasible'] <= 5
        assert all(r['metrics'] == {} for r in group['candidates'] if r['status'] == 'screened_out')


def test_mgraph_global_audit_and_best_config_roundtrip(tmp_path):
    manifest, axes = tmp_path / 'base.json', tmp_path / 'search.json'
    import json
    manifest.write_text(json.dumps(single()), encoding='utf-8')
    axes.write_text(json.dumps(dict(top_k=1, ep_sizes=[8, 16, 32], prefetch_layers=[0, 1],
                                    mappings=['striped_ep', 'contiguous_ep'], objective='mfu')), encoding='utf-8')
    output = tmp_path / 'search'
    assert main(['training-fidelity', str(manifest), '--search', str(axes), '--mgraph',
                 '--levels', 'L1', '--audit', '-o', str(output)]) == 0
    result = read_data(output / 'result.json')
    group, = result['groups']
    assert result['search_complete']
    assert group['audit']['extra_checks'] > 0 and group['audit']['full_grid']
    best = group['best']
    assert best['metrics']['mgraph']['mode'] == 'global'
    assert best['metrics']['mfu'] == max(r['metrics']['mfu'] for r in group['candidates'])
    replay = run_training_fidelity(output / 'group-000.best.json', ['L1'])
    assert replay['cases'][0]['step_time_s'] == best['metrics']['step_time_s']
    assert replay['cases'][0]['mfu'] == best['metrics']['mfu']
    assert (output / 'candidates.csv').is_file()
    assert 'group-000.best.json' in (output / 'report.md').read_text(encoding='utf-8')


def test_missing_rtt_is_invalid_and_outside_baseline_cannot_win():
    result = search_fidelity(single(), dict(top_k=1, su_sizes=[128], screening='L1'), 'L2')
    group, = result['groups']
    assert group['counts']['invalid_config'] == 1
    assert group['candidates'][-1]['reference_only']
    assert group['candidates'][-1]['status'] == 'feasible'
    assert group['best'] is None
    assert result['status'] == 'infeasible'


def test_L1_shortlist_replayed_at_L2_preserves_communication_model():
    result = search_fidelity(single(), dict(top_k=1, screening='L1', ep_sizes=[8, 16, 32]), 'L2')
    group, = result['groups']
    assert group['best']['metrics']['mgraph']['mode'] == 'bounded'
    assert group['best']['metrics']['comm_exposed_s'] > 0
    assert group['best']['metrics']['step_time_s'] != group['best']['estimate']['step_time_s']


@pytest.mark.parametrize('axes,level', [
    ({'top_k': True}, 'L1'), ({'top_k': 1, 'screening': 'L1'}, 'L1'),
    ({'top_k': 2}, 'L0'), ({'top_k': 2, 'max_candidates': 1, 'ep_sizes': [8, 16]}, 'L3'),
    ({'top_k': 1, 'objective': 'effective_mfu'}, 'L4'),
])
def test_bad_options_are_not_silently_ignored(axes, level):
    with pytest.raises(ValueError):
        search_fidelity(single(), axes, level)
