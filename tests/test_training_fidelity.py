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
