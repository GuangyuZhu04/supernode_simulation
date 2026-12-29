"""Price real table rows, then exercise the CLI and pinned-plan replay."""
import csv
import json
from pathlib import Path

import pytest

from supernode_sim.cli import main
from supernode_sim.config import read_data
from supernode_sim.smart_sharding import smart_sharding


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


def projection(**changes):
    return dict({
        'dimensions': {'B': 4, 'D': 8, 'F': 6},
        'mesh': {'X': {'size': 2, 'bandwidth_Bps': 100, 'latency_s': 0.001}},
        'input': {'name': 'x', 'dims': ['B', 'D']},
        'blocks': [{'name': 'q', 'inputs': ['x'], 'weight': ['D', 'F'], 'dims': ['B', 'F']}],
        'tie_io': False, 'flops_s': 1000, 'hbm_Bps': 1000, 'capacity_bytes': 258,
        'state_bytes_per_weight': 6, 'fixed_bytes': 10,
        'allowed_layouts': {'x': [{'X': 'B'}], 'q.weight': [{'X': 'D'}], 'q': [{'X': 'B'}]},
    }, **changes)


def test_weight_gather_uses_full_local_compute_shape_but_only_sharded_residency():
    best = smart_sharding(projection())['best']
    block = best['blocks'][0]
    assert best['resident_bytes'] == 10 + 16 * 2 + 24 * 8 + 12 * 2
    assert block['hbm_s'] == (16 + 48 + 12) * 2 / 1000
    assert block['compute_s'] == best['block_s'] == 2 * 2 * 8 * 6 / 1000
    assert best['time_s'] == best['gather_s'] == pytest.approx(0.001 + 48 / 100)
    assert block['communication_s'] == {'X': 0}
    assert smart_sharding(projection(capacity_bytes=257))['best'] is None
    direct = smart_sharding(projection(prefetch=False))['best']
    assert direct['gather_s'] == 0
    assert direct['blocks'][0]['communication_s']['X'] == best['time_s']


def test_matching_reduction_shards_require_all_reduce():
    best = smart_sharding(projection(capacity_bytes=1000, allowed_layouts={
        'x': [{'X': 'D'}], 'q.weight': [{'X': 'D'}], 'q': [{}]}))['best']
    assert best['gather_s'] == 0
    assert best['time_s'] == pytest.approx(2 * (0.001 + 24 / 100))
    assert best['blocks'][0]['hbm_s'] == (16 + 24 + 24) * 2 / 1000


def test_matching_reduction_shards_scatter_to_partitioned_output():
    best = smart_sharding(projection(allowed_layouts={
        'x': [{'X': 'D'}], 'q.weight': [{'X': 'D'}], 'q': [{'X': 'B'}]}))['best']
    assert best['blocks'][0]['reductions'] == {'X': 'reduce_scatter'}
    assert best['time_s'] == pytest.approx(0.001 + 24 / 100)
    assert best['blocks'][0]['hbm_s'] == (16 + 24 + 24) * 2 / 1000
    assert best['resident_bytes'] == 258


def test_same_dimension_can_use_multiple_axes_only_when_their_product_divides():
    spec = projection(mesh={axis: {'size': 2, 'bandwidth_Bps': 100} for axis in 'XY'},
                      allowed_layouts={'x': [{'X': 'B', 'Y': 'B'}]}, capacity_bytes=1000)
    result = smart_sharding(spec)
    assert result['best']['layouts']['x'] == {'X': 'B', 'Y': 'B'}
    assert result['stats']['cost_rows'] == {'q': 8 * 8}  # F cannot split over both axes
    spec['allowed_layouts']['q'] = [{'X': 'F', 'Y': 'F'}]
    with pytest.raises(ValueError, match='divisible by 4'):
        smart_sharding(spec)


def test_non_retained_outputs_do_not_change_compute():
    spec = projection()
    spec['blocks'][0]['retain'] = False
    best = smart_sharding(spec)['best']
    assert best['resident_bytes'] == 258 - 12 * 2
    assert best['time_s'] == smart_sharding(projection())['best']['time_s']


@pytest.mark.parametrize('patch', [
    {'max_rows': 2, 'allowed_layouts': {}}, {'max_transitions': 1, 'allowed_layouts': {}},
    {'layers': 2}, {'tie_io': True}, {'capacity_bytes': True}, {'flops_s': float('inf')},
    {'allowed_layouts': {'x': [{'X': 'F'}]}}, {'allowed_layouts': {'q': [{'Z': 'B'}]}},
    {'allowed_layouts': {'unknown': [{}]}}, {'dimensions': {'B': 1, 'D': 2}},
    {'blocks': [{'name': 'q', 'inputs': ['x'], 'weight': ['D', 'F'], 'dims': ['F']}]},
    {'blocks': [{'name': 'q', 'inputs': ['z'], 'weight': ['D', 'F'], 'dims': ['B', 'F']}]},
])
def test_bad_graph_or_budget_fails_without_a_truncated_best(patch):
    with pytest.raises(ValueError):
        smart_sharding(projection(**patch))


def test_cli_finds_consistent_residual_layout_replays_and_clears_old_winner(tmp_path, capsys):
    directory = tmp_path / 'search'
    assert main(['smart-sharding', str(EXAMPLES / 'smart_sharding.yaml'), '-o', str(directory)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary['stats']['pruned_memory'] and summary['stats']['pruned_dominated']
    result = read_data(directory / 'result.json')
    best = result['best']
    assert best['layouts']['x'] == best['layouts']['out']
    assert best['time_s'] == max(best['block_s'], best['gather_s'])
    assert best['resident_bytes'] <= result['config']['capacity_bytes']
    assert read_data(directory / 'config.resolved.json') == result['config']
    plan = directory / 'best.plan.json'
    replay = smart_sharding(read_data(plan))
    assert set(replay['stats']['cost_rows'].values()) == {1}
    assert replay['best'] == best
    assert '单层前向' in (directory / 'report.md').read_text(encoding='utf-8')
    tight = tmp_path / 'tight.json'
    tight.write_text(json.dumps(projection(capacity_bytes=1)), encoding='utf-8')
    assert main(['smart-sharding', str(tight), '-o', str(directory)]) == 3
    assert not plan.exists()
    assert read_data(directory / 'result.json')['status'] == 'no_feasible_candidate'


def test_independent_feedback_cli_overrides_axes_and_exports_both_meshes(tmp_path, capsys):
    assert main(['feedback', str(EXAMPLES / 'independent_parallel_groups.yaml'),
                 '--search', str(EXAMPLES / 'feedback_independent.yaml'),
                 '--layout-search', 'independent', '--cp-sizes', '1', '--expert-tp-sizes', '2',
                 '--tp-sizes', '1', '--ep-sizes', '2', '-o', str(tmp_path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['counts']['feasible'] == result['counts']['total'] == 1
    with (tmp_path / 'candidates.csv').open(encoding='utf-8-sig', newline='') as handle:
        row, = csv.DictReader(handle)
    for key, value in dict(cp=1, expert_tp=2, tp=1, ep=2, attention_dp=8, expert_dp=2).items():
        assert int(row[key]) == result['best']['parameters'][key] == value
    report = (tmp_path / 'report.md').read_text(encoding='utf-8')
    assert 'Attention DP' in report and 'Expert TP' in report and '单卡 HBM' in report
