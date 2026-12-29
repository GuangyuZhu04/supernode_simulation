"""Exact K-best screen, symbolic reuse, event-level reranking, and pinned replay."""
import itertools
import json
from pathlib import Path
import random

import pytest

from supernode_sim.cli import main
from supernode_sim.config import read_data
from supernode_sim.sharding_cost import CostTable
from supernode_sim.sharding_dp import BlockTable, CostRow, solve_sharding
from supernode_sim.sharding_replay import replay_sharding
from supernode_sim.sharding_study import sharding_study
from supernode_sim.smart_sharding import ShardingSpec, smart_sharding
from tests.test_smart_sharding import projection


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


@pytest.mark.parametrize('tied', [False, True])
def test_top_k_preserves_even_dominated_runners_up_on_branched_graphs(tied):
    rng = random.Random(1097)
    inputs = {('',): 4, ('D',): 2}
    for _ in range(20):
        tables = []
        for name, args in [('a', ('x',)), ('b', ('a',)), ('c', ('a', 'b')), ('out', ('x', 'c'))]:
            rows = []
            for layouts in itertools.product(inputs, repeat=len(args) + 1):
                for i in range(2):
                    rows.append(CostRow(layouts[:-1], layouts[-1], rng.randrange(5),
                                        rng.randrange(6), rng.randrange(5), {'weight': i}))
            tables.append(BlockTable(name, args, name, rows))
        bound = rng.randint(4, 16)
        expected = []
        for x, a, b, c, y in itertools.product(inputs, repeat=5):
            if tied and x != y:
                continue
            layout = dict(x=x, a=a, b=b, c=c, out=y)
            matches = [[row for row in block.rows if row.output == layout[block.output]
                        and row.inputs == tuple(layout[i] for i in block.inputs)] for block in tables]
            for rows in itertools.product(*matches):
                memory = inputs[x] + sum(r.resident_bytes for r in rows)
                if memory > bound:
                    continue
                body, gather = sum(r.block_s for r in rows), sum(r.gather_s for r in rows)
                expected.append((max(body, gather), memory, body, gather, x))
        for k in (1, 2, 5, 9):
            result = solve_sharding(tables, 'x', inputs, bound, tie_io=tied, top_k=k, diverse=True)
            assert [tuple(p[key] for key in ('time_s', 'resident_bytes', 'block_s', 'gather_s', 'input_layout'))
                    for p in result['plans']] == sorted(expected)[:k]
            paths = [tuple(map(id, p['rows'])) for p in result['plans']]
            assert len(paths) == len(set(paths))
            if result['alternative']:
                assert tuple(map(id, result['alternative']['rows'])) not in paths


def test_rebind_shape_links_and_peak_without_reusing_numerical_costs():
    book = CostTable()
    spec = projection()
    first = smart_sharding(spec, cost_table=book)
    changed = projection(dimensions={'B': 8, 'D': 8, 'F': 6}, capacity_bytes=1000,
                         mesh={'X': {'size': 4, 'bandwidth_Bps': 250}}, flops_s=3000)
    second = smart_sharding(changed, cost_table=book)
    assert second['stats']['formulas_compiled'] == 0
    assert second['stats']['formulas_reused'] == 1
    assert second['best'] == smart_sharding(changed)['best']
    assert first['best']['time_s'] != second['best']['time_s']
    detail = second['best']['blocks'][0]
    assert detail['transfers'][0]['wire_bytes'] == 72
    assert detail['transfers'][0]['kind'] == 'all_gather'
    assert 'X' in detail['formulas']['flops']
    with pytest.raises(ValueError, match='divisible'):
        smart_sharding(dict(changed, dimensions={'B': 6, 'D': 8, 'F': 6}), cost_table=book)


def test_infeasible_analytical_winner_cannot_override_dynamic_peak(tmp_path, capsys):
    spec = projection(allowed_layouts={}, capacity_bytes=370, verification={'top_k': 4})
    result = smart_sharding(spec)
    assert result['status'] == 'feasible' and result['best_id'] == 1
    first, second = result['candidates'][:2]
    assert first['plan']['resident_bytes'] < 370
    assert first['replay']['status'] == 'infeasible'
    assert first['replay']['diagnostics']
    assert second['replay']['peak_hbm_bytes'] <= 370
    assert second['replay']['peak_hbm_bytes'] > second['plan']['resident_bytes']
    assert second['plan'] == result['best']
    assert second['replay']['duration_s'] == min(
        r['replay']['duration_s'] for r in result['candidates'] if r['replay']['status'] == 'feasible')
    directory = tmp_path / 'report'
    source = tmp_path / 'search.json'
    source.write_text(json.dumps(spec), encoding='utf-8')
    assert main(['smart-sharding', str(source), '-o', str(directory)]) == 0
    assert json.loads(capsys.readouterr().out)['best']['id'] == 1
    assert read_data(directory / 'replay.json')['trace']
    replay = smart_sharding(read_data(directory / 'best.plan.json'))
    assert replay['best'] == result['best'] and replay['verified'] == result['verified']
    assert len(replay['candidates']) == 1
    source.write_text(json.dumps(dict(spec, capacity_bytes=258)), encoding='utf-8')
    assert main(['smart-sharding', str(source), '-o', str(directory)]) == 3
    assert not (directory / 'best.plan.json').exists()
    assert not (directory / 'replay.json').exists()
    assert read_data(directory / 'result.json')['status'] == 'no_verified_candidate'


def chain():
    return dict(
        mesh={'X': {'size': 2, 'bandwidth_Bps': 200}}, dimensions=dict(B=4, D=8, F=6),
        input={'name': 'x', 'dims': ['B', 'D']}, capacity_bytes=20_000,
        flops_s=1000, hbm_Bps=1_000_000, state_bytes_per_weight=6,
        blocks=[dict(name='a', inputs=['x'], weight=['D', 'F'], dims=['B', 'F'], retain=False),
                dict(name='b', inputs=['a'], weight=['F', 'D'], dims=['B', 'D']),
                dict(name='y', inputs=['x', 'b'], op='add', dims=['B', 'D'])],
        allowed_layouts={n: [{'X': 'B'}] for n in ['x', 'a', 'b', 'y']} | {
            'a.weight': [{}], 'b.weight': [{'X': 'F'}]})


def test_prefetch_window_overlaps_only_eligible_gathers_and_charges_buffers():
    def verify(distance):
        spec = ShardingSpec(**chain(), verification=dict(top_k=1, prefetch_distance=distance, mode='forward'))
        result = smart_sharding(spec)
        return replay_sharding(spec, result['best'], trace=True)
    off, on = verify(0), verify(1)
    assert off['duration_s'] > on['duration_s']
    assert off['communication']['overlap_with_kernels_s'] == pytest.approx(0)
    assert on['communication']['overlap_with_kernels_s'] > 0
    assert on['communication']['wire_bytes_by_role']['weight_all_gather'] == 48
    assert sum(on['communication']['wire_bytes_by_role'].values()) == sum(on['communication_bytes_by_axis'].values())
    assert on['communication_bytes_by_axis'] == off['communication_bytes_by_axis']
    gather = next(r for r in on['trace'] if r['metadata'].get('weight'))
    first = next(r for r in on['trace'] if r['id'] == 'l0.a.fwd.kernel')
    assert gather['start_s'] == first['start_s']
    assert gather['allocations'][0]['size_bytes'] == 96
    assert not any(r['metadata']['phase'] == 'wgrad' for r in on['trace'])


def test_training_replay_tracks_derivatives_recomputation_and_residual_gradient():
    spec = ShardingSpec(**chain(), layers=2, verification=dict(top_k=1, peak_flops_s=2000))
    result = smart_sharding(spec)
    detail = replay_sharding(spec, result['best'], trace=True)
    phases = detail['phase_s']
    for key in ('dgrad', 'wgrad', 'grad_sum', 'optimizer', 'recompute', 'forward'):
        assert phases[key] > 0
    assert sum(phases.values()) == pytest.approx(detail['duration_s'])
    assert detail['model_mfu'] == pytest.approx((2 * (6 * 4 * 8 * 6 * 2 + 4 * 8)) / (4000 * detail['duration_s']))
    assert any(e['metadata']['kind'] == 'reduce_scatter' and e['metadata']['phase'] == 'wgrad'
               for e in detail['trace'])
    allocations = {a['allocation_id'] for a in detail['memory_log'] if a['action'] == 'allocate'}
    released = {a['allocation_id'] for a in detail['memory_log'] if a['action'] == 'release'}
    assert allocations - released == {'input', 'weights', 'training_state'}


def test_overlap_policies_reprice_same_plan_and_reserve_a_user_baseline():
    data = chain()
    plans = [smart_sharding(dict(data, prefetch=policy))['best'] for policy in ('ideal', 'local', 'serial')]
    ideal, local, serial = (p['time_s'] for p in plans)
    assert ideal < local < serial
    assert plans[0]['overlap_sensitivity_s'] == pytest.approx(dict(ideal=ideal, local=local, serial=serial))
    reference = plans[0]['layouts']
    result = smart_sharding(dict(data, verification=dict(top_k=2, baselines={'existing': reference})))
    assert len(result['candidates']) == 1
    assert 'baseline_existing' in result['candidates'][0]['reasons']
    with pytest.raises(ValueError, match='Baseline'):
        smart_sharding(dict(data, verification=dict(top_k=2, baselines={'bad': {'x': {}}})))


def test_reoptimized_designs_group_only_comparable_workloads_and_share_formulas():
    cases = {'base': {}, 'slower': {'mesh': {'X': {'bandwidth_Bps': 50}}},
             'larger': {'dimensions': {'B': 8}}, 'tiny': {'capacity_bytes': 10}}
    search = sharding_study(chain(), {'points': cases})
    assert search['formulas_compiled'] == 3
    assert search['formulas_reused'] == 9
    assert search['winners'] == [0, 2]
    assert search['cases'][-1]['status'] == 'no_feasible_candidate'
    assert search['cases'][0]['time_s'] < search['cases'][1]['time_s']


@pytest.mark.parametrize('invalid', [
    {'top_k': 0}, {'top_k': True}, {'top_k': 1, 'max_events': 1},
    {'top_k': 1, 'axis_fabric': {'missing': 'nic'}, 'shared_bandwidth_Bps': {'nic': 1.}},
    {'top_k': 1, 'peak_flops_s': 1.}, {'top_k': 1, 'gradient_bytes': 10},
])
def test_verification_limits_fail_explicitly(invalid):
    with pytest.raises(ValueError):
        smart_sharding(dict(chain(), verification=invalid))


def test_joint_analytic_search_includes_gradients_without_changing_pinned_replay():
    options = dict(top_k=2, peak_flops_s=2000)
    forward = smart_sharding(dict(chain(), verification=options))
    joint = smart_sharding(dict(chain(), verification=dict(options, joint_search=True)))
    assert forward['best']['layouts'] == joint['best']['layouts']
    assert joint['verified'] == forward['verified']
    assert joint['analytical_scope'] == 'training_layer'
    assert joint['best']['time_s'] > forward['best']['time_s']
    assert joint['best']['time_s'] == pytest.approx(joint['best']['overlap_sensitivity_s']['ideal'])
    assert joint['best']['blocks'][0]['recompute_factor'] == 1
    assert joint['best']['blocks'][-1]['merge_s'] > 0
    with pytest.raises(ValueError, match='joint_search'):
        smart_sharding(dict(chain(), verification=dict(options, joint_search=True, mode='forward')))


def test_joint_top_k_matches_all_pinned_layouts():
    spec = projection(allowed_layouts={}, capacity_bytes=2000,
                      verification={'top_k': 5, 'joint_search': True, 'diverse': False, 'include_baseline': False})
    oracle = []
    for x, weight, q in itertools.product(('', 'B', 'D'), ('', 'D', 'F'), ('', 'B', 'F')):
        pinned = {name: [{'X': dim} if dim else {}] for name, dim in [('x', x), ('q.weight', weight), ('q', q)]}
        plan = smart_sharding(dict(spec, allowed_layouts=pinned))['best']
        oracle.append((plan['time_s'], plan['resident_bytes']))
    result = smart_sharding(spec)
    assert [(r['plan']['time_s'], r['plan']['resident_bytes']) for r in result['candidates']] == sorted(oracle)[:5]


def test_shared_fabric_and_dynamic_allocations_are_replayed_not_just_reported():
    manifest = read_data(EXAMPLES / 'smart_sharding.yaml')
    manifest['layers'] = 1
    # Pin a projection and reduction spanning both mesh axes.
    manifest['allowed_layouts'] = {name: [mapping] for name, mapping in {
        'x': {'X': 'B', 'Y': 'D'}, 'up': {'X': 'F', 'Y': 'F'}, 'up.weight': {'X': 'F', 'Y': 'F'},
        'down': {'X': 'B', 'Y': 'D'}, 'down.weight': {'X': 'F', 'Y': 'F'}, 'out': {'X': 'B', 'Y': 'D'}}.items()}
    unshared = smart_sharding(dict(manifest, verification={'top_k': 1}))
    limits = dict(top_k=1, axis_fabric={'X': 'uplink', 'Y': 'uplink'}, shared_bandwidth_Bps={'uplink': 1e9})
    shared = smart_sharding(dict(manifest, verification=limits))
    assert unshared['best']['time_s'] == shared['best']['time_s']
    assert shared['verified']['duration_s'] > unshared['verified']['duration_s']
    work = shared['verified']['resource_work']
    assert work['shared:uplink'] == pytest.approx(work['link:X'] + work['link:Y'])


def test_design_cli_never_compares_unequal_workloads_and_pinned_winner_replays(tmp_path, capsys):
    source = EXAMPLES / 'smart_sharding_prefetch.yaml'
    designs = tmp_path / 'designs.json'
    designs.write_text(json.dumps({'points': {'a': {}, 'b': {'dimensions': {'B': 32}}}}), encoding='utf-8')
    assert main(['smart-sharding', str(source), '--top-k', '2', '--joint-search',
                 '--designs', str(designs), '-o', str(tmp_path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['winners'] == [0, 1]
    assert result['formulas_reused'] > 0
    for child in ['point-000', 'point-001']:
        plan = read_data(tmp_path / child / 'best.plan.json')
        selected = read_data(tmp_path / child / 'result.json')
        assert selected['analytical_scope'] == 'training_layer'
        assert smart_sharding(plan)['verified'] == selected['verified']
        assert '单层训练' in (tmp_path / child / 'report.md').read_text(encoding='utf-8')
