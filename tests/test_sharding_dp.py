"""Check backward search against exhaustive forward execution of tiny graphs."""
from itertools import product
import random

import pytest

from supernode_sim.sharding_dp import BlockTable, CostRow, solve_sharding


R = ('', '')
B = ('batch', '')
H = ('', 'heads')


def _exhaustive(tables, sizes, capacity, tie_io):
    solutions = []
    for initial, size in sizes.items():
        for rows in product(*(block.rows for block in tables)):
            layouts = {'x': initial}
            for block, row in zip(tables, rows):
                if row.inputs != tuple(layouts[name] for name in block.inputs):
                    break
                layouts[block.output] = row.output
            else:
                if tie_io and rows[-1].output != initial:
                    continue
                memory = size + sum(row.resident_bytes for row in rows)
                if memory <= capacity:
                    block = sum(row.block_s for row in rows)
                    gather = sum(row.gather_s for row in rows)
                    solutions.append((max(block, gather), memory, block, gather, initial))
    return min(solutions, default=None)


@pytest.mark.parametrize('tie_io', [True, False])
def test_fan_out_and_residual_match_exhaustive_plans(tie_io):
    rng = random.Random(613)
    sizes = {R: 7, B: 3}
    tables = []
    for name, inputs in [('q', ('x',)), ('k', ('q',)), ('v', ('q', 'k')), ('y', ('v', 'x'))]:
        rows = []
        for *layouts, output in product(sizes, repeat=len(inputs) + 1):
            for weight in ((R, H) if name == 'q' else (R,)):
                rows.append(CostRow(tuple(layouts), output, rng.randrange(1, 6), rng.randrange(8),
                                    rng.randrange(8), {'weight': weight}))
        tables.append(BlockTable(name, inputs, name, rows))
    for capacity in [0, 8, 12, 14, 16, 19, 25]:
        expected = _exhaustive(tables, sizes, capacity, tie_io)
        best = solve_sharding(tables, 'x', sizes, capacity, tie_io=tie_io)['best']
        if expected is None:
            assert best is None
            continue
        assert tuple(best[k] for k in ('time_s', 'resident_bytes', 'block_s', 'gather_s', 'input_layout')) == expected
        layouts = {'x': best['input_layout']}
        for block, row in zip(tables, best['rows'], strict=True):
            assert row in block.rows
            assert row.inputs == tuple(layouts[name] for name in block.inputs)
            layouts[block.output] = row.output
        assert not tie_io or layouts['x'] == layouts['y']
        assert best['resident_bytes'] == sizes[layouts['x']] + sum(row.resident_bytes for row in best['rows'])


def test_suffix_keeps_memory_and_prefetch_tradeoffs_until_prefix_is_known():
    prefix = CostRow((R,), H, 4, 10, 0)
    balanced = CostRow((H,), R, 4, 4, 4)
    prefetch = CostRow((H,), R, 5, 1, 8, {'weight': B})
    slower = CostRow((H,), R, 5, 2, 9)
    tables = [BlockTable('first', ('x',), 'h', [prefix]),
              BlockTable('second', ('h',), 'y', [balanced, prefetch, slower])]
    large = solve_sharding(tables, 'x', {R: 1}, 10)
    assert large['best'] == dict(input_layout=R, resident_bytes=10, block_s=11, gather_s=8,
                                 time_s=11, rows=[prefix, prefetch])
    assert large['stats']['peak_frontier'] == 2
    assert large['stats']['pruned_dominated'] == 1
    tight = solve_sharding(tables, 'x', {R: 1}, 9)
    assert tight['best']['rows'] == [prefix, balanced]
    assert tight['stats']['pruned_memory'] > 0
    assert solve_sharding(tables, 'x', {R: 1}, 8)['best'] is None


def test_tied_endpoints_cannot_take_an_unmatched_output_or_unpriced_input():
    rows = [CostRow((R,), H, 1, 1, 2), CostRow((R,), R, 1, 5, 1), CostRow((B,), B, 0, 0, 0)]
    tables = [BlockTable('project', ('x',), 'y', rows)]
    assert solve_sharding(tables, 'x', {R: 2}, 3)['best']['time_s'] == 5
    assert solve_sharding(tables, 'x', {R: 2}, 3, tie_io=False)['best']['time_s'] == 2
    assert solve_sharding(tables, 'x', {R: 2}, 2, tie_io=False)['best'] is None
    assert solve_sharding(tables, 'x', {}, 3)['best'] is None
    assert solve_sharding([BlockTable('empty', ('x',), 'y', [])], 'x', {R: 0}, 0)['best'] is None


@pytest.mark.parametrize('tie_io', [True, False])
def test_prefix_memory_bound_reserves_input_once_before_its_last_read(tie_io):
    tables = [
        BlockTable('a', ('x',), 'a', [CostRow((R,), H, 3, 1, 0)]),
        BlockTable('b', ('a',), 'b', [CostRow((H,), B, 4, 1, 0)]),
        BlockTable('y', ('b',), 'y', [CostRow((B,), R, 5, 1, 0)]),
    ]
    # Even the smallest input would exceed the cap. Discard the last row
    # without expanding either earlier block or exhausting the search limit.
    sizes = {R: 4, B: 2}
    result = solve_sharding(tables, 'x', sizes, 13, tie_io=tie_io, max_transitions=1)
    assert result['best'] is None
    assert result['stats']['pruned_memory'] == result['stats']['transitions'] == 1
    # Only R is actually compatible, so the exact input costs 4, not 2.
    assert solve_sharding(tables, 'x', sizes, 15, tie_io=tie_io)['best'] is None
    best = solve_sharding(tables, 'x', sizes, 16, tie_io=tie_io)['best']
    assert best['input_layout'] == R and best['resident_bytes'] == 16


def test_incompatible_consumers_have_no_plan():
    tables = [
        BlockTable('a', ('x',), 'a', [CostRow((R,), H, 0, 0, 0)]),
        BlockTable('b', ('a',), 'b', [CostRow((H,), R, 0, 0, 0)]),
        BlockTable('join', ('a', 'b'), 'y', [CostRow((B, R), R, 0, 0, 0)]),
    ]
    assert solve_sharding(tables, 'x', {R: 0}, 0)['best'] is None


def test_transition_limit_is_inclusive_and_equal_rows_keep_first_choice():
    rows = [CostRow((R, R), R, 0, 0, 0, {'weight': w}) for w in [B, H]]
    tables = [BlockTable('multiply', ('x', 'x'), 'y', rows)]
    result = solve_sharding(tables, 'x', {R: 0}, 0, max_transitions=2)
    assert result['stats']['transitions'] == 2
    assert result['best']['rows'] == rows[:1]
    with pytest.raises(ValueError, match='max_transitions=1'):
        solve_sharding(tables, 'x', {R: 0}, 0, max_transitions=1)


@pytest.mark.parametrize('row', [
    CostRow((R,), R, -1, 0, 0), CostRow((R,), R, 0, float('nan'), 0),
    CostRow((R,), R, 0, 0, float('inf')), CostRow((R,), R, 0, 0, -1),
    CostRow((R,), ('',), 0, 0, 0), CostRow((), R, 0, 0, 0),
])
def test_invalid_rows_are_rejected_even_when_unreachable(row):
    with pytest.raises(ValueError):
        solve_sharding([BlockTable('invalid', ('x',), 'y', [row])], 'x', {B: 1}, 1)


@pytest.mark.parametrize('tables', [
    [], [BlockTable('missing', ('z',), 'y', [])], [BlockTable('overwrite', ('x',), 'x', [])],
    [BlockTable('dead', ('x',), 'a', []), BlockTable('copy', ('x',), 'y', [])],
])
def test_invalid_graph_rejected(tables):
    with pytest.raises(ValueError):
        solve_sharding(tables, 'x', {R: 1}, 1)
