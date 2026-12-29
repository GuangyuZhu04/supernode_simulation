"""Check the feedback Pareto sweep against direct pairwise dominance."""
import math
import random

from supernode_sim.feedback import _frontier


def _rows(points):
    return [
        {'id': 1000 - i,
         'parameters': {'prefill_length': length, 'decode_batch_size': batch},
         'metrics': {'decode_throughput_tokens_s': throughput}}
        for i, (length, batch, throughput) in enumerate(points)
    ]


def test_empty_and_equal_points_keep_input_order():
    assert _frontier([]) == []
    rows = _rows([(4, 2, 6.0), (4, 2, 6.0), (4, 2, 6.0)])
    assert _frontier(rows) == [1000, 999, 998]


def test_each_axis_can_break_ties_and_throughput_is_compared_exactly():
    rows = _rows([(4, 2, 6.0), (3, 2, 6.0), (4, 1, 6.0),
                  (4, 2, math.nextafter(6.0, 0)), (3, 2, math.nextafter(6.0, math.inf)),
                  (2, 4, 5.0), (4, 2, 6.0)])
    assert _frontier(rows) == [1000, 996, 995, 994]


def test_random_grids_match_pairwise_dominance():
    rng = random.Random(42)
    for _ in range(100):
        points = [(rng.randint(1, 8), rng.choice([1, 3, 7, 8, 1024]), rng.randint(1, 8) / 3)
                  for _ in range(rng.randint(1, 80))]
        rows = _rows(points)
        expected = [row['id'] for row, point in zip(rows, points)
                    if not any(other != point and all(a >= b for a, b in zip(other, point))
                               for other in points)]
        assert _frontier(rows) == expected
