"""Backward sharding search over priced, single-output blocks (SMART-Sharding §3).

Each row already includes any local layout conversions. Its resident bytes are
additive, excluding the external input, and its two time components overlap
across the plan. This solver has no hardware or operator-specific assumptions.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from heapq import nsmallest
from math import isfinite


Layout = tuple[str, ...]  # One dimension name per mesh axis, '' for replication.


@dataclass(frozen=True)
class CostRow:
    inputs: tuple[Layout, ...]
    output: Layout
    resident_bytes: int
    block_s: float
    gather_s: float
    detail: dict = field(default_factory=dict)


@dataclass
class BlockTable:
    name: str
    inputs: tuple[str, ...]
    output: str
    rows: list[CostRow]


@dataclass(slots=True)
class _Plan:
    resident_bytes: int
    block_s: float = 0.0
    gather_s: float = 0.0
    row: CostRow | None = None
    suffix: _Plan | None = None
    better_count: int = 0

    def dominates(self, other: _Plan) -> bool:
        return (self.resident_bytes <= other.resident_bytes and
                self.block_s <= other.block_s and self.gather_s <= other.gather_s)

    @property
    def time_s(self) -> float:
        return max(self.block_s, self.gather_s)


def _insert(front: list[_Plan], plan: _Plan, k: int) -> int:
    """Prune only after K distinct, no-worse suffixes exist for this state.

    A single Pareto frontier loses runners-up. With additive prefix costs,
    each dominator remains no worse after adding *any* compatible prefix.
    Even a subsequently evicted dominator is still a valid witness. Equal
    triples count once per path, and favour earlier paths deterministically.
    """
    worse = []
    for other in front:
        if other.dominates(plan):
            plan.better_count += 1
            if plan.better_count >= k:
                return 1
        elif plan.dominates(other):
            worse.append(other)
    previous = len(front)
    if worse:
        for other in worse:
            other.better_count += 1
        front[:] = [other for other in front if other.better_count < k]
    front.append(plan)
    return previous + 1 - len(front)


def _validate(tables, input_name, input_bytes, capacity_bytes, tie_io, max_transitions):
    if not tables:
        raise ValueError('At least one sharding block is required')
    if type(max_transitions) is not int or max_transitions <= 0:
        raise ValueError('max_transitions must be a positive integer')
    if type(tie_io) is not bool:
        raise ValueError('tie_io must be a boolean')

    def check_bytes(value):
        if type(value) is not int or value < 0:
            raise ValueError('Memory costs and capacity_bytes must be nonnegative integer bytes')

    width = None

    def check_layout(layout):
        nonlocal width
        if not isinstance(layout, tuple) or not all(isinstance(dim, str) for dim in layout):
            raise ValueError('A layout must be a tuple of dimension names')
        if width is None:
            width = len(layout)
        if len(layout) != width:
            raise ValueError('All layouts must use the same number of mesh axes')

    check_bytes(capacity_bytes)
    for layout, size in input_bytes.items():
        check_layout(layout)
        check_bytes(size)
    produced = {input_name}
    consumed = set()
    for block in tables:
        if block.output in produced or not produced.issuperset(block.inputs):
            raise ValueError(f'{block.name}: expected ordered blocks with single-assignment outputs')
        produced.add(block.output)
        consumed.update(block.inputs)
        repeated = len(set(block.inputs)) < len(block.inputs)
        for row in block.rows:
            if len(row.inputs) != len(block.inputs):
                raise ValueError(f'{block.name}: row inputs must match block inputs')
            for layout in row.inputs:
                check_layout(layout)
            if repeated and len(set(zip(block.inputs, row.inputs))) > len(set(block.inputs)):
                raise ValueError(f'{block.name}: repeated inputs must have identical layouts')
            check_layout(row.output)
            check_bytes(row.resident_bytes)
            for value in (row.block_s, row.gather_s):
                if type(value) not in (float, int) or value < 0 or not isfinite(value):
                    raise ValueError(f'{block.name}: times must be finite and nonnegative')
    if produced - consumed != {tables[-1].output}:
        raise ValueError('All blocks and the external input must contribute to the final output')


def solve_sharding(tables: list[BlockTable], input_name: str, input_bytes: dict[Layout, int],
                   capacity_bytes: int, *, tie_io: bool = True, max_transitions: int = 2_000_000,
                   top_k: int = 1, diverse: bool = False) -> dict:
    """Minimize max(sum(block_s), sum(gather_s)) under a per-device memory cap.

    A state is the tuple of layouts in the current live-name order. For repeated
    layers we keep the input live through the terminal boundary, tying it to the
    output without running separate searches. Every matched row/suffix pair
    counts as a transition, including candidates pruned by memory or dominance.
    """
    _validate(tables, input_name, input_bytes, capacity_bytes, tie_io, max_transitions)
    if type(top_k) is not int or top_k < 1:
        raise ValueError('top_k must be a positive integer')
    stats = dict(transitions=0, pruned_memory=0, pruned_dominated=0, peak_states=0, peak_frontier=0)
    result = {'best': None, 'stats': stats, 'plans': [], 'alternative': None}
    allowed = {layout: size for layout, size in input_bytes.items() if size <= capacity_bytes}
    if not allowed or any(not block.rows for block in tables):
        return result
    live = (tables[-1].output,)
    if tie_io:
        live += (input_name,)
        fronts = {(layout, layout): [_Plan(size)] for layout, size in allowed.items()}
    else:
        fronts = {(row.output,): [_Plan(0)] for row in tables[-1].rows}
    stats.update(peak_states=len(fronts), peak_frontier=1)

    # Even ignoring layout compatibility, the unprocessed prefix must pay
    # for at least its smallest rows. Use this lower bound to prune suffixes.
    prefix = [0]
    for block in tables:
        prefix.append(prefix[-1] + min(row.resident_bytes for row in block.rows))
    min_input = min(allowed.values())
    for index in reversed(range(len(tables))):
        block = tables[index]
        # A tensor read by this block and a later consumer must have the
        # same layout in both. Index the rows by all these shared bindings.
        out = live.index(block.output)
        shared = [i for i, name in enumerate(block.inputs) if name in live]
        positions = [live.index(block.inputs[i]) for i in shared]
        added = tuple(dict.fromkeys(name for name in block.inputs if name not in live))
        new_indices = [block.inputs.index(name) for name in added]
        available = capacity_bytes - prefix[index]
        if input_name not in live and input_name not in added:
            available -= min_input
        by_output = defaultdict(list)
        for row in block.rows:
            key = (row.output,) + tuple(row.inputs[i] for i in shared)
            extra = tuple(row.inputs[i] for i in new_indices)
            # With free endpoints the input first becomes live at its last
            # read in forward order. Charge for it exactly once here.
            size = row.resident_bytes
            if input_name in added:
                layout = extra[added.index(input_name)]
                if layout not in allowed:
                    continue
                size += allowed[layout]
            by_output[key].append((extra, size, row))

        previous = {}
        for state, front in fronts.items():
            key = (state[out],) + tuple(state[i] for i in positions)
            kept = state[:out] + state[out + 1:]
            for extra, size, row in by_output.get(key, ()):
                source = kept + extra
                for suffix in front:
                    stats['transitions'] += 1
                    if stats['transitions'] > max_transitions:
                        raise ValueError(f'Sharding search exceeds max_transitions={max_transitions}')
                    memory = size + suffix.resident_bytes
                    if memory > available:
                        stats['pruned_memory'] += 1
                        continue
                    plan = _Plan(memory, row.block_s + suffix.block_s, row.gather_s + suffix.gather_s,
                                 row, suffix)
                    if not isfinite(plan.block_s) or not isfinite(plan.gather_s):
                        raise ValueError('Accumulated sharding times must be finite')
                    target = previous.setdefault(source, [])
                    stats['pruned_dominated'] += _insert(target, plan, top_k)
                    stats['peak_frontier'] = max(stats['peak_frontier'], len(target))
        if not previous:
            return result
        fronts = previous
        live = live[:out] + live[out + 1:] + added
        stats['peak_states'] = max(stats['peak_states'], len(fronts))

    def rank(candidate):
        plan, layout = candidate
        return plan.time_s, plan.resident_bytes, plan.block_s, plan.gather_s, layout

    def expand(plan, layout):
        rows = []
        point = dict(input_layout=layout, resident_bytes=plan.resident_bytes, block_s=plan.block_s,
                     gather_s=plan.gather_s, time_s=plan.time_s, rows=rows)
        while plan.row is not None:
            rows.append(plan.row)
            plan = plan.suffix
        return point

    def candidates():
        return ((plan, layout) for (layout,), front in fronts.items() for plan in front)

    leaders = nsmallest(top_k, candidates(), key=rank)
    result['plans'] = [expand(*pair) for pair in leaders]
    result['best'] = result['plans'][0]
    if diverse:
        used = {layout for _, layout in leaders}
        alternative = min((pair for pair in candidates() if pair[1] not in used), key=rank, default=None)
        if alternative is None:
            # With a pinned input, favour a low-memory continuation outside the leaders.
            ids = {id(plan) for plan, _ in leaders}
            alternative = min((pair for pair in candidates() if id(pair[0]) not in ids),
                              key=lambda pair: (pair[0].resident_bytes, rank(pair)), default=None)
        if alternative:
            result['alternative'] = expand(*alternative)
    return result
