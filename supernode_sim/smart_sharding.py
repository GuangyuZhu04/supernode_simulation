"""Analytical per-tensor sharding search for a repeated forward block graph."""

from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StrictBool, model_validator

from .config import Spec
from .sharding_cost import CostTable, Evaluator
from .sharding_dp import BlockTable, CostRow, Layout, solve_sharding


Name = Annotated[str, Field(pattern=r'^[A-Za-z_][A-Za-z_0-9]*$')]
Count = Annotated[int, Field(strict=True, gt=0)]
Rate = Annotated[float, Field(strict=True, gt=0)]
Dims = Annotated[list[Name], Field(min_length=1)]


class MeshAxis(Spec):
    size: Annotated[int, Field(strict=True, ge=2)]
    bandwidth_Bps: Rate
    latency_s: float = Field(default=0, strict=True, ge=0)


class Tensor(Spec):
    name: Name
    dims: Dims


class Block(Tensor):
    """The block's name also names its output. A weight is private to its block."""

    op: Literal['einsum', 'add'] = 'einsum'
    inputs: list[Name] = Field(min_length=1, max_length=2)
    weight: Dims | None = None
    retain: StrictBool = True


class Verification(Spec):
    """The analytical leaders are always kept, even with extra safeguards."""

    top_k: Count
    mode: Literal['training', 'forward'] = 'training'
    joint_search: StrictBool = False
    diverse: StrictBool = True
    include_baseline: StrictBool = True
    baselines: dict[Name, dict[str, dict[Name, Name]]] = Field(default_factory=dict)
    prefetch_distance: int = Field(default=1, strict=True, ge=0)
    gradient_bytes: Count = 2
    optimizer_flops_per_weight: Count = 14
    peak_flops_s: Rate | None = None
    axis_fabric: dict[Name, Name] = Field(default_factory=dict)
    shared_bandwidth_Bps: dict[Name, Rate] = Field(default_factory=dict)
    weight_priority: Rate = 1
    max_events: Count = 200_000


class ShardingSpec(Spec):
    mesh: dict[Name, MeshAxis] = Field(min_length=1)
    dimensions: dict[Name, Count] = Field(min_length=1)
    input: Tensor
    blocks: list[Block] = Field(min_length=1)
    flops_s: Rate
    hbm_Bps: Rate
    capacity_bytes: Count
    fixed_bytes: int = Field(default=0, strict=True, ge=0)
    layers: Count = 1
    activation_bytes: Count = 2
    weight_bytes: Count = 2
    state_bytes_per_weight: int = Field(strict=True, ge=0)
    prefetch: StrictBool | Literal['ideal', 'local', 'serial'] = True
    tie_io: StrictBool = True
    allowed_layouts: dict[str, Annotated[list[dict[Name, Name]], Field(min_length=1)]] = Field(default_factory=dict)
    max_rows: Count = 100_000
    max_transitions: Count = 2_000_000
    verification: Verification | None = None

    @model_validator(mode='after')
    def check_graph(self):
        activations = {self.input.name: self.input.dims}
        shapes = dict(activations)
        for block in self.blocks:
            if block.name in activations or any(name not in activations for name in block.inputs):
                raise ValueError(f'{block.name}: use a new output name and only previously defined inputs')
            operands = [activations[name] for name in block.inputs]
            if block.weight:
                shapes[block.name + '.weight'] = block.weight
                operands.append(block.weight)
            if len(operands) != 2 or len(set(block.inputs)) != len(block.inputs):
                raise ValueError(f'{block.name}: use two distinct inputs or one input and a weight')
            left, right = map(set, operands)
            output = set(block.dims)
            if block.op == 'add':
                if block.weight or not operands[0] == operands[1] == block.dims:
                    raise ValueError(f'{block.name}: add needs two same-shaped activations and matching output')
            elif not (left ^ right) <= output <= (left | right) or not (left & right) - output:
                raise ValueError(f'{block.name}: einsum must contract shared dimensions and retain all free indices')
            activations[block.name] = shapes[block.name] = block.dims
        for name, dims in shapes.items():
            if len(dims) != len(set(dims)) or not set(dims) <= self.dimensions.keys():
                raise ValueError(f'{name}: dimensions must be distinct and defined in dimensions')
        if self.tie_io and self.blocks[-1].dims != self.input.dims:
            raise ValueError('tie_io requires identical input and final output dimensions')
        if not self.tie_io and self.layers > 1:
            raise ValueError('Repeated layers require tie_io to avoid unpriced inter-layer conversions')
        unknown = self.allowed_layouts.keys() - shapes.keys()
        if unknown:
            raise ValueError(f'Unknown allowed_layouts tensors: {sorted(unknown)}')
        verify = self.verification
        if verify:
            if verify.joint_search and verify.mode != 'training':
                raise ValueError('joint_search requires training verification')
            if (verify.mode == 'training' and any(b.weight for b in self.blocks)
                    and self.state_bytes_per_weight < verify.gradient_bytes):
                raise ValueError('Training state_bytes_per_weight must include the local gradient')
            if verify.peak_flops_s is not None and self.flops_s > verify.peak_flops_s:
                raise ValueError('flops_s cannot exceed verification.peak_flops_s')
            if (verify.axis_fabric.keys() - self.mesh.keys() or
                    set(verify.axis_fabric.values()) != verify.shared_bandwidth_Bps.keys()):
                raise ValueError('axis_fabric must map mesh axes to the declared shared_bandwidth_Bps groups')
            for name, layouts in verify.baselines.items():
                if set(layouts) != set(shapes):
                    raise ValueError(f'Baseline {name} must assign every activation and weight')
                if any(mapping.keys() - self.mesh.keys() for mapping in layouts.values()):
                    raise ValueError(f'Baseline {name} uses an unknown mesh axis')
        return self


def _layouts(spec: ShardingSpec, name: str, dims: list[str]) -> list[Layout]:
    # Incremental divisibility checks avoid enumerating the infeasible Cartesian tail.
    if name not in spec.allowed_layouts:
        partial = [((), {dim: spec.dimensions[dim] for dim in dims})]
        for axis in spec.mesh.values():
            expanded = []
            for prefix, remaining in partial:
                expanded.append(((*prefix, ''), remaining))
                for dim, n in remaining.items():
                    if n % axis.size == 0:
                        expanded.append(((*prefix, dim), {**remaining, dim: n // axis.size}))
                if len(expanded) > spec.max_rows:
                    raise ValueError(f'{name}: too many layouts for max_rows={spec.max_rows}')
            partial = expanded
        return [layout for layout, _ in partial]
    allowed = set()
    for mapping in spec.allowed_layouts[name]:
        if not mapping.keys() <= spec.mesh.keys() or not set(mapping.values()) <= set(dims):
            raise ValueError(f'{name}: unknown mesh axis or tensor dimension in allowed_layouts')
        for dim in dims:
            degree = math.prod(spec.mesh[axis].size for axis, d in mapping.items() if d == dim)
            if spec.dimensions[dim] % degree:
                raise ValueError(f'{name}: dimension {dim} must be divisible by {degree}')
        allowed.add(tuple(mapping.get(axis, '') for axis in spec.mesh))
    return sorted(allowed)


def _mapping(spec: ShardingSpec, layout: Layout) -> dict[str, str]:
    return {axis: dim for axis, dim in zip(spec.mesh, layout, strict=True) if dim}


def _block_price(evaluator, block, shapes, layouts, *, detailed=False):
    spec = evaluator.spec
    widths = (spec.activation_bytes, spec.weight_bytes if block.weight else spec.activation_bytes)
    block_s, gather_s, out_bytes, weights, detail = evaluator.price(
        shapes, tuple(block.dims), layouts, block.op, widths, spec.activation_bytes,
        weight=bool(block.weight), detailed=detailed)
    resident = (out_bytes if block.retain else 0) + weights * (spec.weight_bytes + spec.state_bytes_per_weight)
    verify = spec.verification
    if verify and verify.mode == 'training' and (verify.joint_search or detailed):
        derivatives = list(evaluator.derivatives(block, shapes, layouts, detailed=detailed))
        # Additive costs can be charged to the owning forward row. Nonlocal
        # resource contention and the precise prefetch window belong to replay.
        merge_s = sum(max(derivatives[i][2] / verify.gradient_bytes / spec.flops_s,
                          3 * derivatives[i][2] / spec.hbm_Bps) for i in evaluator.merge_inputs[block.name])
        update_s = max(weights * verify.optimizer_flops_per_weight / spec.flops_s,
                       weights * (2 * (spec.weight_bytes + spec.state_bytes_per_weight)
                                  - verify.gradient_bytes) / spec.hbm_Bps)
        recompute = evaluator.recompute.get(block.name, 0.)
        if detailed:
            detail.update(derivatives=[d[-1] for d in derivatives], merge_s=merge_s, update_s=update_s,
                          recompute_factor=recompute, forward_block_s=block_s, forward_gather_s=gather_s)
        if verify.joint_search:
            block_s = block_s * (1 + recompute) + sum(d[0] for d in derivatives) + merge_s + update_s
            gather_s = gather_s * (1 + recompute) + sum(d[1] for d in derivatives)
    return CostRow(inputs=layouts[:len(block.inputs)], output=layouts[-1], resident_bytes=resident * spec.layers,
                   block_s=block_s, gather_s=gather_s, detail=detail if detailed else
                   {'weight': layouts[1] if block.weight else None})


def _tables(spec: ShardingSpec, evaluator: Evaluator) -> tuple[list[BlockTable], dict[Layout, int]]:
    source = spec.input
    shapes = {source.name: source.dims}
    choices = {source.name: _layouts(spec, source.name, source.dims)}
    size = math.prod(spec.dimensions[d] for d in source.dims) * spec.activation_bytes
    initial = {layout: spec.fixed_bytes + size // math.prod(
        axis.size for axis, dim in zip(spec.mesh.values(), layout) if dim)
        for layout in choices[source.name]}
    tables = []
    count = 0
    for block in spec.blocks:
        operands = list(block.inputs)
        if block.weight:
            weight = block.name + '.weight'
            shapes[weight] = block.weight
            operands.append(weight)
        shapes[block.name] = block.dims
        for name in (*operands, block.name):
            if name not in choices:
                choices[name] = _layouts(spec, name, shapes[name])
        axes = [choices[name] for name in (*operands, block.name)]
        count += math.prod(map(len, axes))
        if count > spec.max_rows:
            raise ValueError(f'{block.name}: cost table exceeds max_rows={spec.max_rows}. '
                             'Restrict allowed_layouts or increase the limit explicitly.')
        dims = tuple(tuple(shapes[name]) for name in operands)
        rows = [_block_price(evaluator, block, dims, layouts) for layouts in itertools.product(*axes)]
        tables.append(BlockTable(block.name, tuple(block.inputs), block.name, rows))
    return tables, initial


def _expand_plan(spec, evaluator, point):
    """Expand only shortlisted rows to a complete operation and byte ledger."""
    shapes = {spec.input.name: tuple(spec.input.dims)}
    layouts = {spec.input.name: _mapping(spec, point['input_layout'])}
    blocks = []
    for block, row in zip(spec.blocks, point['rows'], strict=True):
        shapes[block.name] = tuple(block.dims)
        operands = tuple(shapes[name] for name in block.inputs)
        local = row.inputs
        if block.weight:
            operands += (tuple(block.weight),)
            local += (row.detail['weight'],)
        price = _block_price(evaluator, block, operands, local + (row.output,), detailed=True)
        layouts[block.name] = _mapping(spec, row.output)
        weight_layout = None
        if block.weight:
            weight_layout = layouts[block.name + '.weight'] = _mapping(spec, row.detail['weight'])
        blocks.append(dict(name=block.name, inputs=list(block.inputs), block_s=row.block_s,
                           gather_s=row.gather_s, resident_bytes=row.resident_bytes,
                           weight_layout=weight_layout, **price.detail))
    # Fixed-plan sensitivity. Vary overlap without changing the selected layouts.
    components = [(b, 1.) for b in blocks]
    extra = 0.
    if spec.verification and spec.verification.joint_search:
        components = [(b, 1. + b['recompute_factor']) for b in blocks]
        components.extend((d, 1.) for b in blocks for d in b['derivatives'])
        extra = sum(b['merge_s'] + b['update_s'] for b in blocks)
    body = extra + sum(b['body_s'] * n for b, n in components)
    gather = sum(b['weight_gather_s'] * n for b, n in components)
    sensitivity = dict(ideal=max(body, gather), serial=body + gather,
                       local=extra + sum(max(b['body_s'], b['weight_gather_s']) * n for b, n in components))
    return {key: point[key] for key in ('time_s', 'block_s', 'gather_s', 'resident_bytes')} | {
        'layouts': layouts, 'blocks': blocks, 'overlap_sensitivity_s': sensitivity,
        'communication_bytes_by_axis': {
            axis: sum(t['wire_bytes'] * n for b, n in components for t in b['transfers'] if t['axis'] == axis)
            for axis in spec.mesh}}


def _pinned(spec, tables, initial, assignment):
    """Look up one fully specified baseline in the very same legal tables."""
    layouts = {k: tuple(mapping.get(a, '') for a in spec.mesh) for k, mapping in assignment.items()}
    source = layouts[spec.input.name]
    if source not in initial or (spec.tie_io and source != layouts[tables[-1].output]):
        return None
    rows = []
    for table in tables:
        inputs = tuple(layouts[key] for key in table.inputs)
        weight = layouts.get(table.name + '.weight')
        row = next((r for r in table.rows if r.inputs == inputs and r.output == layouts[table.name]
                    and r.detail['weight'] == weight), None)
        if row is None:
            return None
        rows.append(row)
    body = gather = 0.
    for row in reversed(rows):
        body += row.block_s
        gather += row.gather_s
    return dict(input_layout=source, rows=rows, resident_bytes=initial[source] + sum(r.resident_bytes for r in rows),
                block_s=body, gather_s=gather, time_s=max(body, gather))


def _baseline(spec, tables, initial):
    """Compare simple replicated, first-dimension data and output-channel splits."""
    shapes = {spec.input.name: spec.input.dims}
    for b in spec.blocks:
        shapes[b.name] = b.dims
        if b.weight:
            shapes[b.name + '.weight'] = b.weight
    options = []
    for policy in ('replicated', 'data', 'output'):
        assignment = {}
        for key, dims in shapes.items():
            mapping = {}
            if policy == 'data' and spec.input.dims[0] in dims and not key.endswith('.weight'):
                mapping = dict.fromkeys(spec.mesh, spec.input.dims[0])
            elif policy == 'output':
                mapping = dict.fromkeys(spec.mesh, dims[-1])
            assignment[key] = mapping
        point = _pinned(spec, tables, initial, assignment)
        if point and point['resident_bytes'] <= spec.capacity_bytes:
            options.append((policy, point))
    return min(options, key=lambda pair: (pair[1]['time_s'], pair[1]['resident_bytes']), default=None)


def _verify(spec, evaluator, tables, initial, result):
    from .sharding_replay import replay_sharding
    verify = spec.verification
    shortlist = [(f'top_{index}', point) for index, point in enumerate(result['plans'], 1)]
    if result['alternative']:
        shortlist.append(('diverse', result['alternative']))
    baseline = _baseline(spec, tables, initial) if verify.include_baseline else None
    if baseline:
        shortlist.append(('template_' + baseline[0], baseline[1]))
    for name, assignment in verify.baselines.items():
        point = _pinned(spec, tables, initial, assignment)
        if point is None:
            raise ValueError(f'Baseline {name} violates allowed layouts, divisibility or tie_io')
        shortlist.append(('baseline_' + name, point))

    candidates = {}
    for reason, point in shortlist:
        plan = _expand_plan(spec, evaluator, point)
        key = json.dumps(plan['layouts'], sort_keys=True)
        if key in candidates:
            candidates[key]['reasons'].append(reason)
            continue
        if plan['resident_bytes'] > spec.capacity_bytes:
            replay = dict(status='infeasible', duration_s=None, peak_hbm_bytes=None,
                          diagnostics=[dict(code='resident_budget_exceeded')])
        else:
            replay = replay_sharding(spec, plan)
        candidates[key] = dict(id=len(candidates), reasons=[reason], plan=plan, replay=replay)
    rows = list(candidates.values())
    feasible = sorted((r for r in rows if r['replay']['status'] == 'feasible'),
                      key=lambda r: (r['replay']['duration_s'], r['replay']['peak_hbm_bytes'],
                                     r['plan']['time_s'], r['id']))
    for index, row in enumerate(feasible, 1):
        row['verified_rank'] = index
    winner = feasible[0] if feasible else None
    best = winner['plan'] if winner else None
    status = ('error' if any(r['replay']['status'] == 'error' for r in rows) else
              'feasible' if winner else 'no_verified_candidate' if result['best'] else 'no_feasible_candidate')
    return dict(best=best, status=status, candidates=rows,
                objective='step_time_s' if verify.mode == 'training' else 'forward_time_s',
                best_id=winner['id'] if winner else None, verified=winner['replay'] if winner else None,
                analytical_top_k=len(result['plans']), template_available=bool(baseline),
                selection_scope='Only shortlisted plans are compared by event simulation.')


def smart_sharding(manifest: ShardingSpec | dict, *, cost_table: CostTable | None = None) -> dict:
    """Price a declared forward graph and recover the best constrained layout."""
    spec = manifest if isinstance(manifest, ShardingSpec) else ShardingSpec.model_validate(manifest)
    evaluator = Evaluator(spec, cost_table)
    book = evaluator.book
    start_hits, start_rows = book.hits, len(book.recipes)
    try:
        tables, initial = _tables(spec, evaluator)
    except OverflowError as exc:
        raise ValueError('Tensor or mesh size exceeds the numerical range of the cost model') from exc
    verify = spec.verification
    result = solve_sharding(tables, spec.input.name, initial, spec.capacity_bytes,
                            tie_io=spec.tie_io, max_transitions=spec.max_transitions,
                            top_k=verify.top_k if verify else 1, diverse=verify.diverse if verify else False)
    stats = result['stats']
    stats.update(cost_rows={table.name: len(table.rows) for table in tables},
                 formulas_compiled=len(book.recipes) - start_rows, formulas_reused=book.hits - start_hits)
    if verify:
        return dict(mode='smart-sharding', config=spec.model_dump(), stats=stats,
                    analytical_scope='training_layer' if verify.joint_search else 'forward_layer',
                    **_verify(spec, evaluator, tables, initial, result))
    best = _expand_plan(spec, evaluator, result['best']) if result['best'] else None
    return dict(mode='smart-sharding', status='feasible' if best else 'no_feasible_candidate', analytical_scope='forward_layer',
                objective='forward_layer_time_s', config=spec.model_dump(), stats=stats, best=best)


def _verification_report(result, directory):
    verify = result['config']['verification']
    label = '训练步' if verify['mode'] == 'training' else '全部层前向'
    proxy = '单层训练' if verify['joint_search'] else '单层前向'
    lines = ['## 事件复核', '',
             f"保留解析排名前 {result['analytical_top_k']} 项，再合并多样化方案和基线。"
             f"去重后共 {len(result['candidates'])} 项。按入选方案的{label}时间排序，不保证完整空间的事件最优。",
             f"采用均衡代表卡，权重最多提前 {verify['prefetch_distance']} 个操作发起。"
             '通信与计算共享 HBM，映射到同一物理带宽池的轴共享带宽。', '',
             f'| ID | 入选原因 | 解析{proxy} / µs | {label} / ms | 单卡峰值 / B | 状态 | 复核排名 |',
             '|---:|---|---:|---:|---:|---|---:|']
    fields = ['id', 'reasons', 'analytical_scope', 'analytical_layer_time_s', 'resident_bytes', 'duration_s', 'peak_hbm_bytes',
              'model_mfu', 'status', 'verified_rank', 'diagnostics']
    with (directory / 'candidates.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in result['candidates']:
            plan, replay = row['plan'], row['replay']
            reasons = ', '.join(row['reasons'])
            duration = replay['duration_s']
            duration_ms = f'{duration * 1e3:.6g}' if duration is not None else '—'
            peak = replay['peak_hbm_bytes']
            hbm = f'{peak:,.0f}' if peak is not None else '—'
            lines.append(f"| {row['id']} | {reasons} | {plan['time_s'] * 1e6:.6g} | {duration_ms} | "
                         f"{hbm} | {replay['status']} | {row.get('verified_rank', '—')} |")
            writer.writerow({**replay, 'id': row['id'], 'reasons': reasons, 'verified_rank': row.get('verified_rank'),
                             'analytical_scope': result['analytical_scope'],
                             'analytical_layer_time_s': plan['time_s'], 'resident_bytes': plan['resident_bytes'],
                             'diagnostics': json.dumps(replay['diagnostics'], ensure_ascii=False)})
    lines += ['']
    if verify['include_baseline'] and not result['template_available']:
        lines += ['简单模板均不满足布局或常驻预算约束。', '']
    if result['verified']:
        metrics = result['verified']
        lines += [f"推荐候选 **{result['best_id']}**，模拟{label}耗时 **{metrics['duration_s'] * 1e3:.6g} ms**，"
                  f"单卡动态峰值 **{metrics['peak_hbm_bytes']:,.0f} B**。"
                  '可在 `replay.json` 检查通信事件和分配释放记录。', '']
        if metrics['model_mfu'] is not None:
            lines += [f"按所给单卡峰值和本图有效 FLOPs 计算，MFU 为 {metrics['model_mfu']:.2%}。", '']
        lines += ['| 执行阶段 | 墙钟时间 / ms |', '|---|---:|']
        labels = {'forward': '前向', 'recompute': '重算', 'backward': '反传入口', 'dgrad': '激活梯度',
                  'wgrad': '权重梯度', 'grad_sum': '分支梯度累加', 'optimizer': '优化器'}
        for phase, duration in metrics['phase_s'].items():
            if duration:
                lines.append(f'| {labels[phase]} | {duration * 1e3:.6g} |')
        lines += ['', '各段取有序算子完成点之间的时间，已重叠的预取只计一次。', '']
        comm = metrics['communication']
        if comm['wire_bytes_by_role']:
            lines += ['| 通信类型 | 全程单卡发送 / B |', '|---|---:|']
            for role, volume in sorted(comm['wire_bytes_by_role'].items()):
                lines.append(f'| `{role}` | {volume:,.0f} |')
            lines += ['']
        if comm['overlap_fraction'] is not None:
            lines += [f"权重聚合活动时间共 {comm['weight_gather_s'] * 1e3:.6g} ms，"
                      f"其中 {comm['overlap_with_kernels_s'] * 1e3:.6g} ms 与计算核重叠"
                      f"（{comm['overlap_fraction']:.2%}）。"
                      '其余时间可能与其他通信并行，不能直接视为步时损失。', '']
    return lines


def write_sharding_report(result: dict, directory: str | Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config, best, stats = result['config'], result['best'], result['stats']
    files = {'result.json': result, 'config.resolved.json': config}
    verification = config.get('verification')
    joint = bool(verification and verification['joint_search'])
    proxy = '单层训练' if joint else '单层前向'
    lines = [
        '# SMART-Sharding 逐张量分片搜索', '',
        f"单卡常驻预算 {config['capacity_bytes']:,} B，固定占用 {config['fixed_bytes']:,} B。"
        f"按 {config['layers']} 层计常驻量，解析初筛使用{proxy}时间。",
        f"局部代价表共 {sum(stats['cost_rows'].values()):,} 行，反向搜索检查了 {stats['transitions']:,} 次转移。"
        f"显存下界排除了 {stats['pruned_memory']:,} 项，Pareto 筛选移除了 {stats['pruned_dominated']:,} 项。",
        f"初筛新编译 {stats['formulas_compiled']:,} 行公式，复用 {stats['formulas_reused']:,} 行。", '',
    ]
    if verification:
        lines += _verification_report(result, directory)
    else:
        (directory / 'candidates.csv').unlink(missing_ok=True)
    if not (verification and best):
        (directory / 'replay.json').unlink(missing_ok=True)
    if best:
        # Pin every layout so the chosen plan can be replayed independently.
        files['best.plan.json'] = {**config, 'allowed_layouts': {k: [v] for k, v in best['layouts'].items()}}
        if verification:
            from .sharding_replay import replay_sharding
            files['best.plan.json']['verification'] = {
                **verification, 'top_k': 1, 'diverse': False, 'include_baseline': False, 'baselines': {}}
            files['replay.json'] = replay_sharding(ShardingSpec.model_validate(config), best, trace=True)
        sensitivity = best['overlap_sensitivity_s']
        lines += [
            '## 推荐方案的解析估计', '',
            f"{proxy} **{best['time_s'] * 1e6:,.6g} µs**，单卡常驻 **{best['resident_bytes']:,} B**。",
            '固定相同布局，改变权重预取假设后，'
            f"跨块理想预取为 {sensitivity['ideal'] * 1e6:,.6g} µs，"
            f"只在块内重叠为 {sensitivity['local'] * 1e6:,.6g} µs，"
            f"完全串行为 {sensitivity['serial'] * 1e6:,.6g} µs。", '',
            '## 每个张量的分片维度', '',
            '| 张量 | ' + ' | '.join(config['mesh']) + ' |',
            '|---|' + '---|' * len(config['mesh']),
        ]
        for tensor, layout in best['layouts'].items():
            lines.append(f'| `{tensor}` | ' + ' | '.join(layout.get(axis, '复制') for axis in config['mesh']) + ' |')
        lines += ['', '## 各块代价', '',
                  '时间单位为 µs。计算、HBM、通信轴和权重聚合列为前向分项，块时间使用本次初筛口径。'
                  '新增常驻量已包含重复层数。', '',
                  '| 输出 | 计算 | HBM | 最慢通信轴 | 块时间 | 权重聚合 | 新增常驻 / B |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for block in best['blocks']:
            comm = block['communication_s']
            axis = max(comm, key=comm.get)
            slowest = f"{axis} {comm[axis] * 1e6:.6g}" if comm[axis] else '无'
            lines.append(f"| `{block['name']}` | {block['compute_s'] * 1e6:.6g} | {block['hbm_s'] * 1e6:.6g} | "
                         f"{slowest} | {block['block_s'] * 1e6:.6g} | {block['weight_gather_s'] * 1e6:.6g} | "
                         f"{block['resident_bytes']:,} |")
        lines += ['', '用 `smart-sharding` 读取 `best.plan.json` 复算选中方案，读取 `config.resolved.json` 重跑搜索。'
                  '用 `-o` 为复算指定新目录，保留本次结果。']
    else:
        (directory / 'best.plan.json').unlink(missing_ok=True)
        lines += ['入选方案均未通过事件复核。' if verification and result['analytical_top_k']
                  else '在指定的张量布局、首尾约束和显存预算下没有可行方案。']
    lines += ['', '## 适用范围', '',
              ('联合初筛计入梯度、分支累加、重算与优化器时长。' if joint else '解析阶段只评估前向。')
              + '常驻量包含固定占用、分片权重、训练状态和留存激活。'
              '首阶段最优性限于声明的布局和代价模型。'
              '代表卡复核无法体现实际 PP 拓扑、路由偏斜和故障恢复。部署前仍需实测校验。', '']
    for name, data in files.items():
        (directory / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    (directory / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    return directory.resolve()
