"""Re-optimize a fixed graph for several model/hardware design points."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from pydantic import Field

from .config import Spec, deep_merge
from .sharding_cost import CostTable
from .smart_sharding import Name, ShardingSpec, smart_sharding, write_sharding_report


class DesignSpace(Spec):
    points: dict[Name, dict] = Field(min_length=1)


def sharding_study(manifest: dict, designs: dict) -> dict:
    """Keep a fresh numerical evaluator per point, reusing structural cost formulas."""
    space = DesignSpace.model_validate(designs)
    base = ShardingSpec.model_validate(manifest).model_dump()
    book = CostTable()
    cases = []
    groups = {}
    for index, (name, patch) in enumerate(space.points.items()):
        if set(patch) & {'input', 'blocks', 'tie_io', 'allowed_layouts', 'max_rows', 'max_transitions'}:
            raise ValueError(f'{name}: design points share the graph, layout rules and search limits')
        if not isinstance(patch.get('dimensions', {}), dict) or set(patch.get('dimensions', {})) - base['dimensions'].keys():
            raise ValueError(f'{name}: unknown model dimension')
        merged = deep_merge(base, patch)
        spec = ShardingSpec.model_validate(merged)
        result = smart_sharding(spec, cost_table=book)
        count = math.prod(axis.size for axis in spec.mesh.values())
        # Do not declare a winner by silently shrinking the workload, changing
        # precision or adding cards. Such points remain available for inspection.
        group = (tuple(sorted(spec.dimensions.items())), spec.layers, count, spec.activation_bytes,
                 spec.weight_bytes, spec.state_bytes_per_weight, result['objective'],
                 spec.verification.gradient_bytes if spec.verification else None,
                 spec.verification.optimizer_flops_per_weight if spec.verification else None)
        group_id = groups.setdefault(group, len(groups))
        verified = result.get('verified')
        best = result['best']
        timing = verified['duration_s'] if verified else best['time_s'] if best else None
        cases.append(dict(id=index, name=name, group=group_id, devices=count, status=result['status'],
                          objective=result['objective'], time_s=timing, resident_bytes=best and best['resident_bytes'],
                          peak_hbm_bytes=verified and verified['peak_hbm_bytes'],
                          compiled=result['stats']['formulas_compiled'], reused=result['stats']['formulas_reused'],
                          result=result))
    winners = []
    for group in groups.values():
        feasible = [c for c in cases if c['group'] == group and c['status'] == 'feasible']
        if feasible:
            winners.append(min(feasible, key=lambda c: (c['time_s'], c['resident_bytes'], c['id']))['id'])
    status = ('error' if any(c['status'] == 'error' for c in cases) else
              'feasible' if winners else 'no_verified_candidate' if any(c['status'] == 'no_verified_candidate'
                                                                        for c in cases) else 'no_feasible_candidate')
    # Count only the screen. Expanding winners can additionally compile a few
    # backward rows for event-only verification of a forward-only search.
    return dict(mode='sharding-study', status=status, cases=cases, winners=winners,
                config=base, designs=space.model_dump(), formulas_compiled=sum(c['compiled'] for c in cases),
                formulas_reused=sum(c['reused'] for c in cases))


def write_sharding_study(study, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in study['cases']:
        path = f"point-{case['id']:03d}"
        write_sharding_report(case['result'], directory / path)
        rows.append({k: v for k, v in case.items() if k != 'result'} | {
            'selected': case['id'] in study['winners'], 'report': f'{path}/report.md'})
    summary = {**study, 'cases': rows}
    (directory / 'result.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
                                            encoding='utf-8')
    with (directory / 'designs.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# 分片与硬件设计点比较', '',
             f"共编译 {study['formulas_compiled']:,} 行公式，复用 {study['formulas_reused']:,} 行。"
             '每个设计点重新检查整除条件、绑定速率、计算显存和搜索布局。',
             '只在相同工作量、精度、卡数和计时口径的组内选出最快的已验证方案。解析模式仅比较单层前向估计。', '',
             '| 设计点 | 组 | 卡数 | 指标 | 时间 / ms | 状态 | 组内入选 |',
             '|---|---:|---:|---|---:|---|---|']
    for row in rows:
        ms = f"{row['time_s'] * 1e3:.6g}" if row['time_s'] is not None else '—'
        lines.append(f"| [{row['name']}]({row['report']}) | {row['group']} | {row['devices']} | "
                     f"{row['objective']} | {ms} | {row['status']} | {'是' if row['selected'] else '—'} |")
    (directory / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return directory.resolve()
