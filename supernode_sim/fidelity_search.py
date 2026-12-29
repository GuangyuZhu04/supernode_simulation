"""Screen large MoE layouts, then re-rank with the existing MGraph scheduler."""
from __future__ import annotations

import csv
import itertools
import json
from collections import Counter
from math import prod
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StrictBool, model_validator

from .config import Spec
from .shortlist import include_audit, screen_audit, shortlist
from .training_fidelity import load_fidelity_study, run_case


Count = Annotated[int, Field(strict=True, gt=0)]
Axis = Annotated[list[Count], Field(min_length=1)]


class FidelitySearch(Spec):
    top_k: Count
    max_candidates: Count = 256
    objective: Literal['step_time_s', 'mfu'] = 'step_time_s'
    screening: Literal['L0', 'L1'] = 'L0'
    ep_sizes: Axis | None = None
    fsdp_sizes: Axis | None = None
    su_sizes: Axis | None = None
    mappings: list[Literal['contiguous_ep', 'striped_ep']] | None = Field(default=None, min_length=1)
    prefetch_layers: list[Annotated[int, Field(strict=True, ge=0)]] | None = Field(default=None, min_length=1)
    attention_tiles: Axis | None = None
    moe_chunks: Axis | None = None
    include_baseline: StrictBool = True
    diverse: StrictBool = True
    audit: StrictBool = False

    @model_validator(mode='after')
    def canonical_axes(self):
        for key in type(self).model_fields:
            values = getattr(self, key)
            if isinstance(values, list):
                setattr(self, key, sorted(set(values)))
        return self


def _grid(base, spec):
    template = dict(ep=base.ep, fsdp=base.fsdp, su_size=base.su_size, mapping=base.mapping,
                    prefetch_layers=base.schedule.prefetch_layers, attention_tiles=base.schedule.attention_tiles,
                    moe_chunks=base.schedule.moe_chunks)
    axes = (spec.ep_sizes, spec.fsdp_sizes, spec.su_sizes, spec.mappings,
            spec.prefetch_layers, spec.attention_tiles, spec.moe_chunks)
    choices = [values or [default] for values, default in zip(axes, template.values())]
    outside = spec.include_baseline and any(v not in c for c, v in zip(choices, template.values()))
    total = (prod(map(len, choices)) + int(outside)) * len(base.cards) * len(base.models)
    if total > spec.max_candidates:
        raise ValueError(f'{total} fidelity combinations exceed max_candidates={spec.max_candidates}')
    grid = [dict(zip(template, values)) for values in itertools.product(*choices)]
    if outside:
        grid.append(template)
    return grid, grid.index(template) if spec.include_baseline else None, outside


def _bind(data, name, cards, params):
    # Never share compiled dependency graphs across different layouts. Shape-
    # scoped CA profiles must also pass validation under each new EP degree.
    case = {**data, 'cards': [cards], 'models': {name: data['models'][name]},
            'schedule': dict(data['schedule'])}
    for key, value in params.items():
        target = case['schedule'] if key in case['schedule'] else case
        target[key] = value
    if case.get('ascend'):
        case['ascend'] = {**case['ascend'], 'kernels': [
            k for k in case['ascend']['kernels'] if k['model'] == name]}
    return load_fidelity_study(case)


def _evaluate_group(data, name, cards, spec, level, grid, reference, outside, cache):
    rows = []
    studies = {}
    for i, params in enumerate(grid):
        row = dict(id=i, parameters=params, reference_only=outside and i == reference,
                   selection=[], metrics={}, status='screened_out', diagnostics=[])
        rows.append(row)
        try:
            study = _bind(data, name, cards, params)
        except ValueError as exc:
            row.update(status='invalid_config', diagnostics=[str(exc)])
            continue
        try:
            case = run_case(study, name, cards, spec.screening)
        except (ValueError, KeyError) as exc:
            row.update(status='error', diagnostics=[str(exc)])
            continue
        if case['status'] != 'feasible':
            # All levels share the same admission calculation.
            row.update(status='infeasible', diagnostics=[case['reason']], hbm_bytes=case['hbm_peak_bytes'])
            continue
        studies[i] = study
        row['estimate'] = dict(pressure=case['hbm_peak_bytes'] / case['hbm_limit_bytes'],
                               hbm_bytes=case['hbm_peak_bytes'], step_time_s=case['step_time_s'],
                               su_sent_bytes=case['su_sent_bytes'], so_sent_bytes=case['so_sent_bytes'],
                               resource_bounds_s=case.get('resource_bounds_s'))
    selected = shortlist([r for r in rows if not r['reference_only']], spec.top_k,
                         training=True, diverse=spec.diverse, baseline_id=reference)
    if outside and reference in studies:
        rows[reference]['selection'] = ['baseline']
        selected.add(reference)
    if spec.audit:
        include_audit(rows, selected)
    for i in sorted(selected):
        row = rows[i]
        try:
            case = run_case(studies[i], name, cards, level, _network_cache=cache)
            if case['status'] != 'feasible':
                row.update(status='infeasible', diagnostics=[case['reason']])
                continue
            metrics = {key: case[key] for key in ('step_time_s', 'mfu', 'tokens_per_s', 'comm_exposed_s',
                                                  'su_sent_bytes', 'so_sent_bytes', 'hbm_peak_bytes')}
            metrics['mgraph'] = {k: case['mgraph'][k] for k in ('mode', 'materialized_nodes', 'critical_comm_s')}
            row.update(status='feasible', metrics=metrics)
        except (ValueError, KeyError) as exc:
            row.update(status='error', diagnostics=[str(exc)])

    def rank(row):
        metric = row['metrics']
        return (metric['step_time_s'] if spec.objective == 'step_time_s' else -metric['mfu'],
                metric['hbm_peak_bytes'], row['id'])

    feasible = sorted((r for r in rows if r['status'] == 'feasible' and not r['reference_only']), key=rank)
    for position, row in enumerate(feasible, 1):
        row['verified_rank'] = position
    best = dict(feasible[0], config=studies[feasible[0]['id']].model_dump()) if feasible else None
    counts = Counter(r['status'] for r in rows)
    complete = not (counts['screened_out'] or counts['error'])
    return dict(model=name, cards=cards, level=level, search_complete=complete, counts=dict(counts, total=len(rows)),
                best=best, candidates=rows, baseline_id=reference,
                audit=screen_audit(rows, spec.objective, complete) if spec.audit else None)


def search_fidelity(manifest, search, level='L1', *, ascend_profile=None, operator_profile=None, mgraph=None):
    spec = FidelitySearch.model_validate(search)
    if level not in ('L1', 'L2', 'L3', 'L4') or level <= spec.screening:
        raise ValueError('Choose one verification level L1–L4 above the fidelity screening level')
    base = load_fidelity_study(manifest, ascend_profile=ascend_profile, operator_profile=operator_profile, mgraph=mgraph)
    data = base.model_dump()
    if base._captures:
        source = ascend_profile or manifest
        root = Path(source).resolve().parent if isinstance(source, (str, Path)) else Path.cwd()
        for kernel in data['ascend']['kernels']:
            files = kernel['capture']
            for key, value in files.items():
                if value:
                    files[key] = str((root / value).resolve())
    grid, reference, outside = _grid(base, spec)
    cache = {}
    groups = [_evaluate_group(data, name, cards, spec, level, grid, reference, outside, cache)
              for name in base.models for cards in base.cards]
    found = sum(bool(group['best']) for group in groups)
    errors = any(group['counts'].get('error') for group in groups)
    status = ('error' if errors else 'complete' if found == len(groups) else 'partial' if found else
              'no_verified_candidate' if any(not g['search_complete'] for g in groups) else 'infeasible')
    return dict(mode='fidelity-search', status=status, level=level, config=data, search_spec=spec.model_dump(exclude_none=True),
                search_complete=all(g['search_complete'] for g in groups), groups=groups)


def write_fidelity_search(result, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    spec, level = result['search_spec'], result['level']
    for key, filename in [('search_spec', 'search.resolved.json'), ('config', 'config.resolved.json'), (None, 'result.json')]:
        (directory / filename).write_text(json.dumps(result[key] if key else result, ensure_ascii=False, indent=2,
                                                      allow_nan=False), encoding='utf-8')
    lines = ['# 大规模 MoE 训练寻优', '',
             f"按模型和卡数分别比较。{spec['screening']} 初筛，{level} 用 MGraph 复核并按 `{spec['objective']}` 排序。",
             '显存按各级共用的容量清单判断。只在完整复核的网格内确认最优，未复核项不计作失败。', '',
             '| 模型 | 卡数 | 复核数 / 总数 | 完整 | EP | FSDP | SU | 步时 / s | MFU | 全量差距 | 复跑配置 |',
             '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|']
    fields = ['model', 'cards', 'id', 'status', 'reference_only', 'ep', 'fsdp', 'su_size', 'mapping',
              'prefetch_layers', 'attention_tiles', 'moe_chunks', 'estimated_rank', 'screen_time_s', 'selection',
              'verified_rank', 'step_time_s', 'mfu', 'hbm_peak_bytes', 'comm_exposed_s', 'su_sent_bytes',
              'so_sent_bytes', 'diagnostics']
    with (directory / 'candidates.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for index, group in enumerate(result['groups']):
            best = group['best']
            filename = f'group-{index:03d}.best.json'
            path = directory / filename
            selected = sum(bool(row['selection']) for row in group['candidates'])
            name = group['model'].replace('|', '\\|').replace('\n', ' ')
            line = f"| {name} | {group['cards']:,} | {selected} / {group['counts']['total']} | "
            line += ('是' if group['search_complete'] else '否') + ' |'
            if best:
                path.write_text(json.dumps(best['config'], ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
                p, m = best['parameters'], best['metrics']
                gap = (group['audit'] or {}).get('relative_gap')
                difference = f'{gap:.3%}' if gap is not None else '—'
                line += (f" {p['ep']} | {p['fsdp']} | {p['su_size']} | {m['step_time_s']:.6g} | "
                         f"{m['mfu']:.3%} | {difference} | [{filename}]({filename}) |")
            else:
                path.unlink(missing_ok=True)
                line += ' — | — | — | — | — | — | 无 |'
            lines.append(line)
            for row in group['candidates']:
                writer.writerow(dict(row, **row['parameters'], **row['metrics'], model=group['model'],
                                     cards=group['cards'], selection=','.join(row['selection']),
                                     screen_time_s=row.get('estimate', {}).get('step_time_s'),
                                     diagnostics=json.dumps(row['diagnostics'], ensure_ascii=False)))
    lines += ['', f'使用 `training-fidelity <复跑配置> --levels {level}` 单独复核推荐。'
              '配置已包含本次 MGraph 和算子模型设置，运行时另选输出目录。', '']
    (directory / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    return directory.resolve()
