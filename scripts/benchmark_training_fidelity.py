"""Benchmark one bounded training case at a time, independently of simulated step time."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
import tracemalloc


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from supernode_sim.case_studies.weak_scaling.performance import local_peer_fraction
from supernode_sim.training_fidelity import LEVELS, load_fidelity_study, run_case


SCOPE = (
    '每个配置预热一次，每次调用前清空同域比例缓存。计时只覆盖单次 run_case，'
    '不含导入、清单解析、缓存清空、结果校验和导出。另跑一次 tracemalloc 记录 Python '
    '新增分配峰值，包含结果对象，未计进程常驻内存和外部库全部开销。'
    '结果按完整输出校验一致性。耗时为本机观测，不能据此保证固定时限或证明渐进复杂度。'
)


def digest(result):
    data = json.dumps(result, sort_keys=True, allow_nan=False, ensure_ascii=False)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def measure(study, name, cards, level, repeats):
    local_peer_fraction.cache_clear()
    reference = run_case(study, name, cards, level)
    expected = digest(reference)
    seconds = []
    gc.collect()
    for _ in range(repeats):
        local_peer_fraction.cache_clear()
        start = perf_counter_ns()
        result = run_case(study, name, cards, level)
        seconds.append((perf_counter_ns() - start) / 1e9)
        if digest(result) != expected:
            raise ValueError(f'Non-deterministic run_case: {name}, {cards}, {level}')
        del result

    gc.collect()
    local_peer_fraction.cache_clear()
    tracemalloc.start()
    try:
        result = run_case(study, name, cards, level)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    if digest(result) != expected:
        raise ValueError(f'Memory run diverged: {name}, {cards}, {level}')
    return dict(model=name, cards=cards, level=level, status=result['status'], reason=result.get('reason'),
                total_params=result['inventory']['total_params'], expansion=result['expansion'],
                result_sha256=expected, wall_seconds=seconds, median_seconds=median(seconds),
                peak_traced_bytes=peak)


def ratios(cases):
    lookup = {(c['model'], c['cards'], c['level']): c for c in cases}
    for (name, cards, level), base in lookup.items():
        targets = [('cards', name, 2 * cards)]
        if name == '10T':
            targets.append(('model', '20T', cards))
        for axis, model, count in targets:
            other = lookup.get((model, count, level))
            if not other or base['status'] != 'feasible' or other['status'] != 'feasible':
                continue
            yield dict(axis=axis, level=level, from_model=name, to_model=model, from_cards=cards, to_cards=count,
                       scale_ratio=(count / cards if axis == 'cards' else other['total_params'] / base['total_params']),
                       time_ratio=other['median_seconds'] / base['median_seconds'],
                       memory_ratio=other['peak_traced_bytes'] / base['peak_traced_bytes'])


def markdown(report):
    env = report['environment']
    lines = ['# 分级训练仿真的主机开销', '',
             f"{env['python']} · {env['platform']} · {env['logical_cpus']} 个逻辑 CPU · 每点计时 {report['repeats']} 次",
             '', SCOPE, '',
             '| 级别 | 模型 | 参数 T | 参训卡数 | 中位耗时 ms | 峰值 KiB | 卡 / 层模板 | tile / 访问 / 指令 | 包 / 事件 | 状态 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for row in report['cases']:
        e = row['expansion']
        lines.append(f"| {row['level']} | {row['model']} | {row['total_params']/1e12:.3f} | {row['cards']:,} | "
                     f"{row['median_seconds']*1000:.3f} | {row['peak_traced_bytes']/1024:.1f} | "
                     f"{e['rank_templates']} / {e['layer_templates']} | {e['sampled_tiles']} / "
                     f"{e['sampled_accesses']} / {e['sampled_instructions']} | {e['sampled_packets']} / "
                     f"{e['sampled_events']} | {row['reason'] or row['status']} |")
    if report['ratios']:
        lines += ['', '## 可行配置的开销比', '',
                  '各比值均为后者除以前者。模型规模按结构推导的总参数计算。', '',
                  '| 级别 | 变更 | 固定项 | 规模比 | 耗时比 | 峰值比 |', '|---|---|---|---:|---:|---:|']
        for row in report['ratios']:
            if row['axis'] == 'cards':
                change, fixed = f"{row['from_cards']:,} → {row['to_cards']:,} 卡", row['from_model']
            else:
                change, fixed = '10T → 20T', f"{row['from_cards']:,} 卡"
            lines.append(f"| {row['level']} | {change} | {fixed} | {row['scale_ratio']:.3f} | "
                         f"{row['time_ratio']:.3f} | {row['memory_ratio']:.3f} |")
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path, nargs='?', default=ROOT / 'examples/training_fidelity.yaml')
    parser.add_argument('--levels', nargs='+', choices=tuple(LEVELS), default=list(LEVELS))
    parser.add_argument('--ascend-profile', type=Path)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('-o', '--output', type=Path, default=Path('outputs/training-fidelity-benchmark'))
    args = parser.parse_args()
    if args.repeats < 1 or len(set(args.levels)) != len(args.levels):
        parser.error('Specify positive --repeats and distinct levels')
    if tracemalloc.is_tracing():
        parser.error('Run without -X tracemalloc or PYTHONTRACEMALLOC to isolate timing')
    try:
        study = load_fidelity_study(args.manifest, ascend_profile=args.ascend_profile)
        cases = [measure(study, name, cards, level, args.repeats)
                 for level in args.levels for name in study.models for cards in study.cards]
        environment = dict(python=f'{platform.python_implementation()} {platform.python_version()}',
                           platform=platform.platform(), logical_cpus=os.cpu_count(), clock='perf_counter_ns')
        report = dict(scope=SCOPE, environment=environment, repeats=args.repeats,
                      config=study.model_dump(), levels=args.levels, cases=cases, ratios=list(ratios(cases)))
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'benchmark.json').write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
        (args.output / 'report.md').write_text(markdown(report), encoding='utf-8')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({'cases': len(cases), 'report': str(args.output / 'report.md')}))
    return 0 if all(c['status'] == 'feasible' for c in cases) else 3


if __name__ == '__main__':
    raise SystemExit(main())
