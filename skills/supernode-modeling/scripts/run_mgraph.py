#!/usr/bin/env python3
"""Replay an aligned training window and compare independent what-if changes."""

from __future__ import annotations

import argparse
import csv
from html import escape
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
if (ROOT / 'supernode_sim').is_dir():
    sys.path.insert(0, str(ROOT))

from supernode_sim.config import read_data  # noqa: E402
from supernode_sim.fidelity_replay_export import _cell  # noqa: E402
from supernode_sim.mgraph import Execution, Experiment, Replay  # noqa: E402
from supernode_sim.mgraph_import import from_dag, from_l4  # noqa: E402


def _csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        for index, row in enumerate(rows):
            if index == 0:
                writer.writerow(row)
            writer.writerow(_cell(list(x) if isinstance(x, tuple) else x) for x in row.values())


def _spans(results):
    """One process per (scenario, rank), with separate gap, wait and service spans."""
    lanes, processes = {}, {}
    for name, result in results.items():
        for e in result.events.values():
            key = name, e['rank']
            if key not in processes:
                processes[key] = len(processes) + 1
                yield dict(ph='M', name='process_name', pid=processes[key], tid=0,
                           args=dict(name=f"{name} · rank {e['rank']}"))
            pid = processes[key]
            lane = pid, e['stream']
            if lane not in lanes:
                lanes[lane] = len(lanes) + 1
                yield dict(ph='M', name='thread_name', pid=pid, tid=lanes[lane], args=dict(name=e['stream']))
            service = 'body' if e['collective'] else e['kind']
            for cat, start, end in (
                ('gap', e['ready_us'], e['start_us']),
                ('rendezvous', e['start_us'], e['service_start_us']),
                (service, e['service_start_us'], e['end_us']),
            ):
                if start < end:
                    yield dict(ph='X', name=f"{e['op']} · {cat}", cat='mgraph.' + cat, pid=pid,
                               tid=lanes[lane], ts=start, dur=end - start,
                               args=dict(id=e['id'], blocker=e['blocker_id'], last=e['last_arrival_id']))


def _report(trace, results, check):
    base = results['baseline'].summary
    lines = [
        '# 训练窗口回放',
        '',
        f"来源 `{trace.source.status}` · {len(trace.nodes)} 个操作 · {len(trace.collectives)} 次同步汇合。"
        f"原图复现的最大时间戳偏差为 {base['max_timestamp_error_us']:.5g} µs。",
        '',
        '各方案从同一基线出发。缩短比例为正代表更快，负值代表更慢。时间只覆盖输入窗口。',
        '',
        '| 方案 | 操作回放 µs | 缩短 | 关键路径通信 µs |' + (
            ' L4 复核 µs | L4 缩短 | 最大排队 µs | 提前发送消息数 |' if check
            else ' 关键路径延迟 µs | 累计汇合等待 µs |'),
        '|---|---:|---:|---:|' + ('---:|---:|---:|---:|' if check else '---:|---:|'),
    ]
    for name, result in results.items():
        s = result.summary
        label = escape(' '.join(name.split())).replace('|', '&#124;')
        row = (f"| {label} | {s['step_us']:.5f} | {s.get('reduction_pct', 0):.3f}% | "
               f"{s['critical_comm_us']:.5f} |")
        if check:
            detail = check['baseline'] if name == 'baseline' else check['candidates'][name]
            row += (f" {detail['step_us']:.5f} | {detail.get('reduction_pct', 0):.3f}% | "
                    f"{detail['max_queue_us']:.5f} | {detail['pre_rendezvous_messages']} / {detail['messages']} |")
        else:
            row += f" {s['critical_delay_us']:.5f} | {s['rendezvous_wait_us']:.5f} |"
        lines.append(row)
    if check:
        lines.extend(['', '操作回放按整段计算窗口缩放。L4 仅缩放独占计算服务，保留访存字节并重排分包，'
                      '用于判断端口和 HBM 是否会限制收益。提前发送按首包在组内最后到达前开始传输计数。'])
    if trace.collectives:
        lines.extend(['', f"基线中，各卡累计汇合等待 {base['rendezvous_wait_us']:.5f} µs，"
                      f"通信主体 {base['body_us']:.5f} µs。汇合前可能已有数据传输。"
                      '这些累计量不能直接当作窗口节省时间。最后到达的卡也可能只是上游工作更晚结束。'])
    if base['unsplit_comm_us']:
        lines.extend(['', '存在未拆分的通信窗口，无法确定其中各卡的等待时长。'])
    lines.extend(['', '[逐操作时序](replay_events.csv) · [关键路径](critical_path.csv) · '
                  '[指标与改动](summary.json) · [Perfetto 时间线](timeline.trace.json)', ''])
    return '\n'.join(lines)


def _write(output, trace, plan, replay, results, check):
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(source=trace.source.model_dump(), nodes=len(trace.nodes),
                   collectives=len(trace.collectives), units='us',
                   baseline=replay.baseline.summary, edits=plan.model_dump(exclude_none=True)['candidates'],
                   candidates={k: v.summary for k, v in results.items() if k != 'baseline'},
                   l4_check=check)
    (output / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    _csv(output / 'replay_events.csv',
         (dict(scenario=name, **e) for name, r in results.items() for e in r.events.values()))
    _csv(output / 'critical_path.csv',
         (dict(scenario=name, **p) for name, r in results.items() for p in r.critical_path))
    with (output / 'timeline.trace.json').open('w', encoding='utf-8') as handle:
        handle.write('{"traceEvents":[')
        for i, event in enumerate(_spans(results)):
            if i:
                handle.write(',\n')
            json.dump(event, handle, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        handle.write(']}')
    (output / 'report.md').write_text(_report(trace, results, check), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--trace', type=Path, help='已对齐的带时长执行图，YAML 或 JSON，单位 µs')
    source.add_argument('--dag-events', type=Path, help='代表卡训练图的 events.csv')
    source.add_argument('--l4-operations', type=Path, help='多卡 L4 窗口的 operations.csv')
    parser.add_argument('--rank', type=int, help='导出代表卡事件时使用的 rank')
    parser.add_argument('--l4-spec', type=Path, help='生成 operations.csv 的原始窗口清单')
    parser.add_argument('--l4-study', type=Path, help='可选，按原资源清单重新调度 L4 分包和 HBM 进行复核')
    parser.add_argument('--edits', type=Path, help='独立候选修改清单，省略则只复核基线并导出关键路径')
    parser.add_argument('-o', '--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if bool(args.dag_events) != (args.rank is not None):
        parser.error('Use --rank together with --dag-events')
    if bool(args.l4_operations) != bool(args.l4_spec) or (args.l4_study and not args.l4_operations):
        parser.error('Use --l4-operations and --l4-spec together for L4 replay')
    try:
        if args.dag_events:
            raw = from_dag(args.dag_events, args.rank)
        elif args.l4_operations:
            raw = from_l4(args.l4_operations, args.l4_spec)
        else:
            raw = read_data(args.trace)
        trace = Execution.model_validate(raw)
        plan = Experiment.model_validate(read_data(args.edits)) if args.edits else Experiment()
        if 'baseline' in plan.candidates:
            raise ValueError('The scenario name baseline is reserved')
        replay = Replay(trace)
        results = {'baseline': replay.baseline}
        for name, edits in plan.candidates.items():
            results[name] = replay.candidate(edits)
        check = None
        if args.l4_study:
            from supernode_sim.mgraph_l4 import check_l4

            check = check_l4(args.l4_study, args.l4_spec, replay, plan)
        _write(args.output, trace, plan, replay, results, check)
    except (ValueError, OSError, ArithmeticError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(status='complete', summary=str(args.output / 'summary.json'),
                          report=str(args.output / 'report.md'),
                          step_us={name: r.summary['step_us'] for name, r in results.items()},
                          l4_check=check), ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
