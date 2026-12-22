"""Compare one-factor changes to the bundled synthetic 8-rank L4 replay window."""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from supernode_sim.config import read_data
from supernode_sim.training_fidelity import run_training_fidelity


def variants():
    base = read_data(ROOT / 'examples/training_fidelity_multirank.yaml')
    window = read_data(ROOT / 'examples/l4_replay.yaml')
    yield 'baseline', '原始窗口', base, window

    no_rs = deepcopy(window)
    no_rs['operations'] = [op for op in no_rs['operations'] if op['stream'] != 'grad']
    yield 'without_rs', '移除梯度 RS 流', base, no_rs

    reverse = deepcopy(window)
    delayed = deepcopy(window)
    for op in reverse['operations']:
        if op['stream'] == 'grad':
            # Rebind only the RS ranks. Other operators share a YAML anchor.
            op['ranks'] = [op['ranks'][0], *op['ranks'][:0:-1]]
    for op in delayed['operations']:
        if op['name'] == 'rs_large':
            op['ready_us'] = {r: 20 for r in op['ranks']}
    yield 'reverse_rs', '反转 RS 环序', base, reverse
    yield 'later_rs', '首桶 RS 最早在 20 μs 就绪', base, delayed

    late = deepcopy(window)
    next(op for op in late['operations'] if op['name'] == 'ag_large')['ready_us'] = {2: 40}
    yield 'late_rank', '卡 2 首桶 AG 最早在 40 μs 就绪', base, late
    yield 'priority', '按 SL 严格优先', base, dict(window, arbitration='strict_priority')

    reduced = deepcopy(base)
    reduced['network']['credit_flits'] = 128
    yield 'credit128', '信用窗口从 512 缩至 128 Flit', reduced, window

    light = deepcopy(window)
    next(op for op in light['operations'] if op['name'] == 'independent')['hbm_bytes'] = 0
    yield 'no_background_hbm', '去除并行计算的 HBM 需求', base, light
    yield 'bundle4', '每事件合并 4 包', base, dict(window, packets_per_event=4)


def compare():
    rows = []
    for name, change, study, window in variants():
        # The sweep only needs full-window counters, not a retained hop trace.
        result = run_training_fidelity(study, ['L4'], l4_replay=dict(window, trace_limit=0))['l4_replay']
        summary = result['summary']
        ops = {(r['op'], r['rank']): r for r in result['operations']}
        rs = [r['end_s'] for r in ops.values() if r['kind'] == 'reducescatter']
        elapsed = summary['window_s'] * 1e6
        if rows and name != 'without_rs':
            for key in ('payload_bytes', 'packets', 'wire_byte_hops'):
                if summary[key] != rows[0][key]:
                    raise ValueError(f'{name} unexpectedly changed {key}')
        rows.append(dict(
            case=name, change=change, window_us=elapsed,
            delta_window_us=elapsed - rows[0]['window_us'] if rows else 0.,
            rank0_ag1_end_us=ops['ag_large', 0]['end_s'] * 1e6,
            rank0_ag2_end_us=ops['ag_small', 0]['end_s'] * 1e6,
            rank0_consumer_wait_us=ops['consumer', 0]['dependency_wait_s'] * 1e6,
            max_consumer_wait_us=max(r['dependency_wait_s'] for r in ops.values()
                                     if r['op'] == 'consumer') * 1e6,
            last_rs_end_us=max(rs) * 1e6 if rs else None,
            max_queue_us=summary['max_queue_s'] * 1e6,
            credit_stall_port_us=summary['credit_stall_s'] * 1e6,
            payload_bytes=summary['payload_bytes'], wire_byte_hops=summary['wire_byte_hops'],
            packets=summary['packets'], events=summary['events'],
            reference_step_us=summary['reference_step_s'] * 1e6,
        ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-o', '--output', type=Path, default=Path('outputs/l4-replay-compare'))
    out = parser.parse_args().output
    rows = compare()
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = ['# 8 卡多流窗口单因素对照', '',
             '以下均为合成窗口，时间单位为 μs。复跑命令为 '
             '`python scripts/compare_l4_replay.py -o outputs/l4-replay-compare`。', '',
             '| 相对原始窗口的改动 | 窗口跨度 | 跨度差 | 卡 0 两桶 AG 完成 | RS 最晚完成 | 消费者最大等待 | 最长排队 | 各端口信用阻塞之和 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        rs = '—' if row['last_rs_end_us'] is None else f"{row['last_rs_end_us']:.3f}"
        lines.append('| {change} | {window_us:.3f} | {delta_window_us:+.3f} | {rank0_ag2_end_us:.3f} | '
                     '{rs} | {max_consumer_wait_us:.3f} | {max_queue_us:.3f} | {credit_stall_port_us:.3f} |'
                     .format(rs=rs, **row))
    lines += ['', '首桶就绪时间以窗口起点为零。去除 HBM 需求时保留该计算的独占时长下界。'
              '反转 RS 改变邻居和分域路径，首尾接入仍可能竞争。移除 RS 同时改变了工作量。', '',
              '消费者最大等待取各卡 consumer 就绪后等待 AG 的最大值。各端口可能同时阻塞，'
              '不能把阻塞之和当成窗口损失。原始窗口逐包调度，最后一行检验包束近似。'
              '信用窗口也影响参考 L4 的整步估算，详见 [明细](comparison.csv)。']
    (out / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(out / 'report.md')


if __name__ == '__main__':
    main()
