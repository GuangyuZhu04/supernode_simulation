"""从仓库根目录运行 python -m docs.examples.compare_bucket_recovery。

固定两层四卡合成任务，在相同故障时刻对照整步重跑和梯度桶局部重试。
CSV 列出六组结果，SVG 取开启梯度同步重叠时的真实仿真事件。
"""
import csv
from math import ceil, floor
from pathlib import Path

from supernode_sim.analysis import run
from supernode_sim.config import read_data


ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / 'examples' / 'training_reliability_buckets.yaml'
OUTPUT = ROOT / 'outputs' / 'buckets'


def compare():
    rows, traces = [], {}
    reference = None
    for overlap, mode in [(True, 'healthy'), (True, 'healthy_protected'),
                          (True, 'step_retry'), (True, 'gradient_bucket_retry'),
                          (False, 'step_retry'), (False, 'gradient_bucket_retry')]:
        cfg = read_data(EXAMPLE)
        cfg['execution']['overlap_gradient_sync'] = overlap
        campaign = cfg['workload']['training']['pretrain']['reliability']
        actions = campaign['policy']['actions']
        if mode in ('healthy', 'step_retry'):
            actions['glitch'] = dict(kind='step_retry', state_source='resident',
                                     rollback_s=actions['glitch']['rebuild_s'])
        if mode.startswith('healthy'):
            campaign['trace'] = []
        case, = run(cfg)['training_reliability']['cases']
        trial, = case['trials']
        if not trial['completed'] or trial['net_tokens'] != case['target_tokens']:
            raise ValueError(f'{mode} 未完成相同 token 预算')
        incident = None
        if campaign['trace']:
            incident, = case['first_trial_incidents']
            reference = reference or trial['trace_sha256']
            if trial['trace_sha256'] != reference or incident['effect'] != mode:
                raise ValueError(f'{mode} 的故障轨迹或实际恢复动作不匹配，请核对注入时刻和目标桶')
            if overlap:
                trace = case['operator_recovery']
                if trace['truncated']:
                    raise ValueError('请增大 max_trace_events 以保留绘图所需的事件')
                traces[mode] = trace['events']
        ledger = trial['operator_recovery']
        bucket = ledger.get('bucket_recovery', {})
        cost = bucket['protected_step_s'] - bucket['unprotected_step_s'] if bucket else 0.
        rows.append(dict(mode=mode, overlap_gradient_sync=overlap, net_tokens=trial['net_tokens'],
                         wall_us=trial['wall_s'] * 1e6, baseline_wall_us=ledger['baseline_wall_s'] * 1e6,
                         extra_wall_us=ledger['extra_wall_s'] * 1e6,
                         fault_us=incident['at_s'] * 1e6 if incident else None,
                         fault_to_commit_us=(incident['first_commit_at_s'] - incident['at_s']) * 1e6 if incident else None,
                         protection_us_per_step=cost * 1e6, overlap_compute_us=bucket.get('overlap_compute_s', 0) * 1e6,
                         **{key: bucket.get(key, 0) for key in ('snapshot_bytes', 'peak_snapshot_bytes_per_rank',
                            'restore_bytes', 'aborted_payload_bytes', 'retry_payload_bytes')},
                         **ledger['observed_work'], trace_sha256=trial['trace_sha256']))
    return rows, traces


def timeline(traces):
    """整步共用时间轴，局部放大图展示物理卡 0 的并发事件。"""
    step, local = traces['step_retry'], traces['gradient_bucket_retry']

    def span(events):
        selected = list(events)
        return min(e['start_s'] for e in selected) * 1e6, max(e['end_s'] for e in selected) * 1e6

    _, cut = span(e for e in step if e['phase'] == 'discarded')
    restart, finish = span(e for e in step if e['phase'] == 'replay')
    _, commit = span(local)
    gqa = span(e for e in local if '.backward.' in e['event'] and e['event'].endswith('.l0.npu0.GQA'))
    stages = {stage: span(e for e in local if e.get('bucket_stage') == stage and e.get('rank') in ('npu0', None))
              for stage in ('aborted', 'wait', 'restore', 'retry')}
    retry, done = stages['retry']
    concurrent = max(0., min(gqa[1], done) - max(gqa[0], retry))
    ink, blue, teal, red, amber = '#152F45', '#375E83', '#007C71', '#AE4136', '#F7D48E'
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="504" viewBox="0 0 1120 504">',
           '<title>四卡合成训练的整步重跑与梯度桶重试时间线</title>',
           '<rect width="1120" height="504" fill="#fff"/>',
           '<g font-family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif">']

    def label(x, y, text, size=16, color=ink, anchor='start', weight=400):
        svg.append(f'<text x="{x:.2f}" y="{y}" fill="{color}" font-size="{size}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{text}</text>')

    def axis(lo, hi, stride, right, top, bottom):
        def x(t):
            return 172 + (right - 172) * (t - lo) / (hi - lo)
        for tick in range(lo, hi + 1, stride):
            svg.append(f'<path d="M{x(tick):.2f} {top}V{bottom}" stroke="#D8E2E9"/>')
            label(x(tick), bottom + 20, tick, 14, '#4F6678', 'middle')
        svg.append(f'<path d="M{x(cut):.2f} {top - 5}V{bottom}" stroke="{red}" stroke-dasharray="4 3"/>')
        label(x(cut), top - 11, f'故障 {cut:.1f} μs', 15, red, 'middle', 600)
        return x

    def bar(y, start, end, color, text='', fg='#fff'):
        svg.append(f'<rect x="{x(start):.2f}" y="{y}" width="{x(end) - x(start):.2f}" height="32" fill="{color}"/>')
        if text:
            label(x((start + end) / 2), y + 22, text, 15, fg, 'middle', 600)

    label(32, 41, f'局部重试让同一步提前 {finish - commit:.2f} μs 提交', 26, weight=700)
    label(32, 70, '四卡合成预训练   /   DP 4   /   梯度同步与计算重叠   /   时间单位 μs', 15, '#4F6678')
    x = axis(0, ceil(max(finish, commit) / 20) * 20, 20, 970, 108, 210)
    label(32, 138, '整步重跑', weight=600)
    bar(116, 0, cut, red, '作废的工作')
    bar(116, cut, restart, amber)
    bar(116, restart, finish, blue, '重新执行整个优化步')
    label(1086, 138, f'{finish:.2f} μs', 17, blue, 'end', 600)
    label(32, 190, '梯度桶重试', weight=600)
    bar(168, 0, cut, blue, '保留进度')
    bar(168, cut, done, teal, '局部恢复')
    bar(168, done, commit, blue, '完成更新')
    label(1086, 190, f'{commit:.2f} μs', 17, teal, 'end', 600)

    label(32, 280, '局部重试放大图   /   物理卡 0', 20, weight=700)
    x = axis(floor(stages['aborted'][0]/2)*2, ceil(done/2)*2, 2, 1080, 318, 425)
    label(32, 348, '第 0 层反向', weight=600)
    bar(326, *gqa, blue, 'GQA 持续计算')
    label(32, 400, '第 1 层梯度桶', weight=600)
    bar(378, *stages['aborted'], red, '作废的归约')
    bar(378, *stages['wait'], amber, '控制等待', ink)
    bar(378, *stages['restore'], ink)
    bar(378, retry, done, teal, '重新归约第 1 层梯度')
    svg.append(f'<rect x="{x(retry):.2f}" y="358" width="{x(retry + concurrent) - x(retry):.2f}" '
               'height="20" fill="#A8E6DB"/>')
    label(x(gqa[1]) + 12, 349, f'与重新归约并行 {concurrent:.3f} μs', 16, teal, weight=600)
    label(32, 483, f'控制等待 {restart - cut:.2f} μs。深色窄条为恢复快照，耗时 {retry - stages["restore"][0]:.3f} μs。'
          f'梯度桶在 {done:.2f} μs 完成，优化步在 {commit:.2f} μs 提交。', 15, '#4F6678')
    return '\n'.join(svg + ['</g></svg>'])


if __name__ == '__main__':
    rows, traces = compare()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / 'comparison.svg').write_text(timeline(traces), encoding='utf-8')
    print(OUTPUT)
