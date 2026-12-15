"""运行 python -m docs.examples.compare_replica_recovery 复跑两组同轨迹对照。

CSV 中 observed_work 的原字段为实际总量，extra_ 开头的工作量相对本组
无保护健康作业。fault_overhead_us 相对同一保护策略下的无故障作业。
"""
import csv
from math import ceil
from pathlib import Path

from supernode_sim.analysis import run
from supernode_sim.config import read_data


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'outputs' / 'replica-study'
MODES = {
    'hsdp_peer': ('healthy', 'host_restart', 'replica_restart'),
    'experts': ('healthy', 'healthy_mirrored', 'host_restart', 'replica_restart', 'mirror_all', 'mirror_l0'),
}
LABELS = {
    'healthy': '健康 · 无镜像', 'healthy_mirrored': '健康 · 全层镜像',
    'host_restart': 'Host 读回与重跑', 'replica_restart': '同代迁移与重跑',
    'mirror_all': '全层镜像与补算', 'mirror_l0': '仅第 0 层镜像与补算',
}


def simulate_case(group, mode):
    cfg = read_data(ROOT / 'examples' / f'training_reliability_{group}.yaml')
    campaign = cfg['workload']['training']['pretrain']['reliability']
    action = campaign['policy']['actions']['loss']
    if mode.startswith('healthy'):
        campaign['trace'] = []
    if mode in ('healthy', 'host_restart', 'replica_restart'):
        action.pop('expert_replay', None)
        action.pop('expert_layers', None)
    if mode == 'host_restart':
        action['kind'] = 'process_restart'
    elif mode == 'mirror_l0':
        action.update(expert_replay=True, expert_layers=[0])
    elif mode in ('mirror_all', 'healthy_mirrored'):
        action.update(expert_replay=True)
        action.pop('expert_layers', None)
    case, = run(cfg)['training_reliability']['cases']
    trial, = case['trials']
    if not trial['completed'] or trial['net_tokens'] != case['target_tokens']:
        raise ValueError(f'{group}/{mode} 在窗口内未完成目标')
    event = None
    if campaign['trace']:
        event, = case['first_trial_incidents']
        expected = 'expert_replay' if mode.startswith('mirror_') else action['kind']
        if event['effect'] != expected or case['operator_recovery']['truncated']:
            raise ValueError(f'{group}/{mode} 未命中预期动作或明细截断，请检查配置')
    return trial, event, case['operator_recovery']['events']


def compare():
    rows, detail = [], {}
    for group, modes in MODES.items():
        reference = None
        for mode in modes:
            trial, event, trace = simulate_case(group, mode)
            ledger = trial['operator_recovery']
            replica = ledger.get('replica_recovery', {})
            if mode == 'healthy':
                baseline = trial
            if trial['net_tokens'] != baseline['net_tokens']:
                raise ValueError(f'{group} 组内的有效 token 预算不相同')
            if event:
                reference = reference or trial['trace_sha256']
                if reference != trial['trace_sha256']:
                    raise ValueError(f'{group} 组内的故障轨迹不相同')
                if group == 'experts':
                    detail[mode] = event, trace
            healthy = baseline['operator_recovery']['observed_work']
            work = ledger['observed_work']
            source = (event or {}).get('donors') or {}
            rows.append(dict(
                scenario=group, mode=mode, net_tokens=trial['net_tokens'], wall_us=trial['wall_s'] * 1e6,
                baseline_wall_us=ledger['baseline_wall_s'] * 1e6,
                protection_us_per_step=(replica.get('protected_step_s', 0) - replica.get('unprotected_step_s', 0)) * 1e6,
                fault_overhead_us=ledger['extra_wall_s'] * 1e6,
                extra_wall_us=(trial['wall_s'] - baseline['wall_s']) * 1e6,
                fault_us=event['at_s'] * 1e6 if event else None,
                fault_to_commit_us=(event['first_commit_at_s'] - event['at_s']) * 1e6 if event else None,
                rollback_tokens=trial['rollback_tokens'], dense_donor=source.get('dense'), expert_donor=source.get('expert'),
                **{key: replica.get(key, 0) for key in ('mirror_bytes', 'dense_state_bytes', 'expert_state_bytes',
                    'context_return_bytes', 'aborted_flops', 'replayed_flops')},
                **work, **{'extra_' + k: v - healthy[k] for k, v in work.items()}, trace_sha256=trial['trace_sha256']))
    return rows, detail


def chart(rows, detail):
    """工期按组归一到各自的时间轴。恢复窗口使用仿真事件起止时刻，不将重叠的时长相加。"""
    ink, muted, blue, amber, teal = '#15324A', '#4B6778', '#436B8C', '#E9B35E', '#008175'
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="834" viewBox="0 0 1200 834">',
           '<title>同代副本迁移与 MoE 专家补算的合成训练对照</title>',
           '<rect width="1200" height="834" fill="white"/>',
           '<g font-family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif">']

    def label(x, y, value, size=15, color=ink, anchor='start', weight=400):
        svg.append(f'<text x="{x:.2f}" y="{y}" fill="{color}" font-size="{size}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{value}</text>')

    def bar(x, y, width, height, color):
        if width > 0:
            svg.append(f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="{height}" fill="{color}"/>')

    label(32, 40, '掉卡后的同代副本迁移与专家补算', 26, weight=700)
    label(32, 70, '合成训练  /  组内故障轨迹相同  /  各组独立时间轴  /  增量相对本组无镜像健康作业', 15, muted)
    for x, name, color in [(666, '健康训练', blue), (819, '例行镜像', amber), (969, '故障增加的时间', teal)]:
        bar(x, 27, 18, 12, color)
        label(x + 26, 39, name)

    def panel(group, y, title, unit, scale, precision):
        data = [r for r in rows if r['scenario'] == group]
        base = data[0]['wall_us']
        px = 492 / max(row['wall_us'] for row in data)
        fault = next(r['fault_us'] for r in data if r['fault_us'] is not None)
        label(32, y, f"{title}    /    {data[0]['net_tokens']:,} token    /    {fault:g} μs 掉卡", 19, weight=600)
        for x, key in [(816, '工期 / μs'), (990, '额外计算 / MFLOP'), (1166, f'额外网络发送 / {unit}')]:
            label(x, y, key, 14, muted, 'end')
        for i, row in enumerate(data):
            line = y + 33 + i * 33
            label(32, line, LABELS[row['mode']])
            mirror = row['baseline_wall_us'] - base
            bar(211, line - 15, base * px, 18, blue)
            bar(211 + base * px, line - 15, mirror * px, 18, amber)
            bar(211 + (base + mirror) * px, line - 15, row['fault_overhead_us'] * px, 18, teal)
            label(816, line, f"{row['wall_us']:,.2f}", 16, ink, 'end', 600)
            label(990, line, f"{row['extra_npu_flops'] / 1e6:,.3f}", 15, ink, 'end')
            label(1166, line, f"{row['extra_network_payload_bytes'] / scale:,.{precision}f}", 15, ink, 'end')

    panel('hsdp_peer', 112, '八卡 HSDP', 'kB', 1e3, 3)
    panel('experts', 260, '四卡 MoE', 'MB', 1e6, 3)
    label(32, 495, '镜像改变了执行进度。相同掉卡时刻，无镜像作业可能已执行到其他算子。网络发送量不含 Host 读回。', 15, muted)
    bar(32, 515, 1134, 1, '#CDDBE1')

    # Compare wall-clock spans until the replacement worker has all required data.
    fault, trace = detail['mirror_l0']
    restart, _ = detail['replica_restart']
    label(32, 552, '四卡 MoE 恢复窗口    /    从掉卡到重新入组', 19, weight=600)
    origin = fault['at_s']
    def elapsed(t):
        return (t - origin) * 1e6

    span = ceil(elapsed(max(fault['rejoined_at_s'], restart['rejoined_at_s'])) / 10) * 10

    def axis(t):
        return 211 + 766 * t / span

    for tick in range(0, span + 1, 10):
        bar(axis(tick), 571, 1, 178, '#D9E3EA')
        label(axis(tick), 770, f'{tick} μs', 14, muted, 'middle')

    def lane(y, name, start, end, color, left=32):
        label(left, y, name)
        bar(axis(elapsed(start)), y - 15, axis(elapsed(end)) - axis(elapsed(start)), 18, color)
        label(1166, y, f'{(end - start) * 1e6:.3f} μs', 15, ink, 'end', 600)

    label(1166, 552, '各段持续时间', 14, muted, 'end')
    lane(595, '无镜像 · 迁移至入组', origin, restart['rejoined_at_s'], blue)
    lane(627, '第 0 层 · 补算至入组', origin, fault['rejoined_at_s'], teal)
    for y, stage, family, name, color in [(659, 'expert_recompute', None, '专家补算', amber),
                                           (685, 'state_copy', 'dense', '稠密状态迁移', blue),
                                           (711, 'state_copy', 'expert', '专家状态迁移', blue),
                                           (737, 'expert_return', None, '上下文回传', teal)]:
        event, = [e for e in trace if e.get('replica_stage') == stage and e.get('state_family') == family]
        lane(y, name, event['start_s'], event['end_s'], color, left=48)
    label(32, 809, '末四行拆解仅保护第 0 层时的恢复过程。并行区间不能相加，重新入组后还要完成剩余训练。', 15, muted)
    return '\n'.join(svg + ['</g></svg>'])


if __name__ == '__main__':
    data, traces = compare()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    (OUTPUT / 'comparison.svg').write_text(chart(data, traces), encoding='utf-8')
    print(OUTPUT)
