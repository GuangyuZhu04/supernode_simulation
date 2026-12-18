"""Operator recovery artifacts for the first native reliability trial."""
from __future__ import annotations

import csv
import json
from pathlib import Path


RECOVERY_EVENTS = 'training_recovery_events.csv'
_WORK = {
    'npu_flops': 'NPU FLOP',
    'hbm_bytes': 'HBM',
    'host_dram_bytes': 'Host DRAM',
    'network_payload_bytes': '网络发送',
    'network_physical_bytes': '网络逐跳',
    'h2d_bytes': 'H2D',
    'd2h_bytes': 'D2H',
}
_PHASES = {
    'discarded': '中断作废',
    'aborted_checkpoint': '中断的检查点保存',
    'rolled_back': '已提交后回滚',
    'restore': '状态读回',
    'replica_restore': '独立副本迁移',
    'replay': '成功重放',
    'bucket_retry': '完成局部重试的整步',
    'expert_replay': '含专家补算的整步',
    'checkpoint': '检查点保存',
    'disrupted': '降速影响',
    'incomplete': '窗口末尾未完成',
}
_ROUTE_FIELDS = ('route_stage', 'route_fault', 'payload_offset_bytes', 'acknowledged_bytes',
                 'retransmitted_bytes', 'reroute_wait_s')
_BUCKET_FIELDS = ('gradient_bucket', 'bucket_stage', 'bucket_generation', 'bucket_bytes', 'layer', 'rank')
_REPLICA_FIELDS = ('replica_stage', 'rank', 'donor', 'state_family', 'layer', 'weight_bytes',
                   'optimizer_bytes', 'expert_input_bytes', 'expert_partition', 'expert_count', 'execution_rank')
_REPLICA_ACTIONS = {'replica_restart': '副本迁移', 'expert_replay': '专家补算', 'process_restart': 'Host 读回'}
_HCCL_PATHS = {'rank_table_snapshot': '从快照恢复', 'rank_table_init': '按 Rank Table 初始化', 'subcomm': '复用全局域切分子域'}
_HCCL_FALLBACKS = {'unverified_spare_mapping': '换备映射未核验', 'multiple_spare_swaps': '多卡同时换备'}
_HCCL_STAGES = {
    'snapshot_parse': '解析快照', 'rank_table_update': '更新 Rank Table', 'rank_table_load': '加载 Rank Table',
    'world_init': '重建全局域', 'subcomm_init': '重建子域', 'transport': '恢复传输通道',
    'ccu_restore': '恢复 CCU 状态', 'wait_ready': '等待通信域就绪',
}


def write_recovery_events(result: dict, directory: Path) -> None:
    """Write the retained event prefix, including a header for a zero-row trace."""
    path = Path(directory) / RECOVERY_EVENTS
    cases = [case for case in result['cases'] if 'operator_recovery' in case]
    if not cases:
        path.unlink(missing_ok=True)
        return
    fields = ['trial', 'incident', 'attempt', 'step', 'phase', 'event', 'start_s', 'end_s', 'duration_s',
              'progress', 'interrupted', 'src', 'dst', 'path', *_WORK]
    for key, columns in (('network_recovery', _ROUTE_FIELDS), ('bucket_recovery', _BUCKET_FIELDS),
                         ('replica_recovery', _REPLICA_FIELDS)):
        if any(key in case['trials'][0]['operator_recovery'] for case in cases):
            fields.extend(column for column in columns if column not in fields)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for case in cases:
            for event in case['operator_recovery']['events']:
                row = {**event, 'path': json.dumps(event['path'], ensure_ascii=False)}
                if row.get('replica_stage') == 'state_copy' and row.get('donor') is None:
                    row['donor'] = row.get('src')
                writer.writerow(row)


def _work_row(label: str, work: dict, duration_s: float | None = None) -> str:
    duration = '—' if duration_s is None else f'{duration_s * 1e6:,.9g}'
    values = ' | '.join(f'{work[key]:,.10g}' for key in _WORK)
    return f'| {label} | {duration} | {values} |'


def _bucket_markdown(bucket: dict, incidents: list[dict]) -> list[str]:
    plain, protected = bucket['unprotected_step_s'], bucket['protected_step_s']
    lines = ['', '#### 梯度桶快照与局部重试', '',
             '| 无保护步时 / μs | 有保护步时 / μs | 每步时差 / μs | 每步快照 / B | 单卡快照峰值 / B |',
             '|---:|---:|---:|---:|---:|',
             f"| {plain * 1e6:,.9g} | {protected * 1e6:,.9g} | {(protected - plain) * 1e6:,.9g} | "
             f"{bucket['snapshot_bytes_per_step']:,.10g} | {bucket['peak_snapshot_bytes_per_rank']:,.10g} |", '',
             '| 局部重试次数 | 完成重试的桶数 | 回退整步次数 | 恢复与计算重叠 / μs |',
             '|---:|---:|---:|---:|',
             f"| {bucket['retry_count']:,} | {bucket['committed_retries']:,} | {bucket['fallback_count']:,} | "
             f"{bucket['overlap_compute_s'] * 1e6:,.9g} |", '',
             '| 实际快照 / B | 局部恢复复制 / B | 作废归约发送 / B | 重试归约发送 / B |',
             '|---:|---:|---:|---:|',
             f"| {bucket['snapshot_bytes']:,.10g} | {bucket['restore_bytes']:,.10g} | "
             f"{bucket['aborted_payload_bytes']:,.10g} | {bucket['retry_payload_bytes']:,.10g} |", '',
             '无故障基准已计入例行快照。快照与恢复按实际复制量统计，每复制 1 B 产生 1 B HBM 读和 1 B HBM 写。'
             '保留步梯度桶净增量只计保留步中作废的归约和恢复复制，避免与回滚、改道重复计费。',
             '', '重叠时间统计局部恢复期间（含控制等待）至少一张受影响卡仍在计算的墙钟时间，多卡同时计算只计一次。'
             '桶提交后，优化步仍须等其余计算和通信完成。']
    local = [(i, event) for i, event in enumerate(incidents[:10], 1)
             if event.get('gradient_bucket') or (event.get('fallback_reason') and event.get('effect') in (None, 'step_retry'))]
    if local:
        lines += ['', '下表沿用故障序号，耗时从故障发生时算起。', '',
                  '| 序号 | 梯度桶 | 快照恢复 / μs | 桶提交 / μs | 整步回退原因 |',
                  '|---:|---|---:|---:|---|']
        for index, event in local:
            name, reason = [' '.join((event.get(key) or '—').splitlines()).replace('|', r'\|')
                            for key in ('gradient_bucket', 'fallback_reason')]
            times = ['未观测' if event.get(key) is None else f"{(event[key] - event['at_s']) * 1e6:,.9g}"
                     for key in ('bucket_restored_at_s', 'bucket_commit_at_s')]
            lines.append(f'| {index} | {name} | {times[0]} | {times[1]} | {reason} |')
    return lines


def _replica_markdown(replica: dict, incidents: list[dict]) -> list[str]:
    lines = ['', '#### 同代副本迁移与专家补算', '',
             '| 副本重启次数 | 回退 Host 次数 | 专家补算次数 |',
             '|---:|---:|---:|',
             f"| {replica['peer_restarts']:,} | {replica['host_fallbacks']:,} | {replica['expert_replays']:,} |", '',
             '| 迁移的稠密状态 / B | 迁移的专家状态 / B | 其中权重 / B | 其中优化器 / B |',
             '|---:|---:|---:|---:|',
             f"| {replica['dense_state_bytes']:,.10g} | {replica['expert_state_bytes']:,.10g} | "
             f"{replica['weight_bytes']:,.10g} | {replica['optimizer_bytes']:,.10g} |", '',
             '前两列按分片类型统计，后两列按内容拆分同一批状态。独立副本迁移已计入硬故障额外工作量。']
    if replica['mirror_bytes_per_step'] or replica['expert_replays']:
        plain, protected = replica['unprotected_step_s'], replica['protected_step_s']
        lines += ['', '| 无镜像步时 / μs | 有镜像步时 / μs | 每步时差 / μs | 每步镜像 / B | 单卡镜像峰值 / B |',
                  '|---:|---:|---:|---:|---:|',
                  f"| {plain * 1e6:,.9g} | {protected * 1e6:,.9g} | {(protected - plain) * 1e6:,.9g} | "
                  f"{replica['mirror_bytes_per_step']:,.10g} | {replica['peak_mirror_bytes_per_rank']:,.10g} |", '',
                  '| 实际镜像 / B | 上下文回传 / B | 中断的专家计算 / FLOP | 专家补算 / FLOP |',
                  '|---:|---:|---:|---:|',
                  f"| {replica['mirror_bytes']:,.10g} | {replica['context_return_bytes']:,.10g} | "
                  f"{replica['aborted_flops']:,.10g} | {replica['replayed_flops']:,.10g} |", '',
                  '每个健康步都传输输入和激活镜像，无故障基准已含这项成本。保留步专家恢复净增量扣除了原本需要的专家计算。'
                  '整步作废或回滚的消耗只计入硬故障额外工作量。']
    selected = [(i, e) for i, e in enumerate(incidents[:10], 1) if e.get('effect') in _REPLICA_ACTIONS]
    if selected:
        lines += ['', '下表使用物理卡编号，耗时从故障发生时算起。', '',
                  '| 序号 | 目标卡 | 恢复方式 | 稠密源卡 | 专家源卡 | 状态就绪 / μs | 补算完成 / μs | 重新入组 / μs | 回退原因 |',
                  '|---:|---:|---|---:|---:|---:|---:|---:|---|']
        for index, event in selected:
            donors = event.get('donors') or {}
            method = _REPLICA_ACTIONS[event['effect']]
            reason = ' '.join((event.get('fallback_reason') or '—').splitlines()).replace('|', r'\|')
            times = []
            for key in ('state_loaded_at_s', 'expert_done_at_s', 'rejoined_at_s'):
                if event.get(key) is not None:
                    times.append(f"{(event[key] - event['at_s']) * 1e6:,.9g}")
                else:
                    times.append('未观测' if key == 'state_loaded_at_s' or event['effect'] == 'expert_replay' else '—')
            lines.append(f"| {index} | {event['target']} | {method} | {donors.get('dense', '—')} | "
                         f"{donors.get('expert', '—')} | {' | '.join(times)} | {reason} |")
    return lines


def _network_markdown(network: dict) -> list[str]:
    lines = ['', '#### 通信分块重传与改道', '',
             '| 中断的在途流数 | 启用备路的流数 | 备路发送 / B | 其中重传 / B |',
             '|---:|---:|---:|---:|',
             f"| {network['interrupted_flows']:,} | {network['rerouted_flows']:,} | "
             f"{network['rerouted_payload_bytes']:,.10g} | {network['retransmitted_bytes']:,.10g} |", '',
             '备路发送量已包含重传的重复字节。保留步改道净增量只比较最终保留的成功步与健康步，'
             '逐跳字节为负表示新路径节省了传输。已作废或回滚步的工作量归入硬故障额外工作量。',
             '', '明细中的 `route_stage` 标记原路中断前已执行的部分（`primary`）、备路续传（`retry`）'
             '和直接从备路发送的新流（`alternate`）。']
    links = network['link_bytes']
    if links:
        lines += ['', f'下表按观测期累计字节列出流量最高的 {min(10, len(links))} 条有向链路，含正常训练、原路及备路流量。'
                  '事件明细截断不影响统计。完整计数见 `training_reliability.json` 中的 `link_bytes`。',
                  '', '| 有向链路 ID | 累计传输 / B |', '|---|---:|']
        for edge, size in sorted(links.items(), key=lambda item: (-item[1], item[0]))[:10]:
            name = ' '.join(edge.splitlines()).replace('|', r'\|')
            lines.append(f'| {name} | {size:,.10g} |')
    return lines


def _hccl_markdown(incidents: list[dict], unit: str, scale: float) -> list[str]:
    plans = [(i, event['at_s'], event['control_detail']['hccl']) for i, event in enumerate(incidents[:10], 1)
             if (event.get('control_detail') or {}).get('hccl')]
    if not plans:
        return []
    lines = ['', '#### Ascend 950 HCCL 通信域重建', '',
             '各阶段为仿真估时，已计入控制面的“建链”一项。完成时间从故障发生时算起，超出观测窗口记为“未观测”。', '',
             '| 故障序号 | 重建方式 | 全局域重建规模 | 恢复 rank 数 | 子域数 | 无向邻接对数 | 单卡最多子域数 | 单卡最多邻接对数 | 建链批数 |',
             '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for index, _, plan in plans:
        method = _HCCL_PATHS[plan['path']]
        if reason := _HCCL_FALLBACKS.get(plan.get('fallback_reason')):
            method += f'（{reason}）'
        counts = ['—' if plan.get(key) is None else f'{plan[key]:,}' for key in
                  ('world_size', 'recovering_ranks', 'subcomm_count', 'transport_pairs',
                   'max_subcomms', 'max_peers', 'transport_batches')]
        lines.append(f"| {index} | {method} | {' | '.join(counts)} |")
    lines += ['', f'| 故障序号 | 阶段 | 计划耗时 / {unit} | 故障至阶段完成 / {unit} |', '|---:|---|---:|---:|']
    for index, start, plan in plans:
        for stage in plan['stages']:
            end = stage['completed_at_s']
            elapsed = '未观测' if end is None else f'{(end - start) * scale:,.9g}'
            lines.append(f"| {index} | {_HCCL_STAGES[stage['name']]} | {stage['duration_s'] * scale:,.9g} | {elapsed} |")
    return lines


def _latency_markdown(incidents: list[dict], trial: dict, *, operators: bool) -> list[str]:
    if not incidents:
        return []
    unit, scale = ('μs', 1e6) if operators else ('s', 1)
    columns = ('control_plane_s', 'data_plane_s', 'recovery_overlap_s', 'recovery_total_s',
               'training_runnable_at_s', 'first_commit_at_s')
    lines = ['', '### 控制面与数据面恢复时延（首条试验）', '',
             f'列出前 10 次故障，发生时刻以秒计，其余时间以 {unit} 计。可继续训练和首次提交均从该次故障发生时算起。', '',
             '| 序号 | 故障 | 发生时刻 / s | 控制面 | 数据面 | 两面重叠 | 恢复总时延 | 可继续训练 | 首次提交 |',
             '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for index, event in enumerate(incidents[:10], 1):
        start = event['at_s']
        name = ' '.join(event['fault'].splitlines()).replace('|', r'\|')
        times = []
        for key in columns:
            if key not in event or event.get('effect') == 'standby_only':
                times.append('—')
            elif event[key] is None:
                times.append('未观测')
            else:
                duration = event[key] - start if key.endswith('_at_s') else event[key]
                times.append(f'{duration * scale:,.9g}')
        lines.append(f"| {index} | {name} | {start:.9g} | {' | '.join(times)} |")
    lines += ['', '恢复总时延 = 控制面 + 数据面 − 两面重叠。控制面含检测、等待设备可用和建链等开销。'
              '数据面计入状态加载、续传、重新归约或局部补算，整步重放另计。局部恢复期间其他训练工作仍可推进。'
              '“—”表示不适用或缺少记录，“未观测”表示未观测到该阶段完成。']
    if trial.get('global_stall_s') is not None:
        lines.append(f"本次试验的作业全停时间按停顿区间并集统计，共 {trial['global_stall_s'] * scale:,.9g} {unit}。")
    details = [(i, event['control_detail']) for i, event in enumerate(incidents[:10], 1) if event.get('control_detail')]
    if details:
        lines += ['', f'#### 控制面阶段明细（计划耗时 / {unit}）', '',
                  '| 故障序号 | 检测 | 排队 | 调度 | 屏障等待 | 成员确认 | 启动 | 建链 | 成员数 | 启动批数 | 通信组数 |',
                  '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for index, detail in details:
            times = ['—' if detail.get(key) is None else f'{detail[key] * scale:,.9g}'
                     for key in ('detection_s', 'queue_s', 'dispatch_s', 'barrier_wait_s',
                                 'membership_s', 'launch_s', 'rebuild_s')]
            counts = ['—' if detail.get(key) is None else f'{detail[key]:,}'
                      for key in ('participants', 'launch_waves', 'group_count')]
            lines.append(f"| {index} | {' | '.join(times + counts)} |")
        lines += ['', '部分控制阶段可与设备维修重叠，不能直接累加估算停顿。'
                  '请查看上方恢复时延表的“恢复总时延”列，确认是否在观测窗口内完成恢复。']
        lines += _hccl_markdown(incidents, unit, scale)
    return lines


def recovery_markdown(result: dict) -> list[str]:
    """Use full phase counters even when the bounded event sample has no rows."""
    cases = result.get('training_reliability', {}).get('cases', ())
    if not cases or not cases[0].get('trials'):
        return []
    incidents = cases[0].get('first_trial_incidents', [])
    trial = cases[0]['trials'][0]
    lines = _latency_markdown(incidents, trial, operators='operator_recovery' in cases[0])
    if 'operator_recovery' not in cases[0]:
        return lines
    trace = cases[0]['operator_recovery']
    recovery = trial['operator_recovery']
    phases = recovery['by_phase']
    network = recovery.get('network_recovery')
    bucket = recovery.get('bucket_recovery')
    replica = recovery.get('replica_recovery')
    lines += ['', '### 算子级故障恢复（首条试验）', '',
              '耗时以微秒计，计算量以 FLOP 计，其余列以字节计。网络发送按发送端统计，网络逐跳按每条经过的链路累计。',
              '', '| 阶段 | 耗时 / μs | ' + ' | '.join(_WORK.values()) + ' |', '|---|' + '---:|' * (1 + len(_WORK))]
    for phase, label in _PHASES.items():
        if phase in phases:
            counters = phases[phase]
            if network and phase == 'disrupted':
                label = '降速或改道影响'
            lines.append(_work_row(label, counters, counters['duration_s']))
    if 'observed_work' in recovery:
        lines.append(_work_row('**观测期总工作量（含正常训练）**', recovery['observed_work']))
    lines.append(_work_row('**硬故障额外工作量**', recovery['extra_work']))
    if network:
        lines.append(_work_row('**保留步改道净增量**', network['retained_work_delta']))
    if bucket:
        lines.append(_work_row('**保留步梯度桶净增量**', bucket['retained_work_delta']))
    if replica and (replica['mirror_bytes_per_step'] or replica['expert_replays']):
        lines.append(_work_row('**保留步专家恢复净增量**', replica['retained_work_delta']))
    lines += ['',
              '硬故障额外工作量计入中断作废、写到一半被丢弃的检查点、已提交后回滚的整步和状态读回，排除例行保存、成功重放与控制面开销。'
              '重放后再次回滚的整步只计入回滚。各行耗时不能相加推算停顿。不同列可能记录同一份数据经过的不同资源。',
              '', f"首条试验共记录 {trace['event_count']:,} 个事件。[逐事件明细]({RECOVERY_EVENTS})中的时间以秒计。"]
    if trace['truncated']:
        lines.append(f"明细已截断，仅保留前 {len(trace['events']):,} 条。表中统计覆盖整条试验的观测区间。")
    if not trial['completed']:
        lines.append('观测窗口内未完成训练，仅统计窗口内的工作量，尚未完成的恢复未计入后续开销。')
    elif recovery.get('extra_wall_s') is not None:
        delta_s = recovery['extra_wall_s']
        effects = ['控制等待', '状态恢复', '重算', '降速']
        if network:
            effects.append('改道')
        if bucket:
            effects.append('梯度桶局部重试')
        if replica:
            effects.append('副本迁移与专家补算')
        lines += ['', f"相同 token 预算与保存周期下，无故障基准为 {recovery['baseline_wall_s'] * 1e6:,.9g} μs，"
                  f"本次工期{'减少' if delta_s < 0 else '增加'} {abs(delta_s) * 1e6:,.9g} μs，"
                  f"包含{'、'.join(effects[:-1])}和{effects[-1]}的影响。"]
    if bucket:
        lines += _bucket_markdown(bucket, incidents)
    if replica:
        lines += _replica_markdown(replica, incidents)
    if network:
        lines += _network_markdown(network)
    return lines
