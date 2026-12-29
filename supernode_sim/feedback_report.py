"""Reports for finite feedback searches over latency-constrained inference."""
from __future__ import annotations

import csv
import json
from pathlib import Path


def _number(value) -> str:
    if value is None:
        return '—'
    if isinstance(value, bool):
        return '是' if value else '否'
    return f'{value:,.6g}' if isinstance(value, (int, float)) else str(value)


def _cell(value) -> str:
    return str(value).replace('|', '\\|').replace('\n', ' ')


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _layout_columns(search: dict) -> dict[str, str]:
    if search.get('layout_search') == 'independent':
        return {'tp': 'Attention TP', 'cp': 'CP', 'attention_dp': 'Attention DP',
                'expert_tp': 'Expert TP', 'ep': 'EP', 'expert_dp': 'Expert DP',
                'sp': 'SP', 'sequence_parallel': 'Sequence parallel'}
    return {'tp': 'TP', 'sp': 'SP', 'ep': 'EP', 'sequence_parallel': 'Sequence parallel'}


def _screening_lines(result):
    counts = result['counts']
    checked = [row for row in result['candidates'] if row.get('selection')]
    training = result['mode'] == 'training-feedback'
    key, unit = ('step_time_s', '步时 / s') if training else ('decode_throughput_tokens_s', 'Decode token/s')
    lines = [
        '## 解析初筛与事件复核', '',
        f"保留解析前 {result['search_spec']['top_k']} 项，按设置补入基线与多样化候选，"
        f"去重后送入仿真的有 {len(checked)} 项。另有 {counts.get('screened_out', 0)} 项仅作估算，"
        f"{counts['invalid_config']} 项配置无效。",
        ('计算图初筛结合依赖路径、资源下界和乐观调度显存。'
         if result['search_spec'].get('screening') == 'graph' else '初筛按代表阶段的均衡负载估计计算、访存和通信。')
        + '只有事件仿真结果用于最终可行性判断和排序。', '',
        f'| ID | 入选原因 | 解析排名 | 估计{unit} | 仿真{unit} | 复核排名 | 状态 |',
        '|---:|---|---:|---:|---:|---:|---|',
    ]
    audit = result.get('audit')
    for row in sorted(checked, key=lambda r: r.get('estimated_rank', float('inf'))):
        if 'audit' in row['selection'] and row.get('verified_rank') != 1:
            continue
        reasons = ', '.join(row['selection'])
        lines.append(f"| {row['id']} | {reasons} | {_number(row.get('estimated_rank'))} | "
                     f"{_number(row['estimate'].get(key))} | {_number(row['metrics'].get(key))} | "
                     f"{_number(row.get('verified_rank'))} | {row['status']} |")
    if result['search_spec'].get('include_baseline') and not any('baseline' in r['selection'] for r in checked):
        lines += ['', '原始布局不在可执行候选中，本轮没有可用的原始布局对照。']
    if any(r.get('reference_only') for r in checked):
        lines += ['', '标有 reference_only 的原始布局在指定网格以外，仅作对照，不参与推荐。']
    if audit:
        gap = audit['relative_gap']
        lines += ['', '### 全量核对', '',
                  f"初筛入选 {audit['shortlisted']} 项，额外复核 {audit['extra_checks']} 项。"
                  '上表保留初筛入选项和全量第一名，完整记录见 candidates.csv。']
        if gap is not None:
            lines.append(f"初筛推荐 ID 为 {audit['shortlist_best_id']}，完整网格推荐 ID 为 {audit['grid_best_id']}，"
                         f"目标值相对差距 **{gap:.4%}**。")
        else:
            lines.append('初筛缺少合格候选、完整网格有错误或目标值无法相除，相对差距不可用。')
    return lines + ['']


def _training_markdown(result):
    counts, best = result['counts'], result['best']
    objective = result['objective']
    lines = ['# 训练并行策略寻优', '',
             f"模型 `{_cell(result['config']['model']['name'])}`，全局 batch 为 {result['global_batch_size']}，"
             f"共 {counts['total']} 项。排序依据为 `{objective}`。",
             '每项按外层 DP 调整累积轮数。基线若在声明范围外，仅作对照。'
             '候选的训练步时包含前向、反向、梯度同步与优化器执行。', '',
             '已检查整个声明网格。' if result['search_complete'] else
             '结果仅覆盖完成仿真的候选，未检查或执行出错的方案仍可能改变结论。', '',
             *_screening_lines(result)]
    if best:
        m = best['metrics']
        p = best['parameters']
        lines += [f"## 推荐候选 {best['id']}", '',
                  f"平均步时 **{_number(m['step_time_s'] * 1e3)} ms**，"
                  f"单卡动态 HBM 峰值 **{_number(m['peak_hbm_bytes'])} B**，"
                  f"MFU {_number(m['mfu'])}，有效 MFU {_number(m['effective_mfu'])}。",
                  f"每步累积 {best['gradient_accumulation']} 轮。", '',
                  '| 参数 | 选中值 |', '|---|---:|']
        lines.extend(f'| `{key}` | {_number(value)} |' for key, value in p.items() if value is not None)
        communication = m['training_communication']
        lines += ['', f"全体 NPU 网络活动合计 {_number(communication['network_rank_s'])} rank·s，"
                  f"与计算重叠比例 {_number(communication['overlap_fraction'])}。"
                  '轨迹按卡累计，不能将这些时间直接加到步时上。',
                  '使用 `simulate best.config.json` 复跑完整轨迹。']
    else:
        lines += ['## 未找到通过复核的范围内方案', '', '请检查候选诊断和复核覆盖范围。']
    lines += ['', 'MFU 使用训练账本的模型前反向 FLOPs 口径。存在预训练故障日历时，'
              '有效 MFU 乘入有效训练时间比例的 P50。无日历则留空。'
              '平均步时反映健康步，故障恢复使用独立的工期模拟。', '',
              '在 `candidates.csv` 核对逐项结果，在 `result.json` 查看通信分类、重叠与故障摘要。'
              '用 `config.resolved.json` 和 `search.resolved.json` 重跑完整搜索。', '']
    return '\n'.join(lines)


def feedback_markdown(result: dict) -> str:
    if result['mode'] == 'training-feedback':
        return _training_markdown(result)
    from .report import latency_markdown
    targets = result['targets']
    search = result['search_space']
    counts = result['counts']
    best = result.get('best')
    model = result.get('config', {}).get('model', {})
    columns = _layout_columns(search)
    layout_header = '| ' + ' | '.join(columns.values()) + ' |'
    layout_rule = '|' + ''.join('---|' if key == 'sequence_parallel' else '---:|' for key in columns)
    if search.get('layout_search') == 'independent':
        scope = [
            '在固定模型、硬件和拓扑下，联合搜索注意力和专家的独立分片布局、SP、Prefill 长度与 Decode batch size。',
            '每个外层 DP 副本的每个流水线阶段内，Attention TP × CP × Attention DP 和 Expert TP × EP × Expert DP '
            '都等于该阶段的卡数。SP 与 Attention TP 共用设备。',
            '仿真计入两种布局间必要的数据传输。各层沿用同一组分片参数。',
        ]
    else:
        scope = ['模型、拓扑、硬件及其余执行参数沿用基线配置；搜索 TP、SP、EP、Prefill 长度和 Decode batch size。']
    lines = [
        '# Feedback：时延约束下的并行与负载搜索', '',
        f"状态：**{result['status']}**；模型：`{_cell(model.get('name', '—'))}`。", '',
        f"目标 TTFT ≤ {_number(targets.get('ttft_s'))} s；TPOT（兼容输入名 TPOP）≤ {_number(targets.get('tpot_s'))} s。",
        '在满足时延和资源约束的候选中，优先最大化 Decode 吞吐量（token/s）。', '',
        *scope,
        '每个候选采用同一固定 batch 联合执行 Prefill 和 Decode，batch size 同时作用于两个阶段。',
        'Decode 吞吐量只统计首 token 之后的输出 token；首 token 计入 TTFT，不计入 Decode 吞吐量。',
        '计算公式：所有请求的（输出 token 数 − 1）之和 ÷（最晚末 token 完成时间 − 最早首 token 完成时间）。',
        '当 DP 或 PP 大于 1 时，此全局 Decode 窗口可能与其他请求尚未完成的 Prefill 重叠。',
        f"每请求输出长度为 {_number(search.get('output_length'))} token（含首 token）。", '',
        '## 搜索范围与完成情况', '',
        f"搜索完成：{'是' if result.get('search_complete') else '否'}；候选上限：{_number(search.get('max_candidates'))}。",
        f"Prefill 长度候选：`{_cell(_json(search.get('prefill_lengths', [])))}`。",
        f"Decode batch size 候选：`{_cell(_json(search.get('decode_batch_sizes', [])))}`。",
        f"并行布局数：{len(search.get('layouts', []))}；完整布局和默认值来源见 result.json 的 search_space。", '',
        '| 总候选 | 可行 | 配置无效 | SLO 未达标 | 资源不可行 | 仅估算 | 错误 |',
        '|---:|---:|---:|---:|---:|---:|---:|',
        '| ' + ' | '.join(_number(counts.get(key, 0)) for key in
                         ('total', 'feasible', 'invalid_config', 'slo_failed', 'infeasible', 'screened_out', 'error')) + ' |', '',
        ('结果仅表示已声明有限网格和当前仿真模型下的最优值，不是连续参数空间或真实部署的全局最优值。'
         if result.get('search_complete') else
         '当前结果只覆盖成功评估的候选，尚不能确认整个有限网格的最优值。'),
    ]
    if search.get('top_k'):
        lines += ['', *_screening_lines(result)]
    if counts['error']:
        lines += ['', '搜索未完整完成；现有候选和失败原因保留在 candidates.csv 与 result.json，不能据此确认整个网格的最优值。']
    if best:
        params = best['parameters']
        metrics = best['metrics']
        heading = '最优可行候选' if result.get('search_complete') else '入选方案中已验证的最佳候选'
        lines += ['', f'## {heading}', '',
                  f"候选：`{_cell(best['id'])}`；引擎：`{_cell(best.get('engine', '—'))}`。", '',
                  layout_header + ' Prefill 长度 / token | Decode batch size |',
                  layout_rule + '---:|---:|',
                  '| ' + ' | '.join(_number(params.get(key)) for key in
                                   (*columns, 'prefill_length', 'decode_batch_size')) + ' |', '',
                  '| 指标 | 实际值 |', '|---|---:|']
        for label, key in (
            ('TTFT / s', 'ttft_s'), ('TPOT（TPOP）/ s', 'tpot_s'),
            ('Decode 吞吐量 / token/s', 'decode_throughput_tokens_s'),
            ('Decode 时间窗口 / s', 'decode_window_s'),
            ('全程吞吐量 / token/s', 'throughput_tokens_s'),
        ):
            lines.append(f'| {label} | {_number(metrics.get(key))} |')
        peak_hbm = max((size for pool, size in best.get('memory_peaks_bytes', {}).items()
                        if pool.endswith('.hbm')), default=None)
        lines.append(f"| 单卡 HBM 峰值 / B | {format(peak_hbm, ',') if peak_hbm is not None else '—'} |")
        if params.get('attention_dp', 1) > params['decode_batch_size']:
            lines += ['', f"每个外层 DP 副本只有 {params['decode_batch_size']} 条请求，"
                      f"少于 {params['attention_dp']} 个注意力副本。部分注意力副本未分配到请求，"
                      '相关设备仍可能参与专家计算。']
        lines += ['', '最佳完整配置已导出为 best.config.json，可使用 simulate 命令复现该候选。']
        lines += latency_markdown(metrics, heading='### 最佳候选 TTFT / TPOT（TPOP）时延拆解')
    else:
        lines += ['', '## 未找到通过复核的候选', '',
                  '本次已检查方案均未同时满足约束。仅估算的方案仍有可能达标。详见 candidates.csv 与 result.json。']
    boundaries = result.get('feasible_boundaries', [])
    lines += ['', '## 可行长度与 batch 边界', '',
              '以下最大值分别在同一布局的可行候选中取值，最大长度和最大 batch 可能来自不同候选，不能直接组合。']
    if boundaries:
        lines += ['', layout_header + ' 最大 Prefill 长度 | 最大 Decode batch | 可行候选 ID |',
                  layout_rule + '---:|---:|---|']
        for row in boundaries:
            values = [_number(row.get(key)) for key in
                      (*columns, 'max_prefill_length', 'max_decode_batch_size')]
            values.append(_cell(', '.join(str(item) for item in row.get('candidate_ids', []))))
            lines.append('| ' + ' | '.join(values) + ' |')
    else:
        lines += ['', '当前没有可行边界。']
    frontier = result.get('pareto_frontier', [])
    lines += ['', 'Pareto 候选 ID：' + (', '.join(f'`{_cell(item)}`' for item in frontier) if frontier else '无') + '。',
              '', '## 产物与复现', '',
              '- result.json：完整搜索参数、候选指标、SLO、失败诊断、可行边界与最佳配置。',
              '- 将 search.resolved.json 传给 `--search`，配合 config.resolved.json 复跑整次搜索。',
              '- candidates.csv：逐候选参数、指标、状态、SLO 与失败诊断，可筛选比较。',
              '- latency_breakdown.csv：所有候选的 TTFT / TPOT（TPOP）及计算、通信、同步、调度、内存准入与资源争用分项；单位秒，空值表示不可用。',
              '- operator_breakdown.csv：所有候选的算子耗时与占比，以及算子内部计算、通信、访存、启动、等待、争用和未细分服务；时间为秒，占比为 %。',
              '- config.resolved.json：应用校准后的基线快照，避免重复加载校准。']
    if best:
        lines += ['- best.config.json：最佳候选的完整可复现配置。']
    if result.get('assumptions'):
        lines += ['', '## 假设', '']
        lines.extend(f'- {_cell(item)}' for item in result['assumptions'])
    return '\n'.join(lines) + '\n'


def write_feedback_report(result: dict, directory: str | Path) -> Path:
    from .report import write_latency_csv
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = dict(result['config'])
    snapshot['calibration'] = None
    payloads = {'result.json': result, 'config.resolved.json': snapshot,
                'search.resolved.json': result.get('search_spec', {})}
    best = result.get('best')
    if best:
        best_snapshot = dict(best['config'])
        best_snapshot['calibration'] = None
        payloads['best.config.json'] = best_snapshot
    else:
        # Reusing an output directory must not leave an old winner behind.
        (directory / 'best.config.json').unlink(missing_ok=True)
    for name, payload in payloads.items():
        with (directory / name).open('w', encoding='utf-8') as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    training = result['mode'] == 'training-feedback'
    fields = ([
        'id', 'tp', 'ep', 'cp', 'expert_tp', 'attention_dp', 'expert_dp', 'pp', 'dp', 'fsdp', 'dense_degree',
        'expert_degree', 'prefetch_layers', 'overlap_gradient_sync', 'reshard_after_forward',
        'activation_checkpointing', 'gradient_accumulation', 'reference_only', 'status',
        'step_time_s', 'mfu', 'effective_mfu', 'peak_hbm_bytes', 'throughput_tokens_s', 'slo', 'diagnostics',
    ] if training else [
        'id', *_layout_columns(result['search_space']), 'prefill_length', 'decode_batch_size',
        'status', 'ttft_s', 'tpot_s', 'tpop_s', 'decode_throughput_tokens_s', 'decode_window_s',
        'throughput_tokens_s', 'engine', 'pareto_optimal', 'slo', 'diagnostics', 'memory_peaks_bytes',
    ])
    if result.get('search_spec', {}).get('top_k'):
        if not training:
            fields.append('reference_only')
        fields.extend(['estimated_rank', 'selection', 'verified_rank', 'screen_frontier', 'estimate'])
    frontier = set(result.get('pareto_frontier', []))
    with (directory / 'candidates.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for candidate in result.get('candidates', []):
            row = {**candidate.get('parameters', {}), **candidate.get('metrics', {}),
                   **{k: candidate.get(k) for k in ('estimated_rank', 'screen_frontier', 'verified_rank',
                                                    'gradient_accumulation', 'reference_only')},
                   'selection': ','.join(candidate.get('selection', [])),
                   'estimate': _json(candidate.get('estimate', {})),
                   'id': candidate['id'], 'status': candidate['status'],
                   'engine': candidate.get('engine'), 'pareto_optimal': candidate['id'] in frontier,
                   'slo': _json(candidate.get('slo', {})),
                   'diagnostics': _json(candidate.get('diagnostics', [])),
                   'memory_peaks_bytes': _json(candidate.get('memory_peaks_bytes', {}))}
            writer.writerow(row)
    if not training:
        write_latency_csv(result, directory)
    (directory / 'report.md').write_text(feedback_markdown(result), encoding='utf-8')
    return directory.resolve()
