"""Bounded homogeneous MoE training studies. No per-rank or per-layer graph."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .case_studies.weak_scaling.inputs import Assumptions, Bucket, Count, Hardware, Model, Schedule
from .case_studies.weak_scaling.performance import healthy
from .config import Source, Spec, read_data
from .fidelity_compute import ComputeSpec, compute_probe
from .fidelity_energy import EnergySpec, project_energy
from .fidelity_network import NetworkSpec, network_probe
from .fidelity_trace import step_trace


LEVELS = {
    'L0': '整步计算、HBM、SU、SO 独占服务下界，忽略启动并允许完全重叠',
    'L1': '代表卡算子与集合通信依赖图，计入启动、分块重叠和预取',
    'L2': '代表 GEMM 分块流水与逐包多跳传输，按算子工作量和轮次数量推算',
    'L3': '组相联 L2、UB Bank 和向量依赖，有限交换缓存、PFC 暂停及 ECN 调速',
    'L4': '向量微操作发射、寄存器与在途限制、HBM 行调度及片上带宽，按域选择 Flit 信用流控',
}


class FidelityStudy(Spec):
    models: dict[str, Model] = Field(min_length=1)
    cards: list[Count] = Field(min_length=1)
    hardware: Hardware
    su_size: Count
    fsdp: Count
    ep: Count
    mapping: Literal['contiguous_ep', 'striped_ep'] = 'contiguous_ep'
    sequence_length: Count
    local_sequence_length: Count
    schedule: Schedule
    assumptions: Assumptions
    source: Source
    compute: ComputeSpec = Field(default_factory=ComputeSpec)
    network: NetworkSpec = Field(default_factory=NetworkSpec)
    energy: EnergySpec | None = None

    @model_validator(mode='after')
    def layout(self):
        cp, remainder = divmod(self.sequence_length, self.local_sequence_length)
        if not cp or remainder:
            raise ValueError('local_sequence_length must divide sequence_length')
        if self.su_size not in self.hardware.su_rtt_us:
            raise ValueError('su_size requires a matching su_rtt_us entry')
        if self.fsdp % self.ep or any(model.experts % self.ep for model in self.models.values()):
            raise ValueError('ep must divide fsdp and the expert count for every model')
        if len(set(self.cards)) != len(self.cards) or any(
                n % self.su_size or n % self.fsdp or n % cp for n in self.cards):
            raise ValueError('cards must be distinct exact multiples of su_size, fsdp and CP')
        return self


class _Probes:
    """Replace services before applying the same overlap schedule as L1."""

    def __init__(self, study, model, level):
        self.study, self.model, self.level = study, model, level
        self.kernels, self.paths = {}, {}

    def operators(self, work, baseline, peak, bandwidth):
        # Rate proxies for projection GEMMs, QK panels, and one expert. The
        # number of identical launches is implicit in each family's FLOPs.
        model, local = self.model, self.study.local_sequence_length
        panels = min(local, self.study.schedule.attention_tiles)
        # One local expert sees routed tokens from every EP sender. Each
        # dispatch chunk launches its own GEMM, including its own tail.
        expert_batches = (model.experts//self.study.ep)*min(local, self.study.schedule.moe_chunks)
        tokens_per_expert = (local*model.top_k + expert_batches-1)//expert_batches
        shapes = {
            'dense_and_shared': (local, model.hidden, model.hidden),
            'causal_attention': ((local+panels-1)//panels, self.study.sequence_length, model.head_dim),
            'routed_experts': (tokens_per_expert, model.intermediate, model.hidden),
        }
        services = dict(baseline)
        for key, (m, n, k) in shapes.items():
            probe = compute_probe(self.study.compute, level=self.level, m=m, n=n, k=k,
                                  peak_flops=peak, hbm_Bps=bandwidth)
            scale = work[key]['flops']/probe['logical_flops']
            probe['equivalent_calls'] = scale
            self.kernels[key] = probe
            # Keep the original non-GEMM streaming requirement as a floor.
            # Do not add another whole GEMM or count L2 reads as HBM.
            work[key]['baseline_hbm_bytes'] = work[key]['hbm_bytes']
            work[key]['hbm_bytes'] = max(probe['hbm_bytes']*scale, work[key]['hbm_bytes'])
            services[key] = max(probe['service_s']*scale, work[key]['hbm_bytes']/bandwidth)
        return services

    def transfers(self, traffic, su_rate, so_rate, su_rtt_us, so_rtt_us):
        services = {}
        for key, t in traffic.items():
            rounds = t['calls']*t['phases']*t['rounds']
            # Startup is the longest applicable path once per logical round.
            # Serialize the two domain payloads, subtracting propagation that
            # the common collective startup has already charged.
            services[key] = t['startup_s']
            for domain, rate, rtt in [('SU', su_rate, su_rtt_us), ('SO', so_rate, so_rtt_us)]:
                amount = t[domain.lower()+'_bytes']
                if not amount:
                    continue
                latency = rtt*0.5e-6
                probe = network_probe(self.study.network, level=self.level, domain=domain,
                                      payload_bytes=amount/rounds, bandwidth_Bps=rate,
                                      latency_s=latency, peers=t['group']-1)
                probe.update(rounds=rounds, payload_bytes=amount/rounds, latency_s=latency)
                self.paths[key+'.'+domain] = probe
                services[key] += (probe['service_s']-latency)*rounds
        return services

    def diagnostics(self):
        report = dict(compute_probes=self.kernels, network_probes=self.paths,
                    projected_packets=sum(t['packet_count']*t['rounds'] for t in self.paths.values()),
                    projected_wire_bytes=sum(t['wire_bytes']*t['rounds'] for t in self.paths.values()))
        if self.level >= 3:
            cache = [p['cache'] for p in self.kernels.values()]
            paths = self.paths.values()
            report['sample_metrics'] = dict(
                l2_hit_fraction=1 - sum(c['sampled_misses'] for c in cache)/sum(c['sampled_accesses'] for c in cache),
                bank_conflict_cycles=sum(p['vector']['bank_conflict_cycles'] for p in self.kernels.values()),
                peak_buffer_bytes=max((p['peak_buffer_bytes'] for p in paths), default=0),
                pfc_pauses=sum(p['pfc_pauses'] for p in paths),
                ecn_marks=sum(p['ecn_marks'] for p in paths),
                upstream_holds=sum(p['upstream_holds'] for p in paths),
                min_rate_fraction=min((p['min_rate_fraction'] for p in paths), default=1.))
        if self.level == 4:
            kernels = self.kernels.values()
            controllers = [p['controller'] for p in kernels]
            fills = sum(p['cache']['sampled_misses'] for p in kernels)
            report['sample_metrics'].update(
                row_hit_fraction=sum(c['row_hits'] for c in controllers)/fills,
                remote_fraction=sum(c['remote_fills'] for c in controllers)/fills,
                outstanding_wait_cycles=sum(p['vector']['outstanding_wait_cycles'] for p in kernels),
                credit_returns=sum(p['credit_returns'] for p in self.paths.values()))
        return report


def phase_graph(perf):
    """A fixed-size equivalent DAG of the balanced, repeated layer schedule.

    Aggregate the serial heads and parallel tails of each chunk pipeline.
    Place prefetched gathers only in compute windows still free of CP/EP.
    Times represent phase totals, not the temporal order of individual layers.
    """
    graph = {}

    def stage(key, duration, *deps):
        start = max((graph[d]['end_s'] for d in deps), default=0.)
        graph[key] = dict(deps=list(deps), start_s=start, end_s=start+duration, duration_s=duration)
        return key

    op, comm = perf['operator_service_s'], perf['comm_service_by_collective_s']
    overlap = perf['overlap_s']
    gather = comm['fsdp_ag_dense'] + comm['fsdp_ag_expert']
    remaining = overlap['fsdp']
    tail = stage('gather_exposed', gather-remaining)
    for key, axis, transfer in [('dense_and_shared', None, None),
                                ('causal_attention', 'cp', 'cp_kv_and_dkv'),
                                ('routed_experts', 'ep', 'ep_dispatch_combine')]:
        hidden = overlap.get(axis, 0.)
        if transfer:
            tail = stage(transfer + '_exposed', comm[transfer]-hidden, tail)
        parallel = stage(key, op[key], tail)
        if transfer:
            tail = stage(transfer + '_overlap', hidden, tail)
        prefetch = min(remaining, op[key]-hidden)
        remaining -= prefetch
        load = stage('prefetch_' + key, prefetch, tail)
        tail = stage('join_' + key, 0., parallel, load)
    tail = stage('reduce_scatter', comm['fsdp_rs_dense']+comm['fsdp_rs_expert'], tail)
    tail = stage('dp_gradient_ar', comm['dp_gradient_ar'], tail)
    stage('adam', op['adam'], tail)
    return graph


def run_case(study: FidelityStudy, name: str, cards: int, level: str) -> dict:
    if level not in LEVELS or cards not in study.cards or name not in study.models:
        raise ValueError('Choose a supported level and a model/card count in the manifest')
    model, hw = study.models[name], study.hardware
    inv = model.inventory(include_operator_weights=True)
    bucket = Bucket(name='fixed', sequence_length=study.sequence_length)
    work = bucket.workload(study.local_sequence_length, cards)
    rates = study.assumptions.model_copy(update=hw.calibrated_efficiencies)
    probes = _Probes(study, model, int(level[1:])) if level not in ('L0', 'L1') else None
    perf, _ = healthy(model, inv, hw, rates, study.schedule, work, cards=cards, su=study.su_size,
                      rtt_us=hw.su_rtt_us[study.su_size], ep=study.ep, fsdp=study.fsdp,
                      mapping=study.mapping, aggregate_only=level == 'L0', describe_templates=True,
                      probes=probes)
    if perf['status'] == 'feasible':
        if level != 'L0':
            perf['phase_graph'] = phase_graph(perf)
            perf['hbm_access_bytes'] = sum(d['hbm_bytes'] for d in perf['operator_work_per_rank'].values())
        if probes is not None:
            perf.update(probes.diagnostics())
        perf['tokens_per_s'] = work['effective_tokens']/perf['step_time_s']
    samples = [*perf.get('compute_probes', {}).values(), *perf.get('network_probes', {}).values()]
    counters = {key: sum(p.get(key, 0) for p in samples) for key in
                ('sampled_tiles', 'sampled_packets', 'sampled_events', 'sampled_flits',
                 'sampled_accesses', 'sampled_instructions')}
    result = dict(model=name, cards=cards, level=level, inventory=inv, workload=work,
                  outer_dp=cards//study.fsdp, su_count=cards//study.su_size,
                  expansion=dict(rank_templates=1, layer_templates=min(model.layers, 3),
                                 phase_nodes=len(perf.get('phase_graph', {})), **counters),
                  **perf)
    if level == 'L4' and study.energy is not None and perf['status'] == 'feasible':
        result['energy'] = project_energy(study.energy, result)
    result['operator_trace'] = step_trace(result)
    return result


def run_training_fidelity(manifest, levels=None):
    if isinstance(manifest, (Path, str)):
        manifest = read_data(manifest)
    study = manifest if isinstance(manifest, FidelityStudy) else FidelityStudy.model_validate(manifest)
    levels = list(LEVELS) if levels is None else list(levels)
    if not levels or len(set(levels)) != len(levels) or set(levels) - LEVELS.keys():
        raise ValueError(f'Choose distinct levels from {list(LEVELS)}')
    cases = [run_case(study, name, n, level)
             for name in study.models for n in study.cards for level in levels]
    feasible = sum(c['status'] == 'feasible' for c in cases)
    return dict(status='complete' if feasible == len(cases) else 'partial' if feasible else 'infeasible',
                levels={k: LEVELS[k] for k in levels}, config=study.model_dump(), cases=cases)


def write_fidelity_report(result, output):
    from .fidelity_trace_export import export_traces

    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    trace_files = export_traces(result, directory)
    (directory / 'result.json').write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    cfg = result['config']
    lines = ['# 分级 MoE 训练仿真', '', cfg['source']['description'], '',
             f"每个 SU 有 {cfg['su_size']:,} 卡，FSDP 域 {cfg['fsdp']:,} 卡，EP {cfg['ep']}。"
             f"完整序列 {cfg['sequence_length']:,}，每卡 {cfg['local_sequence_length']:,} token。",
             '均衡代表卡，TP=PP=1，FP8 权重、BF16 梯度、Adam 和整层重算。按形状计算参数，'
             '卡数为实际参训数。L0 吞吐与 MFU 仅为乐观上界。', '']
    lines += [f'- **{k}** {v}' for k, v in result['levels'].items()]
    lines += ['', '## 一步训练的算子 Trace', '',
              '[交互查看算子占比](operator_trace.html) · [算子明细 CSV](operator_breakdown.csv)', '']
    if any(trace_files):
        lines += ['[汇总 Chrome Trace](timeline.json) 将每个可行场景放在独立进程，起点均为 0。'
                  '在 `chrome://tracing` 中选择 Load，或用 Perfetto 打开 JSON。'
                  '下表可单独下载每个场景。', '',
                  '### 计算、通信与 Overlap', '',
                  '仅计算 + 仅通信 + 重叠 = 单步时长。总计算与总通信都含重叠，不能直接相加。'
                  'L0 的三项为理想分解，没有算子配对。L1–L4 的 Overlap 轨道展示同时执行的算子。'
                  '[下载区间与配对 CSV](step_activity.csv)', '',
                  '![单步时间构成](step_activity.svg)', '',
                  '### 算子归因', '',
                  '![一步训练算子占比](operator_breakdown.svg)', '',
                  '| 模型 | 卡数 | 级别 | 最大贡献项 | 占比 | Chrome Trace |',
                  '|---|---:|---|---|---:|---|']
        for c, trace_file in zip(result['cases'], trace_files):
            if trace_file:
                top = max(c['operator_trace']['operators'], key=lambda row: row['share_pct'])
                lines.append(f"| {c['model']} | {c['cards']:,} | {c['level']} | {top['label']} | "
                             f"{top['share_pct']:.2f}% | [JSON]({trace_file}) |")
        lines += ['', 'L0 按限制资源分摊下界，各资源的堆叠顺序无时序含义。L1–L4 是代表卡的等价阶段，'
                  '“步时归因”轨道只计计算和暴露通信。细分轨道按工作量估算，不能与父算子相加。']
    else:
        lines.append('所有场景均未通过容量检查，没有可导入的训练步。')
    lines += ['', '## 训练结果']
    lines += ['', '| 模型 | 参数 T | 卡数 | 级别 | 步时 ms | token/s | MFU | HBM GB/卡 | 状态 |',
              '|---|---:|---:|---|---:|---:|---:|---:|---|']
    fields = ['model', 'cards', 'level', 'status', 'reason', 'total_params', 'active_params', 'global_batch_size',
              'step_time_s', 'tokens_per_s', 'mfu', 'hbm_peak_bytes', 'hbm_access_bytes',
              'compute_service_s', 'comm_service_s', 'comm_exposed_s', 'su_sent_bytes', 'so_sent_bytes',
              'projected_packets', 'projected_wire_bytes', 'l2_hit_fraction', 'bank_conflict_cycles',
              'peak_buffer_bytes', 'pfc_pauses', 'ecn_marks', 'upstream_holds', 'row_hit_fraction',
              'remote_fraction', 'credit_returns', 'board_power_w', 'cluster_power_w', 'joules_per_token',
              'trace_file', 'trace_basis', 'activity_basis', 'compute_only_s', 'communication_only_s',
              'overlap_s', 'compute_only_pct', 'communication_only_pct', 'overlap_pct',
              *result['cases'][0]['expansion']]
    with (directory / 'cases.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for c, trace_file in zip(result['cases'], trace_files):
            activity = c['operator_trace'].get('activity', {})
            writer.writerow({**c, **c['inventory'], **c['workload'], **c['expansion'],
                             **c.get('sample_metrics', {}), **c.get('energy', {}),
                             'activity_basis': activity.get('basis'),
                             **{k+'_s': v for k, v in activity.get('totals_s', {}).items()},
                             **{k+'_pct': v for k, v in activity.get('share_pct', {}).items()},
                             'trace_file': trace_file, 'trace_basis': c['operator_trace'].get('basis')})
            scores = (f"{c['step_time_s']*1e3:.3f} | {c['tokens_per_s']:,.0f} | {c['mfu']:.2%}"
                      if c['status'] == 'feasible' else '— | — | —')
            lines.append(f"| {c['model']} | {c['inventory']['total_params']/1e12:.3f} | {c['cards']:,} | "
                         f"{c['level']} | {scores} | {c['hbm_peak_bytes']/1e9:.2f} | {c.get('reason',c['status'])} |")
    scheduled = [c for c in result['cases'] if 'phase_graph' in c]
    if scheduled:
        lines += ['', '## 代表卡的整步时间', '',
                  '计算与暴露通信相加得到步时。总通信包含与计算重叠的部分。每卡发送量按有效载荷计。',
                  '', '| 模型 | 卡数 | 级别 | 计算 ms | 总通信 ms | 暴露通信 ms | SU GB | SO GB |',
                  '|---|---:|---|---:|---:|---:|---:|---:|']
        for c in scheduled:
            lines.append(f"| {c['model']} | {c['cards']:,} | {c['level']} | {1e3*c['compute_service_s']:.3f} | "
                         f"{1e3*c['comm_service_s']:.3f} | {1e3*c['comm_exposed_s']:.3f} | "
                         f"{c['su_sent_bytes']/1e9:.2f} | {c['so_sent_bytes']/1e9:.2f} |")
    sampled = [c for c in scheduled if 'compute_probes' in c]
    if sampled:
        lines += ['', '## 实际采样与全步推算', '',
                  '按代表矩阵的单位 FLOP 服务时间和每轮平均消息推算。每卡包数及含头逐跳字节是整步推算值，'
                  '队列及控制计数只覆盖样本。完整明细见 result.json 的 compute_probes 和 network_probes。',
                  '', '| 模型 | 卡数 | 级别 | 采样 tile | 采样包 | 网络采样事件 | 推算包数/卡 | 逐跳 GB/卡 |',
                  '|---|---:|---|---:|---:|---:|---:|---:|']
        for c in sampled:
            e = c['expansion']
            lines.append(f"| {c['model']} | {c['cards']:,} | {c['level']} | {e['sampled_tiles']} | "
                         f"{e['sampled_packets']} | {e['sampled_events']} | {c['projected_packets']:,} | "
                         f"{c['projected_wire_bytes']/1e9:.2f} |")
    detailed = [c for c in sampled if 'sample_metrics' in c]
    if detailed:
        lines += ['', '## 代表窗口观测', '',
                  'L2 命中率按样本行访问次数加权。Bank 冲突为向量加载的额外端口服务周期，'
                  '多个窗口计数相加，只用于诊断。上游暂存表示有限队列无法直接接纳到达包。',
                  '', '| 模型 | 卡数 | 级别 | L2 命中率 | Bank 冲突周期 | 缓存峰值 B | PFC 暂停 | ECN 标记 | 上游暂存 |',
                  '|---|---:|---|---:|---:|---:|---:|---:|---:|']
        for c in detailed:
            s = c['sample_metrics']
            lines.append(f"| {c['model']} | {c['cards']:,} | {c['level']} | {s['l2_hit_fraction']:.2%} | "
                         f"{s['bank_conflict_cycles']:,} | {s['peak_buffer_bytes']:,.0f} | "
                         f"{s['pfc_pauses']} | {s['ecn_marks']} | {s['upstream_holds']} |")
    fine = [c for c in detailed if c['level'] == 'L4']
    if fine:
        domains = ', '.join(cfg['network']['l4_credit_domains']) or '无'
        lines += ['', '## L4 微操作与网络', '',
                  f'采用 Flit/Credit 的域为 {domains}。其余多跳路径保留 L3 的流控。'
                  'HBM 行命中与跨 Die 比例的分母为样本未命中读取次数。指令计数只覆盖向量尾处理。',
                  '', '| 模型 | 卡数 | 微操作 | 在途限制等待周期 | 行命中 | 跨 Die | Flit | 信用返回 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for c in fine:
            e, s = c['expansion'], c['sample_metrics']
            lines.append(f"| {c['model']} | {c['cards']:,} | {e['sampled_instructions']:,} | "
                         f"{s['outstanding_wait_cycles']:,} | {s['row_hit_fraction']:.2%} | "
                         f"{s['remote_fraction']:.2%} | {e['sampled_flits']:,} | {s['credit_returns']:,} |")
    power = [c for c in fine if 'energy' in c]
    if power:
        lines += ['', '## L4 固定频率能耗估算', '', cfg['energy']['source']['description'],
                  '集群功耗含计算板及外部互联估算，不含设施制冷。温度用单节点热阻热容近似，未反馈到频率。',
                  '', '| 模型 | 卡数 | 板均功耗 W | 集群 MW | J/token | 步末温度 °C |',
                  '|---|---:|---:|---:|---:|---:|']
        for c in power:
            energy = c['energy']
            end = f"{energy['thermal']['end_of_step_c']:.2f}" if energy['thermal'] else '—'
            lines.append(f"| {c['model']} | {c['cards']:,} | {energy['board_power_w']:.2f} | "
                         f"{energy['cluster_power_w']/1e6:.3f} | {energy['joules_per_token']:.4g} | {end} |")
    path = directory / 'report.md'
    path.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return path
