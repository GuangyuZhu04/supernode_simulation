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


LEVELS = {
    'L0': '整步计算、HBM、SU、SO 独占服务下界，忽略启动并允许完全重叠',
    'L1': '代表卡算子与集合通信依赖图，计入启动、分块重叠和预取',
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
    inv = model.inventory()
    bucket = Bucket(name='fixed', sequence_length=study.sequence_length)
    work = bucket.workload(study.local_sequence_length, cards)
    rates = study.assumptions.model_copy(update=hw.calibrated_efficiencies)
    perf, _ = healthy(model, inv, hw, rates, study.schedule, work, cards=cards, su=study.su_size,
                      rtt_us=hw.su_rtt_us[study.su_size], ep=study.ep, fsdp=study.fsdp,
                      mapping=study.mapping, aggregate_only=level == 'L0', describe_templates=level != 'L0')
    if perf['status'] == 'feasible':
        if level != 'L0':
            perf['phase_graph'] = phase_graph(perf)
            perf['hbm_access_bytes'] = sum(d['hbm_bytes'] for d in perf['operator_work_per_rank'].values())
        perf['tokens_per_s'] = work['effective_tokens']/perf['step_time_s']
    return dict(model=name, cards=cards, level=level, inventory=inv, workload=work,
                outer_dp=cards//study.fsdp, su_count=cards//study.su_size,
                expansion=dict(rank_templates=1, layer_templates=min(model.layers, 3),
                               phase_nodes=len(perf.get('phase_graph', {})),
                               sampled_tiles=0, sampled_packets=0, sampled_events=0,
                               sampled_accesses=0, sampled_instructions=0),
                **perf)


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
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'result.json').write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    cfg = result['config']
    lines = ['# 分级 MoE 训练仿真', '', cfg['source']['description'], '',
             f"每个 SU 有 {cfg['su_size']:,} 卡，FSDP 域 {cfg['fsdp']:,} 卡，EP {cfg['ep']}。"
             f"完整序列 {cfg['sequence_length']:,}，每卡 {cfg['local_sequence_length']:,} token。",
             '均衡代表卡，TP=PP=1，FP8 权重、BF16 梯度、Adam 和整层重算。按形状计算参数，'
             '卡数为实际参训数。L0 吞吐与 MFU 仅为乐观上界。', '']
    lines += [f'- **{k}** {v}' for k, v in result['levels'].items()]
    lines += ['', '| 模型 | 参数 T | 卡数 | 级别 | 步时 ms | token/s | MFU | HBM GB/卡 | 状态 |',
              '|---|---:|---:|---|---:|---:|---:|---:|---|']
    fields = ['model', 'cards', 'level', 'status', 'reason', 'total_params', 'active_params', 'global_batch_size',
              'step_time_s', 'tokens_per_s', 'mfu', 'hbm_peak_bytes', 'hbm_access_bytes',
              'compute_service_s', 'comm_service_s', 'comm_exposed_s', 'su_sent_bytes', 'so_sent_bytes',
              *result['cases'][0]['expansion']]
    with (directory / 'cases.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for c in result['cases']:
            writer.writerow({**c, **c['inventory'], **c['workload'], **c['expansion']})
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
    path = directory / 'report.md'
    path.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return path
