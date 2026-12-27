"""MoE training studies with bounded or per-layer MGraph timing."""
from __future__ import annotations

import csv
from copy import deepcopy
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, PrivateAttr, model_validator

from .case_studies.weak_scaling.inputs import Assumptions, Bucket, Count, Hardware, Model, Schedule
from .case_studies.weak_scaling.performance import healthy
from .config import Source, Spec, read_data
from .fidelity_ascend import (COMPUTE_DEFAULTS, AscendSpec, apply_captures, fidelity_target,
                              load_captures, representative_shapes, resolve_rates)
from .fidelity_compute import ComputeSpec, compute_probe
from .fidelity_energy import EnergySpec, project_energy
from .fidelity_gemm import fp32_matrix_peak
from .fidelity_kernels import OperatorModel, training_services
from .fidelity_mgraph import MGraphSpec, bounded_timing, training_scheduler
from .fidelity_network import NetworkSpec, network_probe
from .fidelity_trace import step_trace


LEVELS = {
    'L0': '整步计算、HBM、SU、SO 独占服务下界，忽略启动并允许完全重叠',
    'L1': 'MGraph 调度算子与集合通信，计入启动、分块重叠和预取',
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
    ascend: AscendSpec | None = None
    operator_model: OperatorModel | None = None
    mgraph: MGraphSpec | None = None
    _captures: list[dict] = PrivateAttr(default_factory=list)
    _capture_scope: dict | None = PrivateAttr(default=None)

    def capture_scope(self):
        # Physical fleet size does not change the local, balanced GEMM.
        return self.model_dump(include={'models', 'compute', 'ascend', 'hardware', 'ep',
                                        'local_sequence_length', 'sequence_length', 'schedule'})

    @model_validator(mode='before')
    @classmethod
    def chip_defaults(cls, data):
        if isinstance(data, dict) and data.get('ascend') is not None:
            compute = data.get('compute', {})
            if isinstance(compute, dict):
                return {**data, 'compute': {**COMPUTE_DEFAULTS, **compute}}
        return data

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
        if self.ascend and self.compute.active_cores > 32:
            raise ValueError('npusim_v100 models up to 32 participating AICs per chip')
        if self.operator_model and self.ascend and self.ascend.kernels:
            raise ValueError('CA captures target the legacy representative shapes; use separate studies')
        return self


def load_fidelity_study(manifest, *, ascend_profile=None, operator_profile=None, mgraph=None, targets_only=False):
    """Resolve external captures once, relative to the study rather than the CLI cwd."""
    if isinstance(manifest, FidelityStudy):
        if ascend_profile is not None or operator_profile is not None or mgraph is not None:
            raise ValueError('Apply profiles before resolving the study')
        return manifest
    base = Path.cwd()
    if isinstance(manifest, (Path, str)):
        base = Path(manifest).resolve().parent
        manifest = read_data(manifest)
    if mgraph is not None:
        if manifest.get('mgraph') is not None:
            raise ValueError('Use either inline mgraph or --mgraph, not both')
        manifest = {**manifest, 'mgraph': read_data(mgraph) if isinstance(mgraph, (str, Path)) else mgraph}
    if operator_profile is not None:
        if manifest.get('operator_model') is not None:
            raise ValueError('Use either inline operator_model or --operator-profile, not both')
        manifest = {**manifest, 'operator_model': read_data(operator_profile)}
    if ascend_profile is not None:
        if manifest.get('ascend') is not None:
            raise ValueError('Use either inline ascend or --ascend-profile, not both')
        base = Path(ascend_profile).resolve().parent
        manifest = {**manifest, 'ascend': read_data(ascend_profile)}
    study = FidelityStudy.model_validate(manifest)
    if study.ascend and study.ascend.kernels and not targets_only:
        study._captures = load_captures(study, base)
        study._capture_scope = study.capture_scope()
    return study


def list_npusim_targets(manifest, *, ascend_profile=None):
    study = load_fidelity_study(manifest, ascend_profile=ascend_profile, targets_only=True)
    if not study.ascend or not study.ascend.kernels:
        raise ValueError('Declare ascend.kernels with the expected GEMM implementations first')
    return [fidelity_target(study, k) for k in study.ascend.kernels]


class _Probes:
    """Replace services before applying the same overlap schedule as L1."""

    def __init__(self, study, name, level, network_cache=None):
        self.study, self.name, self.level = study, name, level
        self.network_cache = {} if network_cache is None else network_cache
        self.kernels, self.paths = {}, {}
        self.calibration = None
        self.details = []
        self.typed_probes = {}
        self.replacements = {}

    def operators(self, work, baseline, peak, bandwidth):
        if self.study.operator_model is not None:
            services, _, self.details, self.typed_probes = training_services(
                self.study, self.name, self.level, work, baseline['adam'])
            return services
        # Rate proxies for projection GEMMs, QK panels, and one expert. The
        # number of identical launches is implicit in each family's FLOPs.
        shapes = representative_shapes(self.study, self.study.models[self.name]) if self.level >= 2 else {}
        services = dict(baseline)

        def probe_for_shape(m, n, k):
            return compute_probe(self.study.compute, level=self.level, m=m, n=n, k=k,
                                  peak_flops=peak, hbm_Bps=bandwidth, ascend=self.study.ascend)

        for key, (m, n, k) in shapes.items():
            probe = probe_for_shape(m, n, k)
            scale = work[key]['flops']/probe['logical_flops']
            probe['equivalent_calls'] = scale
            self.kernels[key] = probe
            # Keep the original non-GEMM streaming requirement as a floor.
            # Do not add another whole GEMM or count L2 reads as HBM.
            work[key]['baseline_hbm_bytes'] = work[key]['hbm_bytes']
            work[key]['hbm_bytes'] = max(probe['hbm_bytes']*scale, work[key]['hbm_bytes'])
            services[key] = max(probe['service_s']*scale, work[key]['hbm_bytes']/bandwidth)
        if self.study.ascend:
            self.calibration = apply_captures(self.study, self.name, work, services, baseline,
                                              self.kernels, bandwidth, probe_for_shape)
        return services

    def transfers(self, traffic, su_rate, so_rate, su_rtt_us, so_rtt_us):
        if self.level == 1:
            return {key: t['startup_s'] + t['su_bytes']/su_rate + t['so_bytes']/so_rate
                    for key, t in traffic.items()}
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
                payload, peers = amount/rounds, t['group']-1
                # L4 keeps L3's FIFO in domains without credit flow control.
                # All network settings are fixed over one study. Only scalar
                # probe fields are cached, never the per-collective metadata.
                spec = self.study.network
                mode = 3 if self.level == 4 and domain not in spec.l4_credit_domains else self.level
                signature = (mode, domain, payload, rate, latency, peers)
                sample = self.network_cache.get(signature)
                if sample is None:
                    sample = network_probe(spec, level=self.level, domain=domain,
                                           payload_bytes=payload, bandwidth_Bps=rate,
                                           latency_s=latency, peers=peers)
                    if len(self.network_cache) < 256:
                        self.network_cache[signature] = sample
                probe = dict(sample, level=self.level, rounds=rounds, payload_bytes=payload, latency_s=latency)
                self.paths[key+'.'+domain] = probe
                services[key] += (probe['service_s']-latency)*rounds
        for key, (fraction, replacement_s) in self.replacements.items():
            services[key] = services[key] * (1 - fraction) + replacement_s
        return services

    def diagnostics(self):
        report = dict(compute_probes=self.kernels, network_probes=self.paths,
                    projected_packets=sum(t['packet_count']*t['rounds'] for t in self.paths.values()),
                    projected_wire_bytes=sum(t['wire_bytes']*t['rounds'] for t in self.paths.values()))
        kernels = (self.typed_probes or self.kernels).values()
        if self.level >= 3:
            cache = [p['cache'] for p in kernels]
            paths = self.paths.values()
            report['sample_metrics'] = dict(
                l2_hit_fraction=1 - sum(c['sampled_misses'] for c in cache)/sum(c['sampled_accesses'] for c in cache),
                bank_conflict_cycles=sum(p['vector']['bank_conflict_cycles'] for p in kernels),
                peak_buffer_bytes=max((p['peak_buffer_bytes'] for p in paths), default=0),
                pfc_pauses=sum(p['pfc_pauses'] for p in paths),
                ecn_marks=sum(p['ecn_marks'] for p in paths),
                upstream_holds=sum(p['upstream_holds'] for p in paths),
                min_rate_fraction=min((p['min_rate_fraction'] for p in paths), default=1.))
        if self.level == 4:
            controllers = [p['controller'] for p in kernels]
            fills = sum(p['cache']['sampled_misses'] for p in kernels)
            report['sample_metrics'].update(
                row_hit_fraction=sum(c['row_hits'] for c in controllers)/fills,
                remote_fraction=sum(c['remote_fills'] for c in controllers)/fills,
                outstanding_wait_cycles=sum(p['vector']['outstanding_wait_cycles'] for p in kernels),
                credit_returns=sum(p['credit_returns'] for p in self.paths.values()))
            if self.study.ascend:
                report['sample_metrics'].update({
                    key: sum(p[key] for p in kernels) for key in
                    ('issue_wait_cycles', 'slot_wait_cycles', 'sync_cycles', 'tail_cycles')})
        return report


def phase_graph(perf):
    """Compatibility helper for callers supplying bounded service and overlap budgets."""
    if perf.get('mgraph', {}).get('mode') == 'global':
        raise ValueError('Global cases use mgraph.finish_events and mgraph.critical_path')
    return bounded_timing(perf['operator_service_s'], perf['comm_service_by_collective_s'],
                          perf['overlap_s'])['phase_graph']


def run_case(study: FidelityStudy, name: str, cards: int, level: str, *, _feedback=None, _plans=None,
             _network_cache=None) -> dict:
    if level not in LEVELS or cards not in study.cards or name not in study.models:
        raise ValueError('Choose a supported level and a model/card count in the manifest')
    if study._captures and study._capture_scope != study.capture_scope():
        raise ValueError('Ascend capture scope changed. Reload and verify the study')
    model = study.models[name]
    hw, rates, chip = resolve_rates(study)
    inv = model.inventory(include_operator_weights=True)
    bucket = Bucket(name='fixed', sequence_length=study.sequence_length)
    work = bucket.workload(study.local_sequence_length, cards)
    if study.ascend and len(study._captures) != len(study.ascend.kernels):
        raise ValueError('Use load_fidelity_study to verify Ascend capture files before running cases')
    probe_level = int(level[1:])
    probes = (_Probes(study, name, probe_level, _network_cache)
              if probe_level >= 2 or (probe_level == 1 and (chip or study.operator_model)) else None)
    if _feedback:
        if level != 'L4':
            raise ValueError('Replay feedback is only available for L4')
        probes.replacements = {_feedback['target']: (_feedback['coverage'], _feedback['replacement_s'])}
    perf, _ = healthy(model, inv, hw, rates, study.schedule, work, cards=cards, su=study.su_size,
                      rtt_us=hw.su_rtt_us[study.su_size], ep=study.ep, fsdp=study.fsdp,
                      mapping=study.mapping, aggregate_only=level == 'L0', describe_templates=True,
                      probes=probes, scheduler=training_scheduler(
                          study, name, cards, probes, {} if _plans is None else _plans),
                      weight_dtype=study.operator_model.weight_dtype if study.operator_model else 'fp8',
                      gradient_dtype=study.operator_model.gradient_dtype if study.operator_model else 'bf16')
    if perf['status'] == 'feasible':
        if study.operator_model:
            ledger = perf['operator_work_per_rank']
            if level == 'L0':
                _, compute, rows, _ = training_services(study, name, 0, ledger, 0.)
                bandwidth = hw.hbm_Bps * rates.hbm_efficiency
                memory = {key: v['hbm_bytes']/bandwidth for key,v in ledger.items()}
                perf['resource_service_by_operator_s'].update(compute=compute, hbm=memory)
                perf['resource_bounds_s'].update(compute=sum(compute.values()), hbm=sum(memory.values()))
                perf['hbm_access_bytes'] = sum(v['hbm_bytes'] for v in ledger.values())
                perf['step_time_s'] = max(perf['resource_bounds_s'].values())
                perf['mfu'] = perf['training_flops_per_step']/(cards*hw.fp8_flops*perf['step_time_s'])
            else:
                rows = probes.details
            perf['kernel_details'] = rows
            perf['precision'] = dict(weight=study.operator_model.weight_dtype,
                                     gradient=study.operator_model.gradient_dtype)
            # Full recompute has four forward-equivalent passes. Only three
            # are useful training FLOPs. Use installed, not effective, peaks.
            if (study.operator_model.weight_dtype == 'bf16' or
                    any(p != 'fp8' for p in study.operator_model.role_dtype.values())):
                rates_by_type = dict(fp8=hw.fp8_flops,
                    bf16=min(hw.fp8_flops/2, study.operator_model.bf16_peak_flops or hw.fp8_flops/2))
                if 'fp32' in study.operator_model.role_dtype.values():
                    rates_by_type['fp32'] = fp32_matrix_peak(study, hw, rates, installed=True)
                ideal = sum(.75*r['flops']*r['calls']/rates_by_type[r.get('dtype',study.operator_model.weight_dtype)]
                            for r in rows if not r['auxiliary'])
                perf.update(mfu=ideal/perf['step_time_s'],mfu_basis='useful_time_at_dtype_peaks',
                            mfu_peaks=rates_by_type)
        if level != 'L0':
            info = perf['mgraph']
            info['service_level'] = level
            if 'comparison' in info:
                comparison = info['comparison']
                comparison['baseline_mfu'] = perf['mfu'] * perf['step_time_s'] / comparison['baseline_step_s']
                comparison['mfu_delta'] = perf['mfu'] - comparison['baseline_mfu']
            perf['hbm_access_bytes'] = sum(d['hbm_bytes'] for d in perf['operator_work_per_rank'].values())
        if probe_level >= 2:
            perf.update(probes.diagnostics())
        perf['tokens_per_s'] = work['effective_tokens']/perf['step_time_s']
    if chip is not None:
        perf['ascend'] = chip
        if probes is not None and probes.calibration is not None:
            chip.update(probes.calibration)
    samples = [*perf.get('compute_probes', {}).values(), *perf.get('network_probes', {}).values()]
    samples.extend(r['diagnostic_expansion'] for r in perf.get('ascend', {}).get('comparisons', [])
                   if 'diagnostic_expansion' in r)
    counters = {key: sum(p.get(key, 0) for p in samples) for key in
                ('sampled_tiles', 'sampled_packets', 'sampled_events', 'sampled_flits',
                 'sampled_accesses', 'sampled_instructions')}
    if 'kernel_details' in perf:
        unique = {(r['implementation'],r['phase'],r['m'],r['n'],r['k']): r
                  for r in perf['kernel_details'] if r['kind']=='gemm'}
        for key in ('sampled_tiles','sampled_accesses','sampled_instructions'):
            counters[key] += sum(r.get(key, 0) for r in unique.values())
    finish = perf.pop('_finish_activity', None)
    result = dict(model=name, cards=cards, level=level, inventory=inv, workload=work,
                  outer_dp=cards//study.fsdp, su_count=cards//study.su_size,
                  expansion=dict(rank_templates=1, layer_templates=min(model.layers, 3),
                                 phase_nodes=len(perf.get('phase_graph', {})),
                                 rank_states=len(perf.get('mgraph', {}).get('rank_states', [])),
                                 **counters),
                  **perf)
    if _feedback:
        from .fidelity_feedback import reconcile_traffic
        reconcile_traffic(study, result, _feedback)
    if level == 'L4' and study.energy is not None and perf['status'] == 'feasible':
        result['energy'] = project_energy(study.energy, result)
    result['operator_trace'] = step_trace(result, _finish_activity=finish)
    return result


def run_training_fidelity(manifest, levels=None, *, ascend_profile=None, operator_profile=None,
                          l4_replay=None, mgraph=None):
    study = load_fidelity_study(manifest, ascend_profile=ascend_profile, operator_profile=operator_profile,
                                mgraph=mgraph)
    levels = list(LEVELS) if levels is None else list(levels)
    if not levels or len(set(levels)) != len(levels) or set(levels) - LEVELS.keys():
        raise ValueError(f'Choose distinct levels from {list(LEVELS)}')
    cases, network_cache = [], {}
    for name in study.models:
        for n in study.cards:
            # Keep at most one potentially large per-layer plan across levels.
            plans = {}
            for level in levels:
                cases.append(run_case(study, name, n, level, _plans=plans, _network_cache=network_cache))
    feasible = sum(c['status'] == 'feasible' for c in cases)
    result = dict(status='complete' if feasible == len(cases) else 'partial' if feasible else 'infeasible',
                  levels={k: LEVELS[k] for k in levels}, config=study.model_dump(), cases=cases)
    if study._captures:
        result['npusim_captures'] = deepcopy(study._captures)
    if l4_replay is not None:
        from .fidelity_replay import run_l4_replay
        window = run_l4_replay(study, cases, l4_replay)
        result['l4_replay'] = window
        if window['config'].get('step_feedback'):
            from .fidelity_feedback import aggregate_binding
            index = next(i for i,c in enumerate(cases) if c['level']=='L4' and
                         c['model']==window['model'] and c['cards']==window['cards'])
            reference = cases[index]
            feedback = aggregate_binding(reference, window)
            if (reference['model'], reference['cards']) not in plans:
                plans.clear()
            cases[index] = run_case(study, reference['model'], reference['cards'], 'L4',
                                    _feedback=feedback, _plans=plans, _network_cache=network_cache)
            result['l4_reference'] = reference
            window['step_feedback'] = cases[index]['replay_feedback']
    return result


def _ascend_report(result, directory):
    chip = result['cases'][0]['ascend']
    lines = ['', '## Ascend 芯片约束与 NPUSim 对照', '',
             f"{chip['hardware_name']}，参考 CANN npu-simulator `{chip['reference_revision'][:12]}`。"
             f"参与 {chip['active_aic']} 个 AIC，时钟 {chip['clock_hz']/1e9:g} GHz。"
             f"MFU 分母为每卡 {chip['mfu_peak_flops']/1e12:g} TOP/s。"
             f"有效 FP8 {chip['effective_fp8_flops']/1e12:g} TOP/s，"
             f"有效 HBM {chip['effective_hbm_Bps']/1e12:g} TB/s。",
             '架构参考和流水调度属于模型假设。L0 只计算资源下界。L1–L4 在更新算子服务后重新计算通信重叠。']
    comparisons = [(c, r) for c in result['cases'] for r in c['ascend'].get('comparisons', [])]
    if comparisons:
        lines += ['', '仅按声明的每卡调用数替换对应阶段的工作量，validate 只比较。'
                  '偏差为校准前估算除以 CA 窗口再减 1。synthetic 表示人为构造，不能用于性能结论。',
                  '', '| 模型 | 卡数 | 级别 | 算子族 / 阶段 | 证据 / 用途 | FLOPs 覆盖 | 估算 μs | CA μs | 偏差 |',
                  '|---|---:|---|---|---|---:|---:|---:|---:|']
        for c, r in comparisons:
            lines.append(f"| {c['model']} | {c['cards']:,} | {c['level']} | {r['family']} / {r['phase']} | "
                         f"{r['evidence_kind']} / {r['policy']} | {r['work_fraction']:.2%} | "
                         f"{r['projected_s_per_call']*1e6:.3f} | {r['ca_s_per_call']*1e6:.3f} | "
                         f"{r['relative_to_ca']:+.2%} |")
    else:
        lines += ['', '本次没有参与对照或校准的 CA 窗口。']
    rows = []
    for c in result['cases']:
        for family, probe in c.get('compute_probes', {}).items():
            diag = probe['stage_diagnostics']
            util = diag['pipe_utilization']['pipeline_util_summary']
            vec = probe['vector'] or {}
            rows.append(dict(model=c['model'], cards=c['cards'], level=c['level'], family=family,
                             **probe['shape'], waves=probe['waves'], modeled_aic_count=diag['modeled_aic_count'],
                             pipeline_cycles=probe['pipeline_cycles'], expanded_k_slices=probe['expanded_k_slices'],
                             cube_util=util['AIC_CUBE']['mean'], mte2_util=util['AIC_MTE2']['mean'],
                             mte1_util=util['AIC_MTE1']['mean'],
                             mte2_cube_overlap=diag['pipeline_overlap']['AIC_MTE2_vs_AIC_CUBE'],
                             mte1_cube_overlap=diag['pipeline_overlap']['AIC_MTE1_vs_AIC_CUBE'],
                             active_aivs=vec.get('active_aivs'), ub_bytes_per_aiv=vec.get('ub_required_bytes_per_aiv'),
                             bank_conflict_cycles=vec.get('bank_conflict_cycles'), issue_wait_cycles=probe['issue_wait_cycles'],
                             slot_wait_cycles=probe['slot_wait_cycles'], sync_cycles=probe['sync_cycles'],
                             tail_cycles=probe['tail_cycles'], modeled_probe_s=probe['service_s'],
                             applied_family_s=c['operator_service_s'][family]))
    if rows:
        with (directory/'ascend_pipelines.csv').open('w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        lines += ['', '[分算子流水、核数、UB 和等待周期](ascend_pipelines.csv) 来自校准前的代表 GEMM。'
                  '末列为调度采用的整族服务时间。长 K 只展开有限片段，流水重叠和等待周期为近似值。']
    return lines


def _mgraph_report(cases, directory, profile):
    """Write the critical chain and only the requested physical rank traces."""
    tables = {'critical_path': [], 'rank_states': [], 'events': [], 'windows': []}
    for case in cases:
        context = {k: case[k] for k in ('model', 'cards', 'level')}
        info = case['mgraph']
        if 'finish_windows' in info:
            tables['windows'].append(dict(**context, rank=info['finish_rank'], **info['finish_windows']))
        tables['critical_path'].extend({**context, **p} for p in info['critical_path'])
        tables['rank_states'].extend({**context, **r} for r in info.get('rank_states', ()))
        for trace in [info.get('finish_events', ()), *info.get('traces', ())]:
            tables['events'].extend(dict(**context, **e) for e in trace)
    for name, rows in tables.items():
        if rows:
            with (directory/f'mgraph_{name}.csv').open('w', encoding='utf-8-sig', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                for row in rows:
                    if 'deps' in row:
                        row['deps'] = json.dumps(row['deps'], separators=(',', ':'))
                    writer.writerow(row)
    lines = ['', '## MGraph 全局时序', '',
             '沿[关键路径](mgraph_critical_path.csv)回溯。路径上的计算、通信主体和启动延迟合计为步时。'
             '并列时只选一条路径。']
    if profile is None:
        return lines + ['阶段图合并重复层，按预取与重叠预算拆分服务。跨卡等待需用 --mgraph 逐层调度。']
    lines += ['', profile['source']['description'], '',
              '每卡一条计算流和一条通信流，按依赖与通信组到达时刻调度。'
              '[逐卡事件](mgraph_events.csv)包含最晚结束卡和指定卡。'
              '[最晚结束卡的通信窗口](mgraph_windows.csv)按整次调用统计，分列被计算覆盖和未覆盖的汇合等待。'
              '[等价状态](mgraph_rank_states.csv)按相同扰动和各通信组的对端状态复用，multiplicity 为卡数。'
              '等待是逐卡累计值，可能与计算重叠。局部样本重定价后重跑整图。',
              '', '| 模型 | 卡数 | 级别 | 状态数 | 逻辑节点 | 实际调度节点 | 最晚结束卡 | '
              '关键计算 µs | 关键通信 µs | 关键启动延迟 µs | 相对无扰动步时变化 µs |',
              '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c in cases:
        m = c['mgraph']
        delta = f"{m['comparison']['delta_s']*1e6:+.4f}" if 'comparison' in m else '—'
        lines.append(f"| {c['model']} | {c['cards']:,} | {c['level']} | {len(m['rank_states'])} | "
                     f"{m['logical_nodes']:,} | {m['materialized_nodes']:,} | {m['finish_rank']} | "
                     f"{m['critical_compute_s']*1e6:.4f} | {m['critical_comm_s']*1e6:.4f} | "
                     f"{m['critical_delay_s']*1e6:.4f} | {delta} |")
    return lines


def write_fidelity_report(result, output):
    from .fidelity_trace_export import export_traces

    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    trace_files = export_traces(result, directory)
    (directory / 'result.json').write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    cfg = result['config']
    full = cfg.get('mgraph') is not None
    scope = '逐层跨卡调度' if full else '均衡代表卡'
    scheduled = [c for c in result['cases'] if 'mgraph' in c]
    precision = cfg.get('operator_model') or {}
    lines = ['# 分级 MoE 训练仿真', '', cfg['source']['description'], '',
             f"每个 SU 有 {cfg['su_size']:,} 卡，FSDP 域 {cfg['fsdp']:,} 卡，EP {cfg['ep']}。"
             f"完整序列 {cfg['sequence_length']:,}，每卡 {cfg['local_sequence_length']:,} token。",
             f"{scope}，TP=PP=1，{precision.get('weight_dtype','fp8').upper()} 权重、"
             f"{precision.get('gradient_dtype','bf16').upper()} 梯度、Adam 和整层重算。按形状计算参数，"
             '卡数为实际参训数。L0 吞吐与 MFU 仅为乐观上界。', '']
    lines += [f'- **{k}** {v}' for k, v in result['levels'].items()]
    if scheduled:
        lines += _mgraph_report(scheduled, directory, cfg.get('mgraph'))
    if 'l4_replay' in result:
        from .fidelity_replay_export import write_replay_report
        window = result['l4_replay']
        write_replay_report(window, directory / 'l4_replay')
        summary = window['summary']
        lines += ['', '## L4 多卡通信离散事件窗口', '',
                  f"{window['model']} · {summary['ranks']} 张参与卡 · "
                  f"窗口 {summary['window_s']*1e6:,.3f} μs，{summary['packets']:,} 包。"
                  + ('按声明的同组数据量替换后重新调度。' if window.get('step_feedback') else
                     '独立窗口保留逐卡依赖，未加到整步预测中。'), '',
                  '[交互回放](l4_replay/replay.html) · [窗口报告](l4_replay/report.md) · '
                  '[Chrome Trace](l4_replay/timeline.json)']
        if 'step_feedback' in window:
            f = window['step_feedback']
            basis = '按全组最后到达后的通信主体' if f['mode'] == 'collective_body' else f"按 Rank {f['rank']} 的整个窗口"
            lines += ['', f"{basis}回填 {f['target']}，覆盖 {f['coverage']:.2%} 的发送量。"
                      f"原步时 {f['reference_step_s']*1e3:.4f} ms，"
                      f"替换后 {f['adjusted_step_s']*1e3:.4f} ms。"
                      '原步保留在 l4_reference，网络探针保留原样本，投影包数与逐跳流量按覆盖量更新。']
            early = sum(call['pre_rendezvous_messages'] for call in f['calls'])
            if early:
                lines += ['', f'该窗口有 {early} 条消息在全组到齐前开始传输。'
                          '汇合前的区间包含在途传输，不能全部归因于等待。到达顺序变化时需重新模拟局部窗口。']
    if cfg.get('ascend'):
        lines += _ascend_report(result, directory)
    if cfg.get('operator_model'):
        rows = [dict(model=c['model'], cards=c['cards'], level=c['level'], **r)
                for c in result['cases'] for r in c.get('kernel_details', ())]
        if rows:
            # Work on row copies so result.json retains the nested stage ledger.
            stages = []
            for kernel_id, row in enumerate(rows):
                detail = row.pop('stages', ())
                if not detail:
                    continue
                row.update(kernel_id=kernel_id, stage_count=len(detail))
                parent = {k: row[k] for k in ('kernel_id', 'model', 'cards', 'level', 'family',
                                             'role', 'kind', 'phase', 'dtype', 'calls')}
                stages.extend(dict(**parent, stage_index=i, **stage) for i, stage in enumerate(detail))
            with (directory/'kernel_breakdown.csv').open('w', encoding='utf-8-sig', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                writer.writeheader()
                writer.writerows(rows)
            lines += ['', '## 形状与融合算子', '', cfg['operator_model']['source']['description'],
                      '使用实际投影维度、分组专家和分块 FlashAttention。'
                      '[单次工作量、服务时间与每卡调用数](kernel_breakdown.csv) 按级别分列。'
                      '整族仍保留基础流式访存下界，额外算子单独计费。'
                      'L0 只计算资源下界。计算效率须按实现与矩阵形状验证。']
            if stages:
                with (directory/'kernel_stages.csv').open('w', encoding='utf-8-sig', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for s in stages for k in s)))
                    writer.writeheader()
                    writer.writerows(stages)
                lines += ['', '[融合算子分阶段明细](kernel_stages.csv) 用 `kernel_id` 关联父算子。'
                          '每行记录单次调用的阶段工作量，乘 `calls` 得到每卡整步需求。'
                          '`executed_flops` 包含填充和额外重算，计入 MFU 的工作量保持不变。'
                          '阶段可以流水重叠，不能将各阶段 `solo_s` 相加作为父算子时长。']
    lines += ['', '## 一步训练的算子 Trace', '',
              '[交互查看算子占比](operator_trace.html) · [算子明细 CSV](operator_breakdown.csv)', '']
    if any(trace_files):
        lines += ['[汇总 Chrome Trace](timeline.json) 将每个可行场景放在独立进程，起点均为 0。'
                  '在 `chrome://tracing` 中选择 Load，或用 Perfetto 打开 JSON。'
                  '下表可单独下载每个场景。', '',
                  '### 计算、通信与 Overlap', '',
                  ('最晚结束卡的仅计算 + 仅通信主体 + 重叠 + 空闲 = 单步时长。' if full else
                   '仅计算 + 仅通信 + 重叠 = 单步时长。总计算与总通信都含重叠，不能直接相加。') +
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
        lines += ['', 'L0 按限制资源分摊下界，各资源的堆叠顺序无时序含义。' +
                  ('L1–L4 按最晚结束卡的活动归因，跨卡阻塞来源见关键路径。' if full else
                   'L1–L4 是代表卡的等价阶段，“步时归因”轨道只计计算和暴露通信。细分轨道按工作量估算，不能与父算子相加。')]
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
              'overlap_s', 'compute_only_pct', 'communication_only_pct', 'overlap_pct', 'idle_s', 'idle_pct',
              'mode', 'logical_nodes', 'materialized_nodes', 'finish_rank', 'critical_compute_s',
              'critical_comm_s', 'critical_delay_s', 'baseline_step_s', 'delta_s', 'mfu_delta',
              *result['cases'][0]['expansion']]
    if cfg.get('ascend'):
        fields.extend(['profile', 'active_aic', 'mfu_peak_flops', 'effective_fp8_flops', 'effective_hbm_Bps',
                       'ca_calibrations', 'ca_validations', 'ca_service_delta_s', 'issue_wait_cycles',
                       'slot_wait_cycles', 'sync_cycles', 'tail_cycles'])
    with (directory / 'cases.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for c, trace_file in zip(result['cases'], trace_files):
            activity = c['operator_trace'].get('activity', {})
            timing = c.get('mgraph', {})
            writer.writerow({**c, **c['inventory'], **c['workload'], **timing,
                             **timing.get('comparison', {}), **c['expansion'],
                             **c.get('sample_metrics', {}), **c.get('energy', {}), **c.get('ascend', {}),
                             'activity_basis': activity.get('basis'),
                             **{k+'_s': v for k, v in activity.get('totals_s', {}).items()},
                             **{k+'_pct': v for k, v in activity.get('share_pct', {}).items()},
                             'trace_file': trace_file, 'trace_basis': c['operator_trace'].get('basis')})
            scores = (f"{c['step_time_s']*1e3:.3f} | {c['tokens_per_s']:,.0f} | {c['mfu']:.2%}"
                      if c['status'] == 'feasible' else '— | — | —')
            lines.append(f"| {c['model']} | {c['inventory']['total_params']/1e12:.3f} | {c['cards']:,} | "
                         f"{c['level']} | {scores} | {c['hbm_peak_bytes']/1e9:.2f} | {c.get('reason',c['status'])} |")
    if scheduled:
        lines += ['', '## 最晚结束卡的整步时间' if full else '## 代表卡的整步时间', '',
                  '计算、暴露通信与空闲相加得到步时。总通信包含与计算重叠的部分。每卡发送量按有效载荷计。',
                  '', '| 模型 | 卡数 | 级别 | 计算 ms | 总通信 ms | 暴露通信 ms | 空闲 ms | SU GB | SO GB |',
                  '|---|---:|---|---:|---:|---:|---:|---:|---:|']
        for c in scheduled:
            lines.append(f"| {c['model']} | {c['cards']:,} | {c['level']} | {1e3*c['compute_service_s']:.3f} | "
                         f"{1e3*c['comm_service_s']:.3f} | {1e3*c['comm_exposed_s']:.3f} | "
                         f"{1e3*c.get('idle_s', 0):.3f} | "
                         f"{c['su_sent_bytes']/1e9:.2f} | {c['so_sent_bytes']/1e9:.2f} |")
    sampled = [c for c in scheduled if 'compute_probes' in c]
    if sampled:
        lines += ['', '## 实际采样与全步推算', '',
                  '按算子工作量和每轮平均消息推算。每卡包数及含头逐跳字节是整步推算值，'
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
                  'HBM 行命中与跨 Die 比例的分母为样本未命中读取次数。' +
                  ('指令计数含矩阵流水模板和向量尾处理。' if cfg.get('ascend') else '指令计数只覆盖向量尾处理。'),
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
