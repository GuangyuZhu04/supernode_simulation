"""Offline study bundle, including every candidate and the frozen replay inputs."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from html import escape
from itertools import groupby, product
from pathlib import Path
from uuid import uuid4

from ...config import read_data
from .inputs import Dataset, Study
from .study import Experiment, design


CASES = {1: '10T 随集群扩展', 2: '10T 随超节点扩展', 3: '模型与集群联合变化',
         4: '硬件与等算力对照', 5: '故障、恢复与主备资源'}
CSV_FIELDS = ('id target installed active resource_utilization target_delta reserved_cards idle_cards cp ep fsdp '
              'expert_fsdp outer_dp recovery_unit mapping schedule status reason hbm_peak_bytes hbm_limit_bytes '
              'global_batch_size effective_tokens gradient_accumulation redistributable_step_fraction '
              'step_time_s mfu ttr effective_mfu fleet_effective_mfu').split()


def _json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


@contextmanager
def _staging(output):
    # Inherit the workspace ACL, including when the runner and the user have distinct Windows identities.
    directory = output / ('.study-'+uuid4().hex)
    directory.mkdir()
    try:
        yield directory
    finally:
        for name in ('manifest.json','dataset.json','candidates.csv','study.json','reproduce.py','report.html'):
            (directory/name).unlink(missing_ok=True)
        directory.rmdir()


def _show(v):
    if v is None:
        return '—'
    if isinstance(v, float):
        return f'{v:,.4g}'
    return escape(str(v))


def _table(headers, rows):
    return ('<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(h)+'</th>' for h in headers)+
            '</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+_show(v)+'</td>' for v in row)+'</tr>'
            for row in rows)+'</tbody></table></div>')


def _metric_pct(row, key):
    return None if row.get(key) is None else 100*row[key]


def _comparisons(rows):
    refs = {(r['model'], r['hardware'], r['bucket'], r['local_sequence_length'], r['target'], r['su']): r
            for r in rows if r['variant'] == 'reference'}
    changes = []
    for r in rows:
        if r['variant'] == 'baseline' or not (set(r['cases']) & {2, 4, 5}):
            continue
        hw, su, target = r['hardware'], r['su'], r['target']
        if 2 in r['cases'] and su != 1024:
            su = 1024
        elif 4 in r['cases'] and r['variant'] in ('reference', 'equal_peak'):
            hw, target = '950DT', 100_000
        ref = refs.get((r['model'], hw, r['bucket'], r['local_sequence_length'], target, su))
        if r['variant'].startswith('mttr_') and r['policy'].get('spares'):
            spare_variant = f"spares_{r['policy']['spares']}"
            ref = next((s for s in rows if s['variant'] == spare_variant and s['model'] == r['model']
                        and s['target'] == target and s['bucket'] == r['bucket']
                        and s['local_sequence_length'] == r['local_sequence_length']), None)
        if r['variant'] == 'half_hbm_ddr':
            ref = next((s for s in rows if s['variant'] == 'half_hbm_capacity' and
                        s['bucket'] == r['bucket'] and s['local_sequence_length'] == r['local_sequence_length']), None)
        if not ref or ref is r:
            continue
        matched = r['status'] == ref['status'] == 'feasible'
        changes.append(dict(candidate=r['id'], reference=ref['id'], status=r['status'], reference_status=ref['status'],
                            batch_invariant=r.get('batch_invariant'), delta_effective_mfu_pp=(
                            100*(r['effective_mfu']-ref['effective_mfu']) if matched else None),
                            delta_fleet_effective_mfu_pp=(100*(r['fleet_effective_mfu']-ref['fleet_effective_mfu'])
                            if matched else None), equal_actual_peak=(r['installed_peak_flops']==ref['installed_peak_flops']
                            if matched else None), same_healthy_batch=(r['global_batch_size']==ref['global_batch_size']
                            if matched else None), same_layout=(all(r[k]==ref[k] for k in
                            ('active','cp','ep','fsdp','mapping','schedule')) if matched else None)))
    return changes


def _dataset_totals(dataset, rows):
    """Steady-state repeated mixture. A bucket's mass is physical rows, not optimizer steps."""
    if dataset is None:
        return []
    buckets = {b.name: b for b in dataset.buckets}
    def key(r):
        # All fallback baselines belong to the same logical comparison, even when fleet sizes differ.
        target = 1024 if r['variant'] == 'baseline' else r['target']
        return r['model'], r['hardware'], target, r['su'], r['variant'], r['local_sequence_length']
    totals = []
    for group, iterator in groupby(sorted(rows, key=key), key=key):
        points = list(iterator)
        fields = ('model','hardware','target','su','variant','local_sequence_length')
        result = dict(zip(fields, group), bucket_ids=[p['id'] for p in points])
        missing = [r['bucket'] for r in points if r['status'] != 'feasible']
        if missing:
            totals.append(dict(result, status='incomplete', unavailable_buckets=missing))
            continue
        tokens = sum(b.count*sum(b.documents()) for b in buckets.values())
        healthy_s = effective_s = card_seconds = 0.
        stalled = False
        for r in points:
            steps = buckets[r['bucket']].count/r['global_batch_size']
            seconds = steps*r['step_time_s']
            healthy_s += seconds
            card_seconds += seconds*r['active']
            if r['ttr'] > 0:
                effective_s += seconds/r['ttr']
            else:
                stalled = True
        totals.append(dict(result, status='zero_goodput' if stalled else 'feasible', effective_tokens=tokens,
                           healthy_s=healthy_s, wall_s=None if stalled else effective_s,
                           throughput_tokens_s=tokens/healthy_s, per_active_card_tokens_s=tokens/card_seconds,
                           net_tokens_s=0. if stalled else tokens/effective_s, ttr=0. if stalled else healthy_s/effective_s))
    return totals


def _design_findings(rows, comparisons):
    """Attribute current bottlenecks and the sign and size of the modeled design changes."""
    by_id = {r['id']: r for r in rows}
    findings = []
    for r in rows:
        if 1 not in r['cases'] or r['target'] < 100000 or r['status'] != 'feasible':
            continue
        axis = max(r['traffic_by_axis'], key=lambda a: r['traffic_by_axis'][a]['exposed_s'])
        findings.append({'case': r['id'], 'axis': axis, 'axis_exposed_step_pct': 100*r['traffic_by_axis'][axis]['exposed_s']/r['step_time_s'],
                         'hbm_headroom_GB': (r['hbm_limit_bytes']-r['hbm_peak_bytes'])/1e9,
                         'recovery_mfu_cost_pp': 100*(r['mfu']-r['effective_mfu'])})
    deltas = []
    for c in comparisons:
        r = by_id[c['candidate']]
        if r['variant'] == 'no_overlap' and c['delta_effective_mfu_pp'] is not None:
            deltas.append({'change': '启用分块与预取', 'candidate': c['reference'], 'reference': c['candidate'],
                           'effective_mfu_gain_pp': -c['delta_effective_mfu_pp']})
        elif c['batch_invariant'] and c['delta_effective_mfu_pp'] is not None:
            deltas.append({'change': r['variant'] if r['variant'] != 'reference' else f"{r['hardware']} SU{r['su']}",
                           'candidate': c['candidate'], 'reference': c['reference'], 'effective_mfu_gain_pp': c['delta_effective_mfu_pp']})
    return findings, deltas


def _trend_projections(study, inventory, rows):
    projections = []
    for name, fractions in study.trend_activation_fractions.items():
        params = int(name[:-1])*10**12
        scale = params/inventory['10T']['total_params']
        anchors = []
        for r in rows:
            if 1 not in r['cases'] or r['target'] < 100_000 or r['status'] != 'feasible':
                continue
            traffic = r['traffic_by_axis']
            by_axis = {a: {k: t[k]*(scale if a in ('fsdp','dp') else 1) for k in ('su_bytes','so_bytes')}
                       for a,t in traffic.items()}
            so_bytes = sum(t['so_bytes'] for t in by_axis.values())
            anchors.append(dict(reference=r['id'], active_cards=r['active'], fsdp=r['fsdp'],
                                sharded_model_state_bytes_per_rank=params*(15+1/32)/r['fsdp'],
                                sent_bytes_per_rank_by_axis=by_axis, so_Bps_floor_at_reference_step=so_bytes/r['step_time_s'],
                                root_events_per_hour_at_fixed_fleet=r['root_events_per_hour'],
                                checkpoint_write_s_at_fixed_storage_Bps=study.recovery.checkpoint_write_s*scale))
        projections.append(dict(model=name, total_params=params, state_bytes=params*(15+1/32),
                                activation_sensitivity=[dict(active_fraction=f, active_params=params*f,
                                    parameter_training_flops_per_token=6*params*f) for f in fractions],
                                fixed_layout_extrapolations=anchors))
    return projections


def _nominal_loads(study, dataset, matrix):
    if dataset is None:
        return []
    preview = []
    for b, local, target in product(dataset.buckets, study.local_sequence_lengths, sorted({p.target for p in matrix})):
        row = dict(bucket=b.name, local_sequence_length=local, target=target)
        try:
            preview.append(dict(row, **b.workload(local,target,dataset.max_documents_per_step)))
        except ValueError as error:
            preview.append(dict(row, reason=str(error)))
    return preview


def render(bundle):
    ds, rows = bundle['dataset'], bundle['results']
    out = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
           '<title>超节点训练弱扩展研究</title><style>body{font:15px/1.65 system-ui,sans-serif;margin:2rem auto;max-width:96rem;padding:0 1rem;color:#172d39}h1,h2{color:#153e55}table{border-collapse:collapse;font-size:.89rem;margin-bottom:1rem}th,td{padding:.34rem .65rem;text-align:left;border-bottom:1px solid #cedae0}th{background:#e6f0f3}tr:nth-child(even){background:#f7fafb}.scroll{overflow-x:auto}details{margin:.7rem 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}a{color:#146383}</style><main>',
           '<h1>10T 训练的弱扩展与有效 MFU</h1>',
           '<p>核心为 950DT 十万卡，二十万卡用于规模扩展。2T 基线与 20T 扩展的业务定位待对齐。50T、100T 仅用于远期外推。</p>']
    if ds:
        out.append('<p>数据集 <b>'+escape(ds['name'])+'</b> · '+escape(ds['source']['status'])+' · '+
                   escape(ds['source']['description'])+'。'+('当前交付为研究计划。' if not rows else
                   '健康步时来自均衡代表卡解析模型，恢复时间来自故障日历回放。')+'</p>')
    else:
        out.append('<p><b>待绑定训练数据集。</b> 输入每类完整样本或装箱长度后才可派生 CP、全局批量和步负载。</p>')
    out.append('<h2>模型参数校验</h2>'+_table(['模型','目标总量 T','按形状 T','目标激活 B','按形状 B','激活量偏差 %','按形状激活率 %'],
        [(m, a['reported_total']/1e12, a['total_params']/1e12, a['reported_active']/1e9, a['active_params']/1e9,
          a['active_delta_pct'], a['active_fraction']*100) for m,a in bundle['model_validation'].items()]))
    out.append('<p>缺失的注意力与词表结构使用输入文件所列假设。训练有效 FLOPs 按有效文档的激活参数前反向与因果注意力计算。步时包含填充、重算与优化器开销。</p>')
    if ds:
        out.append('<details><summary>按名义参训卡数验算数据集与批量</summary>'+_table(
                   ['数据桶','完整长度','本地长度','假定参训卡数','CP','GBS','每步有效 token','状态'],
                   [(r['bucket'],r.get('sequence_length'),r['local_sequence_length'],r['target'],r.get('cp'),
                     r.get('global_batch_size'),r.get('effective_tokens'),r.get('reason') or r['convergence'])
                    for r in bundle['nominal_workloads']])+'</details>')
    if not rows:
        out.append(_table(['研究问题','每个数据桶的场景数（含本地长度）'], [
            (name, sum(case in p['cases'] for p in bundle['points'])*len(bundle['local_sequence_lengths']))
            for case,name in CASES.items()]))
    else:
        out.append('<p>单卡吞吐使用实际参训卡数与有效 token。两列线性度取同桶、同模型、同本地长度的 950DT 基线。'
                   '外层 DP 的三种批量策略固定参照布局，其余收益为候选域内重新选优后的百分点差值。各策略数值可在原始候选表中复查。</p>')
        out.append('<h2>950DT 十万与二十万卡的主要瓶颈</h2>'+_table(
            ['场景','最大暴露通信域','该域占步时 %','HBM 准入余量 GB/卡','可靠性损失 MFU 百分点'],
            [(r['case'],r['axis'].upper(),r['axis_exposed_step_pct'],r['hbm_headroom_GB'],r['recovery_mfu_cost_pp'])
             for r in bundle['bottlenecks']]))
        if len(ds['buckets']) > 1:
            out.append('<h2>按数据集分布合成的吞吐</h2><p>按各桶物理行数反推步数后累加墙钟。数值代表重复采样的稳态均值，有限数据最后一个不满批次需按训练方的丢弃或补齐策略另计。</p>'+
                       _table(['模型','硬件','目标卡','SU','对照','本地长度','有效 token','健康 token/s','有效 token/s','TTR %','状态'],
                        [(r['model'],r['hardware'],r['target'],r['su'],r['variant'],r['local_sequence_length'],r.get('effective_tokens'),
                          r.get('throughput_tokens_s'),r.get('net_tokens_s'),_metric_pct(r,'ttr'),r['status']) for r in bundle['dataset_totals']]))
        for case, name in {0:'950DT 弱扩展基线', **CASES}.items():
            selected = [r for r in rows if case in r['cases'] or (not case and not r['cases'])]
            out.append(f'<h2>{escape(name)}</h2>'+_table(
                ['模型 / 硬件','数据桶','目标卡 / SU','对照','本地长度','实际 / 装机卡','GBS','CP / EP / FSDP / DP',
                 'MFU %','TTR %','有效 MFU %','单卡 token/s','线性度 / 有效线性度','暴露通信 %','状态 / 收敛'],
                [(r['model']+' / '+r['hardware'],r['bucket'],f"{r['target']} / {r['su']}",r['variant'],r['local_sequence_length'],
                f"{r['active']} / {r['installed']}" if 'active' in r else None,r.get('global_batch_size'),
                ' / '.join(str(r[k]) for k in ('cp','ep','fsdp','outer_dp')) if 'ep' in r else None,
                _metric_pct(r,'mfu'),_metric_pct(r,'ttr'),_metric_pct(r,'effective_mfu'),r.get('per_card_tokens_s'),
                ' / '.join(_show(r.get(k)) for k in ('linearity','effective_linearity')),
                _metric_pct(r, 'comm_exposed_fraction'),r.get('reason') or r.get('convergence')) for r in selected]))
            if case == 1:
                out.append('<details><summary>各内层 FSDP 域的最优候选</summary>'+_table(
                    ['场景','FSDP','外层 DP','实际卡数','EP','有效 MFU %','GBS','步时 s'],
                    [(r['id'],d['fsdp'],d['outer_dp'],d['active'],d['ep'],100*d['effective_mfu'],d['global_batch_size'],
                      d['step_time_s']) for r in selected for d in r.get('best_by_fsdp',{}).values()])+'</details>')
            if case == 5:
                out.append('<details><summary>故障后提交、备用卡与恢复时间</summary>'
                    '<p>三种外层 DP 策略使用同一布局与故障轨迹。180 秒是单卡故障时有健康备卡、可读状态的快恢假设。'
                    'MTTR 扫描与同备卡档的 180 秒场景比较，原卡先修好时按实际可用时间恢复。'
                    '满编就绪表示所有受损资源可用，满吞吐表示首个健康满编步开始。P50 按观测到的终点计算，删失数见 study.json。</p>'+_table(
                    ['场景','成员与批量策略','预留卡','健康 GBS','观测提交 GBS','单卡状态就绪预算 s','首次提交 P50 s',
                     '满编就绪 P50 s','满吞吐 P50 s','降级墙钟 %','全停墙钟 %','检查点墙钟 %'],
                    [(r['id'],r['policy'].get('batch_policy'),r['reserved_cards'],r['global_batch_size'],r['observed_global_batch_sizes'],
                      r.get('single_card_state_ready_budget_s', r.get('single_fault_restart_budget_s')),r['first_commit_latency_s']['p50'],
                      r.get('full_capacity_latency_s', {}).get('p50'),r.get('full_throughput_latency_s', {}).get('p50'),
                      _metric_pct(r, 'degraded_window_fraction'),
                      100*r['recovery_wall_fractions']['stalled'],100*r['recovery_wall_fractions']['checkpoint'])
                     for r in selected if r['status']=='feasible'])+'</details>')
        if bundle['design_deltas']:
            out.append('<h2>可优先验证的设计改动</h2><p>下表按设备、网络、存储、掩盖和恢复各列出有效 MFU 正向增益最大的对照。外层 DP 恢复策略沿用参照布局，其他候选按固定本地负载选优。</p>')
            selected = {}
            for change in bundle['design_deltas']:
                name = change['change']
                if name.startswith(('mttr_', 'rebuild_', 'local_', 'spares_', 'twice_checkpoint', 'half_mtbf')):
                    family = '故障与恢复'
                elif name.startswith(('su', 'hypothetical_su')) or name.startswith('950DT SU'):
                    family = '互联'
                elif 'hbm' in name:
                    family = '显存'
                elif 'overlap' in name or name == '启用分块与预取':
                    family = '通算掩盖'
                else:
                    family = '芯片与总算力'
                if change['effective_mfu_gain_pp'] > 0 and (family not in selected or change['effective_mfu_gain_pp'] > selected[family]['effective_mfu_gain_pp']):
                    selected[family] = change
            out.append(_table(['方向','改动','相对参照的增益 pp','候选','参照'],
                              [(family, c['change'], c['effective_mfu_gain_pp'],c['candidate'],c['reference']) for family,c in selected.items()]))
        out.append('<h2>设计改动的有效性能收益</h2>'+_table(['候选','参照','有效 MFU 差值 pp','装机口径差值 pp','恢复保持 Batch','同健康 GBS','同布局','同实际峰值'],
                   [(c['candidate'],c['reference'],c['delta_effective_mfu_pp'],c['delta_fleet_effective_mfu_pp'],
                     c['batch_invariant'],c['same_healthy_batch'],c['same_layout'],c['equal_actual_peak']) for c in bundle['comparisons']]))
        out.append('<h2>单点负载、时延、流量与峰值显存</h2>')
        for r in rows:
            detail = {k:v for k,v in r.items() if k not in ('first_trial_incidents','trials','trace_sha256','id')}
            out.append('<details><summary>'+escape(r['id'])+'</summary><pre>'+escape(json.dumps(detail,indent=2,ensure_ascii=False))+'</pre></details>')
    if bundle['trend_projections']:
        out.append('<h2>50T 与 100T 远期外推</h2><p>激活率取研究配置中的敏感性区间。下表列参数矩阵的训练算量，注意力额外工作取决于未来结构与数据长度。'
                   '原始记录还按 10T 获选布局给出端点流量、保持参照步时所需的最小 SO 带宽、固定装机下的根因事件率及等存储带宽下的保存时间。</p>'+
                   _table(['模型','假设激活率 %','每 token 激活 B','参数训练 GFLOPs/token','集群一份训练状态 TB'],
                   [(t['model'],100*f['active_fraction'],f['active_params']/1e9,f['parameter_training_flops_per_token']/1e9,
                     t['state_bytes']/1e12) for t in bundle['trend_projections'] for f in t['activation_sensitivity']]))
    out.append('<h2>输入与复现</h2><p><a href="manifest.json">研究配置与假设</a> · <a href="dataset.json">数据快照</a> · '
               '<a href="study.json">原始研究记录</a> · <a href="candidates.csv">全部候选</a> · <a href="reproduce.py">复现脚本</a></p></main></html>')
    return '\n'.join(out)


def run_bundle(manifest, dataset, output, *, plan_only=False):
    study = Study.model_validate(read_data(manifest))
    data = Dataset.model_validate(read_data(dataset)) if dataset else None
    matrix = design(study)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with _staging(output) as stage:
        with (stage/'candidates.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            experiment = Experiment(study, data, writer.writerow)
            results = experiment.run(matrix) if data and not plan_only else []
        root = Path(__file__).resolve().parents[2]
        sources = sorted([*Path(__file__).parent.glob('*.py'), *(root/k for k in (
            'config.py','components.py','training_attention.py','reliability.py'))])
        comparisons = _comparisons(results)
        bottlenecks, deltas = _design_findings(results, comparisons)
        counts = dict(Counter(r['status'] for r in results))
        if results:
            status = 'completed' if any(r['status']=='feasible' and r['cases'] for r in results) else 'no_feasible_cases'
        else:
            status = 'planned' if data else 'awaiting_dataset'
        bundle = dict(schema_version=1, status=status,
            fidelity='homogeneous_rank_analytical_and_discrete_fault_replay',
            source_sha256={p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            dataset=data.model_dump() if data else None, model_validation=experiment.inventory,
            local_sequence_lengths=study.local_sequence_lengths, trend_only=['50T','100T'],
            points=[dict(asdict(p), cases=c) for p,c in matrix.items()], results=results,
            result_counts=counts, comparisons=comparisons, bottlenecks=bottlenecks, design_deltas=deltas,
            dataset_totals=_dataset_totals(data, results), nominal_workloads=_nominal_loads(study,data,matrix),
            trend_projections=_trend_projections(study,experiment.inventory,results))
        _json(stage/'manifest.json', study.model_dump())
        _json(stage/'dataset.json', bundle['dataset'])
        _json(stage/'study.json', bundle)
        args = (['--dataset', 'dataset.json'] if data else [])+(['--plan-only'] if plan_only else [])
        replay = ('from pathlib import Path\nimport subprocess\nimport sys\n\n'
                  'here = Path(__file__).resolve().parent\n'
                  'args = [sys.executable, "-m", "supernode_sim", "training-weak-study", str(here / "manifest.json")]\n')
        if '--dataset' in args:
            replay += 'args += ["--dataset", str(here / "dataset.json")]\n'
        if plan_only:
            replay += 'args += ["--plan-only"]\n'
        replay += 'subprocess.run(args + ["-o", str(here / "replayed")], check=True)\n'
        (stage/'reproduce.py').write_text(replay, encoding='utf-8')
        (stage/'report.html').write_text(render(bundle), encoding='utf-8')
        for filename in ('manifest.json','dataset.json','candidates.csv','study.json','reproduce.py','report.html'):
            (stage/filename).replace(output/filename)
    return dict(status=bundle['status'], result_counts=bundle['result_counts'], report=str(output/'report.html'))
