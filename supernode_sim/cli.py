"""Command line interface for reproducible scenario files."""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

from .analysis import run
from .config import Config, import_hf_config, load_config, read_data
from .feedback import feedback
from .features import build_feature_plan, feature_catalog
from .report import write_report
from .search import size_su, sweep


class _ConsistentTPOT(argparse.Action):
    """Accept both spellings while rejecting conflicting explicit targets."""

    def __call__(self, parser, namespace, values, option_string=None):
        current = getattr(namespace, self.dest, None)
        if current is not None and current != values:
            parser.error('--tpot-s and --tpop-s must specify the same value when repeated')
        setattr(namespace, self.dest, values)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog='snmodel', description='超节点通信与资源数值建模')
    root.add_argument('--version', action='version', version='snmodel 0.1.0')
    sub = root.add_subparsers(dest='command', required=True)
    web = sub.add_parser('web', help='启动本地仿真可视化工作台')
    web.add_argument('--host', default='127.0.0.1')
    web.add_argument('--port', type=int, default=8765)
    web.add_argument('--output', '-o', type=Path, default=Path('outputs') / 'web')
    for name in ('validate', 'estimate', 'simulate', 'sweep', 'size-su', 'feedback'):
        p = sub.add_parser(name)
        p.add_argument('config', type=Path)
        p.add_argument('--features', type=Path, help='JSON/YAML feature object; conflicts with explicit canonical configuration are rejected')
        if name != 'validate':
            p.add_argument('--output', '-o', type=Path, default=Path('outputs') / name)
        if name in ('estimate', 'simulate'):
            p.add_argument('--full-detail', action='store_true',
                           help='导出全部原始事件、张量和内存日志；大图默认精简明细，保留完整数值汇总')
        if name in ('sweep', 'size-su', 'feedback'):
            p.add_argument('--workers', type=int, default=1,
                           help='候选仿真进程数；默认 1，0 自动选择（最多 4），每进程独立占用图和缓存内存')
        if name == 'sweep':
            p.add_argument('--axes', required=True, type=Path, help='JSON/YAML mapping dotted paths to candidate lists')
            p.add_argument('--mode', choices=['estimate', 'simulate'], default='simulate')
        if name == 'size-su':
            p.add_argument('--mode', choices=['single', 'multi', 'both'], default='both')
        if name == 'feedback':
            p.add_argument('--top-k', type=int, help='启用两阶段搜索，复核解析前 K 项并保留基线与多样化候选')
            p.add_argument('--screening', choices=['roofline', 'graph'], help='配合 --top-k 使用的初筛代价模型')
            p.add_argument('--audit', action='store_true', default=None, help='配合 --top-k 复核完整网格，量化初筛损失')
            p.add_argument('--objective', choices=['step_time_s', 'mfu', 'effective_mfu'], help='训练复核的排序指标')
            p.add_argument('--search', type=Path, help='JSON/YAML feedback 搜索参数；显式命令行参数覆盖文件值')
            p.add_argument('--layout-search', choices=['configured', 'independent'],
                           help='默认沿用现有分组约束，independent 独立组合注意力和专家分片')
            p.add_argument('--tp-sizes', type=int, nargs='+', help='注意力 TP 候选')
            p.add_argument('--ep-sizes', type=int, nargs='+', help='专家并行度候选')
            p.add_argument('--cp-sizes', type=int, nargs='+', help='独立分片模式下的 CP 候选')
            p.add_argument('--expert-tp-sizes', type=int, nargs='+', help='独立分片模式下的专家 TP 候选')
            p.add_argument('--ttft-s', type=float, help='目标首 token 时延 / s；默认使用 config.targets.ttft_s')
            p.add_argument('--tpot-s', '--tpop-s', dest='tpot_s', type=float, action=_ConsistentTPOT,
                           help='目标每输出 token 时延 / s；TPOP 作为 TPOT 的兼容别名')
            p.add_argument('--prefill-lengths', type=int, nargs='+', help='Prefill 输入 token 长度候选')
            p.add_argument('--decode-batch-sizes', type=int, nargs='+', help='固定批次大小候选，联合执行 Prefill 和 Decode')
            p.add_argument('--output-length', type=int, help='输出 token 数（含首 token），至少为 2')
            p.add_argument('--max-candidates', type=int, help='允许评估的最大候选数')
            p.add_argument('--engine', choices=['auto', 'simulate', 'streaming'], help='候选仿真引擎')
    p = sub.add_parser('smart-sharding', help='给定训练前向块图和单卡显存，反向搜索逐张量分片')
    p.add_argument('manifest', type=Path, help='含 mesh、张量维度和有序算子块的 YAML/JSON')
    p.add_argument('--top-k', type=int, help='保留解析前 K 项，启用事件复核')
    p.add_argument('--joint-search', action='store_true', help='在训练复核前，将两类梯度、重算和优化器也计入初筛')
    p.add_argument('--designs', type=Path, help='在多个模型和硬件设计点复用代价公式并重新寻优')
    p.add_argument('-o', '--output', type=Path, default=Path('outputs') / 'smart-sharding')
    p = sub.add_parser('training-fidelity', help='分级仿真 MoE 训练，支持代表卡与跨卡逐层调度')
    p.add_argument('manifest', type=Path)
    p.add_argument('--search', type=Path, help='按模型和卡数独立初筛、复核 EP/FSDP/SU 和调度策略')
    p.add_argument('--audit', action='store_true', help='配合 --search 全量核对入选方案')
    p.add_argument('--ascend-profile', type=Path, help='启用 Ascend 芯片参数与可选 NPUSim CA 校准')
    p.add_argument('--operator-profile', type=Path, help='按形状、精度和实现选择分块，使用融合注意力和专家模型')
    p.add_argument('--l4-replay', type=Path, help='额外模拟一个多卡通信窗口，按 rank 与逐跳队列调度，需包含 L4')
    p.add_argument('--mgraph', type=Path, nargs='?', const={}, metavar='PROFILE',
                   help='L1–L4 按全 rank 逐层调度，可给出局部扰动与跟踪 rank 的 YAML/JSON')
    p.add_argument('--list-npusim-targets', action='store_true', help='列出 ascend.kernels 声明的本地 FP8 GEMM 校准目标，不执行仿真')
    p.add_argument('--levels', nargs='+', help='按指定顺序执行仿真级别，省略时运行全部级别')
    p.add_argument('-o', '--output', type=Path, default=Path('outputs') / 'training-fidelity')
    p = sub.add_parser('training-weak-study', help='按数据集与单卡长度派生负载，研究十万卡预训练的弱扩展与有效 MFU')
    p.add_argument('manifest', type=Path)
    p.add_argument('--dataset', type=Path, help='完整序列长度与文档装箱分布，省略时输出待绑定的研究计划')
    p.add_argument('--plan-only', action='store_true')
    p.add_argument('-o', '--output', type=Path, default=Path('outputs') / 'training-weak-study')
    p = sub.add_parser('training-scaling', help='冻结基线参数，验证训练强/弱扩展效率与留出实测误差')
    p.add_argument('manifest', type=Path, help='含基线、留出配置与可选实测的 YAML/JSON')
    p.add_argument('--output', '-o', type=Path, default=Path('outputs') / 'training-scaling')
    p = sub.add_parser('training-reliability', help='在共同物理故障轨迹上比较大规模预训练恢复策略')
    p.add_argument('manifest', type=Path, help='含有效 token 预算、规模、步时来源、故障和策略的 YAML/JSON')
    p.add_argument('--output', '-o', type=Path, default=Path('outputs') / 'training-reliability')
    p = sub.add_parser('import-hf')
    p.add_argument('config', type=Path)
    p.add_argument('--overrides', type=Path)
    p.add_argument('--output', '-o', required=True, type=Path)
    p = sub.add_parser('schema')
    p.add_argument('--output', '-o', type=Path)
    p = sub.add_parser('list-features', help='List modeled options, required scopes and unsupported serving features')
    p.add_argument('--output', '-o', type=Path)
    p = sub.add_parser('serve', help='显式到达 trace + 隔离实例的 FCFS 成批服务仿真')
    p.add_argument('config', type=Path)
    p.add_argument('--serving', required=True, type=Path, help='请求、实例、成批与服务 SLO 配置')
    p.add_argument('--features', type=Path)
    p.add_argument('--output', '-o', type=Path, default=Path('outputs') / 'serving')
    p = sub.add_parser('serving-schema', help='输出服务请求与调度参数 schema；与模型 schema 分开')
    p.add_argument('--output', '-o', type=Path)
    return root


def _main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    args = parser().parse_args(argv)
    try:
        if args.command == 'web':
            from .web import main as web_main
            return web_main(['--host', args.host, '--port', str(args.port), '--output', str(args.output)])
        if args.command in ('schema', 'list-features', 'serving-schema'):
            if args.command == 'serving-schema':
                from .serving import ServingSpec
                payload = ServingSpec.model_json_schema()
            else:
                payload = Config.model_json_schema() if args.command == 'schema' else feature_catalog()
            data = json.dumps(payload, ensure_ascii=False, indent=2)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(data, encoding='utf-8')
                print(json.dumps({'status': 'written', 'path': str(args.output)}, ensure_ascii=False))
            else:
                print(data)
            return 0
        if args.command == 'smart-sharding':
            from .smart_sharding import smart_sharding, write_sharding_report
            manifest = read_data(args.manifest)
            if args.top_k is not None:
                if manifest.get('verification') is None:
                    manifest['verification'] = {}
                if not isinstance(manifest['verification'], dict):
                    raise ValueError('verification must be a mapping')
                manifest['verification']['top_k'] = args.top_k
            if args.joint_search:
                if not isinstance(manifest.get('verification'), dict):
                    raise ValueError('--joint-search requires --top-k or verification in the manifest')
                manifest['verification']['joint_search'] = True
            if args.designs:
                from .sharding_study import sharding_study, write_sharding_study
                study = sharding_study(manifest, read_data(args.designs))
                path = write_sharding_study(study, args.output)
                print(json.dumps(dict(status=study['status'], output=str(path), winners=study['winners'],
                                      formulas_compiled=study['formulas_compiled'],
                                      formulas_reused=study['formulas_reused']), ensure_ascii=False))
                return 2 if study['status'] == 'error' else 0 if study['winners'] else 3
            result = smart_sharding(manifest)
            path = write_sharding_report(result, args.output)
            best = result['best']
            summary = dict(status=result['status'], output=str(path), stats=result['stats'],
                           objective=result['objective'], analytical_scope=result['analytical_scope'],
                           best={k: best[k] for k in ('time_s', 'resident_bytes')} if best else None)
            if result.get('verified'):
                summary['best'].update(id=result['best_id'], verified_time_s=result['verified']['duration_s'],
                                       peak_hbm_bytes=result['verified']['peak_hbm_bytes'])
            print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
            return 2 if result['status'] == 'error' else 0 if best else 3
        if args.command == 'training-fidelity':
            from .training_fidelity import list_npusim_targets, run_training_fidelity, write_fidelity_report
            if args.search:
                from .fidelity_search import search_fidelity, write_fidelity_search
                if args.list_npusim_targets or args.l4_replay:
                    raise ValueError('Use --list-npusim-targets or --l4-replay on a single layout outside --search')
                if args.levels and len(args.levels) != 1:
                    raise ValueError('Choose one verification level for --search')
                axes = read_data(args.search)
                if args.audit:
                    axes['audit'] = True
                study = search_fidelity(args.manifest, axes, (args.levels or ['L1'])[0],
                                        ascend_profile=args.ascend_profile, operator_profile=args.operator_profile,
                                        mgraph=args.mgraph)
                path = write_fidelity_search(study, args.output)
                print(json.dumps(dict(status=study['status'], search_complete=study['search_complete'],
                                      output=str(path), level=study['level'], groups=len(study['groups'])),
                                 ensure_ascii=False))
                return 2 if study['status'] == 'error' else 0 if study['status'] == 'complete' else 3
            if args.audit:
                raise ValueError('training-fidelity --audit requires --search')
            if args.list_npusim_targets:
                if args.mgraph is not None:
                    raise ValueError('--mgraph cannot be combined with --list-npusim-targets')
                if args.operator_profile is not None:
                    raise ValueError('--operator-profile cannot be combined with --list-npusim-targets')
                if args.l4_replay is not None:
                    raise ValueError('--list-npusim-targets cannot be combined with --l4-replay')
                print(json.dumps(list_npusim_targets(args.manifest, ascend_profile=args.ascend_profile),
                                 ensure_ascii=False, indent=2))
                return 0
            study = run_training_fidelity(args.manifest, args.levels, ascend_profile=args.ascend_profile,
                                          operator_profile=args.operator_profile,
                                          l4_replay=args.l4_replay, mgraph=args.mgraph)
            path = write_fidelity_report(study, args.output)
            extra = {}
            if 'l4_replay' in study:
                if 'l4_reference' in study:
                    extra['step_feedback'] = study['l4_replay']['step_feedback']
                extra['l4_replay'] = dict(**study['l4_replay']['summary'],
                                          report=str(args.output/'l4_replay'/'report.md'),
                                          viewer=str(args.output/'l4_replay'/'replay.html'),
                                          timeline=str(args.output/'l4_replay'/'timeline.json'))
            print(json.dumps(dict(status=study['status'], output=str(path), cases=len(study['cases']),
                                  operator_trace=str(args.output/'operator_trace.html'),
                                  timeline=(str(args.output/'timeline.json') if study['status'] != 'infeasible' else None),
                                  levels=list(study['levels']), **extra), ensure_ascii=False))
            return 3 if study['status'] == 'infeasible' else 0
        if args.command == 'training-weak-study':
            from .case_studies.weak_scaling.report import run_bundle
            summary = run_bundle(args.manifest, args.dataset, args.output, plan_only=args.plan_only)
            print(json.dumps(summary, ensure_ascii=False))
            return 3 if summary['status'] == 'no_feasible_cases' else 0
        if args.command == 'training-reliability':
            from .training_reliability import run_study, write_reliability_report
            study = run_study(args.manifest)
            path = write_reliability_report(study, args.output)
            print(json.dumps({'status': 'complete', 'cases': len(study['cases']), 'output': str(path),
                              'censored_trials': sum(c['summary']['censored'] for c in study['cases']),
                              'unrecoverable_trials': sum(c['summary']['unrecoverable'] for c in study['cases'])},
                             ensure_ascii=False))
            return 0
        if args.command == 'training-scaling':
            from .training_scaling import run_training_scaling, write_scaling_report
            study = run_training_scaling(args.manifest, output=args.output)
            path = write_scaling_report(study, args.output)
            complete = all(row['comparability'] == 'matched' for row in study['cases'][1:])
            print(json.dumps({'status': 'complete' if complete else 'incomplete', 'output': str(path),
                              'measured_holdouts_compared': study['measured_holdouts_compared']}, ensure_ascii=False))
            return 0 if complete else 3
        if args.command == 'import-hf':
            result = import_hf_config(args.config, read_data(args.overrides) if args.overrides else None)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
            print(json.dumps({'status': 'missing_input' if result['missing_fields'] else 'imported', 'missing_fields': result['missing_fields'], 'path': str(args.output)}, ensure_ascii=False))
            return 2 if result['missing_fields'] else 0
        config = load_config(args.config, features=args.features)
        if args.command == 'serve':
            from .serving import simulate_serving
            from .serving_report import write_serving_report
            result = simulate_serving(config, read_data(args.serving))
            output = write_serving_report(result, args.output)
            goodput = result['goodput']
            passed = (goodput['passed_requests'] == len(result['requests'])) if goodput['specified'] else None
            print(json.dumps({'status': result['status'], 'output': str(output),
                'hardware': result['hardware'], 'throughput': result['throughput'],
                'slo_satisfied': passed}, ensure_ascii=False, allow_nan=False))
            return 3 if result['status'] == 'completed_with_failures' or passed is False else 0
        if args.command == 'validate':
            from .rank_layout import configured_groups
            task = config.workload.training
            campaign = task and task.pretrain and task.pretrain.reliability
            buckets = campaign and any(a.kind == 'gradient_bucket_retry' for a in campaign.policy.actions.values())
            peers = campaign and [a for a in campaign.policy.actions.values() if a.kind == 'replica_restart']
            if campaign and (buckets or peers or any(f.reroute for f in campaign.faults.values())):
                # Both protection coverage and backup paths depend on the compiled sends.
                from .analysis import compile_graph
                from .gradient_buckets import protect_buckets
                from .reroute_routes import alternate_transfers
                workload = config.workload.model_copy(update={'training_steps': 1})
                graph = compile_graph(config.model_copy(update={'workload': workload}))
                if buckets:
                    graph = protect_buckets(graph)
                if peers:
                    from .expert_snapshots import protect_experts
                    from .replica_transfers import ReplicaTransfers
                    placement = ReplicaTransfers(config, graph)
                    if any(a.expert_replay for a in peers):
                        graph = protect_experts(config, graph, placement)
                alternate_transfers(config, graph)
            print(json.dumps({'status': 'valid', 'schema_version': config.schema_version, 'model': config.model.name,
                              'feature_plan': build_feature_plan(config),
                              **configured_groups(config.execution.model_dump(), config.hardware.npu_count)}, ensure_ascii=False))
            return 0
        if args.command == 'sweep':
            result = sweep(config, read_data(args.axes), args.mode, workers=args.workers)
        elif args.command == 'size-su':
            result = size_su(config, args.mode, workers=args.workers)
        elif args.command == 'feedback':
            search = read_data(args.search) if args.search else {}
            if not isinstance(search, dict):
                raise ValueError('feedback --search must contain a JSON/YAML object')
            for key in ('ttft_s', 'tpot_s', 'prefill_lengths', 'decode_batch_sizes',
                        'layout_search', 'tp_sizes', 'ep_sizes', 'cp_sizes', 'expert_tp_sizes',
                        'output_length', 'max_candidates', 'engine', 'top_k', 'objective', 'screening', 'audit'):
                value = getattr(args, key)
                if value is not None:
                    if key == 'tpot_s':
                        search.pop('tpop_s', None)
                    search[key] = value
            result = feedback(config, search, workers=args.workers)
        else:
            result = run(config, args.command, full_detail=args.full_detail)
        output = write_report(result, args.output, full_detail=getattr(args, 'full_detail', False))
        summary = {'status': result['status'], 'output': str(output), 'metrics': {k: v for k, v in result.get('metrics', {}).items() if k != 'requests'}}
        if args.command == 'size-su':
            summary['searches'] = {k: {'status': v['status'], 'minimum_su_size': v.get('minimum_su_size'),
                                       **({'highest_throughput': v['highest_throughput']} if 'highest_throughput' in v else {})}
                                   for k, v in result['searches'].items()}
        if args.command == 'feedback':
            best = result.get('best')
            summary.pop('metrics', None)
            if 'audit' in result:
                summary['audit'] = result['audit']
            keys = (('step_time_s', 'mfu', 'effective_mfu', 'peak_hbm_bytes', 'throughput_tokens_s')
                    if result['mode'] == 'training-feedback' else
                    ('ttft_s', 'tpot_s', 'tpop_s', 'latency_breakdown', 'decode_throughput_tokens_s', 'decode_window_s'))
            summary.update(counts=result['counts'], search_complete=result['search_complete'], objective=result['objective'],
                           best=({'id': best['id'], 'parameters': best['parameters'],
                                  'metrics': {key: best['metrics'].get(key) for key in keys}}
                                 if best else None))
        print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
        if result['status'] in ('error', 'missing_input'):
            return 2
        return 3 if result['status'] in ('infeasible', 'slo_failed', 'no_feasible_candidate', 'no_verified_candidate') else 0
    except (ValueError, KeyError, OSError) as exc:
        print(json.dumps({'status': 'invalid_input', 'message': str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


def main(argv: list[str] | None = None) -> int:
    # HTTP handlers live for the server lifetime and can retain reference cycles.
    # Numerical web workers manage their own short-lived GC policy.
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] == 'web':
        return _main(argv)
    # Scenario graphs contain IDs rather than object back-links. Reference
    # counting reclaims these acyclic ledgers; repeated full cyclic-GC scans of
    # million-event graphs otherwise dominate command execution. Always restore
    # the caller's collector state, including parser and validation failures.
    enabled = gc.isenabled()
    gc.disable()
    try:
        return _main(argv)
    finally:
        if enabled:
            gc.enable()


if __name__ == '__main__':
    raise SystemExit(main())
