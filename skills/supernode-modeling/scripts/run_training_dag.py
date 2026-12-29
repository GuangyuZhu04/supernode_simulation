#!/usr/bin/env python3
"""Schedule a standalone MegaMoE invocation or a rank-local or distributed training graph."""

from __future__ import annotations

import argparse
from dataclasses import fields
import gzip
import json
import os
from pathlib import Path
import sys


def project_root():
    explicit = os.getenv('SUPERNODE_SIM_ROOT')
    if explicit:
        paths = [Path(explicit).expanduser().resolve()]
    else:
        paths = [*Path(__file__).resolve().parents, Path.cwd(), *Path.cwd().parents]
    for root in paths:
        if (root / 'supernode_sim/__init__.py').is_file() and (root / 'pyproject.toml').is_file():
            return root
    if explicit:
        raise SystemExit('SUPERNODE_SIM_ROOT must point to a supernode_sim checkout')
    return None


ROOT = project_root()
if ROOT:
    sys.path.insert(0, str(ROOT))

from supernode_sim.config import read_data  # noqa: E402
from supernode_sim.fidelity_dag import Compiler, Compute, Graph, Mechanisms  # noqa: E402
from supernode_sim.fidelity_dag_export import write_dag_report  # noqa: E402
from supernode_sim.fidelity_dag_schedule import DagSchedule  # noqa: E402
from supernode_sim.fidelity_ports import PortModel  # noqa: E402
from supernode_sim.training_fidelity import LEVELS, load_fidelity_study  # noqa: E402


# All three presets retain the independent BF16 Scatter allocation.
PANGU = {
    'pangu-cp4': 'panels',
    'pangu-cp4-vision': 'vision_staged',
    'pangu-cp4-physical': 'external_staged',
}


def apply_preset(name, study, graph, ports, schedule):
    """Mutate CLI-owned structural inputs once, before any level is priced."""
    if name in PANGU:
        if ROOT is None or not (ROOT / 'scripts/study_pangu_compute.py').is_file():
            raise ValueError('PanGu CP4 requires a checkout with scripts/study_pangu_compute.py. '
                             'Set SUPERNODE_SIM_ROOT to the checkout.')
        from scripts.study_pangu_compute import configure

        raw = schedule.model_dump(mode='json', exclude_none=True) if schedule else None
        schedule, meta = configure(study, graph, ports, raw, PANGU[name])
        return schedule, dict(stage=PANGU[name], scatter='materialized', **meta)

    if not study.ascend or not study.operator_model:
        raise ValueError('ascend-moe requires ascend and operator_model')
    active = (graph.recipes[key] for key in {node.recipe for node in graph.nodes})
    parts = [p for r in active if isinstance(r, Compute) for p in (r.refined or r.parts)]
    if not any(p.kernel.kind == 'megamoe' for p in parts):
        raise ValueError('ascend-moe requires explicit megamoe kernels')
    plan = schedule.model_dump(mode='json', exclude_none=True) if schedule else {'source': {}}
    board = plan.setdefault('board', {})
    if board.get('streaming_scope', 'program') != 'program':
        raise ValueError('ascend-moe does not override board-wide streaming')
    if not board.get('streaming_parts') and study.compute.input_buffers >= 2:
        # Unlabelled Work programs have no provable transfer semantics.
        # Automatically stream only unambiguous typed primitives.
        eligible = {}
        for part in parts:
            k = part.kernel
            known = k.kind in ('transpose', 'quantize') and k.bytes_moved is None
            eligible[part.name] = eligible.get(part.name, True) and known
        board['streaming_parts'] = sorted(k for k, ok in eligible.items() if ok)
    if plan.get('moe_dispatch'):
        ep = board.setdefault('ep', {})
        if ep.get('path') == 'sdma':
            raise ValueError('Explicit SDMA conflicts with AIV dispatch')
        ep['path'] = 'mte'
    study.operator_model.fused_policy = 'staged'
    study.operator_model.moe.projection_policy = 'dataflow'
    study.operator_model.moe.panel_policy = 'paired'
    return DagSchedule.model_validate(plan), dict(scatter='unchanged')


def read_graph(path: Path) -> Graph:
    if path.name.lower().endswith('.json.gz'):
        with gzip.open(path, 'rt', encoding='utf-8-sig') as handle:
            return Graph.model_validate(json.load(handle))
    return Graph.model_validate(read_data(path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path, help='资源清单，须含无校准规则的 operator_model')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--graph', type=Path, help='无时长依赖图，支持 YAML、JSON 或 JSON.GZ')
    source.add_argument('--megamoe', type=Path, help='独立 MegaMoE 算子的形状、分块、EP 载荷与控制器清单')
    parser.add_argument('--ascend-profile', type=Path, help='外部 Ascend 参数文件，不能与内联 ascend 并用')
    parser.add_argument('--levels', nargs='+', choices=tuple(LEVELS))
    parser.add_argument('--schedule', type=Path, help='可选 MGraph 流序、通知、跨卡与分桶调度清单')
    parser.add_argument('--workload', type=Path, help='可选文档分段、逐源专家行数与激活卸载清单')
    parser.add_argument('--iterations', type=Path, help='可选连续更新、输入预取和同步检查点拷贝')
    parser.add_argument(
        '--ports', type=Path, help='可选有向通信端口及操作分类，须同时启用 buckets 和 protocols'
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--preset', choices=('ascend-moe', *PANGU),
                       help='Ascend 专家配对与搬运，或盘古 CP4 的计算、视觉及完整物理窗口对照')
    modes.add_argument('--megamoe-reference', action='store_true',
                       help='--megamoe 同输入对照，单列块、SDMA、无核内控制器')
    modes.add_argument('--baseline', action='store_true', help='使用同一张图的旧算子、聚合通信和基础依赖')
    modes.add_argument(
        '--mechanisms',
        nargs='+',
        choices=[f.name for f in fields(Mechanisms)],
        help='只打开列出的细化项，分别核对每个机制的影响',
    )
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.megamoe_reference and not args.megamoe:
        parser.error('--megamoe-reference requires --megamoe')
    if args.megamoe and any((args.baseline, args.mechanisms, args.preset, args.ports, args.schedule,
                             args.workload, args.iterations)):
        parser.error('--megamoe owns the graph, ports, schedule and operator policy')
    if args.preset in PANGU and args.study.is_dir():
        if any((args.graph, args.ports, args.schedule, args.ascend_profile, args.workload, args.iterations)):
            parser.error('Supply the original CP4 folder or individual input files, not both')
        folder = args.study
        args.study, args.graph = folder / 'study.json', folder / 'graph.json.gz'
        args.ports, args.schedule = folder / 'ports.json', folder / 'schedule.json'
    if not args.graph and not args.megamoe:
        parser.error('Provide --graph, --megamoe or a CP4 input folder with --preset')
    if args.levels is None:
        args.levels = ['L4'] if args.megamoe or args.preset else list(LEVELS)
    if len(set(args.levels)) != len(args.levels):
        parser.error('Select distinct levels')
    try:
        # Skip CA file resolution: the compiler rejects all timing overrides.
        study = load_fidelity_study(args.study, ascend_profile=args.ascend_profile, targets_only=True)
        graph = read_graph(args.graph) if args.graph else None
        raw = read_data(args.schedule) if args.schedule else None
        for key, file in [('workload', args.workload), ('iterations', args.iterations)]:
            if not file:
                continue
            if raw is not None and raw.get(key) is not None:
                raise ValueError(f'Select either --{key} or the embedded {key}')
            if raw is None:
                raw = {'source': graph.source.model_dump()}
            raw[key] = read_data(file)
        schedule = DagSchedule.model_validate(raw) if raw is not None else None
        del raw
        ports = PortModel.model_validate(read_data(args.ports)) if args.ports else None
        selected = args.preset
        meta = {}
        if args.megamoe:
            from supernode_sim.fidelity_megamoe import build_megamoe

            spec = read_data(args.megamoe)
            study, graph, ports, schedule = build_megamoe(study, spec, reference=args.megamoe_reference)
            selected = 'megamoe-reference' if args.megamoe_reference else 'megamoe'
            meta = dict(scatter=spec.get('scatter', 'materialized'))
        elif args.preset:
            schedule, meta = apply_preset(args.preset, study, graph, ports, schedule)
        policy = Mechanisms() if args.baseline else Mechanisms.detailed()
        if args.mechanisms:
            policy = Mechanisms(**dict.fromkeys(args.mechanisms, True))

        def results():
            # The first compiler resolves any workload and update sequence,
            # and supplies their original manifests to the report writer.
            # Only static inputs survive; each level prices and schedules anew.
            resolved_graph, resolved_schedule = graph, schedule
            for level in args.levels:
                compiler = Compiler(
                    study, resolved_graph, int(level[1:]), policy, ports=ports, schedule=resolved_schedule
                )
                resolved_graph, resolved_schedule = compiler.graph, compiler.schedule
                summary, events = compiler.run()
                if args.megamoe and events:
                    scatter, = [e for e in events if e['op'] == 'scatter']
                    meta.setdefault('calls', {})[level] = dict(
                        scatter_ms=(scatter['end_s'] - scatter['start_s']) * 1000,
                        with_scatter_ms=summary['step_s'] * 1000,
                    )
                yield compiler, summary, events
                del compiler, summary, events

        report = write_dag_report(args.output, results())
        if selected:
            board = schedule.board
            meta.update(preset=selected, panel_policy=study.operator_model.moe.panel_policy,
                        streaming_parts=board.streaming_parts, streaming_scope=board.streaming_scope,
                        moe_dispatch=bool(schedule.moe_dispatch), ep_path=board.ep.path)
            (args.output / 'preset.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf8')
            if ports:
                (args.output / 'ports.resolved.json').write_text(ports.model_dump_json(indent=2), encoding='utf8')
            if args.megamoe:
                (args.output / 'megamoe.input.json').write_text(
                    json.dumps(spec, ensure_ascii=False, indent=2), encoding='utf8'
                )
    except (OSError, EOFError, ValueError, ArithmeticError) as exc:
        parser.error(str(exc))
    mode = 'custom' if args.mechanisms else 'baseline' if args.baseline else 'detailed'
    print(
        json.dumps(
            dict(
                status='complete',
                levels=args.levels,
                mode=mode,
                **({'preset': selected} if selected else {}),
                megamoe=[str(args.output / x['megamoe_file']) for x in report['cases'] if 'megamoe_file' in x],
                summary=str(args.output / 'summary.json'),
                timeline=str(args.output / 'timeline.json'),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == '__main__':
    main()
