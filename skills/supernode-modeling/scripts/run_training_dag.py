#!/usr/bin/env python3
"""Schedule one representative, adaptive rank classes or a fully routed training graph."""

from __future__ import annotations

import argparse
from dataclasses import fields
import gzip
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
if (ROOT / 'supernode_sim').is_dir():
    sys.path.insert(0, str(ROOT))

from supernode_sim.config import read_data  # noqa: E402
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms  # noqa: E402
from supernode_sim.fidelity_dag_export import write_dag_report  # noqa: E402
from supernode_sim.fidelity_dag_schedule import DagSchedule  # noqa: E402
from supernode_sim.fidelity_ports import PortModel  # noqa: E402
from supernode_sim.training_fidelity import LEVELS, load_fidelity_study  # noqa: E402


def read_graph(path: Path) -> Graph:
    if path.name.lower().endswith('.json.gz'):
        with gzip.open(path, 'rt', encoding='utf-8-sig') as handle:
            return Graph.model_validate(json.load(handle))
    return Graph.model_validate(read_data(path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path, help='资源清单，须含无校准规则的 operator_model')
    parser.add_argument(
        '--graph', type=Path, required=True, help='无时长依赖图，支持 YAML、JSON 或 JSON.GZ'
    )
    parser.add_argument('--ascend-profile', type=Path, help='外部 Ascend 参数文件，不能与内联 ascend 并用')
    parser.add_argument('--levels', nargs='+', choices=tuple(LEVELS), default=list(LEVELS))
    parser.add_argument('--schedule', type=Path, help='可选 MGraph 流序、通知、跨卡与分桶调度清单')
    parser.add_argument('--workload', type=Path, help='可选文档分段、逐源专家行数与激活卸载清单')
    parser.add_argument('--iterations', type=Path, help='可选连续更新、输入预取和同步检查点拷贝')
    parser.add_argument(
        '--ports', type=Path, help='可选有向通信端口及操作分类，须同时启用 buckets 和 protocols'
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--baseline', action='store_true', help='使用同一张图的旧算子、聚合通信和基础依赖')
    modes.add_argument(
        '--mechanisms',
        nargs='+',
        choices=[f.name for f in fields(Mechanisms)],
        help='只打开列出的细化项，分别核对每个机制的影响',
    )
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if len(set(args.levels)) != len(args.levels):
        parser.error('Select distinct levels')
    try:
        # Skip CA file resolution: the compiler rejects all timing overrides.
        study = load_fidelity_study(args.study, ascend_profile=args.ascend_profile, targets_only=True)
        graph = read_graph(args.graph)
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
                yield compiler, summary, events
                del compiler, summary, events

        write_dag_report(args.output, results())
    except (OSError, EOFError, ValueError, ArithmeticError) as exc:
        parser.error(str(exc))
    mode = 'custom' if args.mechanisms else 'baseline' if args.baseline else 'detailed'
    print(
        json.dumps(
            dict(
                status='complete',
                levels=args.levels,
                mode=mode,
                summary=str(args.output / 'summary.json'),
                timeline=str(args.output / 'timeline.json'),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == '__main__':
    main()
