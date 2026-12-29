"""Cumulative CP4 experiments. Load only the four structural V3 input files."""
# ruff: noqa: E402
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.study_pangu_schedule import digest, run_prepared
from scripts.pangu_expert_work import fuse_scatter
from scripts.pangu_external_work import apply_external
from supernode_sim.fidelity_dag import Graph
from supernode_sim.fidelity_dag_schedule import DagSchedule
from supernode_sim.fidelity_ports import PortModel
from supernode_sim.training_fidelity import load_fidelity_study

SOURCE = ROOT / 'outputs/pangu-schedule-v3/matched/selected/L4'
DEFAULT = ROOT / 'outputs/pangu-compute-v4'
# The board-wide streaming probe and the copies retained in "panels" and
# "external_staged" are controls. They do not change the other predictions.
STAGES = ('baseline', 'streaming', 'moves', 'dispatch', 'panels', 'experts',
          'vision_staged', 'vision', 'external_staged', 'external')


def stream_parts(graph):
    """Collect primitive names from MLA/experts, including their uses in Router."""
    names = set()
    for node in graph.nodes:
        if not node.op.startswith(('MLA', '专家')):
            continue
        recipe = graph.recipes[node.recipe]
        for part in getattr(recipe, 'refined', None) or getattr(recipe, 'parts', ()):
            if part.name in {'TensorMove', 'Transpose', 'ConcatD', '分段复制', '专家权重转置',
                             '专家权重量化', 'DynamicBlockMxQuant'} or part.name.startswith('layout.'):
                names.add(part.name)
    if not names:
        raise ValueError('No streaming parts found on the historical CP4 graph')
    return sorted(names)


def prepare(folder, stage):
    inputs = {k: digest(folder / k) for k in ('study.json', 'graph.json.gz', 'ports.json', 'schedule.json')}
    study = load_fidelity_study(folder / 'study.json', targets_only=True)
    graph = Graph.model_validate_json(gzip.decompress((folder / 'graph.json.gz').read_bytes()))
    ports = PortModel.model_validate_json((folder / 'ports.json').read_bytes())
    plan = json.loads((folder / 'schedule.json').read_bytes())
    schedule, meta = configure(study, graph, ports, plan, stage)
    return study, graph, ports, schedule, inputs, meta


def configure(study, graph, ports, plan, stage):
    """Apply one scenario to newly loaded CP4 inputs. Never infer it from a filename."""
    if stage not in STAGES:
        raise ValueError(f'Unknown CP4 experiment {stage}')
    groups = {'dp': 64, 'cp': 4, 'tp_ep': 32}
    entries = [(n.phase, n.layer) for n in graph.nodes if n.op == '共享专家']
    expected = {(f'{d}{i}', layer) for d in 'FB' for i in range(1, 5) for layer in range(3, 40)}
    if (graph.cards != 256 or graph.rank != 0 or not study.ascend or not study.operator_model
            or any(len(graph.groups.get(g, ())) != n for g, n in groups.items())
            or len(entries) != len(expected) or set(entries) != expected):
        raise ValueError('Expected the PanGu 200B-VL matched graph (DP64 CP4 EP32, four microbatches)')
    if not plan or not plan.get('board') or not plan.get('control') or not ports:
        raise ValueError('PanGu CP4 requires the original V3 board, control and ports')
    board = plan['board']
    if (plan.get('moe_dispatch') or plan.get('windows') or plan.get('physical') or plan.get('workload')
            or plan.get('iterations') or board.get('streaming_parts')
            or study.operator_model.moe.panel_policy != 'tile'
            or board.get('ep', {}).get('path', 'auto') != 'auto'):
        raise ValueError('Use the original V3 inputs. Replay resolved inputs without a preset.')
    meta = {}
    if stage != 'baseline':
        board['streaming_parts'] = stream_parts(graph)
        source = board.setdefault('source', {})
        source['description'] = source.get('description', '') + ' Directional OUT for pipelined MTE transfers.'
        board['streaming_scope'] = 'board' if stage == 'streaming' else 'program'
    if stage not in ('baseline', 'streaming', 'moves'):
        plan['moe_dispatch'] = dict(entry_op='共享专家', routed_ops=['路由专家'])
        board.setdefault('ep', {})['path'] = 'mte'
    if stage in ('panels', 'experts', 'vision_staged', 'vision', 'external_staged', 'external'):
        study.operator_model.moe.panel_policy = 'paired'
    if stage in ('experts', 'vision', 'external'):
        meta['scatter'] = fuse_scatter(graph)
    if stage in ('vision_staged', 'vision', 'external_staged', 'external'):
        meta['external'] = apply_external(study, graph, ports, plan, vocabulary=stage.startswith('external'))
    return DagSchedule.model_validate(plan), meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, default=SOURCE)
    p.add_argument('-o', '--output', type=Path, default=DEFAULT)
    p.add_argument('--stages', nargs='+', choices=STAGES, default=STAGES)
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--audit', action='store_true')
    p.add_argument('--score-each', action='store_true', help='Score after freezing each L4 prediction')
    p.add_argument('--reference', type=Path, default=ROOT / 'outputs/pangu-trace-comparison')
    args = p.parse_args()
    if args.preflight and args.score_each:
        p.error('A preflight has no frozen results to score')
    completed = []
    for stage in args.stages:
        sources = [Path(__file__).resolve(), ROOT / 'scripts/pangu_external_work.py',
                   ROOT / 'scripts/pangu_expert_work.py', ROOT / 'scripts/pangu_layout_work.py']
        run_prepared(args, 'matched', stage, 4, prepare(args.inputs, stage), extra_sources=sources)
        completed.append(stage)
        if args.score_each:
            subprocess.run([
                sys.executable, '-X', 'utf8', str(ROOT / 'scripts/assess_pangu_compute.py'),
                '--runs', str(args.output), '--baseline', str(args.inputs),
                '--reference', str(args.reference), '--stages', *completed,
            ], check=True)


if __name__ == '__main__':
    main()
