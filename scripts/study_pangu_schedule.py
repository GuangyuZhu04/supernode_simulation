"""Structural scheduling ablations starting from the two archived untimed graphs.

Only the four resolved input files are loaded. Never use the primary event
clocks or operator measurements to generate this workload.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_export import _event_row, matrix_shapes
from supernode_sim.fidelity_dag_schedule import DagSchedule, Signal
from supernode_sim.fidelity_ports import PortModel
from supernode_sim.training_fidelity import load_fidelity_study
from scripts.pangu_schedule_cases import (
    BRANCHES,
    handoff,
    physical_handoff,
    visual_hooks,
    visual_offload,
    visual_fabric,
)

DEFAULT = ROOT / 'outputs' / 'pangu-schedule-v3'
PRIMARY = {'matched': 'panels-replay-four', 'issue6': 'panels-replay'}
STAGES = ('reference', 'classes', 'adaptive', 'signals', 'hooks', 'host', 'board', 'affinity', 'die')


def table(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def save(p, doc):
    data = json.dumps(doc, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
    p.write_bytes(gzip.compress(data, compresslevel=4, mtime=0) if p.suffix == '.gz' else data)


def spread_load(plan, graph, new, mixed):
    """Hold each rank's token count fixed. Change document partitioning only.

    Rotate the same input recipe classes within both DP and expert shard
    groups. The rank-bit permutation is an explicit sensitivity assumption.
    """
    mesh = plan['ranks']
    mask = mesh.pop('mask')
    profiles = {v['rank']: v['replace'] for v in mesh['variants']}
    if (graph.rank, graph.cards, mask) != (0, 256, 4 if new else 96):
        raise ValueError('Expected the 256-rank primary CP4/CP8 workload')
    assignments = []
    for rank in range(graph.cards):
        profile = rank & mask
        if mixed:
            profile = profile ^ (((rank >> 5) & 1) << 2 if new else ((rank >> 2) & 3) << 5)
        if profile:
            assignments.append(dict(rank=rank, replace=profiles[profile]))
    mesh.update(mode='adaptive', variants=assignments)
    if mixed:
        mesh['sync_ops'] += (
            ['expert_ag', 'expert_rs', 'dense_replica_ar', 'vision_grad_ar']
            if new
            else ['稠密 AG', '稠密 RS', '路由计数 AR', 'EP 统计 AR', '表计数 AG', '更新输入 AG']
        )
    plan['source']['description'] += ' Same per-card token count. ' + (
        'Assumed document classes split across more group axes, selected synchronous calls.'
        if mixed
        else 'Same workload classes as the XOR baseline, with automatic refinement.'
    )


def emit_weight_signals(graph, plan):
    """Release backward attention gathers after the last pre-quantization part."""
    by = {n.id: n for n in graph.nodes}
    anchor = {
        (n.phase, n.layer): n for n in graph.nodes if n.phase.startswith('B') and n.op == '专家 Scatter'
    }
    added = 0
    for queue in plan['prefetch']:
        for unit in queue['units']:
            consumer = by[unit['consume']]
            producer = anchor.get((consumer.phase, consumer.layer))
            if not producer or not consumer.recipe.endswith('_attention_grad'):
                continue
            r = graph.recipes[producer.recipe]
            steps = [part.name for part in (r.refined or r.parts)]
            boundary = steps.index('DynamicBlockMxQuant')
            if not boundary or by[unit['gather']].stream != 's56':
                raise ValueError('Unexpected prefetch boundary in the historical workload')
            label = steps[boundary - 1]
            plan['signals'].append(
                Signal(
                    producer=producer.id,
                    consumer=unit['gather'],
                    after_part=label,
                    occurrence=steps[:boundary].count(label),
                ).model_dump()
            )
            added += 1
    if added != len(anchor) or not added:
        raise ValueError('Not all expected expert prefetch hooks were matched')
    plan['source']['description'] += ' Release s56 at the pre-quantization boundary of the matching layer.'
    return added


def extend_lifetimes(graph, plan):
    """Conservative assumption: the wrapping module also owns adjacent mHC work."""
    ids = {node.id: i for i, node in enumerate(graph.nodes)}
    changes = Counter()
    for q in plan['prefetch']:
        for unit in q['units']:
            i, j = ids[unit['consume']], ids[unit['release']]
            if i > 0 and graph.nodes[i - 1].recipe.endswith('_ffn_recompute'):
                prev = graph.nodes[i - 1]
                if prev.id not in graph.nodes[i].deps or unit['gather'] not in prev.deps:
                    raise ValueError('Missing mHC backward gather dependency')
                unit['consume'] = prev.id
                changes['consume'] += 1
            if j + 1 < len(graph.nodes):
                n = graph.nodes[j + 1]
                if n.recipe.endswith(('_ffn_pre', '_ffn_post', '_residual_grad')):
                    if unit['release'] not in n.deps:
                        raise ValueError('Unexpected mHC branch endpoint')
                    unit['release'] = n.id
                    changes['release'] += 1
    plan['source']['description'] += ' FSDP lifetime includes adjacent mHC work after graph refinement.'
    return dict(changes)


def prepare(inputs, dataset, stage):
    p = inputs / dataset / PRIMARY[dataset] / 'L4'
    new = dataset == 'issue6'
    files = {key: digest(p / key) for key in ('graph.json.gz', 'study.json', 'schedule.json', 'ports.json')}
    study = load_fidelity_study(p / 'study.json', targets_only=True)
    g = Graph.model_validate_json(gzip.decompress((p / 'graph.json.gz').read_bytes()))
    pt = PortModel.model_validate_json((p / 'ports.json').read_bytes())
    plan = json.loads((p / 'schedule.json').read_bytes())
    alternate = stage in BRANCHES
    idx = (
        {'milestone': 3, 'lifecycle': 4, 'dispatch': 5}.get(stage, 6) if alternate else STAGES.index(stage)
    )
    meta = {}
    if idx >= 1:
        original_sync = plan['ranks']['sync_ops'].copy()
        spread_load(plan, g, new, stage in ('distributed', 'per_call') if alternate else idx >= 2)
        if stage in ('distributed', 'per_call'):
            plan['ranks']['sync_ops'] = original_sync
            if stage == 'per_call':
                _, ids = handoff(g, new)
                plan['ranks']['sync_nodes'] = ids
                plan['ranks']['sync_ops'] += (
                    ['expert_ag', 'expert_rs'] if new else ['路由计数 AR', 'EP 统计 AR']
                )
    if idx >= 3 and not new:
        meta['prefetch_milestones'] = emit_weight_signals(g, plan)
    if idx >= 4:
        meta['lifetime_changes'] = extend_lifetimes(g, plan)
    if idx >= 5:
        plan['host'] = dict(
            clock_hz=2e9,
            submit_cycles=2048,
            runtime_clock_hz=1e9,
            runtime_cycles=512,
            runtime_depth=64,
            queue_depth=32,
            prepare_engines=2,
            skip_ops=['routed'] if new else ['路由专家'],
        )
        # Descriptor setup work moves from the same control budget.
        if not alternate:
            for rule in plan['control']['rules']:
                rule['prepare_commands'] = 'setup'
        plan['source']['description'] += ' Assumed in-order CPU/runtime queues.'
    if idx >= 6:
        plan['board'] = dict(
            source=dict(
                status='assumed', description='Two dies, shared chip budget and directed on-chip resources.'
            )
        )
        if stage == 'affinity':
            plan['board'].update(hccl=dict(engine_dies=[0]), dma_uses_l2=True)
        if stage == 'die':
            # Only change the scope of the same OUT limit, not the installed peak.
            plan['board'].update(ascend_out_scope='die')
    if stage in ('natural', 'striped', 'hierarchical'):
        meta['physical_handoff_nodes'] = physical_handoff(g, plan, new, stage)
    if stage in ('vision', 'offload', 'visual_tree', 'visual_xor'):
        meta['visual_buckets'] = visual_hooks(g, new)
    if stage in ('visual_tree', 'visual_xor'):
        meta['visual_fabric'] = visual_fabric(g, plan, new, stage)
    if stage == 'offload':
        meta['saved_bytes'] = visual_offload(g, plan)
    return study, Graph.model_validate(g.model_dump()), pt, DagSchedule.model_validate(plan), files, meta


def run(args, dataset, stage, level):
    return run_prepared(args, dataset, stage, level, prepare(args.inputs, dataset, stage))


def run_prepared(args, dataset, stage, level, prepared, *, extra_sources=()):
    """Run a resolved graph and freeze it before any independent scoring."""
    t = perf_counter()
    s, g, pt, plan, inputs, meta = prepared
    compiler = Compiler(s, g, level, Mechanisms.detailed(), ports=pt, schedule=plan)
    dest = args.output / dataset / stage / f'L{level}'
    dest.mkdir(exist_ok=True, parents=True)
    sources = {
        f.relative_to(ROOT).as_posix(): digest(f)
        for f in [
            Path(__file__).resolve(),
            ROOT / 'scripts/pangu_schedule_cases.py',
            *extra_sources,
            ROOT / 'supernode_sim/engine.py',
            ROOT / 'supernode_sim/mgraph.py',
            ROOT / 'supernode_sim/training_fidelity.py',
            ROOT / 'supernode_sim/tile_pipeline.py',
            *sorted((ROOT / 'supernode_sim').glob('fidelity_*.py')),
        ]
    }
    if args.preflight:
        jobs = compiler.compile()
        print(dataset, stage, level, len(jobs), compiler.rank_layout.representatives, meta, flush=True)
        return
    result, events = compiler.run(audit=args.audit)
    if events:
        if not (
            isclose(result['device_s'] + result['idle_s'], result['step_s'], abs_tol=1e-9)
            and result['mgraph_max_error_s'] < 1e-10
        ):
            raise ArithmeticError('Primary clock or MGraph mismatch')
    extra = dict(lifecycle=meta, active_classes=result['rank_partition']['representatives'])
    payload = {
        'study.json': s.model_dump(mode='json', exclude_none=True),
        'ports.json': pt.model_dump(mode='json'),
        'graph.json.gz': compiler.graph.model_dump(mode='json', exclude_none=True),
        'schedule.json': compiler.schedule.model_dump(mode='json', exclude_none=True),
        'summary.json': result,
        'events.json.gz': [_event_row(x) for x in events],
        'recipes.json.gz': compiler.detail,
        'path.json.gz': compiler.critical_path,
        'experiment.json': extra,
    }
    if compiler.workload_report:
        payload['workload_audit.json'] = compiler.workload_report
        payload['workload.input.json'] = plan.workload.model_dump(mode='json')
    for file, content in payload.items():
        save(dest / file, content)
    table(dest / 'group_coverage.csv', compiler.group_coverage)
    table(dest / 'matrix_shapes.csv', list(matrix_shapes(compiler.detail)))
    save(
        dest / 'frozen.json',
        dict(
            dataset=dataset,
            step=stage,
            level=level,
            inputs=inputs,
            sources=sources,
            outputs={k: digest(dest / k) for k in [*payload, 'group_coverage.csv', 'matrix_shapes.csv']},
        ),
    )
    print(
        dataset,
        stage,
        level,
        len(result['rank_partition']['representatives']),
        {
            k: round(result[k] * 1e3, 3)
            for k in ('step_s', 'compute_s', 'exposed_s', 'waiting_s', 'idle_s', 'global_step_s')
            if k in result
        },
        round(perf_counter() - t, 2),
        's',
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, default=ROOT / 'outputs/pangu-accuracy-v2')
    p.add_argument('-o', '--output', type=Path, default=DEFAULT)
    p.add_argument('--datasets', nargs='+', choices=tuple(PRIMARY), default=list(PRIMARY))
    p.add_argument('--stages', nargs='+', choices=STAGES + BRANCHES, default=STAGES + BRANCHES)
    p.add_argument('--levels', type=int, nargs='+', choices=range(5), default=[4])
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--audit', action='store_true')
    args = p.parse_args()
    for d in args.datasets:
        for stage in args.stages:
            if (stage in ('signals', 'milestone') and d == 'issue6') or (
                stage == 'offload' and d == 'matched'
            ):
                continue
            for level in args.levels:
                run(args, d, stage, level)


if __name__ == '__main__':
    main()
