"""Build structural PanGu ablations without importing any timing or scoring file."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from supernode_sim.config import read_data
from supernode_sim.fidelity_dag import Compiler, Compute, Graph, Mechanisms
from supernode_sim.fidelity_dag_export import _event_row, write_dag_report
from supernode_sim.fidelity_dag_schedule import DagSchedule
from supernode_sim.fidelity_ports import PortModel
from supernode_sim.training_fidelity import load_fidelity_study
from scripts.pangu_local_work import apply_local
from scripts.pangu_layout_work import apply_layout

STEPS = (
    'base',
    'streams',
    'ranks',
    'moe',
    'fsdp',
    'control',
    'operators',
    'gemm',
    'grouped',
    'layout',
    'phases',
    'panels',
)
INPUTS = {'matched': 'pangu200b-su400-ports', 'issue6': 'issue6-pangu'}
OUT = ROOT / 'outputs' / 'pangu-accuracy-v2'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()


def emit(path, value):
    payload = encode(value)
    path.write_bytes(gzip.compress(payload, mtime=0) if path.suffix == '.gz' else payload)


def stream_plan(g, new):
    """Keep fused EP scheduling separate from submitted external HCCL streams."""
    fifo = sorted({n.stream for n in g.nodes if n.stream not in {'s70', 'ep_in', 'ep_out'}})
    rules = dict(
        source=dict(
            status='assumed',
            description=(
                'Submit local compute and external HCCL in graph order. '
                'Record expert prefetch on the first attention projection launch. '
                'Parallel ranks and local communication streams are structural assumptions.'
            ),
        ),
        fifo_streams=fifo,
        signals=[],
    )
    if not new:
        # Replace the previous *prefetch trigger* (not the weights-to-consumer
        # dependency). AG can start with QKV, it need not wait for QKV to finish.
        index = {node.id: node for node in g.nodes}
        qkv = {}
        for node in g.nodes:
            if node.op in ('MLA QKV', 'MLA QKV 重算'):
                qkv.setdefault((node.phase, node.layer), node)
        for node in g.nodes:
            if node.op == '专家 AG' and index[node.deps[0]].op == 'mHC 与归一化':
                prev = index[node.deps[0]]
                start = qkv[node.phase, prev.layer]
                assert prev.id in start.deps
                node.deps = []
                rules['signals'].append(dict(producer=start.id, at='start', consumer=node.id))
    return rules


def peer_lengths(g, new, offset, *, segments=None):
    """Keep each microbatch's token count, changing only document boundaries."""
    replace = {}
    # No second-rank clocks exist. For the old study circulate the observed
    # *counts* of packed segments one microbatch. In CP8 vary the per-sample
    # split by one segment, keeping total tokens and causal masks consistent.
    used = {n.recipe for n in g.nodes}
    for name, recipe in list(g.recipes.items()):
        if name not in used or not hasattr(recipe, 'parts'):
            continue
        other = recipe.model_copy(deep=True)
        changed = False
        for part in other.parts + (other.refined or []):
            k = part.kernel
            if k.kind != 'flash':
                continue
            length = sum(k.lengths)
            counts = [2, 5, 12, 33]
            pieces = segments or (
                len(k.lengths) - 4 if new else counts[(counts.index(len(k.lengths)) + offset) % 4]
            )
            k.lengths = [(j + 1) * length // pieces - j * length // pieces for j in range(pieces)]
            changed = True
        if changed:
            replace[name] = f'peer{offset}_' + name
            g.recipes[replace[name]] = other
    return replace


def monitored_variants(g, path, rules):
    """Early-load stress case, never a reconstruction of actual remote clocks."""
    with path.open(encoding='utf-8-sig') as f:
        rows = {row['unit']: row for row in csv.DictReader(f)}
    area, tokens = rows['32_dp_groups'], rows['32_ranks']
    if any(row['sampled_steps'] != 'S0-S11' for row in (area, tokens)):
        raise ValueError('Check load monitor scope before using this historical scenario')
    # For fixed total tokens and equal segments, attention work is
    # approximately inversely proportional to the segment count. DP0 is
    # the heavy class. The remaining classes share the residual area.
    ratio = float(area['barrel_efficiency_pct']) / 100
    segments = round(51 * 3 / (4 * ratio - 1))
    average = float(tokens['mean'])
    base = next(g.recipes[n.recipe].parts[0].kernel for n in g.nodes if n.op == 'routed')
    count = sum(base.rows)
    low = round(count * float(tokens['min']) / average)
    high = round(count * float(tokens['max']) / average)
    targets = [low, 3 * count - low - high, high]
    names = {n.recipe for n in g.nodes if n.op == 'routed'}
    variants = []
    for rank, target in zip([4, 8, 12], targets):
        change = peer_lengths(g, True, rank, segments=segments)
        for name in sorted(names):
            rec = g.recipes[name].model_copy(deep=True)
            (part,) = rec.parts
            if part.kernel.kind != 'megamoe' or sum(part.kernel.rows) != count:
                raise ValueError('Unexpected routed expert row geometry')
            width = len(part.kernel.rows)
            part.kernel.rows = [target * (i + 1) // width - target * i // width for i in range(width)]
            change[name] = f'ep{rank}_{name}'
            g.recipes[change[name]] = rec
        variants.append(dict(rank=rank, replace=change))
    rules['ranks'].update(mask=12, variants=variants)
    rules['source']['description'] = (
        f'Issue 6 S0-S11 stress only. Four synthetic DP classes with 51/{segments} segments and '
        f'local routed counts {[count, *targets]}. Conserves grouped rows. Keeps external and fused '
        'transfer templates fixed. No direct timing observations or physical rank reconstruction.'
    )


def stagger(g, new, rules, packing='cycle'):
    """Project DP classes onto a regular binary mesh. No peer clocks."""
    if new and packing != 'cycle':
        raise ValueError('Additional packing variants require the CP4 segment histogram')
    mask = 4 if new else 96 if packing == 'four' else 32
    sync = (
        [
            'dense_ag',
            'dense_rs',
            'route_count_ar',
            'ep_stat_ar',
            'update_ag',
            'muon_broadcast',
            'bias_ar',
            'norm_ar',
            'vision_tp_ar',
        ]
        if new
        else [
            '专家 AG',
            '专家 RS',
            '稠密副本 AR',
            '视觉梯度 AR',
            '视觉权重广播',
            '稠密副本广播',
            '未分片梯度 AR',
        ]
    )
    offsets = [1, 2, 3] if packing == 'four' else [3] if packing == 'reverse' else [1]
    variants = [
        dict(rank=(4 if new else 32) * (i + 1), replace=peer_lengths(g, new, shift))
        for i, shift in enumerate(offsets)
    ]
    if packing == 'four':
        sync += ['表权重 AG', '表梯度 RS']
    rules['ranks'] = dict(mask=mask, sync_ops=sync, variants=variants)
    rules['source']['description'] += (
        ' Synthetic DP peer classes. CP4 rotates the observed per-microbatch segment counts, '
        'CP8 uses four fewer segments at unchanged tokens. No peer clocks are known.'
    )


def fsdp_hooks(g, new, rules, *, distance=1, early=True):
    """Replace inferred lookahead triggers by explicit unit boundaries.

    Keep graph data edges, the microbatch drain, and the CP8 configuration
    with forward prefetch disabled. Gradients of the experts are available
    at the end of fused dX/dW, before the router's own backward completes.
    """
    phases = defaultdict(list)
    for node in g.nodes:
        if node.phase[0] in 'FB':
            phases[node.phase].append(node)
    dq = 'dense_ag' if new else '稠密 AG'
    rules.update(prefetch=[], reductions=[])
    by_id = {n.id: n for n in g.nodes}
    for phase, nodes in phases.items():
        ag = [i for i, n in enumerate(nodes) if n.op == dq]
        units = []
        for i, j in zip(ag, ag[1:] + [len(nodes)]):
            gather = nodes[i]
            block = nodes[i + 1 : j]
            work = [
                n
                for n in block
                if hasattr(g.recipes[n.recipe], 'parts') or getattr(g.recipes[n.recipe], 'fused', False)
            ]
            (consumer,) = [n for n in block if gather.id in n.deps]
            units.append(dict(gather=gather.id, consume=consumer.id, release=work[-1].id))
            if units[0]['gather'] != gather.id and not new:
                # These edges were constructed solely by the previous
                # two-unit lookahead heuristic. Never strip a data consumer.
                gather.deps = []
        depth = (0 if phase[0] == 'F' else 2) if new else distance
        rules['prefetch'].append(
            dict(
                name=phase + '.dense',
                distance=depth,
                slots=depth + 1,
                begin_after=nodes[ag[0]].deps,
                units=units,
            )
        )
        if not phase.startswith('B'):
            continue
        if new:
            for op in ('dense_rs', 'expert_rs'):
                units = [dict(reduce=n.id) for n in nodes if n.op == op]
                rules['reductions'].append(dict(name=phase + '.' + op, units=units))
            continue
        queues = defaultdict(list)
        # The input graph already drains table gradients at the end of each
        # microbatch. Replace only depth-two RS hook edges for text layers.
        for i, n in enumerate(nodes):
            if n.layer < 0:
                continue
            if n.stream == 's61':
                n.ordered_after = [d for d in n.ordered_after if by_id[d].op not in ('稠密 RS', '专家 RS')]
            if n.op not in ('稠密 RS', '专家 RS'):
                continue
            n.ordered_after = []
            continuation = next((x.id for x in nodes[i + 1 :] if x.stream == 's61'), None)
            unit = dict(reduce=n.id, continuation=continuation)
            if n.op == '专家 RS' and early:
                prior = by_id[n.deps[0]]
                assert prior.op == 'Router 统计与 TopK'
                core = by_id[prior.deps[0]]
                assert core.op == 'Router' and all(by_id[d].op == 'EP Dispatch 反传' for d in core.deps)
                # Both RS buckets wait for all EP chunks. The second is
                # submitted by the next post-hook, after the router dW.
                n.deps = list(core.deps)
                unit['ready'] = [core.deps[-1], core.id]
            key = n.op if phase == 'B4' else 'text'
            queues[key].append(unit)
        for key, units in queues.items():
            rules['reductions'].append(dict(name=f'{phase}.{key}', units=units, depth=2))
    if not new:
        # The original builder emitted every replica AR at the end of the
        # list. Interleave them at the depth-two hook on the shared s47
        # stream, not after all of the expert gathers in B4.
        replica = [n for n in g.nodes if n.op == '稠密副本 AR']
        reductions = [n for n in g.nodes if n.op == '稠密 RS' and n.phase in ('F4', 'B4')]
        assert len(replica) == len(reductions)
        after = defaultdict(list)
        for i, (a, rs) in enumerate(zip(replica, reductions)):
            assert rs.id in a.deps
            trigger = reductions[min(i + 2, len(reductions) - 1)]
            a.deps = [rs.id]
            rules['signals'].append(dict(producer=trigger.id, consumer=a.id, at='start'))
            after[trigger.id].append(a)
        g.nodes = [x for n in g.nodes if n.op != '稠密副本 AR' for x in (n, *after[n.id])]


def command_model(cycles):
    # Example uncached small-group setup. 1 GHz / 2048 cycles is a scenario
    # assumption, not a measured AICPU throughput or a per-operator residual.
    # Four peer requests model post, acknowledge, record and wait. Large
    # AR and broadcast use two descriptors per protocol round instead.
    return dict(
        clock_hz=1e9,
        engines=2,
        cycles_per_command=cycles,
        rules=[
            dict(kinds=['allreduce'], max_bytes=65536, per_call=4, per_peer_batch=4, per_round=1),
            dict(kinds=['allreduce'], min_bytes=65537, per_call=4, per_round=2),
            dict(kinds=['broadcast'], per_call=4, per_round=2),
            dict(kinds=['alltoallv'], per_call=2, per_peer_batch=2),
            dict(kinds=['allgather', 'reducescatter', 'p2p'], per_call=2),
        ],
    )


def split_mhc(graph, new, rules):
    """Place the two residual branches at their actual operator boundaries.

    The original representative graph lumped two pre and two post kernels at
    attention entry, delaying CP and making the RS overlap impossible.
    """
    blocks = defaultdict(list)
    for n in graph.nodes:
        if n.phase[0] in 'FB' and 0 <= n.layer < 40:
            blocks[n.phase, n.layer].append(n)
    before, after = {}, {}
    serial = max(n.id for n in graph.nodes)
    for (phase, layer), nodes in blocks.items():

        def matching(*names):
            return [n for n in nodes if n.op in names]

        (root,) = matching('mHC 与归一化', 'mhc_norm')
        full = graph.recipes[root.recipe].refined
        original = root.recipe

        def section(suffix, parts):
            key = f'{original}_{suffix}'
            graph.recipes[key] = Compute(parts=parts)
            return key

        def piece(suffix, parts, deps):
            nonlocal serial
            serial += 1
            return root.model_copy(
                update=dict(id=serial, recipe=section(suffix, parts), deps=list(deps), ordered_after=[])
            )

        if phase[0] == 'F':
            assert len(full) == 8 and full[3].name == full[7].name == 'mhc.post'
            (proj,) = matching('MLA 输出投影', 'attention_output')
            tail = matching('EP Combine', 'ep_combine', '稠密 FFN', 'dense_ffn')
            root.recipe = section('attention_pre', full[:3])
            after[proj.id] = piece('ffn_pre', full[3:7], [proj.id])
            after[tail[-1].id] = piece('ffn_post', full[7:], [x.id for x in tail])
        else:
            assert len(full) == 15 and full[5].name == full[10].name == 'mhc.post.grad'
            first = matching('专家 Scatter', 'expert_layout', '稠密 FFN 重算', 'dense_ffn')[0]
            before[first.id] = piece('ffn_recompute', full[:6], first.deps)
            first.deps.append(before[first.id].id)
            root.recipe = section('attention_grad', full[6:11])
            tail = matching('MLA QKV', 'qkv_grad')[-1]
            after[tail.id] = piece('residual_grad', full[11:], [tail.id])
            # The first two Q/KV projection buckets may be reduced as soon
            # as dW is ready. The remaining small parameters need pre.grad.
            rs = next(n for n in matching('稠密 RS', 'dense_rs') if tail.id in n.deps)
            rules['signals'].append(
                dict(producer=after[tail.id].id, consumer=rs.id, consumer_bucket=0 if new else 2)
            )
    graph.nodes = [x for n in graph.nodes for x in (before.get(n.id), n, after.get(n.id)) if x]


def prepare(
    folder,
    dataset,
    step,
    *,
    balanced=False,
    prefetch=1,
    late=False,
    cycles=2048,
    tiles='search',
    packing='cycle',
    fabric='striped',
    wgrad='bf16',
):
    base = folder / INPUTS[dataset]
    new = dataset == 'issue6'
    study = read_data(base / 'study.yaml')
    graph = Graph.model_validate_json(gzip.decompress((base / 'graph.json.gz').read_bytes()))
    ports = PortModel.model_validate(read_data(base / 'ports.yaml'))
    ports.keep_intervals = False
    if fabric != 'striped':
        # Fixed installed capacities. Single-rail routes may only inject into
        # one of two equal serializers. This is not a measured wiring map.
        link = 'SO' if fabric == 'single-so' else 'access'
        ports.lanes[link] = 2
        for route in ports.routes.values():
            if route.family in ('ag', 'rs', 'ar'):
                route.tx[link] = [0]
                route.rx[link] = [0]
    idx = STEPS.index(step)
    rules = stream_plan(graph, new) if idx else None
    if idx >= 2 and not balanced:
        if packing == 'monitor':
            if not new:
                raise ValueError('S0-S11 monitor scenario applies only to Issue 6')
            stagger(graph, new, rules)
            monitored_variants(graph, base / 'evidence/imbalance.csv', rules)
        else:
            stagger(graph, new, rules, packing)
    if idx >= 3:
        study['operator_model']['moe']['backward'] = dict(schedule='phased', wgrad_dtype=wgrad)
    if idx >= 4:
        fsdp_hooks(graph, new, rules, distance=prefetch, early=not late)
    if idx >= 5:
        rules['control'] = command_model(cycles)
        apply_local(graph, new, router_only=True)
    if idx >= 6:
        apply_local(graph, new)
    if idx >= 7:
        study['operator_model']['gemm_schedule'] = tiles
    if idx >= 8:
        study['operator_model']['moe']['projection_policy'] = 'grouped'
    if idx >= 9:
        apply_layout(graph, new)
    if idx >= 10:
        split_mhc(graph, new, rules)
    if idx >= 11:
        study['operator_model']['moe']['projection_policy'] = 'dataflow'
        study['operator_model']['moe'].pop('efficiency', None)
    plan = DagSchedule.model_validate(rules) if rules else None
    return (
        load_fidelity_study(study, targets_only=True),
        Graph.model_validate(graph.model_dump()),
        ports,
        plan,
    )


def run(args, step, level):
    start = perf_counter()
    # Snapshot sources before compiling. A concurrent edit should never be
    # attributed to an earlier, already running prediction.
    sources = {
        str(f.relative_to(ROOT)): digest(f)
        for f in [
            Path(__file__).resolve(),
            ROOT / 'scripts' / 'pangu_local_work.py',
            ROOT / 'scripts' / 'pangu_layout_work.py',
            ROOT / 'supernode_sim' / 'mgraph.py',
            ROOT / 'supernode_sim' / 'engine.py',
            ROOT / 'supernode_sim' / 'training_fidelity.py',
            ROOT / 'supernode_sim' / 'tile_pipeline.py',
            *sorted((ROOT / 'supernode_sim').glob('fidelity_*.py')),
        ]
    }
    inputs = {
        name: digest(args.inputs / INPUTS[args.dataset] / name)
        for name in ('graph.json.gz', 'study.yaml', 'ports.yaml')
    }
    if args.packing == 'monitor':
        inputs['evidence/imbalance.csv'] = digest(
            args.inputs / INPUTS[args.dataset] / 'evidence/imbalance.csv'
        )
    s, g, pt, plan = prepare(
        args.inputs,
        args.dataset,
        step,
        balanced=args.balanced,
        prefetch=args.prefetch,
        late=args.late,
        cycles=args.cycles,
        tiles=args.tiles,
        packing=args.packing,
        fabric=args.fabric,
        wgrad=args.wgrad,
    )
    c = Compiler(s, g, level, Mechanisms.detailed(), ports=pt, schedule=plan)
    name = step + ('-balanced' if args.balanced else '')
    if args.prefetch != 1:
        name += f'-depth{args.prefetch}'
    if args.late:
        name += '-late'
    if args.cycles != 2048:
        name += f'-cmd{args.cycles}'
    if args.tiles != 'search':
        name += '-' + args.tiles
    if args.packing != 'cycle':
        name += '-' + args.packing
    if args.fabric != 'striped':
        name += '-' + args.fabric
    if args.wgrad != 'bf16':
        name += '-native-dw'
    dst = args.output / args.dataset / name / f'L{level}'
    dst.mkdir(exist_ok=True, parents=True)
    summary, events = c.run(audit=args.export)
    if args.export:
        write_dag_report(dst / 'dag', [(c, summary, events)])
    # Preserve structural inputs and frozen predictions separately from all scores.
    files = {
        'graph.json.gz': g.model_dump(mode='json', exclude_none=True),
        'study.json': s.model_dump(mode='json', exclude_none=True),
        'ports.json': pt.model_dump(mode='json'),
        'summary.json': summary,
        'events.json.gz': [_event_row(e) for e in events],
        'recipes.json.gz': c.detail,
        'path.json.gz': c.critical_path,
        'arrivals.json.gz': [
            [e['id'], e['rank'], e['cohort'], e['start_s'], e['body_start_s'], e['end_s']]
            for e in c.rank_events
            if 'cohort' in e
        ],
    }
    if plan:
        files['schedule.json'] = plan.model_dump(mode='json', exclude_none=True)
    for file, data in files.items():
        emit(dst / file, data)
    emit(
        dst / 'frozen.json',
        dict(
            dataset=args.dataset,
            step=name,
            level=level,
            inputs=inputs,
            outputs={k: digest(dst / k) for k in files},
            sources=sources,
        ),
    )
    print(
        args.dataset,
        name,
        level,
        {
            k: round(1000 * summary[k], 3)
            for k in ('step_s', 'compute_s', 'exposed_s', 'overlap_s', 'waiting_s', 'global_step_s')
            if k in summary
        },
        round(perf_counter() - start, 2),
        's',
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=ROOT / 'outputs')
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--dataset', choices=INPUTS, default='matched')
    parser.add_argument('--steps', choices=STEPS, nargs='+', default=STEPS)
    parser.add_argument('--levels', type=int, choices=range(5), nargs='+', default=[4])
    parser.add_argument('--export', action='store_true', help='Also emit the full port audit and trace')
    parser.add_argument('--balanced', action='store_true', help='Do not vary peer work')
    parser.add_argument('--prefetch', type=int, default=1, help='CP4 dense unit lookahead')
    parser.add_argument('--late', action='store_true', help='Retain the router post-hook for expert RS')
    parser.add_argument('--cycles', type=int, default=2048, help='Controller cycles per command')
    parser.add_argument('--tiles', choices=['estimate', 'replay', 'search'], default='search')
    parser.add_argument('--packing', choices=['cycle', 'reverse', 'four', 'monitor'], default='cycle')
    parser.add_argument('--fabric', choices=['striped', 'single-so', 'single-access'], default='striped')
    parser.add_argument('--wgrad', choices=['input', 'bf16'], default='bf16')
    args = parser.parse_args()
    if args.balanced and args.packing != 'cycle':
        parser.error('Cannot vary peer workload while holding all ranks balanced')
    for step in args.steps:
        for level in args.levels:
            run(args, step, level)


if __name__ == '__main__':
    main()
