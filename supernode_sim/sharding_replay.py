"""Lower a pinned sharding plan to the simulator's resource and allocation DAG.

One rank represents a balanced, homogeneous mesh. The native training search
is the path for physical PP placement, routed experts and recovery calendars.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import prod

from .core import Allocation, Event, Graph, Resource
from .engine import simulate


@dataclass(slots=True)
class Operation:
    name: str
    phase: str
    inputs: tuple[str, ...]
    output: str | None
    cost: dict


def _operations(spec, plan):
    """Reconstruct the reverse contractions from the actual primal layouts."""
    options = spec.verification
    training = options.mode == 'training'
    if spec.layers * len(spec.blocks) > options.max_events:
        raise ValueError('Layer count × block count exceeds verification.max_events')
    shapes = {spec.input.name: tuple(spec.input.dims)}
    for block in spec.blocks:
        shapes[block.name] = tuple(block.dims)
        if block.weight:
            shapes[block.name + '.weight'] = tuple(block.weight)
    operations, forwards = [], []
    saved = {'input': 'input'}
    previous = 'input'
    useful_flops = 0
    params = 0
    for layer in range(spec.layers):
        values = {spec.input.name: previous}
        for block, detail in zip(spec.blocks, plan['blocks'], strict=True):
            name = f'l{layer}.{block.name}'
            inputs = tuple(values[key] for key in block.inputs)
            op = Operation(name + '.fwd', 'forward', inputs, name, detail)
            operations.append(op)
            forwards.append((block, op))
            if block.retain:
                saved[name] = name
            values[block.name] = name
            params += detail['weight_elements']
            dims = set(block.dims)
            for operand in block.inputs:
                dims.update(shapes[operand])
            factor = (6 if training else 2) if block.op == 'einsum' else 1
            useful_flops += factor * prod(spec.dimensions[d] for d in dims)
        previous = values[spec.blocks[-1].name]
    if not training:
        return operations, useful_flops, params

    # Recompute only discarded values actually read by a derivative. Traverse
    # iteratively to handle long chains and share a recomputation across consumers.
    producers = {op.output: op for _, op in forwards}

    def recover(key):
        stack = [key]
        while stack:
            value = stack.pop()
            if value in saved:
                continue
            original = producers[value]
            missing = [n for n in original.inputs if n not in saved]
            if missing:
                stack.extend([value, *missing])
                continue
            saved[value] = value + '.recomputed'
            operations.append(Operation(value + '.recompute', 'recompute',
                                        tuple(saved[n] for n in original.inputs), saved[value], original.cost))
        return saved[key]

    width = options.gradient_bytes
    seed_bytes = plan['blocks'][-1]['output_bytes'] // spec.activation_bytes * width
    operations.append(Operation('seed', 'backward', (), 'dy', _simple(0, 0, seed_bytes)))
    gradients = {previous: 'dy'}
    for block, original in reversed(forwards):
        dy = gradients.pop(original.output)
        # Keep explicitly retained primal outputs through their backward block.
        dependencies = (dy, original.output) if block.retain else (dy,)
        for j, cost in enumerate(original.cost['derivatives']):
            weight_grad = bool(j and block.weight)
            grad = f'{original.output}.grad{j}'
            use = dependencies
            use_weight = bool(block.weight and not j)
            if block.op == 'einsum' and not use_weight:
                use += (recover(original.inputs[1 - j]),)
            # Weight gradients go directly into their reserved shard buffers.
            operations.append(Operation(grad, 'wgrad' if weight_grad else 'dgrad', use,
                                        None if weight_grad else grad, cost))
            if weight_grad:
                continue
            key = original.inputs[j]
            if key in gradients:
                size = cost['output_bytes']
                merge = grad + '.sum'
                operations.append(Operation(merge, 'grad_sum', (gradients[key], grad), merge,
                                            _simple(size // width, size * 3, size)))
                grad = merge
            gradients[key] = grad
    if params:
        # One gradient read and a read/write pass over weights and optimizer state.
        traffic = params * (2 * (spec.weight_bytes + spec.state_bytes_per_weight) - width)
        operations.append(Operation('optimizer', 'optimizer', (), None,
                                    _simple(params * options.optimizer_flops_per_weight, traffic, 0)))
    return operations, useful_flops, params


def _simple(flops, hbm, size):
    return dict(flops=flops, hbm_bytes=hbm, output_bytes=size, partial_bytes=size, transfers=[])


def build_replay_graph(spec, plan):
    """Pin lifetimes to ordered kernels; only weight gathers may look ahead."""
    options = spec.verification
    ops, useful, params = _operations(spec, plan)
    pool = 'npu0.hbm'
    graph = Graph(memory_caps={pool: spec.capacity_bytes})
    graph.resources[pool] = Resource(pool, spec.hbm_Bps, 'byte/s')
    graph.resources['compute'] = Resource('compute', spec.flops_s, 'FLOP/s', 'compute')
    for name, axis in spec.mesh.items():
        graph.resources['link:' + name] = Resource('link:' + name, axis.bandwidth_Bps, 'byte/s')
    for name, capacity in options.shared_bandwidth_Bps.items():
        graph.resources['shared:' + name] = Resource('shared:' + name, capacity, 'byte/s')

    input_size = plan['blocks'][0]['input_bytes'][0]
    resident = dict(fixed=spec.fixed_bytes, input=input_size, weights=params * spec.weight_bytes,
                    training_state=params * spec.state_bytes_per_weight)
    for name, size in resident.items():
        if size:
            graph.initial_allocations.append(Allocation(name, pool, size, name))
    last = {}
    for i, op in enumerate(ops):
        if op.output:
            last[op.output] = i
        for value in op.inputs:
            if value != 'input':
                last[value] = i
    releases = defaultdict(list)
    for value, index in last.items():
        releases[index].append(value)

    def emit(name, deps, work, op, *, startup=0., allocs=(), free=(), **metadata):
        if len(graph.events) >= options.max_events:
            raise ValueError('Replay exceeds verification.max_events')
        event = Event(name, tuple(dict.fromkeys(deps)), work, startup, allocs=tuple(allocs), releases=tuple(free),
                      metadata=dict(phase=op.phase, operation=op.name, **metadata))
        graph.events.append(event)
        return name

    def transfer(op, index, t, deps, allocs=(), free=()):
        wire = t['wire_bytes']
        demand = {'link:' + t['axis']: wire, pool: 2 * wire}
        group = options.axis_fabric.get(t['axis'])
        if group:
            demand['shared:' + group] = wire
        return emit(f'{op.name}.comm{index}', deps, demand, op, startup=t['startup_s'],
                    allocs=allocs, free=free, kind=t['kind'], axis=t['axis'], wire_bytes=wire,
                    weight=t['weight'], qos_weight=options.weight_priority if t['weight'] else 1.)

    ends = []
    phase_start = 0
    for i, op in enumerate(ops):
        if op.name == 'seed':
            phase_start = i
        cost = op.cost
        before = ends[-1:]
        gathers, reductions = defaultdict(list), []
        for index, transfer_row in enumerate(cost['transfers']):
            operand = transfer_row['operand']
            if operand is None:
                reductions.append((index, transfer_row))
            else:
                gathers[operand].append((index, transfer_row))
        dependencies = list(before)
        free = []
        for operand, steps in gathers.items():
            weight = steps[0][1]['weight']
            start = max(phase_start, i - options.prefetch_distance) if weight else i
            deps = ends[start - 1:start] if start else []
            buffer_id = op.name + f'.gathered{operand}'
            # Reserve the full assembled buffer, including the local contribution.
            size = max(t['payload_bytes'] for _, t in steps)
            buffers = [Allocation(buffer_id, pool, size, 'gathered_weight' if weight else 'gathered_activation')]
            for index, t in steps:
                deps = [transfer(op, index, t, deps, buffers)]
                buffers = []
            dependencies.extend(deps)
            free.append(buffer_id)

        allocs = []
        if op.output:
            category = 'activation' if op.phase in ('forward', 'recompute') else 'activation_gradient'
            allocs.append(Allocation(op.output, pool, cost['output_bytes'], category))
        terminal_free = list(releases[i])
        extra = cost['partial_bytes'] - cost['output_bytes']
        if extra:
            scratch = op.name + '.partial'
            allocs.append(Allocation(scratch, pool, extra, 'partial_sum'))
            terminal_free.append(scratch)
        work = {k: v for k, v in [('compute', cost['flops']), (pool, cost['hbm_bytes'])] if v}
        terminal = emit(op.name + '.kernel', dependencies, work, op, allocs=allocs,
                        free=free if reductions else free + terminal_free, kind='kernel')
        for offset, (index, t) in enumerate(reductions):
            terminal = transfer(op, index, t, [terminal], free=terminal_free if offset == len(reductions)-1 else ())
        ends.append(terminal)
    graph.metadata.update(useful_flops=useful, device_count=prod(a.size for a in spec.mesh.values()))
    if options.weight_priority != 1:
        graph.metadata['training_qos'] = {'weight_priority': options.weight_priority}
    return graph


def _communication(trace):
    """Count wire bytes once and measure overlap by timestamp union on the representative rank."""
    by_role = defaultdict(float)
    totals = dict(weight=0., compute=0., either=0.)
    ends = dict.fromkeys(totals, 0.)
    for event in trace:  # engine traces are sorted by start
        meta = event['metadata']
        if 'wire_bytes' in meta:
            phase = 'backward' if meta['phase'] in ('dgrad', 'wgrad') else 'activation'
            role = 'weight_all_gather' if meta['weight'] else phase + '_' + meta['kind']
            by_role[role] += meta['wire_bytes']
            if not meta['weight']:
                continue
            stream = 'weight'
        else:
            stream = 'compute'
        for key in (stream, 'either'):
            totals[key] += max(0., event['end_s'] - max(ends[key], event['start_s']))
            ends[key] = max(ends[key], event['end_s'])
    overlap = max(0., min(totals['weight'], totals['weight'] + totals['compute'] - totals['either']))
    return dict(wire_bytes_by_role=dict(by_role), weight_gather_s=totals['weight'],
                overlap_with_kernels_s=overlap, outside_kernels_s=totals['weight'] - overlap,
                overlap_fraction=overlap / totals['weight'] if totals['weight'] else None)


def replay_sharding(spec, plan, *, trace=False):
    graph = build_replay_graph(spec, plan)
    sim = simulate(graph, retain_event_payload=trace)
    ok = sim['status'] == 'feasible'
    elapsed = sim['duration_s'] if ok else None
    summary = dict(status=sim['status'], duration_s=elapsed, events=sim['total_events'],
                   peak_hbm_bytes=sim['memory_peaks_bytes'].get('npu0.hbm', 0),
                   peak_by_category=sim['memory_categories_at_peak_bytes'].get('npu0.hbm', {}),
                   diagnostics=sim['diagnostics'])
    if ok:
        # Kernels follow a single ordered stream. Charge the interval since
        # the prior terminal to this phase, so lookahead never adds wall time twice.
        phases, wire = defaultdict(float), defaultdict(float)
        terminals = {}
        for event in sim['trace']:
            meta = event['metadata']
            op = meta['operation']
            terminals[op] = max(terminals.get(op, 0.), event['end_s'])
            if 'wire_bytes' in meta:
                wire[meta['axis']] += meta['wire_bytes']
        prior = 0.
        seen = set()
        for event in graph.events:
            name = event.metadata['operation']
            if name not in seen:
                phases[event.metadata['phase']] += terminals[name] - prior
                prior = terminals[name]
                seen.add(name)
        peak = spec.verification.peak_flops_s
        mfu = graph.metadata['useful_flops'] / (graph.metadata['device_count'] * peak * elapsed) if peak and elapsed else None
        summary.update(phase_s=dict(phases), communication_bytes_by_axis=dict(wire), communication=_communication(sim['trace']),
                       model_mfu=mfu, resource_work=sim['resource_work'])
    if trace:
        summary.update(trace=sim['trace'], memory_log=sim['memory_log'])
    return summary
