"""Mirror all live forward state before a grouped routed-expert kernel."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace

from .config import Config, ReplicaRestart
from .core import Allocation, Event, Graph
from .rank_layout import RankLayout
from .replica_transfers import ReplicaTransfers


def validate_expert_replay(config, groups, domains, training_steps):
    """Placement and schedule prerequisites, also checkable before building a DAG."""
    execution = config.execution
    if execution.pp != 1 or config.workload.gradient_accumulation != 1 or training_steps != 1:
        raise ValueError('expert_replay requires a single pretraining step with PP=1 and gradient_accumulation=1')
    if execution.ep < 2 or groups.get('expert_tp') != 1:
        raise ValueError('expert_replay requires independent grouped MoE with EP>1 and expert_tp=1')
    if execution.fsdp != 1 or any(domains.get(family, {}).get('degree', 1) > 1 for family in ('dense', 'expert')):
        raise ValueError('expert_replay requires unsharded resident state for the expert computation')
    if (execution.prefetch or execution.prefetch_layers or execution.features.activation_checkpointing
            or execution.features.optimizer_offload):
        raise ValueError('expert_replay cannot combine with prefetch, activation checkpointing or optimizer offload')


def _routed_layers(config, graph):
    validate_expert_replay(config, graph.metadata.get('parallel_groups', {}),
                           graph.metadata.get('fsdp_domains', {}), graph.metadata.get('training_steps'))
    layers = defaultdict(dict)
    for event in graph.events:
        meta = event.metadata
        if meta.get('replica_stage') in ('expert_kernel', 'expert_mirror'):
            raise ValueError('expert_replay is already installed')
        if meta.get('phase') != 'forward' or meta.get('model_kernel_part') != 'routed':
            continue
        rank = event.slots[0].partition('.')[0] if event.slots else ''
        layer = meta['layer']
        if (meta.get('kernel') != 'moe_routed' or event.slots != (rank + '.compute_stream',)
                or any(not key.startswith(rank + '.') for key in event.work)
                or not event.allocs or event.releases or rank in layers[layer]
                or any(a.category != 'activation' or a.pool != rank + '.hbm' for a in event.allocs)):
            raise ValueError(f'expert_replay requires one intact routed kernel with saved activations: {event.id}')
        layers[layer][rank] = event
    expected = {f'npu{i}' for i in range(config.hardware.npu_count)}
    moe_layers = {i for i, kind in enumerate(config.model.architecture.ffn_by_layer) if kind == 'MoE'}
    if not layers or layers.keys() != moe_layers or any(expected != kernels.keys() for kernels in layers.values()):
        raise ValueError('expert_replay needs a forward routed kernel for every participating NPU in each MoE layer')
    return layers


def protect_experts(config: Config, graph: Graph, peers: ReplicaTransfers) -> Graph:
    """Protect the current dispatch inputs and earlier activations, excluding persistent state.

    A layer's snapshot is taken after every dispatch completes. Walk their
    ancestors once across layers, independent of the storage order of events.
    Never count the target kernel's new outputs.
    """
    layers = _routed_layers(config, graph)
    policy = config.workload.training.pretrain.reliability.policy
    selected = set()
    for action in policy.actions.values():
        if not isinstance(action, ReplicaRestart) or not action.expert_replay:
            continue
        selected.update(action.expert_layers if action.expert_layers is not None else layers)
    if selected - layers.keys():
        raise ValueError(f'expert_layers contains unprotected or non-MoE layers: {sorted(selected - layers.keys())}')
    if selected:
        layers = {i: layers[i] for i in selected}
    mesh = RankLayout.resolve(config.execution.model_dump(), config.hardware.npu_count)
    partition = {rank: i for d in range(mesh.dp) for ranks in mesh.groups(d, 0)['ep']
                 for i, rank in enumerate(ranks)}
    donors = {}
    for target in range(config.hardware.npu_count):
        plan = peers.plan(target, set())
        if not plan or 'expert' not in plan[1]:
            raise ValueError(f'expert_replay needs a matching live expert replica for npu{target}')
        donors[f'npu{target}'] = f"npu{plan[1]['expert']}"

    by_id = {e.id: e for e in graph.events}
    allocations = {a.id: a for e in graph.events for a in e.allocs if a.pool.endswith('.hbm')}
    visited, live, inputs = set(), Counter(), Counter()
    before, after, changed, joins = {}, {}, {}, {}
    resources = graph.resources.copy()
    for layer, kernels in sorted(layers.items()):
        deps = tuple(dict.fromkeys(key for e in kernels.values() for key in e.deps))
        pending = list(deps)
        while pending:
            key = pending.pop()
            if key in visited:
                continue
            visited.add(key)
            event = by_id[key]
            pending.extend(event.deps)
            for ids, sign in (((a.id for a in event.allocs), 1), (event.releases, -1)):
                for aid in ids:
                    a = allocations.get(aid)
                    if a is None:
                        continue
                    live[a.pool] += sign * a.size_bytes
                    if a.category == 'expert_buffer':
                        inputs[a.pool, a.metadata['layer']] += sign * a.size_bytes

        prefix = f'expert_replay.l{layer}'
        dispatch_done = Event(prefix + '.dispatch_done', deps)
        # Two joins avoid N² dependency edges on a many-rank layer.
        ready_id = prefix + '.mirrors_done'
        mirrors = []
        for rank, kernel in kernels.items():
            pool, donor = rank + '.hbm', donors[rank]
            size, expert_input = live[pool], inputs[pool, layer]
            if not 0 < expert_input <= size or kernel.id in visited:
                raise ValueError(f'expert_replay cannot identify a safe dispatch boundary for {kernel.id}')
            common = dict(rank=rank, donor=donor, layer=layer, mirror_bytes=size, expert_input_bytes=expert_input,
                          expert_partition=partition[rank], expert_count=config.model.num_experts // mesh.ep)
            mirror = peers.topology.transfer(f'{prefix}.mirror.{rank}', rank, donor, size, (dispatch_done.id,),
                metadata=dict(common, replica_stage='expert_mirror', phase='forward', component='MoE'))
            if not set(mirror.metadata['domains']) <= {'SU', 'SO'}:
                raise ValueError('expert_replay needs a direct device fabric path to the expert replica')
            for key in mirror.work:
                if key not in resources:
                    resources[key] = replace(peers.topology.resources[key])
            mirror.allocs = (Allocation(mirror.id + '.buffer', donor + '.hbm', size, 'expert_mirror',
                                        metadata=dict(common, state='expert_mirror')),)
            mirrors.append(mirror)
            changed[kernel.id] = replace(kernel, deps=(ready_id,),
                                         metadata={**kernel.metadata, **common, 'replica_stage': 'expert_kernel'})

        ready = Event(ready_id, tuple(m.id for m in mirrors))
        kernel_ids = tuple(e.id for e in kernels.values())
        commit = Event(prefix + '.commit', kernel_ids, releases=tuple(m.allocs[0].id for m in mirrors),
                       metadata={'replica_stage': 'expert_commit', 'layer': layer})
        before[kernel_ids[0]] = [dispatch_done, *mirrors, ready]
        after[kernel_ids[-1]] = commit
        joins.update(dict.fromkeys(kernel_ids, commit.id))

    events = []
    for event in graph.events:
        events.extend(before.get(event.id, ()))
        current = changed.get(event.id, event)
        if any(dep in joins for dep in current.deps):
            current = replace(current, deps=tuple(dict.fromkeys(joins.get(dep, dep) for dep in current.deps)))
        events.append(current)
        if event.id in after:
            events.append(after[event.id])
    return replace(graph, events=events, resources=resources)
