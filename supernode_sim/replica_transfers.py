"""Recover a physical NPU's persistent training state from matching live shards."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from math import ceil, isclose

from .components import parameter_inventory
from .config import Config
from .core import DTYPE_BYTES, Graph
from .rank_layout import RankLayout, independent_groups
from .recovery_transfers import _SNAPSHOT_STATES
from .topology import Topology


_WEIGHT_STATES = {'weight', 'weights', 'quantization_metadata', 'extra_weight_copy'}


def _replica_groups(config, graph):
    """Only corresponding shard lanes within the same parameter family can donate."""
    execution = config.execution.model_dump()
    groups = {}
    if config.execution.fsdp_domain is not None:
        # The compiled domain incorporates PP, TP, EP and explicit rank orders.
        # Peers in shard_groups hold *different* slices, not replicas.
        for family in ('dense', 'expert'):
            for stage in graph.metadata['fsdp_domains'][family]['stages']:
                for group in stage['replica_groups']:
                    members = tuple(int(rank[3:]) for rank in group)
                    for rank in members:
                        groups[rank, family] = members
        return groups

    mesh = RankLayout.resolve(execution, config.hardware.npu_count)
    copies = defaultdict(list)
    independent = independent_groups(execution)
    for d in range(mesh.dp):
        for stage in range(mesh.pp):
            ranks = mesh.ranks(d, stage)
            lane = d % execution['fsdp']
            for i, rank in enumerate(ranks):
                # Legacy layouts combine router and expert allocations. Keep
                # identical pre-shard coordinates across outer DP replicas.
                copies['dense', stage, lane, i % mesh.tp if independent else i].append(int(rank[3:]))
            for i, index in enumerate(mesh.expert_order):
                copies['expert', stage, lane, i % (mesh.ep * mesh.expert_tp)].append(int(ranks[index][3:]))
    for (family, *_), members in copies.items():
        for rank in members:
            groups[rank, family] = members
    return groups


def _families(allocation, state, tensors, execution):
    """Split legacy mixed MoE allocations. For FSDP use actual owned sizes, including tails."""
    meta = allocation.metadata
    shard = meta.get('shard', {})
    names = tuple(meta.get('tensor_members', ()))
    if meta.get('state') == 'fsdp_flat_padding':
        # structured.initial names padding after the final tensor in the flat bucket.
        name = meta['tensor_name'].removeprefix(f"fsdp_pad.{meta['owner_rank']}.").removesuffix('.' + state)
        names = (name,)
    family = shard.get('fsdp_family')
    if family is None and 'group' in shard:
        family = 'expert' if shard['group'] == 'expert' else 'dense'
    if family is not None or not names:
        return [(family or 'dense', names, allocation.size_bytes)]
    routed = tuple(name for name in names if tensors[name].ep_shard)
    if not routed or len(routed) == len(names):
        return [('expert' if routed else 'dense', names, allocation.size_bytes)]

    # Scalar FSDP divides the resident elements evenly, but quantization
    # metadata is rounded independently for each tensor.
    totals = Counter()
    for name in names:
        tensor = tensors[name]
        elements = tensor.local_elements(execution.tp, execution.ep, execution.fsdp)
        if state == 'quantization_metadata':
            size = ceil(elements / execution.features.weight_scale_block) * execution.features.scale_bytes
        else:
            size = elements * DTYPE_BYTES[allocation.dtype]
        totals['expert' if tensor.ep_shard else 'dense'] += size
    if not isclose(sum(totals.values()), allocation.size_bytes):
        raise ValueError('Cannot resolve the physical sizes of mixed MoE state')
    return [('dense', tuple(n for n in names if not tensors[n].ep_shard), totals['dense']),
            ('expert', routed, totals['expert'])]


class ReplicaTransfers:
    """Plan simultaneous peer-to-peer copies from live replicas at one committed generation."""

    def __init__(self, config: Config, graph: Graph):
        if config.execution.features.optimizer_offload:
            raise ValueError('Peer recovery requires optimizer state resident in NPU HBM')
        self._groups = _replica_groups(config, graph)
        self.topology = Topology(config.hardware.model_dump(), config.execution.precision.model_dump())
        self._state = defaultdict(Counter)
        tensors = {t.name: t for t in parameter_inventory(config.model.model_dump())}
        for allocation in graph.initial_allocations:
            rank, _, pool = allocation.pool.partition('.')
            if not rank.startswith('npu') or pool != 'hbm' or not allocation.size_bytes:
                continue
            meta = allocation.metadata
            state = meta.get('padding_for', meta.get('state', allocation.category))
            if state not in _SNAPSHOT_STATES:
                continue
            for family, names, size in _families(allocation, state, tensors, config.execution):
                signature = (state, allocation.dtype, meta.get('layer'), meta.get('component'), names,
                             meta.get('shard', {}).get('fsdp_index'), allocation.category)
                self._state[int(rank[3:]), family][signature] += size

    def plan(self, target: int, unavailable: set[int]) -> tuple[Graph, dict[str, int]] | None:
        """Return no partial plan if even one required family lacks a reachable source."""
        topo = self.topology
        if type(target) is not int or not 0 <= target < topo.npu_count:
            raise ValueError('Invalid physical NPU target for peer recovery')
        graph, donors = Graph(), {}
        dst = f'npu{target}'
        blocked = {f'npu{rank}' for rank in unavailable if rank != target}

        def locality(rank):
            return (topo.host_for(rank) != topo.host_for(target),
                    rank // topo.su_size != target // topo.su_size, rank)

        for family in ('dense', 'expert'):
            state = self._state.get((target, family))
            if not state:
                continue
            total = sum(state.values())
            weights = sum(n for key, n in state.items() if key[0] in _WEIGHT_STATES)
            for rank in sorted(self._groups.get((target, family), ()), key=locality):
                if rank == target or rank in unavailable or self._state.get((rank, family)) != state:
                    continue
                try:
                    event = topo.transfer(f'replica.{family}.{dst}', f'npu{rank}', dst, total,
                        metadata=dict(replica_stage='state_copy', state_family=family, weight_bytes=weights,
                                      optimizer_bytes=total - weights, rank=dst))
                except ValueError as exc:
                    if not str(exc).startswith('No directed '):
                        raise
                    continue
                if not set(event.metadata['domains']) <= {'SU', 'SO'}:
                    continue
                if any(topo.links[edge]['dst'] in blocked for edge in event.metadata['path']):
                    continue
                donors[family] = rank
                graph.events.append(event)
                for key in event.work:
                    if key not in graph.resources:
                        graph.resources[key] = replace(topo.resources[key])
                break
            else:
                return None
        return (graph, donors) if donors else None
