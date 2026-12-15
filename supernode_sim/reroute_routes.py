"""Validate explicit backup paths and compile full-sized transfer templates."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from .config import Config
from .core import Event, Graph
from .topology import Topology


def alternate_transfers(config: Config, graph: Graph) -> dict[str, dict[str, Event]]:
    """Keep the training DAG and its cached primary routes unchanged.

    Each affected send has exactly one failover policy. Backup paths may share
    capacity but cannot themselves require a second failover policy.
    """
    task = config.workload.training
    campaign = task and task.pretrain and task.pretrain.reliability
    faults = {name: f for name, f in campaign.faults.items() if f.reroute} if campaign else {}
    if not faults:
        return {}
    if config.hardware.topology != 'explicit':
        raise ValueError('Link reroute requires hardware.topology: explicit')

    hardware = config.hardware.model_dump()
    precision = config.execution.precision.model_dump()
    primary = Topology(hardware, precision)
    fabric = {edge['resource'] for edge in primary.links.values() if edge['domain'] in ('SU', 'SO')}
    endpoints = {f'npu{i}' for i in range(config.hardware.npu_count)}
    owner = {}
    for name, fault in faults.items():
        for key in fault.resources:
            if key not in fabric:
                raise ValueError(f'{name}: reroute requires a physical SU/SO link resource: {key}')
            if key in owner:
                raise ValueError(f'{name} and {owner[key]}: overlapping reroute policies on {key}')
            owner[key] = name

    affected = defaultdict(list)
    used = set()
    for event in graph.events:
        hit = {key for key, size in event.work.items() if size and key in owner}
        if not hit:
            continue
        names = {owner[key] for key in hit}
        if len(names) != 1:
            raise ValueError(f'{event.id}: overlapping reroute policies {sorted(names)}')
        affected[names.pop()].append(event)
        used.update(hit)
    if missing := owner.keys() - used:
        raise ValueError(f'No training transfer uses reroute resources {sorted(missing)}')

    result = {}
    for name, fault in faults.items():
        routes = fault.reroute.routes
        # Topology caches paths by endpoint pair, so use an independent instance
        # per policy and let path() check edge continuity, fabric and destination.
        backup = Topology({**hardware, 'routes': {**hardware['routes'], **routes}}, precision)
        replacements = {}
        pairs = set()
        for event in affected[name]:
            meta = event.metadata
            src, dst = meta.get('src'), meta.get('dst')
            size = meta.get('payload_bytes', 0)
            if (meta.get('type') != 'transfer' or src not in endpoints or dst not in endpoints
                    or src == dst or size <= 0):
                raise ValueError(f'{event.id}: reroute requires a nonempty NPU-to-NPU transfer')
            pair = f'{src}->{dst}'
            if pair not in routes:
                raise ValueError(f'{name}: missing reroute path for {pair}')
            pairs.add(pair)
            # Never drop unrelated work or a separate latency charge when
            # substituting the physical transport of a fused operation.
            original = primary.transfer(event.id, src, dst, size)
            if (event.work != original.work or event.startup_s != original.startup_s
                    or meta.get('path') != original.metadata['path']):
                raise ValueError(f'{event.id}: reroute requires an unmodified transport event')
            alternate = backup.transfer(event.id, src, dst, size, metadata=meta)
            nodes = [src] + [backup.links[edge]['dst'] for edge in alternate.metadata['path']]
            if len(set(nodes)) != len(nodes):
                raise ValueError(f'{name}: cyclic reroute path for {pair}')
            domains = original.metadata['domains']
            if domains not in (['SU'], ['SO']) or alternate.metadata['domains'] != domains:
                raise ValueError(f'{name}: reroute must stay on the original SU or SO fabric for {pair}')
            if unavailable := owner.keys() & alternate.work.keys():
                raise ValueError(f'{name}: backup for {pair} traverses reroute resources {sorted(unavailable)}')
            if unknown := alternate.work.keys() - graph.resources.keys():
                raise ValueError(f'{name}: missing reroute graph resources {sorted(unknown)}')
            replacements[event.id] = replace(event, work=alternate.work, startup_s=alternate.startup_s,
                                             metadata=alternate.metadata)
        if unmatched := routes.keys() - pairs:
            raise ValueError(f'{name}: unused reroute endpoint pairs {sorted(unmatched)}')
        result[name] = replacements
    return result
