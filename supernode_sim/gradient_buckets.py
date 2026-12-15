"""Protect flat data-parallel gradient AllReduce inputs on the training graph."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from .core import Allocation, Event, Graph


def _ring(name, sends):
    """Validate the complete ring before deriving each rank's original input size."""
    meta = sends[0].metadata
    ranks = meta['communicator']
    n = len(ranks)
    payload = meta['payload_bytes']
    rounds = defaultdict(list)
    for event in sends:
        m = event.metadata
        if m['communicator'] != ranks or m['payload_bytes'] != payload or m['layer'] != meta['layer']:
            raise ValueError(f'Inconsistent gradient bucket {name}')
        rounds[m['collective_phase'], m['round']].append(event)
    if n < 2 or payload <= 0 or len(rounds) != 2 * (n - 1):
        raise ValueError(f'Incomplete gradient bucket {name}')
    peers = set(zip(ranks, ranks[1:] + ranks[:1]))
    previous = None
    for phase in ('reduce_scatter', 'all_gather'):
        for step in range(n - 1):
            group = rounds[phase, step]
            if len(group) != n or {(e.metadata['src'], e.metadata['dst']) for e in group} != peers:
                raise ValueError(f'Incomplete gradient bucket {name}, {phase} round {step}')
            if previous is None:
                first = group
                previous = group[0].deps
            if any(e.deps != previous for e in group):
                raise ValueError(f'Unexpected gradient bucket dependencies in {name}')
            previous = tuple(e.id for e in group)
    return first, previous, n * payload


def protect_buckets(graph: Graph) -> Graph:
    """Snapshot each rank before the first ring round and publish the result once."""
    buckets = defaultdict(list)
    ids = set()
    for event in graph.events:
        ids.add(event.id)
        m = event.metadata
        if 'gradient_bucket' in m:
            raise ValueError('Gradient bucket protection is already installed')
        if (m.get('type') == 'transfer' and m.get('category') == 'data_parallel_gradients'
                and m.get('parallel_axis') == 'dp_replica' and m.get('dp_reduction_scope') == 'flat'
                and m.get('collective') == 'all_reduce' and m.get('algorithm') == 'ring'):
            # Topology.collective appends .<phase>.s<round>.r<sender> to the
            # call ID, which includes task, microbatch, layer and physical group.
            name = event.id.rsplit('.', 3)[0]
            buckets[name].append(event)
    if not buckets:
        raise ValueError('gradient_bucket_retry requires a flat DP gradient AllReduce')

    before, after, updated, publish = {}, {}, {}, {}
    for name, sends in buckets.items():
        if name + '.calibration_timer' in ids:
            raise ValueError(f'gradient_bucket_retry cannot split a matched collective profile for {name}')
        first, terminals, size = _ring(name, sends)
        meta = first[0].metadata
        common = dict(gradient_bucket=name, bucket_generation=0, bucket_bytes=size,
                      communicator=meta['communicator'], layer=meta['layer'])
        snapshots = []
        for rank in common['communicator']:
            eid = f'{name}.snapshot.{rank}'
            pool = rank + '.hbm'
            snapshot = Allocation(eid + '.buffer', pool, size, 'gradient_snapshot', meta.get('buffer_dtype'),
                                  metadata={**common, 'state': 'gradient_snapshot', 'rank': rank})
            snapshots.append(Event(eid, first[0].deps, {pool: 2 * size}, allocs=(snapshot,),
                                   metadata={**common, 'bucket_stage': 'snapshot', 'rank': rank}))
        before[sends[0].id] = snapshots
        ready = tuple(e.id for e in snapshots)
        starts = {e.id for e in first}
        for event in sends:
            updated[event.id] = replace(event, deps=ready if event.id in starts else event.deps,
                                        metadata={**event.metadata, **common, 'bucket_stage': 'reduce'})
        commit = Event(name + '.commit', terminals, releases=tuple(e.allocs[0].id for e in snapshots),
                       metadata={**common, 'bucket_stage': 'commit'})
        after[sends[-1].id] = commit
        publish.update(dict.fromkeys(terminals, commit.id))

    # Add the join only to existing consumers. Independent backward kernels
    # keep their original dependencies and can overlap with the protected call.
    events = []
    for original in graph.events:
        for event in (*before.get(original.id, ()), updated.get(original.id, original)):
            if any(dep in publish for dep in event.deps):
                deps = tuple(dict.fromkeys(publish.get(dep, dep) for dep in event.deps))
                event = replace(event, deps=deps)
            events.append(event)
        if original.id in after:
            events.append(after[original.id])
    return replace(graph, events=events)
