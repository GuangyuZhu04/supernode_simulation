"""Remap a failed forward expert partition to a replica holding its mirrored input."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from math import inf

from .core import Allocation, Event


def replay_graph(graph, kernel_id, plan, peers, cut, detected, linked, cause):
    """Recalculate one partition. Resume at the same slot only after all state is valid."""
    copies, donors = plan
    kernel = next(e for e in graph.events if e.id == kernel_id)
    rank = kernel.metadata['rank']
    donor = kernel.metadata['donor']
    if donor != f"npu{donors['expert']}":
        raise ValueError('Expert replica does not hold the protected dispatch input')
    layer = kernel.metadata['layer']
    base = f'{kernel.id}.recovery{cause}'
    common = dict(rank=rank, donor=donor, layer=layer, replica_incident=cause,
                  expert_partition=kernel.metadata['expert_partition'], expert_count=kernel.metadata['expert_count'])
    # The original allocations reserve destinations for restored tensors. No
    # data on the failed device is used as an input to the recovery branch.
    aborted = replace(kernel, metadata={**kernel.metadata, **common, 'replica_stage': 'expert_aborted'})
    notice = Event(base + '.detect', (kernel_id,), startup_s=detected - cut,
                   metadata=dict(common, replica_stage='detect'))
    ready = Event(base + '.ready', (notice.id,), startup_s=linked - detected,
                  metadata=dict(common, replica_stage='restart'))
    activation = sum(a.size_bytes for a in kernel.allocs)
    saved = Allocation(base + '.saved', donor + '.hbm', activation, 'recomputed_activation')
    work = {donor + key[len(rank):]: amount for key, amount in kernel.work.items()}
    if not work.keys() <= graph.resources.keys():
        raise ValueError('Expert replica lacks a required kernel resource')
    recompute = replace(kernel, id=base + '.compute', deps=(notice.id,), work=work,
                        slots=(donor + '.compute_stream',), allocs=(saved,), releases=(),
                        metadata={**kernel.metadata, **common, 'replica_stage': 'expert_recompute'})

    # The mirrored expert buffer is reused for the output. Copy back both
    # the pre-dispatch activations and the new saved tensors for backward.
    size = kernel.metadata['mirror_bytes'] + activation
    output = peers.topology.transfer(base + '.return', donor, rank, size, (recompute.id, ready.id),
                                     metadata=dict(common, replica_stage='expert_return'))
    output.releases = (saved.id,)
    state = [replace(e, id=base + '.' + e.id, deps=(ready.id,),
                     metadata=dict(e.metadata, replica_incident=cause, donor=e.metadata['src'], layer=layer))
             for e in copies.events]
    join = Event(base + '.rejoin', (output.id, *(e.id for e in state)), metadata=dict(common, replica_stage='rejoin'))
    events = []
    for event in graph.events:
        if event.id == kernel_id:
            events.extend((aborted, notice, ready, recompute, *state, output, join))
        elif kernel_id in event.deps:
            events.append(replace(event, deps=tuple(join.id if d == kernel_id else d for d in event.deps)))
        else:
            events.append(event)
    aborts = dict(graph.metadata.get('recovery_abort_times', {}))
    aborts[kernel_id] = cut
    resources = {**copies.resources, **graph.resources}
    return replace(graph, events=events, resources=resources, metadata=dict(graph.metadata, recovery_abort_times=aborts))


class ReplicaWork:
    """Observed traffic, with a separate counter for the net cost on retained steps."""

    def __init__(self, keys):
        self.counters = dict.fromkeys(('mirror_bytes', 'dense_state_bytes', 'expert_state_bytes',
                                       'weight_bytes', 'optimizer_bytes', 'context_return_bytes',
                                       'aborted_flops', 'replayed_flops'), 0.)
        self.delta = dict.fromkeys(keys, 0.)
        self.kernels = {}
        self.first_update = inf
        self._buffers = set()
        self.peak = 0.
        self.milestones = defaultdict(dict)
        self._copies = defaultdict(list)

    def record(self, event, row, work):
        meta = row['metadata']
        if meta.get('phase') in ('optimizer', 'weight_refresh'):
            self.first_update = min(self.first_update, row['start_s'])
        stage = meta.get('replica_stage')
        if not stage:
            return {}
        stats = self.counters
        cause = meta.get('replica_incident')
        payload = work['network_payload_bytes']
        segment = {k: meta.get(k) for k in ('rank', 'layer', 'donor', 'state_family', 'expert_input_bytes',
                                            'expert_partition', 'expert_count')}
        if stage in ('expert_kernel', 'expert_aborted', 'expert_recompute'):
            segment['execution_rank'] = event.slots[0].split('.')[0]
        segment['replica_stage'] = stage
        if cause:
            segment['incident'] = cause
        if stage == 'expert_mirror':
            stats['mirror_bytes'] += payload
            self._buffers.update(a.id for a in event.allocs)
            segment['incident'] = None
        elif stage == 'expert_kernel':
            self.kernels[meta['rank'], event.id] = (row['start_s'], row['end_s'], meta['donor'])
        elif stage == 'expert_aborted':
            stats['aborted_flops'] += work['npu_flops']
        elif stage == 'expert_recompute':
            stats['replayed_flops'] += work['npu_flops']
            self.milestones[cause]['expert_started_at_s'] = row['start_s']
        elif stage == 'expert_return':
            stats['context_return_bytes'] += payload
        elif stage == 'state_copy':
            segment['donor'] = meta['src']
            stats[meta['state_family'] + '_state_bytes'] += payload
            for key in ('weight_bytes', 'optimizer_bytes'):
                segment[key] = meta[key] * row.get('progress', 1.)
                stats[key] += segment[key]
            if cause and not row.get('interrupted'):
                self._copies[cause].append(row['end_s'])
        if not row.get('interrupted') and cause:
            if stage == 'expert_recompute':
                self.milestones[cause]['expert_done_at_s'] = row['end_s']
            if stage == 'rejoin':
                self.milestones[cause]['rejoined_at_s'] = row['end_s']
        if stage in ('expert_aborted', 'state_copy', 'expert_return'):
            for key in self.delta:
                self.delta[key] += work[key]
        return segment

    def finish(self, graph, result):
        if self._buffers:
            live = defaultdict(float)
            for change in result['memory_log']:
                if change['allocation_id'] in self._buffers:
                    pool = change['pool']
                    live[pool] += change['bytes'] * (1 if change['action'] == 'allocate' else -1)
                    self.peak = max(self.peak, live[pool])
            self._buffers.clear()
        if self._copies:
            expected = defaultdict(int)
            for event in graph.events:
                if event.metadata.get('replica_stage') == 'state_copy':
                    expected[event.metadata.get('replica_incident')] += 1
            for cause, times in self._copies.items():
                if len(times) == expected[cause]:
                    self.milestones[cause]['state_loaded_at_s'] = max(times)

    def add(self, other, count, retained):
        if not other or not count:
            return
        for key in self.counters:
            self.counters[key] += count * other.counters[key]
        self.peak = max(self.peak, other.peak)
        if retained:
            for key in self.delta:
                self.delta[key] += count * other.delta[key]

    def summary(self, model, restarts, fallbacks, replays):
        return dict(self.counters, unprotected_step_s=model.before_mirroring_s,
                    protected_step_s=model.healthy.duration,
                    mirror_bytes_per_step=model.healthy.replica.counters['mirror_bytes'],
                    peak_mirror_bytes_per_rank=self.peak, peer_restarts=restarts, host_fallbacks=fallbacks,
                    expert_replays=replays, retained_work_delta=self.delta)
