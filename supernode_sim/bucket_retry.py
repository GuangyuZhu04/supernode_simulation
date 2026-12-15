"""Restart a single DP ring from its saved inputs, retaining the rest of the step."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from .core import Event
from .engine import simulate


def _latest_sends(graph, prefix, target):
    """A bucket is open from its first issued send through its last completion."""
    issued = {row['id'] for row in prefix}
    done = {row['id'] for row in prefix if not row.get('interrupted')}
    groups = defaultdict(list)
    for event in graph.events:
        meta = event.metadata
        if meta.get('bucket_stage') in ('reduce', 'retry') and target in meta['communicator']:
            groups[meta['gradient_bucket']].append(event)
    return {name: sends for name, sends in groups.items()
            if any(e.id in issued for e in sends) and any(e.id not in done for e in sends)}


def _retry_event(event, ids, restored, generation):
    # Every attempt owns its own send/receive buffers, while all attempts of
    # the same logical bucket read the original, immutable input snapshot.
    alloc_ids = {a.id: f'{a.id}.retry{generation}' for a in event.allocs}
    allocs = tuple(replace(a, id=alloc_ids[a.id]) for a in event.allocs)
    first = event.metadata['collective_phase'] == 'reduce_scatter' and event.metadata['round'] == 0
    deps = restored if first else tuple(ids[key] for key in event.deps)
    return replace(event, id=ids[event.id], deps=deps, allocs=allocs,
                   releases=tuple(alloc_ids[key] for key in event.releases),
                   metadata=dict(event.metadata, bucket_stage='retry', bucket_generation=generation))


def _rewire_windows(windows, ids, issued, generation, restored):
    """A transport failover can still affect a failed attempt or its successor."""
    updated = []
    for window in windows:
        if not ids.keys() & window.transfers.keys():
            updated.append(window)
            continue
        transfers = dict(window.transfers)
        for eid in ids.keys() & window.transfers.keys():
            event = transfers.pop(eid)
            if eid in issued:
                transfers[eid] = replace(event, metadata=dict(event.metadata, bucket_stage='aborted'))
            transfers[ids[eid]] = _retry_event(event, ids, restored, generation)
        updated.append(replace(window, transfers=transfers))
    return tuple(updated)


def retry_graph(graph, windows, cut, target, delay, *, incident, tolerance):
    """Resolve the actual in-flight group before editing any dependencies."""
    # Translating absolute time back to this step can lose precision. At a
    # tie, accept completions but do not select a send just being admitted.
    prefix = simulate(graph, retain_event_payload=False, stop_at_s=cut + tolerance, reroutes=windows)
    if prefix['status'] not in ('interrupted', 'feasible'):
        raise ValueError(f"Cannot locate gradient bucket at the fault: {prefix['diagnostics']}")
    rows = [row for row in prefix['trace'] if row['start_s'] < cut - tolerance]
    groups = _latest_sends(graph, rows, f'npu{target}')
    if len(groups) != 1:
        return None, 'no_active_bucket' if not groups else 'ambiguous_bucket'

    name, sends = next(iter(groups.items()))
    meta = sends[0].metadata
    generation = meta['bucket_generation'] + 1
    group = meta['communicator']
    size = meta['bucket_bytes']
    common = dict(gradient_bucket=name, bucket_generation=generation, bucket_bytes=size,
                  communicator=group, layer=meta['layer'])
    ids = {e.id: f'{e.id}.retry{generation}' for e in sends}
    issued = {row['id']: row for row in rows if row['id'] in ids}
    aborts = dict(graph.metadata.get('recovery_abort_times', {}))
    aborts.update({eid: cut for eid, row in issued.items() if row.get('interrupted')})
    # If the fault hits a gap between rounds, do not begin recovery before it
    # happens. Only this bucket waits. Other streams keep all their dependencies.
    last = max(row['end_s'] for row in issued.values())
    base = f'{name}.retry{generation}'
    trigger = Event(base + '.fault', tuple(issued), startup_s=cut - last) if last < cut else None
    wait = Event(base + '.wait', (trigger.id,) if trigger else tuple(issued), startup_s=delay(len(group)),
                 metadata=dict(common, bucket_stage='wait', bucket_fault_s=cut))
    restores = [Event(f'{base}.restore.{rank}', (wait.id,), {rank + '.hbm': 2 * size},
                      metadata=dict(common, bucket_stage='restore', rank=rank)) for rank in group]
    restored = tuple(e.id for e in restores)
    events = []
    for event in graph.events:
        if event.id in ids:
            if event.id in issued:
                events.append(replace(event, metadata=dict(event.metadata, bucket_stage='aborted')))
        elif event.metadata.get('gradient_bucket') == name and event.metadata.get('bucket_stage') == 'commit':
            if trigger is not None:
                events.append(trigger)
            events.append(wait)
            events.extend(restores)
            events.extend(_retry_event(e, ids, restored, generation) for e in sends)
            events.append(replace(event, deps=tuple(ids[key] for key in event.deps),
                                  metadata=dict(event.metadata, bucket_generation=generation)))
        else:
            events.append(event)
    causes = dict(graph.metadata.get('bucket_causes', {}))
    causes[name, generation] = incident
    revised = replace(graph, events=events, metadata=dict(graph.metadata, recovery_abort_times=aborts, bucket_causes=causes))
    reroutes = _rewire_windows(windows, ids, issued, generation, restored)
    return (revised, reroutes, common), None


def _union_duration(intervals):
    end = total = 0.
    for left, right in sorted(intervals):
        if right > max(left, end):
            total += right - max(left, end)
            end = right
    return total


class BucketWork:
    """One actually executed graph or prefix, independent of the trace row cap."""

    def __init__(self, keys):
        self.snapshot_bytes = self.restore_bytes = self.aborted_payload_bytes = self.retry_payload_bytes = 0.
        self.committed_retries = 0
        self.peak_snapshot_bytes_per_rank = 0.
        self.overlap_compute_s = 0.
        self.delta = dict.fromkeys(keys, 0.)
        self._restores = defaultdict(dict)
        self.restored = {}
        self.committed = {}
        self._windows = {}
        self._buffers = set()

    def record(self, event, row, work):
        meta = row['metadata']
        stage = meta.get('bucket_stage')
        if not stage:
            return
        name, generation = meta['gradient_bucket'], meta['bucket_generation']
        if stage == 'snapshot':
            self.snapshot_bytes += work['hbm_bytes'] / 2
            self._buffers.update(a.id for a in event.allocs)
        elif stage == 'wait':
            self._windows.setdefault(name, (meta['bucket_fault_s'], meta['communicator']))
        elif stage == 'restore':
            self.restore_bytes += work['hbm_bytes'] / 2
            if not row.get('interrupted'):
                ranks = self._restores[name, generation]
                ranks[meta['rank']] = row['end_s']
                if len(ranks) == len(meta['communicator']):
                    self.restored[name, generation] = max(ranks.values())
        elif stage == 'aborted':
            self.aborted_payload_bytes += work['network_payload_bytes']
        elif stage == 'commit' and generation and not row.get('interrupted'):
            self.committed_retries += 1
            self.committed[name, generation] = row['end_s']
        if generation and stage in ('aborted', 'retry'):
            self.retry_payload_bytes += work['network_payload_bytes']
        if stage in ('restore', 'aborted'):
            for key, value in work.items():
                self.delta[key] += value

    def finish(self, result):
        resident = defaultdict(float)
        for record in result['memory_log']:
            if record['allocation_id'] in self._buffers:
                pool = record['pool']
                resident[pool] += record['bytes'] * (1 if record['action'] == 'allocate' else -1)
                self.peak_snapshot_bytes_per_rank = max(self.peak_snapshot_bytes_per_rank, resident[pool])
        self._buffers.clear()
        if not self._windows:
            return
        # Charge overlap once in wall time, not once per participating rank.
        ends = {name: time for (name, _), time in self.committed.items()}
        windows = defaultdict(list)
        for name, (start, members) in self._windows.items():
            for rank in members:
                windows[rank].append((start, ends.get(name, result['duration_s'])))
        overlap = []
        for row in result['trace']:
            for slot in row['slots']:
                rank, _, stream = slot.partition('.')
                if stream == 'compute_stream' and rank in windows:
                    begin = row['start_s'] + row['startup_s']
                    for start, end in windows[rank]:
                        overlap.append((max(start, begin), min(end, row['end_s'])))
        self.overlap_compute_s = _union_duration(overlap)

    def add(self, other, count, retained):
        if not other or not count:
            return
        self.snapshot_bytes += count * other.snapshot_bytes
        self.restore_bytes += count * other.restore_bytes
        self.aborted_payload_bytes += count * other.aborted_payload_bytes
        self.retry_payload_bytes += count * other.retry_payload_bytes
        self.overlap_compute_s += count * other.overlap_compute_s
        self.committed_retries += count * other.committed_retries
        self.peak_snapshot_bytes_per_rank = max(self.peak_snapshot_bytes_per_rank, other.peak_snapshot_bytes_per_rank)
        if retained:
            for key in self.delta:
                self.delta[key] += count * other.delta[key]

    def summary(self, model, retries, fallbacks):
        return dict(unprotected_step_s=model.unprotected_s, protected_step_s=model.healthy.duration,
                    snapshot_bytes_per_step=model.healthy.buckets.snapshot_bytes,
                    peak_snapshot_bytes_per_rank=self.peak_snapshot_bytes_per_rank,
                    retry_count=retries, fallback_count=fallbacks, committed_retries=self.committed_retries,
                    snapshot_bytes=self.snapshot_bytes, restore_bytes=self.restore_bytes,
                    aborted_payload_bytes=self.aborted_payload_bytes, retry_payload_bytes=self.retry_payload_bytes,
                    overlap_compute_s=self.overlap_compute_s, retained_work_delta=self.delta)
