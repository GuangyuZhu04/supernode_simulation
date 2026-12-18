"""Control service on a separate management network, in wall-clock seconds."""
from __future__ import annotations

from dataclasses import replace
from heapq import heapreplace
from math import ceil, ulp

from .config import CommunicatorSetup, ControlPlane, Hccl950Setup, MembershipProtocol
from .control_groups import CommunicationGroups
from .hccl_recovery import hccl_cost, snapshot_fallback


def schedule_alarms(events, faults, layout, scheduler, scale):
    """Order by alarm arrival, then return to physical event order for the simulator."""
    if not scheduler or not events:
        return events
    arrivals = sorted((event.at_s + event.detect_s * scale, i) for i, event in enumerate(events)
                      if not faults[event.name].is_degradation or faults[event.name].reroute)
    workers = [0.] * min(scheduler.workers, len(arrivals))
    scheduled = list(events)
    begin = 0
    while begin < len(arrivals):
        # Reconstructing the same heartbeat tick as onset + delay may differ
        # by a few ULPs. Resolve ties in the original physical trace order.
        tick = arrivals[begin][0]
        end = begin + 1
        while end < len(arrivals) and arrivals[end][0] - tick <= 4 * ulp(tick):
            end += 1
        for arrival, i in sorted(arrivals[begin:end], key=lambda pair: pair[1]):
            event = events[i]
            scope = faults[event.name].scope
            targets = 1 if scope == 'link' else len(layout.members(scope, event.target))
            service = (scheduler.base_s + scheduler.per_target_s * targets) * scale
            start = max(arrival, workers[0])
            heapreplace(workers, start + service)
            scheduled[i] = replace(event, queue_s=start - arrival, dispatch_s=service)
        begin = end
    return scheduled


def membership_cost(spec: MembershipProtocol, participants: int):
    """Reduce to leaders and broadcast back, with one barrier per tree level."""
    levels = 0
    seconds = 0.
    n = participants
    while n > 1:
        leaders = (n + spec.fanout - 1) // spec.fanout
        busiest = min(n, spec.fanout) - 1
        wire_s = busiest * spec.message_bytes / spec.bandwidth_Bps
        if spec.aggregate_Bps:
            wire_s = max(wire_s, (n - leaders) * spec.message_bytes / spec.aggregate_Bps)
        seconds += spec.latency_s + wire_s
        levels += 1
        n = leaders
    messages = 2 * spec.rounds * max(0, participants - 1)
    return dict(membership_s=2 * seconds * spec.rounds, membership_levels=levels,
                membership_bytes=messages * spec.message_bytes)


def communicator_cost(spec: CommunicatorSetup, histogram: dict[int, int]):
    """Largest groups first. A completed wave releases all its setup slots."""
    left = exchanged = 0
    duration = 0.
    for size, count in sorted(histogram.items(), reverse=True):
        # Each member receives the metadata of every other member once.
        payload = (size - 1) * spec.metadata_bytes_per_rank
        exchanged += count * size * payload
        time = spec.setup_s + (size - 1).bit_length() * spec.round_trip_s + payload / spec.bandwidth_Bps
        take = min(left, count)
        left -= take
        count -= take
        if count:
            waves = (count + spec.parallel_groups - 1) // spec.parallel_groups
            duration += waves * time
            left = waves * spec.parallel_groups - count
    return dict(rebuild_s=duration, rebuild_bytes=exchanged,
                rebuild_waves=ceil(sum(histogram.values()) / spec.parallel_groups))


class ControlTiming:
    """Plan control work before dispatching any dependent data-plane event."""

    def __init__(self, spec: ControlPlane | None, groups: CommunicationGroups | None, scale: float):
        self.spec, self.groups, self.scale = spec, groups, scale
        setup = spec and spec.communicator
        self.snapshot_setup = setup if isinstance(setup, Hccl950Setup) and setup.snapshot else None

    def plan(self, record, start, slots, fixed_rebuild, *, bucket_size=None, job_membership=False):
        """Return membership completion and unscaled setup cost for the selected action.

        None slots selects the whole job. None fixed_rebuild skips communicator setup.
        """
        if 'control_detail' in record:
            record['control_detail']['barrier_wait_s'] = max(0., start - record['dispatch_due_s'])
            record['decision_start_due_s'] = start
        if self.spec is None:
            if 'control_detail' in record and fixed_rebuild is not None:
                record['control_detail']['rebuild_s'] = fixed_rebuild * self.scale
            return start, fixed_rebuild or 0.
        detail = record['control_detail']
        if bucket_size is not None:
            histogram = {bucket_size: 1}
            participants = bucket_size
            source = 'gradient_bucket'
        else:
            histogram = self.groups.histogram(slots) if fixed_rebuild is not None else {}
            participants = self.groups.participants(None if job_membership else slots)
            source = self.groups.source
        detail.update(participants=participants, group_count=sum(histogram.values()),
                      group_sizes={str(k): v for k, v in sorted(histogram.items())}, group_source=source)
        if self.spec.membership:
            cost = membership_cost(self.spec.membership, participants)
            cost['membership_s'] *= self.scale
            detail.update(cost)
            start += cost['membership_s']
            record['membership_ready_due_s'] = start
        rebuild = fixed_rebuild or 0.
        setup = self.spec.communicator
        if isinstance(setup, Hccl950Setup) and fixed_rebuild is not None:
            rebuild, detail['hccl'] = hccl_cost(setup, self.groups, slots, self.scale, bucket_size=bucket_size)
        elif setup and fixed_rebuild is not None:
            cost = communicator_cost(setup, histogram)
            rebuild = cost['rebuild_s']
            detail.update(cost)
        if fixed_rebuild is not None:
            detail['rebuild_s'] = rebuild * self.scale
        return start, rebuild

    def swap_delta_s(self, swapped):
        """Compare cold and snapshot preparation before reserving any spare."""
        setup = self.snapshot_setup
        if not setup or not snapshot_fallback(setup.snapshot, swapped):
            return 0.
        snapshot = setup.snapshot
        return (setup.rank_table_load_s - snapshot.parse_s - snapshot.rank_table_update_s
                - snapshot.ccu_restore_s) * self.scale

    def after_swaps(self, record, slots, swapped, rebuild):
        """Recheck snapshot eligibility once the scheduler knows which spares actually took over."""
        setup = self.snapshot_setup
        if setup and (reason := snapshot_fallback(setup.snapshot, swapped)):
            detail = record['control_detail']
            rebuild, detail['hccl'] = hccl_cost(setup, self.groups, slots, self.scale, fallback=reason)
            detail['rebuild_s'] = rebuild * self.scale
        return rebuild

    def launch(self, record, ranks, wave_s):
        waves = int(ranks > 0)
        if self.spec and self.spec.launch_parallelism:
            waves = ceil(ranks / self.spec.launch_parallelism)
        duration = waves * wave_s
        if 'control_detail' in record:
            record['control_detail'].update(launch_waves=waves, launch_s=duration * self.scale)
        return duration
