"""Deterministic discrete-event simulation with optional packet queues.

Each event advances from zero to one. Its ``work`` is charged to every
resource simultaneously; normalized max-min fairness shares each event's
fraction of its solo roofline rate among contending events. This is a multi-resource
roofline approximation. Packet mode submits one service per busy directed
link, using the same clock and shared resources as compute events.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict
from itertools import chain
from typing import Any

from .core import Graph
from .packet import Hop, PacketNetwork
from .route_schedule import RouteWindow


def max_min_rates(work: dict[str, dict[str, float]], capacities: dict[str, float]) -> dict[str, float]:
    """Progress/s with max-min fair fractions of solo roofline service.

    A flow of 10 bytes and a flow of 100 bytes on the same link initially
    receive equal byte/s, rather than finishing at the same instant.
    Sparse incidence avoids scanning resources unused by running events.
    """
    return _max_min_rates({eid: _prepare_service(demands, capacities)
                           for eid, demands in work.items()}, capacities)


def _prepare_service(work, capacities):
    """Invariant roofline service, retained only while an event is active."""
    solo = min((capacities[key] / amount for key, amount in work.items() if amount > 0), default=0.0)
    return solo, tuple((key, amount * solo) for key, amount in work.items() if amount > 0)


def _max_min_rates(services, capacities):
    """Water filling over prepared demands, indexed by active service order."""
    if len(services) == 1:
        eid, (solo, demands) = next(iter(services.items()))
        if solo <= 0:
            return {eid: 0.0}
        # Keep the normalized ratio rather than assuming its rounded value is
        # exactly one, so a lone event uses the same arithmetic as water filling.
        step = min((max(0.0, capacities[key]) / demand for key, demand in demands if demand > 0), default=None)
        if step is None:
            raise ValueError("Events reference no finite-capacity resource")
        return {eid: step * solo}
    # Most training windows have many per-die or point-to-point constraints.
    # Avoid scanning activity sets and constructing generators for one or two
    # users, while keeping general rows on the exact same sum() path.
    # Keep each row in original service order; do not reassociate sums on
    # shared links, even after a participant's rate has frozen.
    incidence = defaultdict(list)
    pending = []
    for i, (solo, demands) in enumerate(services.values()):
        pending.append(solo > 0)
        if solo > 0:
            for key, amount in demands:
                incidence[key].append((i, amount))
    left = sum(pending)
    if not left:
        return dict.fromkeys(services, 0.0)

    single, pairs, shared, candidates = [], [], [], []
    for resource, owners in incidence.items():
        cap = capacities[resource]
        if len(owners) == 1:
            i, slope = owners[0]
            if slope > 0:
                single.append((i, slope, cap, owners))
        elif len(owners) == 2:
            (i, a), (j, b) = owners
            slope = a + b
            pairs.append((i, a, j, b, cap, owners))
        else:
            slope = sum(d for _, d in owners)
            shared.append((owners, cap))
        if slope > 0:
            candidates.append((max(0.0, cap) / slope, owners))
    # All still-active fractions advance by the same increment. Store
    # frozen fractions only; initial zero and each tie cutoff are unchanged.
    current = 0.0
    fractions = [0.0] * len(services)
    while True:
        if not candidates:
            raise ValueError("Events reference no finite-capacity resource")
        step = min(value for value, _ in candidates)
        current += step
        cutoff = step * (1 + 1e-10) + 1e-30
        before = left
        for value, owners in candidates:
            if value <= cutoff:
                for i, _ in owners:
                    if pending[i]:
                        pending[i] = False
                        fractions[i] = current
                        left -= 1
        if left == before:
            raise ValueError("Unable to resolve resource sharing")
        if not left:
            break

        candidates.clear()
        for i, d, cap, owners in single:
            if pending[i]:
                free = cap - d * current
                candidates.append((free / d if free > 0 else 0.0, owners))
        for i, a, j, b, cap, owners in pairs:
            slope = (a if pending[i] else 0.0) + (b if pending[j] else 0.0)
            if slope > 0:
                used = a * (current if pending[i] else fractions[i]) + b * (current if pending[j] else fractions[j])
                free = cap - used
                candidates.append((free / slope if free > 0 else 0.0, owners))
        for owners, cap in shared:
            slope = sum(d for i, d in owners if pending[i])
            if slope > 0:
                used = sum(d * (current if pending[i] else fractions[i]) for i, d in owners)
                candidates.append((max(0.0, cap - used) / slope, owners))
    return {key: f * service[0] for (key, service), f in zip(services.items(), fractions, strict=True)}


def simulate(graph: Graph, *, retain_event_payload: bool = True,
             stop_at_s: float | None = None, reroutes: tuple[RouteWindow, ...] = ()) -> dict[str, Any]:
    """Simulate one compiled graph without mutating it.

    Allocations occur atomically at event start and releases at event end.
    A ready event waits if memory or exclusive execution slots are occupied.
    Initial allocations remain resident unless explicitly released.  Missing
    dependencies, cycles and malformed graphs are errors; capacity exhaustion
    and a memory admission deadlock are infeasible executions.

    At stop_at_s, finish same-time completions and instantaneous markers but
    launch no further work. If unfinished, report an interrupted prefix. Its
    in-flight rows carry actual startup time, service progress and consumed
    work. Metadata describes the original request, and allocations stay live.
    Rerouted transfers retain their original dependency, allocation and slot
    lifetime. Their physical trace has separate primary and retry segments.
    """
    capacities = {key: value.capacity for key, value in graph.resources.items()}
    events = {event.id: event for event in graph.events}
    qos_weights = {}
    if graph.metadata.get('training_qos'):
        from .training_qos import priority_order, weighted_fabric_rates
        qos_weights = {event.id: event.metadata['qos_weight'] for event in graph.events
                       if 'qos_weight' in event.metadata}
        if len(set(qos_weights.values())) <= 1:
            qos_weights = {}
    used: dict[str, float] = defaultdict(float)
    peaks: dict[str, float] = {key: 0.0 for key in graph.memory_caps}
    allocations: dict[str, Any] = {}
    category_used: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    category_peaks: dict[str, dict[str, float]] = {}
    trace: list[dict[str, Any]] = []
    memory_log: list[dict[str, Any]] = []
    busy: dict[str, float] = defaultdict(float)
    work_done: dict[str, float] = defaultdict(float)
    completed_count = 0
    active: dict[str, dict[str, Any]] = {}
    held_slots: set[str] = set()
    diagnostics: list[dict[str, Any]] = []
    now = 0.0
    changes = []
    # Failed sends/kernels keep their demand and priority until cancellation.
    # Rewritten dependencies prevent normal consumers using a partial result.
    aborts = graph.metadata.get('recovery_abort_times', {})
    switches = sorted(reroutes, key=lambda window: window.start, reverse=True)
    backups = {}
    packets = None
    if 'packet_simulation' in graph.metadata:
        if stop_at_s is not None or reroutes or aborts or qos_weights:
            raise ValueError('packet_simulation requires uninterrupted execution with FIFO arbitration')
        if any(resource.capacity_schedule for resource in graph.resources.values()):
            raise ValueError('packet_simulation requires fixed resource capacities')
        packets = PacketNetwork(events, graph.metadata['packet_simulation'])

    def result(status: str) -> dict[str, Any]:
        metrics = {}
        for key, resource in graph.resources.items():
            available = resource.available_work(now) if now and resource.capacity_schedule else resource.capacity * now
            metrics[key] = {
                "capacity": resource.capacity, "unit": resource.unit,
                "kind": resource.kind, "work": work_done[key],
                "busy_s": busy[key],
                "utilization": work_done[key] / available if available > 0 else 0.0,
            }
        return {
            **({'packet_simulation': packets.stats} if packets is not None else {}),
            "status": status, "duration_s": now, "trace": trace,
            "trace_payload_fields_omitted": [] if retain_event_payload else ['work', 'allocations', 'releases'],
            "memory_log": memory_log,
            "memory_peaks_bytes": dict(peaks),
            "memory_categories_at_peak_bytes": category_peaks,
            "memory_final_bytes": dict(used), "resources": metrics,
            "resource_busy_s": dict(busy), "resource_work": dict(work_done),
            "diagnostics": diagnostics, "completed_events": completed_count,
            "total_events": len(graph.events),
        }

    def fail(status: str, code: str, message: str, **detail: Any) -> dict[str, Any]:
        diagnostics.append({"code": code, "message": message, **detail})
        return result(status)

    if stop_at_s is not None and (isinstance(stop_at_s, bool) or not isinstance(stop_at_s, (int, float))
                                  or not math.isfinite(stop_at_s) or stop_at_s < 0):
        return fail("error", "invalid_stop_at_s", "Stop time must be finite and nonnegative")
    if len(events) != len(graph.events):
        return fail("error", "duplicate_event", "Event IDs must be unique")
    for key, capacity in capacities.items():
        if not math.isfinite(capacity) or capacity <= 0:
            return fail("error", "invalid_resource", "Resource capacity must be finite and positive", resource=key)
        resource = graph.resources[key]
        if resource.capacity_schedule:
            try:
                resource.validate_schedule()
            except (TypeError, ValueError) as exc:
                return fail("error", "invalid_capacity_schedule", str(exc), resource=key)
            previous = capacity
            for time, value in resource.capacity_schedule:
                if value != previous:
                    changes.append((time, key, value))
                previous = value
    for key, capacity in graph.memory_caps.items():
        if not math.isfinite(capacity) or capacity < 0:
            return fail("error", "invalid_memory", "Memory capacity must be finite and nonnegative", pool=key)
    allocation_ids: set[str] = set()
    for alloc in chain(graph.initial_allocations, (a for event in graph.events for a in event.allocs)):
        if alloc.id in allocation_ids:
            return fail("error", "duplicate_allocation", "Allocation IDs must be unique", allocation=alloc.id)
        allocation_ids.add(alloc.id)
        if alloc.pool not in graph.memory_caps or not math.isfinite(alloc.size_bytes) or alloc.size_bytes < 0:
            return fail("error", "invalid_allocation", "Allocation has unknown pool or invalid size", allocation=alloc.id)
    del allocation_ids
    for event in graph.events:
        missing = set(event.deps).difference(events)
        if missing:
            return fail("error", "missing_dependency", "Event dependency does not exist", event=event.id, missing=sorted(missing))
        if not math.isfinite(event.startup_s) or event.startup_s < 0:
            return fail("error", "invalid_startup", "Startup must be finite and nonnegative", event=event.id)
        for key, amount in event.work.items():
            if key not in capacities or not math.isfinite(amount) or amount < 0:
                return fail("error", "invalid_work", "Work must reference a resource and be nonnegative", event=event.id, resource=key)
    if changes:
        used_resources = {key for event in graph.events for key, amount in event.work.items() if amount > 0}
        for window in reroutes:
            for event in window.transfers.values():
                used_resources.update(event.work)
        changes = sorted((point for point in changes if point[1] in used_resources), reverse=True)
    # A tiny residual can take appreciable time after a sharp bandwidth drop.
    completion_tolerance = 0.0 if changes or reroutes else 1e-10
    # Diagnose cycles independently of memory admission or numerical behavior.
    indegree = {eid: len(set(event.deps)) for eid, event in events.items()}
    successors: dict[str, list[str]] = defaultdict(list)
    for event in graph.events:
        for dep in set(event.deps):
            successors[dep].append(event.id)
    queue = [eid for eid, count in indegree.items() if count == 0]
    visited = 0
    while queue:
        eid = queue.pop()
        visited += 1
        for successor in successors.get(eid, ()):
            indegree[successor] -= 1
            if indegree[successor] == 0:
                queue.append(successor)
    if visited != len(events):
        return fail("error", "dependency_cycle", "Dependency graph contains a cycle")
    del indegree, queue

    def allocate(alloc: Any) -> None:
        allocations[alloc.id] = alloc
        memory_log.append({"sequence": len(memory_log), "time_s": now, "action": "allocate", "allocation_id": alloc.id, "pool": alloc.pool, "bytes": alloc.size_bytes})
        used[alloc.pool] += alloc.size_bytes
        category_used[alloc.pool][alloc.category] += alloc.size_bytes
        if used[alloc.pool] >= peaks.get(alloc.pool, 0):
            peaks[alloc.pool] = used[alloc.pool]
            category_peaks[alloc.pool] = dict(category_used[alloc.pool])

    def record_event(eid, state, *, interrupted=False, next_segment=None, aborted=False):
        event = events[eid]
        duration = now - state["start"]
        row = {"id": eid, "start_s": state["start"], "end_s": now, "duration_s": duration,
               "startup_s": min(duration, event.startup_s) if interrupted else event.startup_s,
               "metadata": dict(event.metadata), "slots": list(event.slots)}
        row.update(state["admission_timing"])
        if interrupted:
            row.update(interrupted=True, progress=min(1.0, state.get("progress", 0.0)))
        if next_segment is not None:
            row['metadata'].update(route_stage='primary', route_fault=next_segment.metadata['route_fault'],
                                   acknowledged_bytes=next_segment.metadata['payload_offset_bytes'])
        if retain_event_payload:
            work = ({key: amount * row["progress"] for key, amount in event.work.items()}
                    if interrupted else dict(event.work))
            row.update(work=work, allocations=[] if state.get('retry') else [asdict(a) for a in event.allocs],
                       releases=[] if interrupted and not aborted else list(event.releases))
        trace.append(row)

    for alloc in graph.initial_allocations:
        allocate(alloc)
    for pool, value in used.items():
        if value > graph.memory_caps[pool] * (1 + 1e-12):
            return fail("infeasible", "initial_memory_exceeded", "Resident state exceeds memory capacity", pool=pool, required_bytes=value, capacity_bytes=graph.memory_caps[pool])

    waiting_dependencies = {eid: len(set(event.deps)) for eid, event in events.items()}
    ready = {eid for eid, count in waiting_dependencies.items() if count == 0}
    # Keep admission timing only for currently ready/running events. Completed
    # timings live in the normal trace, including its compact payload mode.
    ready_timing = {eid: {"dependency_ready_s": 0.0, "slot_wait_s": 0.0, "memory_wait_s": 0.0}
                    for eid in ready}
    while completed_count < len(events):
        if packets is not None:
            for eid in packets.advance(now):
                active[eid]["remaining"] = 0.
        if changes and changes[-1][0] <= now:
            changed = set()
            while changes and changes[-1][0] <= now:
                _, key, value = changes.pop()
                capacities[key] = value
                changed.add(key)
            for eid, state in active.items():
                if not changed.isdisjoint(events[eid].work):
                    state['service'] = _prepare_service(events[eid].work, capacities)
        # Complete events before admitting new ones, so same-time releases can
        # unblock allocations without introducing artificial overlap.
        finished = []
        time_tolerance = max(1e-15, abs(now) * 1e-14)
        for eid, state in active.items():
            startup_over = now >= state["ready"] - time_tolerance
            no_work = not state["service"][1]
            if ((startup_over and (state["remaining"] <= completion_tolerance or no_work))
                    or (eid in aborts and now >= aborts[eid])):
                finished.append(eid)
        for eid in sorted(finished):
            state = active.pop(eid)
            event = events[eid]
            for alloc_id in event.releases:
                alloc = allocations.pop(alloc_id, None)
                if alloc is None:
                    return fail("error", "invalid_release", "Releasing an allocation that is not live", event=eid, allocation=alloc_id)
                used[alloc.pool] = max(0.0, used[alloc.pool] - alloc.size_bytes)
                memory_log.append({"sequence": len(memory_log), "time_s": now, "action": "release", "allocation_id": alloc.id, "pool": alloc.pool, "bytes": alloc.size_bytes})
                category_used[alloc.pool][alloc.category] -= alloc.size_bytes
            held_slots.difference_update(event.slots)
            completed_count += 1
            # Dependency edges have no further use after their source finishes.
            for successor in successors.pop(eid, ()):
                waiting_dependencies[successor] -= 1
                if waiting_dependencies[successor] == 0:
                    ready.add(successor)
                    ready_timing[successor] = {"dependency_ready_s": now, "slot_wait_s": 0.0, "memory_wait_s": 0.0}
            aborted = eid in aborts and now >= aborts[eid]
            record_event(eid, state, interrupted=aborted, aborted=aborted)
        at_stop = now == stop_at_s
        # Same-time completions win. A switch replaces only the remaining
        # transport service, without freeing a slot or signaling a successor.
        while switches and switches[-1].start <= now and not at_stop:
            window = switches.pop()
            backups.update(dict.fromkeys(window.transfers, window))
            for eid in active.keys() & window.transfers.keys():
                state = active[eid]
                if events[eid].metadata.get('route_stage'):
                    continue  # An earlier backup finishes on its own path.
                suffix = window.backup(eid, now, min(1., state.get('progress', 0.)), state.get('last_rate', 0.))
                if suffix.metadata['duplicate_prefix_bytes'] == 0:
                    # The cut was within clock resolution of an ACK boundary.
                    # Keep trace, per-resource counters and confirmed bytes equal.
                    original = events[eid]
                    fraction = suffix.metadata['payload_offset_bytes'] / original.metadata['payload_bytes']
                    correction = fraction - state.get('progress', 0.)
                    for key, amount in original.work.items():
                        work_done[key] += correction * amount
                    state['progress'] = fraction
                record_event(eid, state, interrupted=True, next_segment=suffix)
                events[eid] = suffix
                state.update(start=now, ready=now + suffix.startup_s, remaining=1., progress=0., retry=True,
                             service=_prepare_service(suffix.work, capacities),
                             admission_timing=dict(dependency_ready_s=now, slot_wait_s=0., memory_wait_s=0.))
        admitted = False
        blocked = []
        wait_reasons = {}
        ordered = sorted(ready)
        if qos_weights:
            priority_order(ordered, events)
        for eid in ordered:
            event = events[eid]
            if at_stop and (event.startup_s or any(event.work.values())):
                continue
            if held_slots.intersection(event.slots):
                wait_reasons[eid] = "slot_wait_s"
                continue
            requested: dict[str, float] = defaultdict(float)
            for alloc in event.allocs:
                requested[alloc.pool] += alloc.size_bytes
            shortage = {pool: used[pool] + amount - graph.memory_caps[pool]
                        for pool, amount in requested.items()
                        if used[pool] + amount > graph.memory_caps[pool] * (1 + 1e-12)}
            if shortage:
                blocked.append({"event": eid, "shortage_bytes": shortage})
                wait_reasons[eid] = "memory_wait_s"
                continue
            for alloc in event.allocs:
                allocate(alloc)
            if eid in backups:
                window = backups[eid]
                if window.end - now > window.end_roundoff_s:
                    event = events[eid] = window.backup(eid, now)
            ready.remove(eid)
            del waiting_dependencies[eid]
            held_slots.update(event.slots)
            active[eid] = {"start": now, "ready": now + event.startup_s, "remaining": 1.0,
                           "service": _prepare_service(event.work, capacities),
                           "admission_timing": ready_timing.pop(eid)}
            if packets is not None and 'packet_route' in event.metadata:
                packets.admit(event, now)
                active[eid]["ready"] = now
            admitted = True
        if admitted or finished:
            continue
        if at_stop:
            break
        if not active:
            if blocked:
                return fail("infeasible", "memory_admission_deadlock", "Ready events cannot fit and no running event can release memory", blocked=blocked)
            if completed_count == len(events):
                break
            return fail("error", "scheduler_deadlock", "No executable event remains")
        working = {eid: state["service"] for eid, state in active.items() if now >= state["ready"]}
        if packets is not None:
            # Dispatch only after all zero-time admissions at this timestamp.
            packets.dispatch(now)
            for eid in packets.outstanding:
                del working[eid]
            for hop in packets.running.values():
                working[hop] = _prepare_service(hop.work, capacities)
        rates = (weighted_fabric_rates(working, capacities, qos_weights, _max_min_rates)
                 if qos_weights and len(working) > 1 else _max_min_rates(working, capacities))
        intervals = [state["ready"] - now for state in active.values() if state["ready"] > now]
        if packets is None:
            intervals.extend(active[eid]["remaining"] / rate for eid, rate in rates.items() if rate > 0)
        else:
            if packets.pending:
                intervals.append(packets.pending[0][0] - now)
            intervals.extend((eid.remaining if isinstance(eid, Hop) else active[eid]["remaining"]) / rate
                             for eid, rate in rates.items() if rate > 0)
        if aborts:
            intervals.extend(aborts[eid] - now for eid in active.keys() & aborts.keys())
        if not intervals:
            return fail("error", "resource_deadlock", "Running events cannot make progress")
        delta = min(intervals)
        next_time = now + delta
        # A wall-clock timestamp translated to step-local seconds can round
        # just before or after an exact completion. Keep the natural service
        # interval for that tie and advance to the shared calendar boundary.
        tied = switches and abs(switches[-1].start - next_time) <= switches[-1].roundoff_s
        if tied:
            next_time = switches[-1].start
        elif switches and switches[-1].start < next_time:
            next_time = switches[-1].start
            delta = next_time - now
        if changes and (changes[-1][0] < next_time or (not tied and changes[-1][0] == next_time)):
            next_time = changes[-1][0]
            delta = next_time - now
        clipped = stop_at_s is not None and stop_at_s < next_time
        if clipped:
            next_time = stop_at_s
            delta = next_time - now
        if not math.isfinite(delta) or delta < 0:
            return fail("error", "invalid_time_step", "Nonfinite or negative simulation time step")
        busy_resources: set[str] = set()
        for eid, rate in rates.items():
            is_hop = packets is not None and isinstance(eid, Hop)
            remaining = eid.remaining if is_hop else active[eid]["remaining"]
            progress = min(remaining, delta * rate)
            if (is_hop or completion_tolerance == 0) and rate > 0 and remaining / rate <= delta:
                progress = remaining
            if is_hop:
                eid.remaining -= progress
            else:
                active[eid]["remaining"] -= progress
            if stop_at_s is not None or reroutes or eid in aborts:
                # Subtraction from 1 loses short prefixes of very long events.
                active[eid]["progress"] = active[eid].get("progress", 0.0) + progress
                if reroutes:
                    active[eid]['last_rate'] = rate
            work = eid.work if is_hop else events[eid].work
            for key, amount in work.items():
                work_done[key] += amount * progress
                if amount > 0 and progress > 0:
                    busy_resources.add(key)
        for key in busy_resources:
            busy[key] += delta
        # Slot blocking takes precedence when both admission constraints apply;
        # these disjoint elapsed intervals sum to start - dependency-ready.
        for eid, reason in wait_reasons.items():
            ready_timing[eid][reason] += delta
        now = next_time
        if clipped:
            # No natural event at this cut. Even a tiny residual is unfinished.
            break
    for eid, state in active.items():
        record_event(eid, state, interrupted=True)
    trace.sort(key=lambda item: (item["start_s"], item["id"]))
    return result("feasible" if completed_count == len(events) else "interrupted")
