"""Bounded projection of one rank's message over a homogeneous SU or SO path.

The sampled switch merges a bounded number of concurrent ingress ports onto
one egress. The ports stripe the *same total* traffic budget. Other hops are
equal-rate pipeline stages. No rank, switch or packet population is created
outside this representative window.
"""
from __future__ import annotations

from collections import deque
import heapq
import math
from typing import Literal

from pydantic import Field, StrictBool, StrictInt, model_validator

from .config import Spec


class NetworkSpec(Spec):
    """Synthetic assumptions to replace with measurements of the chosen link."""

    payload_bytes: StrictInt = Field(default=4096, gt=0)
    header_bytes: StrictInt = Field(default=64, ge=0)
    su_hops: StrictInt = Field(default=2, ge=1, le=32)
    so_hops: StrictInt = Field(default=4, ge=1, le=32)
    sample_packets: StrictInt = Field(default=32, ge=2, le=1024)
    max_sample_events: StrictInt = Field(default=65536, gt=0, le=1_000_000)
    max_incast: StrictInt = Field(default=2, ge=1, le=16)
    buffer_bytes: StrictInt = Field(default=131072, gt=0)
    pfc_enabled: StrictBool = True
    xoff_bytes: StrictInt = Field(default=65536, gt=0)
    xon_bytes: StrictInt = Field(default=32768, ge=0)
    ecn_enabled: StrictBool = True
    ecn_bytes: StrictInt = Field(default=32768, gt=0)
    feedback_s: float = Field(default=1e-7, ge=0, strict=True)
    ecn_decrease_factor: float = Field(default=0.75, gt=0, lt=1, strict=True)
    ecn_recovery_step: float = Field(default=0.125, gt=0, le=1, strict=True)
    ecn_rate_floor: float = Field(default=0.25, gt=0, le=1, strict=True)
    flit_bytes: StrictInt = Field(default=256, gt=0)
    credit_flits: StrictInt = Field(default=64, gt=0)
    credit_return_s: float = Field(default=5e-8, ge=0, strict=True)
    l4_credit_domains: list[Literal['SU', 'SO']] = Field(default_factory=lambda: ['SU', 'SO'])

    @model_validator(mode='after')
    def valid_thresholds(self):
        if self.pfc_enabled and not self.xon_bytes < self.xoff_bytes <= self.buffer_bytes:
            raise ValueError('PFC requires xon_bytes < xoff_bytes <= buffer_bytes')
        if self.ecn_enabled and self.ecn_bytes > self.buffer_bytes:
            raise ValueError('ecn_bytes cannot exceed buffer_bytes')
        return self


def _counters():
    return dict(sampled_flits=0, peak_buffer_bytes=0, upstream_holds=0, queue_wait_s=0.,
                pfc_pauses=0, ecn_marks=0, min_rate_fraction=1., credit_returns=0)


def _pipeline(hops, packets, rate, latency):
    """Equal-rate store-and-forward train. Only the short tail can queue."""
    stats = _counters()
    stats['sampled_events'] = hops*len(packets)
    free = [0.] * hops
    for size in packets:
        # Work in bytes. All packets accumulate the same propagation delay.
        arrived = 0.
        for i in range(hops):
            if i == 1:
                backlog = size + (packets[0] if free[i] > arrived else 0)
                stats['peak_buffer_bytes'] = max(stats['peak_buffer_bytes'], backlog)
                stats['queue_wait_s'] += max(0., free[i] - arrived)/rate
            free[i] = max(free[i], arrived) + size
            arrived = free[i]
    return (latency + free[-1]/rate if packets else 0.), stats


def _finite_switch(spec, hops, packets, sources, rate, latency):
    """One finite FIFO with delayed pause and AIMD source pacing."""
    stats = _counters()
    stats['sampled_events'] = len(packets)*hops
    units = [deque(packets[i::sources]) for i in range(sources)]
    capacity = spec.buffer_bytes
    # Use integer ticks so a line-rate train and its service completions
    # remain simultaneous. One ULP of drift can otherwise trigger XOFF.
    tick = math.ulp(min(packets)/rate)
    hop_latency = round((latency/hops)/tick)
    feedback = round(spec.feedback_s/tick)
    free = [0] * (hops-1)
    next_send = [0] * sources
    pacing = [1.] * sources
    held = deque()
    blocked = [0] * sources
    occupancy = queued = 0
    high = paused = False
    now = 0
    pending = []
    # At equal times drain a serviced unit before allocating its successor.
    RELEASE, PAUSE, FEEDBACK, ARRIVAL = range(4)
    sequence = 0

    def schedule(at, action, port, value):
        nonlocal sequence
        sequence += 1
        heapq.heappush(pending, (at, action, sequence, port, value))
        # ARRIVAL/RELEASE already count as the first and second hop services.
        if action in (PAUSE, FEEDBACK):
            stats['sampled_events'] += 1

    def admit_waiters():
        nonlocal occupancy, queued, high
        while held and occupancy + held[0][1] <= capacity:
            port, size, arrival = held.popleft()
            blocked[port] -= 1
            occupancy += size
            queued += 1
            stats['peak_buffer_bytes'] = max(stats['peak_buffer_bytes'], occupancy)
            if spec.pfc_enabled and not high and occupancy >= spec.xoff_bytes:
                high = True
                stats['pfc_pauses'] += 1
                schedule(now + feedback, PAUSE, 0, True)
            if spec.ecn_enabled:
                marked = occupancy >= spec.ecn_bytes
                stats['ecn_marks'] += int(marked)
                schedule(now + feedback, FEEDBACK, port, marked)
            start = max(now, free[0])
            stats['queue_wait_s'] += (start - arrival)*tick
            tx = round((size/rate)/tick)
            free[0] = start + tx
            schedule(free[0], RELEASE, port, size)
            for i in range(1, len(free)):
                free[i] = max(free[i], free[i-1] + hop_latency) + tx

    while True:
        # A paused port cannot inject, but its in-flight packets still arrive.
        send_at = None
        if not paused:
            # Ascending port order breaks ties. No candidate can precede now.
            for i, q in enumerate(units):
                if q and not blocked[i] and (send_at is None or next_send[i] < send_at):
                    send_at, sender = next_send[i], i
                    if send_at <= now:
                        send_at = now
                        break
        if send_at is not None and (not pending or send_at < pending[0][0]):
            now, port = send_at, sender
            size = units[port].popleft()
            # ECN changes the spacing of future injections, not the line rate.
            tx = round((size/rate)/tick)
            next_send[port] = now + round(tx/pacing[port])
            schedule(now + tx + hop_latency, ARRIVAL, port, size)
        elif pending:
            now, action, _, port, value = heapq.heappop(pending)
            if action == ARRIVAL:
                # Finite FIFO plus lossless upstream hold on headroom shortfall.
                # Held bytes are not part of switch occupancy or successful service.
                held.append((port, value, now))
                blocked[port] += 1
                admit_waiters()
                if held:
                    stats['upstream_holds'] += 1
            elif action == RELEASE:
                queued -= 1
                occupancy = occupancy - value if queued else 0
                if high and occupancy <= spec.xon_bytes:
                    high = False
                    schedule(now + feedback, PAUSE, 0, False)
                admit_waiters()
            elif action == PAUSE:
                paused = value
            elif action == FEEDBACK:
                new = (max(spec.ecn_rate_floor, pacing[port]*spec.ecn_decrease_factor)
                       if value else min(1., pacing[port]+spec.ecn_recovery_step))
                pacing[port] = new
                stats['min_rate_fraction'] = min(stats['min_rate_fraction'], new)
        else:
            if any(units) or held or occupancy:
                raise ValueError('Network sample could not drain the finite FIFO')
            return (free[-1] + hop_latency)*tick, stats


def _credit_switch(spec, hops, packets, sources, rate, latency):
    """Whole flits on virtual ingress lanes share a finite pool of credits."""
    stats = _counters()
    flit = spec.flit_bytes
    units = [0] * sources
    for i, packet in enumerate(packets):
        units[i % sources] += math.ceil(packet/flit)
    n = sum(units)
    stats.update(sampled_events=(hops+1)*n, sampled_flits=n, credit_returns=n)
    slots = min(spec.credit_flits, spec.buffer_bytes // flit)
    returned, releases = deque(), deque()
    # (ready time, source) preserves the lowest-port tie break. Discard
    # drained sources instead of scanning every lane for each flit.
    free = [(0, i) for i, count in enumerate(units) if count]
    tick = math.ulp(flit/rate)
    tx = round((flit/rate)/tick)
    prop = round((latency/hops)/tick)
    reverse = round(spec.credit_return_s/tick)
    egress = 0
    for _ in range(n):
        ready, source = free[0]
        units[source] -= 1
        # One slot is reserved from injection until its credit returns.
        if len(returned) == slots:
            ready = max(ready, returned.popleft())
        if units[source]:
            heapq.heapreplace(free, (ready + tx, source))
        else:
            heapq.heappop(free)
        arrival = ready + tx + prop
        while releases and releases[0] <= arrival:
            releases.popleft()
        start = max(arrival, egress)
        egress = start + tx
        returned.append(egress + reverse)
        releases.append(egress)
        stats['queue_wait_s'] += (start - arrival)*tick
        stats['peak_buffer_bytes'] = max(stats['peak_buffer_bytes'], len(releases)*flit)
    # Downstream equal-rate stages transmit the flits in lockstep.
    return (egress + prop + (hops-2)*(tx+prop))*tick, stats


def network_probe(spec: NetworkSpec, *, level: int, domain: str, payload_bytes: float,
                  bandwidth_Bps: float, latency_s: float, peers: int) -> dict:
    """Project one representative message; queue/control metrics are sample-only.

    L2 is an equal-rate store-and-forward pipeline. L3 adds a finite switch
    FIFO, one priority class and delayed PFC/ECN with simplified AIMD pacing.
    L4 uses flit credits in selected domains and retains L3 on other paths.
    """
    if type(level) is not int or level not in (2, 3, 4) or domain not in ('SU', 'SO'):
        raise ValueError('Expected network level 2, 3 or 4 and domain SU or SO')
    if type(peers) is not int or peers < 0:
        raise ValueError('peers must be a nonnegative integer')
    if (any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
            for x in (payload_bytes, bandwidth_Bps, latency_s)) or not bandwidth_Bps):
        raise ValueError('Payload and latency must be nonnegative and rate positive, all finite')
    hops = spec.su_hops if domain == 'SU' else spec.so_hops
    full, remainder = divmod(payload_bytes, spec.payload_bytes)
    count = int(full) + bool(remainder)
    sample = min(count, spec.sample_packets)
    size = spec.payload_bytes + spec.header_bytes
    tail = (remainder or spec.payload_bytes) + spec.header_bytes if count else 0
    flits = level == 4 and domain in spec.l4_credit_domains
    per_full = math.ceil(size / spec.flit_bytes) if flits else 1
    per_tail = math.ceil(tail / spec.flit_bytes) if flits else int(count > 0)
    sampled_units = max(0, sample-1)*per_full + per_tail
    # Bound before allocating any flits. At most one credit or ECN response
    # plus XOFF and XON frames can be generated for each accepted unit.
    controls = 0
    if hops > 1 and level >= 3 and not flits:
        controls = int(spec.ecn_enabled) + 2*int(spec.pfc_enabled)
    if hops > 1 and flits:
        controls = 1
    if sampled_units*(hops + controls) > spec.max_sample_events:
        raise ValueError('Network window exceeds max_sample_events; reduce sample_packets or increase the budget')
    max_size = size if count > 1 else tail
    if count and hops > 1 and level >= 3 and (spec.flit_bytes if flits else max_size) > spec.buffer_bytes:
        raise ValueError('buffer_bytes must hold one complete packet (L3) or flit (L4)')
    sources = min(max(1, peers), spec.max_incast, max(1, sample)) if level > 2 and hops > 1 else 1
    packets = [size] * max(0, sample-1) + ([tail] if sample else [])
    wire = payload_bytes + count*spec.header_bytes
    if flits:
        wire = ((count-sample)*per_full + sampled_units)*spec.flit_bytes
    sampled_wire = sampled_units*spec.flit_bytes if flits else sum(packets)
    if not count or hops == 1 or level == 2:
        duration, stats = _pipeline(hops, packets, bandwidth_Bps, latency_s)
        if flits:
            duration = latency_s + sampled_wire/bandwidth_Bps if count else 0.
            stats.update(sampled_flits=sampled_units, sampled_events=sampled_units)
    elif not flits:
        duration, stats = _finite_switch(spec, hops, packets, sources, bandwidth_Bps, latency_s)
    else:
        duration, stats = _credit_switch(spec, hops, packets, sources, bandwidth_Bps, latency_s)
    largest = spec.flit_bytes if flits else max_size
    fill = latency_s + (hops-1)*largest/bandwidth_Bps if count else 0.
    # Charge latency and pipeline fill exactly once. Only the sampled excess
    # over ideal serialization is projected at a constant rate per wire byte.
    excess = max(0., duration - fill - sampled_wire/bandwidth_Bps) if level > 2 and hops > 1 else 0.
    service = fill + wire/bandwidth_Bps + (excess*wire/sampled_wire if count else 0.)
    if flits and hops > 1 and count:
        # A short sample might not even exhaust the initial credit window.
        slots = min(spec.credit_flits, spec.buffer_bytes // spec.flit_bytes)
        slot_s = spec.flit_bytes/bandwidth_Bps
        cycle_s = 2*slot_s + latency_s/hops + spec.credit_return_s
        waves = (wire//spec.flit_bytes-1)//slots
        service = max(service, fill + wire/bandwidth_Bps + waves*max(0., cycle_s - slots*slot_s))
    if not math.isfinite(service) or not math.isfinite(wire*hops):
        raise ValueError('Projected network service or traffic is not finite')
    return dict(domain=domain, level=level, hops=hops, ingress_sources=sources,
                service_s=service, wire_bytes=wire*hops, packet_count=count,
                sampled_packets=sample, sample_service_s=duration if count else 0.,
                projected=count > sample, sample_wire_bytes=sampled_wire*hops,
                control=('direct' if hops == 1 else 'fifo' if level == 2 else
                         'flit_credit' if flits else 'finite_fifo_delayed_feedback'),
                **stats)
