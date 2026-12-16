"""Bounded projection of one rank's message over a homogeneous SU or SO path.

The sampled switch merges a bounded number of concurrent ingress ports onto
one egress. The ports stripe the *same total* traffic budget. Other hops are
equal-rate pipeline stages. No rank, switch or packet population is created
outside this representative window.
"""
from __future__ import annotations

import math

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


def network_probe(spec: NetworkSpec, *, level: int, domain: str, payload_bytes: float,
                  bandwidth_Bps: float, latency_s: float, peers: int) -> dict:
    """Project one representative message; queue/control metrics are sample-only.

    L2 is an equal-rate store-and-forward pipeline.
    """
    if type(level) is not int or level != 2 or domain not in ('SU', 'SO'):
        raise ValueError('Expected network level 2 and domain SU or SO')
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
    if sample*hops > spec.max_sample_events:
        raise ValueError('Network window exceeds max_sample_events; reduce sample_packets or increase the budget')
    max_size = size if count > 1 else tail
    packets = [size] * max(0, sample-1) + ([tail] if sample else [])
    wire = payload_bytes + count*spec.header_bytes
    sampled_wire = sum(packets)
    duration, stats = _pipeline(hops, packets, bandwidth_Bps, latency_s)
    service = latency_s + ((hops-1)*max_size + wire)/bandwidth_Bps if count else 0.
    if not math.isfinite(service) or not math.isfinite(wire*hops):
        raise ValueError('Projected network service or traffic is not finite')
    return dict(domain=domain, level=level, hops=hops, ingress_sources=1,
                service_s=service, wire_bytes=wire*hops, packet_count=count,
                sampled_packets=sample, sample_service_s=duration if count else 0.,
                projected=count > sample, sample_wire_bytes=sampled_wire*hops,
                control='direct' if hops == 1 else 'fifo',
                **stats)
