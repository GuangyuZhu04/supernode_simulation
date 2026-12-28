"""Explicit activation saves/restores and directional host I/O resources."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import fsum
from typing import Literal

from pydantic import Field, StrictBool, model_validator

from .config import Spec
from .fidelity_kernels import Count, Label, Nonnegative, Rate


class HostLinks(Spec):
    h2d_Bps: Rate
    d2h_Bps: Rate
    dram_Bps: Rate
    full_duplex: StrictBool = True
    staging_bytes: Count | None = None


class Copy(Spec):
    node: Nonnegative
    direction: Literal['d2h', 'h2d']
    buffer: Label
    size: Count
    purpose: Literal['activation', 'input', 'checkpoint'] = 'activation'


class IOPlan(HostLinks):
    copies: list[Copy] = Field(min_length=1)

    @model_validator(mode='after')
    def unique(self):
        if len({c.node for c in self.copies}) != len(self.copies):
            raise ValueError('Duplicate host copy node')
        sizes = defaultdict(dict)
        for c in self.copies:
            if c.purpose != 'activation':
                if (c.purpose == 'input') != (c.direction == 'h2d'):
                    raise ValueError('Input goes to device and checkpoint goes to host')
                continue
            if c.direction in sizes[c.buffer]:
                raise ValueError('Repeated activation buffer direction')
            sizes[c.buffer][c.direction] = c.size
        if any(len(v) != 2 or v['h2d'] != v['d2h'] for v in sizes.values()):
            raise ValueError('Host save and restore must be paired and equal in size')
        return self


def apply_io(compiler, plan, jobs, caps):
    """One HBM direction per copy. The host DRAM budget is shared by both directions."""
    placement = compiler.schedule.physical
    if placement:
        homes = {p.rank: p.host for p in placement.placement}
    else:
        homes = {}
    copies = {x.node: x for x in plan.copies}
    found = set()
    loads = Counter()
    volumes = Counter()
    for job in jobs:
        item = copies.get(job['node'])
        if not item:
            continue
        found.add(item.node)
        rank = job.get('rank', compiler.graph.rank)
        host = homes.get(rank, f'rank{rank}')
        if job['kind'] != 'compute' or job.get('flops') != 0 or len(job['legs']) != 1:
            raise ValueError('Offload requires a dedicated single local DMA operation')
        leg = job['legs'][0]
        work = leg['work']
        if work[job.get('resource_prefix', '') + 'HBM'] != item.size:
            raise ValueError('Copy bytes disagree with local HBM requirement')
        (part,) = compiler.detail[job['recipe']]
        kernel = part['kernel']
        if kernel['kind'] != 'work' or kernel['read_bytes' if item.direction == 'h2d' else 'write_bytes']:
            raise ValueError('Incorrect host/board memory direction')
        job.update(
            io_direction=item.direction,
            io_purpose=item.purpose,
            io_host=host,
            io_buffer=item.buffer,
            io_bytes=item.size,
        )
        speed = plan.d2h_Bps if item.direction == 'd2h' else plan.h2d_Bps
        # A single half-duplex channel serializes seconds, not bytes, so it
        # can have distinct upload and download speeds.
        wire = f'io:{host}.' + (item.direction if plan.full_duplex else 'link')
        dram = f'io:{host}.dram'
        caps[wire] = speed if plan.full_duplex else 1.0
        work[wire] = item.size if plan.full_duplex else item.size / speed
        caps[dram] = plan.dram_Bps
        work[dram] = item.size
        volumes[item.direction] += item.size
        for key in (wire, dram):
            loads[key] += work[key]
    if found != copies.keys():
        raise ValueError('Unknown activation copy node')
    bound = max(v / caps[k] for k, v in loads.items())
    compiler.bounds['Compute'] = max(compiler.bounds['Compute'], bound)
    if caps is not compiler.capacities:
        compiler.capacities.update({k: caps[k] for k in loads})
    return dict(
        scope='shared_host' if placement else 'per_representative',
        d2h_bytes=volumes['d2h'],
        h2d_bytes=volumes['h2d'],
        bound_s=bound,
        resources={k: dict(demand=v, capacity=caps[k], bound_s=v / caps[k]) for k, v in loads.items()},
    )


def finish_io(plan, info, events, time):
    """Validate actual staging lifetimes. HBM relief is only a tensor lifetime estimate."""
    ordered = defaultdict(list)
    buffers = defaultdict(dict)
    for e in events:
        if 'io_direction' not in e:
            continue
        if e['io_purpose'] != 'activation':
            ordered[e['io_host']].extend([(e['start_s'], e['io_bytes']), (e['end_s'], -e['io_bytes'])])
        else:
            buffers[e.get('rank', 0), e['io_buffer']][e['io_direction']] = e
    rows = []
    for (rank, label), pair in buffers.items():
        save, restore = pair['d2h'], pair['h2d']
        if save['end_s'] > restore['start_s']:
            raise ValueError('Host reload started before activation save completed')
        size = save['io_bytes']
        host = save['io_host']
        ordered[host].extend([(save['start_s'], size), (restore['end_s'], -size)])
        rows.append(
            dict(
                rank=rank,
                host=host,
                buffer=label,
                bytes=size,
                save_s=save['start_s'],
                saved_s=save['end_s'],
                restore_s=restore['start_s'],
                restored_s=restore['end_s'],
                off_device_s=restore['start_s'] - save['end_s'],
            )
        )
    peaks = {}
    for host, edges in ordered.items():
        held = high = 0
        for _, delta in sorted(edges):
            held += delta
            high = max(high, held)
        if held or (plan.staging_bytes and high > plan.staging_bytes):
            raise ValueError(f'Host staging capacity exceeded for {host}: {high} bytes')
        peaks[host] = high
    if time + 1e-10 < info['bound_s']:
        raise ArithmeticError('Host traffic exceeds physical capacity')
    info.update(
        buffers=rows,
        peak_staging_bytes=peaks,
        off_device_byte_seconds=fsum(x['bytes'] * x['off_device_s'] for x in rows),
    )
    return info
