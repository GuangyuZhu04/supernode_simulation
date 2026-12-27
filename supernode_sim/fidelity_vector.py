"""Bounded V100 FP32 accumulator epilogue for representative training tiles.

NPUSim's BiProf v100 constants describe capacities and directional port peaks.
The layout, scheduling and conversion of conflicts to service cycles are model
assumptions. No hardware instructions are decoded here.
"""
from __future__ import annotations

from heapq import heappop, heappush
from math import ceil, gcd, isfinite
from typing import Annotated, Literal

from pydantic import Field, StrictInt, model_validator

from .config import Spec


_Rate = Annotated[float, Field(gt=0, strict=True)]


class AscendVector(Spec):
    """UB capacity and port rates per AIV, except the shared L0C read port."""
    path: Literal['simd', 'simt'] = 'simd'
    access: Literal['contiguous', 'gather', 'scatter', 'gather_scatter'] = 'contiguous'
    indexed_stride_bytes: StrictInt | None = Field(default=None, gt=0)
    aiv_per_core: StrictInt = Field(default=2, ge=1, le=2)
    ub_bytes: StrictInt = Field(default=262144, gt=0)
    l0c_read_bytes_per_cycle: _Rate = 512
    l0c_to_ub_bytes_per_cycle: _Rate = 128
    simd_read_bytes_per_cycle: _Rate = 512
    simd_write_bytes_per_cycle: _Rate = 256
    simt_read_bytes_per_cycle: _Rate = 128
    simt_write_bytes_per_cycle: _Rate = 128

    @model_validator(mode='after')
    def indexed_layout(self):
        if self.indexed_stride_bytes is not None:
            if self.access == 'contiguous':
                raise ValueError('indexed_stride_bytes requires gather or scatter')
            if 'gather' in self.access and self.indexed_stride_bytes % 4:
                raise ValueError('FP32 gather needs a stride aligned to 4 bytes')
        return self


def _div(n, d):
    return (n + d - 1) // d


def _cycles(amount, rate):
    duration = amount / rate
    if not isfinite(duration) or duration <= 0:
        raise ValueError('Vector service must be finite and positive')
    return ceil(duration)


def _group_start(group, lanes, unit, stride):
    page, slot = divmod(group, stride // unit)
    return page * lanes * stride + slot * unit


def _footprint(size, group_bytes, unit, stride):
    """Interleave groups in stride gaps. Count the last full group and the tail."""
    if unit == stride:
        return size
    lanes = _div(group_bytes, unit)

    def end(group, used):
        last, offset = divmod(used - 1, unit)
        return _group_start(group, lanes, unit, stride) + last * stride + offset + 1

    full, tail = divmod(size, group_bytes)
    return max(end(full - 1, group_bytes) if full else 0, end(full, tail) if tail else 0)


def _indexed_conflicts(start, count, stride):
    # BiProf SharedPatterns groups distinct 8-byte blocks by address bits 7:3.
    # Repeated addresses in one block do not generate more conflicts.
    groups = {}
    for lane in range(count):
        block = (start + lane * stride) // 8
        groups.setdefault(block % 32, set()).add(block)
    return max(map(len, groups.values())) - 1


def _memory_op(spec, vector, count, width, group, *, writing, base, output_bytes=1):
    simt = vector.path == 'simt'
    indexed = ('scatter' if writing else 'gather') in vector.access
    unit = output_bytes if writing else 4
    if writing:
        rate = vector.simt_write_bytes_per_cycle if simt else vector.simd_write_bytes_per_cycle
    else:
        rate = vector.simt_read_bytes_per_cycle if simt else vector.simd_read_bytes_per_cycle
    transfer = _cycles(count * unit, rate)
    if simt or indexed:
        # SIMT_LDS/STS or RV_VGATHER2/RV_VSCATTER only. Assume one serialized
        # round per distinct block in the busiest bank group.
        stride = (vector.indexed_stride_bytes or spec.ub_stride_bytes) if indexed else unit
        start = base + _group_start(group, width, unit, stride)
        conflicts = _indexed_conflicts(start, count, stride)
        cycles = max(transfer, 1 + conflicts)
        return cycles, cycles - transfer, conflicts

    # Ordinary SIMD uses the study's UB granule and port assumptions. A wide
    # packed transfer may require multiple rounds even without stride conflicts.
    beats = _div(count * unit, spec.ub_bank_bytes)
    step = 1 if writing else spec.ub_stride_bytes // spec.ub_bank_bytes
    ports = 1 if writing else spec.ub_read_ports
    visited = spec.ub_banks // gcd(spec.ub_banks, step)
    rounds = _div(beats, visited * ports)
    packed = _div(beats, spec.ub_banks * ports)
    cycles = max(transfer, rounds)
    return cycles, cycles - max(transfer, packed), rounds - packed


def _aiv(spec, vector, level, elements, width, output_bytes=1):
    stride = vector.indexed_stride_bytes or spec.ub_stride_bytes
    if 'gather' in vector.access:
        src = _footprint(4 * elements, 4 * width, 4, stride)
    elif vector.path == 'simd':
        src = _footprint(4 * elements, 4 * width, spec.ub_bank_bytes, spec.ub_stride_bytes)
    else:
        src = 4 * elements
    dst = elements * output_bytes
    if 'scatter' in vector.access:
        if stride % output_bytes:
            raise ValueError('Scatter stride must align to the output element size')
        dst = _footprint(dst, width * output_bytes, output_bytes, stride)
    if src + dst > vector.ub_bytes:
        raise ValueError(f'UB needs {src + dst} bytes per AIV, capacity is {vector.ub_bytes}')

    groups = _div(elements, width)
    unroll = min(groups, spec.vector_unroll, spec.register_bytes // (4 * width))
    # A slot holds the input and then its converted output until the store ends.
    registers = [0] * unroll
    pipes = dict(load=0, convert=0, store=0)
    inflight = []
    scalar = blocked = penalty = read_conflicts = write_conflicts = 0

    def issue(pipe, ready, occupancy, latency):
        nonlocal scalar, blocked
        start = max(ready, pipes[pipe])
        if level == 4:
            start = max(start, scalar)
            if len(inflight) == spec.max_outstanding and inflight[0] > start:
                blocked += inflight[0] - start
                start = inflight[0]
            while inflight and inflight[0] <= start:
                heappop(inflight)
            heappush(inflight, start + latency)
            scalar = start + spec.issue_interval_cycles
        pipes[pipe] = start + occupancy
        return start + latency

    for base in range(0, groups, unroll):
        counts = [min(width, elements - j * width) for j in range(base, min(base + unroll, groups))]
        for i, count in enumerate(counts):
            cycles, extra, conflicts = _memory_op(spec, vector, count, width, base + i, writing=False, base=0)
            penalty += extra
            read_conflicts += conflicts
            registers[i] = issue('load', registers[i], cycles, cycles)
        for i, count in enumerate(counts):
            service = _cycles(count, spec.vector_ops_per_cycle)
            ii = max(service, spec.vector_ii_cycles) if level == 4 else service
            latency = service + spec.vector_latency_cycles - 1 if level == 4 else service
            registers[i] = issue('convert', registers[i], ii, latency)
        for i, count in enumerate(counts):
            cycles, extra, conflicts = _memory_op(spec, vector, count, width, base + i, writing=True, base=src,
                                                  output_bytes=output_bytes)
            penalty += extra
            write_conflicts += conflicts
            registers[i] = issue('store', registers[i], cycles, cycles)
    return dict(elements=elements, cycles=max(registers), instructions=3 * groups,
                ub_required_bytes=src + dst, effective_unroll=unroll,
                read_conflicts=read_conflicts, write_conflicts=write_conflicts,
                bank_conflict_cycles=penalty, outstanding_wait_cycles=blocked)


def ascend_epilogue(spec, *, level: int, elements: int, vector: AscendVector, output_bytes=1) -> dict:
    """Stage one output tile in local UBs. The outer model drains to HBM."""
    if type(output_bytes) is not int or output_bytes not in (1, 2, 4):
        raise ValueError('Invalid vector output width')
    if type(level) is not int or level not in (3, 4) or type(elements) is not int or elements < 1:
        raise ValueError('Ascend epilogue requires level 3 or 4 and a positive integer element count')
    # BiProf models a 256-byte default vector or up to 32 threads per warp.
    width = min(spec.vector_lanes * spec.ub_bank_bytes // 4, 64 if vector.path == 'simd' else 32)
    groups = _div(elements, width)
    if groups > 2048:
        raise ValueError('Ascend tile exceeds 2048 vector groups. Reduce tile_m or tile_n.')
    active = min(groups, vector.aiv_per_core)
    share, remainder = divmod(groups, active)
    aivs = []
    # For a fixed tile, equal partitions have the same local UB layout,
    # instruction timing and conflicts. Keep a distinct record for each AIV.
    partitions = {}
    remaining = elements
    for index in range(active):
        count = min(remaining, (share + (index < remainder)) * width)
        if count not in partitions:
            partitions[count] = _aiv(spec, vector, level, count, width, output_bytes)
        aivs.append(dict(aiv=index, **partitions[count]))
        remaining -= count
    fill = max(_cycles(elements * 4, vector.l0c_read_bytes_per_cycle),
               _cycles(aivs[0]['elements'] * 4, vector.l0c_to_ub_bytes_per_cycle))
    totals = {key: sum(a[key] for a in aivs) for key in (
        'instructions', 'read_conflicts', 'write_conflicts', 'bank_conflict_cycles', 'outstanding_wait_cycles')}
    return dict(path=vector.path, access=vector.access, active_aivs=active, aivs=aivs,
                cycles=fill + max(a['cycles'] for a in aivs), l0c_to_ub_cycles=fill,
                ub_read_bytes=4 * elements, ub_write_bytes=elements * output_bytes,
                ub_required_bytes_per_aiv=max(a['ub_required_bytes'] for a in aivs),
                elements_per_group=width, effective_unroll=aivs[0]['effective_unroll'], **totals)
