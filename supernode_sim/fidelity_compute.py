"""Fixed-work FP8 GEMM probes for homogeneous training projections.

The full shape enters integer multiplicities and addresses only. Replay one
representative output wave, a bounded cold panel window and one vector
requantization tile. None of these allocate the matrices or a per-core graph.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from math import ceil, isfinite, isqrt
from typing import Annotated

from pydantic import Field, StrictInt, model_validator

from .config import Spec
from .tile_pipeline import simulate_tile_pipeline


_Positive = Annotated[StrictInt, Field(gt=0)]
_Rate = Annotated[float, Field(gt=0, strict=True)]


def _div(x, y):
    return (x + y - 1) // y


class ComputeSpec(Spec):
    """Synthetic probe settings only. B/s values are chip-wide, cycle rates per core."""
    clock_hz: _Rate = 1e9
    active_cores: _Positive = 32
    tile_m: _Positive = 128
    tile_n: _Positive = 128
    tile_k: _Positive = 64
    input_buffers: StrictInt = Field(ge=1, le=2, default=2)
    mte2_bytes_per_cycle: _Rate = 256
    mte1_bytes_per_cycle: _Rate = 512
    fixpipe_bytes_per_cycle: _Rate = 256
    l1_bytes: _Positive = 524288
    l0a_bytes: _Positive = 65536
    l0b_bytes: _Positive = 65536
    l0c_bytes: _Positive = 131072
    l2_Bps: _Rate = 12e12

    sample_tiles: StrictInt = Field(ge=1, le=64, default=8)
    sample_k_slices: StrictInt = Field(ge=1, le=32, default=4)
    line_bytes: _Positive = 128
    l2_sets: _Positive = 16384
    l2_ways: _Positive = 8
    ub_banks: _Positive = 16
    ub_bank_bytes: _Positive = 32
    ub_stride_bytes: _Positive = 32
    ub_read_ports: _Positive = 1
    vector_lanes: StrictInt = Field(ge=1, le=256, default=16)
    vector_ops_per_cycle: _Rate = 128
    vector_unroll: _Positive = 8

    @model_validator(mode='after')
    def bounded_replay(self):
        if self.ub_bank_bytes % 4 or self.ub_stride_bytes % self.ub_bank_bytes:
            raise ValueError('UB needs whole FP32 words and ub_stride_bytes aligned to ub_bank_bytes')
        lines = _div(self.tile_m * self.tile_k, self.line_bytes) + _div(self.tile_n * self.tile_k, self.line_bytes)
        if self.sample_tiles * self.sample_k_slices * lines > 65536:
            raise ValueError('Sample exceeds 65536 cache accesses. Reduce sample_tiles or sample_k_slices.')
        if _div(self.tile_m * self.tile_n * 4, self.vector_lanes * self.ub_bank_bytes) > 2048:
            raise ValueError('Tile exceeds 2048 vector groups. Reduce tile_m or tile_n.')
        return self


def _packed_lines(d, k, td, tk, line):
    """Compulsory lines for independently line-aligned FP8 panels including edge panels."""
    rows, tail = divmod(d, td)
    slices, final = divmod(k, tk)
    return (rows * slices * _div(td * tk, line) + rows * _div(td * final, line)
            + slices * _div(tail * tk, line) + _div(tail * final, line))


def _memory(spec, m, n, k, rows, cols, slices):
    """Sample a two-dimensional block of adjacent output tiles, in K-major order."""
    tm, tn, tk = spec.tile_m, spec.tile_n, spec.tile_k
    line = spec.line_bytes
    nr = min(rows, isqrt(spec.sample_tiles))
    nc = min(cols, spec.sample_tiles // nr)
    nr = min(rows, spec.sample_tiles // nc)
    ns = min(slices, spec.sample_k_slices)
    # Touch only referenced sets. No array sized by configured cache or model.
    sets = defaultdict(OrderedDict)
    accesses, misses = [0, 0], [0, 0]
    a_pitch, b_pitch = _div(tm * tk, line), _div(tn * tk, line)
    b_base = rows * slices * a_pitch

    def panel(operand, base, size):
        for addr in range(base, base + _div(size, line)):
            accesses[operand] += 1
            bucket = sets[addr % spec.l2_sets]
            if addr in bucket:
                bucket.move_to_end(addr)
                continue
            misses[operand] += 1
            if len(bucket) == spec.l2_ways:
                bucket.popitem(last=False)
            bucket[addr] = None

    for s in range(ns):
        kd = min(tk, k - s * tk)
        for i in range(nr):
            for j in range(nc):
                panel(0, (i * slices + s) * a_pitch, min(tm, m - i * tm) * kd)
                panel(1, b_base + (j * slices + s) * b_pitch, min(tn, n - j * tn) * kd)

    # Estimate A and B misses independently. Every unique panel must be read
    # once even if the sample sees more reuse than the full GEMM permits.
    cold = [_packed_lines(m, k, tm, tk, line), _packed_lines(n, k, tn, tk, line)]
    fills = sum(max(c, _div(c * peers * miss, reads))
                for c, peers, miss, reads in zip(cold, [cols, rows], misses, accesses))
    cache = dict(sampled_tiles=nr * nc, sampled_k_slices=ns, sampled_accesses=sum(accesses),
                 sampled_misses=sum(misses), hit_fraction=1 - sum(misses) / sum(accesses),
                 compulsory_read_bytes=sum(cold) * line, projected_read_bytes=fills * line)
    return cache


def _epilogue(spec, elements):
    """In-order VLD → requantize → VST bundles, with RAW and register reuse edges."""
    granule = spec.ub_bank_bytes
    width = spec.vector_lanes * granule  # FP32 inputs, FP8 output
    groups = _div(4 * elements, width)
    unroll = min(groups, spec.vector_unroll)
    pipes = dict(load=0, convert=0, store=0)
    conflicts = 0
    registers = [0] * unroll

    def issue(pipe, ready, occupancy, latency):
        start = max(ready, pipes[pipe])
        pipes[pipe] = start + occupancy
        return start + latency

    for base in range(0, groups, unroll):
        batch = range(min(unroll, groups - base))
        counts = [min(width // 4, elements - (base + i) * (width // 4)) for i in batch]
        for i in batch:
            bank_load = {}
            for lane in range(_div(4 * counts[i], granule)):
                bank = lane * (spec.ub_stride_bytes // granule) % spec.ub_banks
                bank_load[bank] = bank_load.get(bank, 0) + 1
            cycles = _div(max(bank_load.values()), spec.ub_read_ports)
            conflicts += cycles - 1
            registers[i] = issue('load', registers[i], cycles, cycles)
        for i in batch:
            service = ceil(counts[i] / spec.vector_ops_per_cycle)
            registers[i] = issue('convert', registers[i], service, service)
        for i in batch:
            cycles = _div(counts[i], spec.ub_banks * granule)
            registers[i] = issue('store', registers[i], cycles, cycles)
    return dict(cycles=max(registers), instructions=3 * groups, bank_conflict_cycles=conflicts,
                effective_unroll=unroll, outstanding_wait_cycles=0)


def compute_probe(spec: ComputeSpec, *, level: int, m: int, n: int, k: int,
                  peak_flops: float, hbm_Bps: float) -> dict:
    """Project one launch-free FP8 GEMM. Supply *effective* whole-chip rates."""
    if type(level) is not int or level not in (2, 3):
        raise ValueError('compute_probe supports levels 2 and 3')
    if any(type(x) is not int or x <= 0 for x in (m, n, k)):
        raise ValueError('m, n, k must be positive integers')
    if any(type(rate) not in (float, int) or not isfinite(rate) or rate <= 0 for rate in (peak_flops, hbm_Bps)):
        raise ValueError('peak_flops and hbm_Bps must be finite and positive')
    tm, tn, tk = spec.tile_m, spec.tile_n, spec.tile_k
    rows, cols, slices = _div(m, tm), _div(n, tn), _div(k, tk)
    tiles = rows * cols
    waves = _div(tiles, spec.active_cores)
    reads = k * (m * cols + n * rows)
    writes = m * n
    hbm_reads, read_rate, shared_rate = reads, hbm_Bps, spec.l2_Bps
    cache = controller = vector = None
    if level >= 3:
        cache = _memory(spec, m, n, k, rows, cols, slices)
        hbm_reads = cache['projected_read_bytes']
        vector = _epilogue(spec, min(m, tm) * min(n, tn))

    # One busiest tile per wave. Spread exact valid chip bytes uniformly over
    # waves, while retaining per-core padded compute and finite buffer stalls.
    clock = spec.clock_hz
    wm, wn = min(m, tm), min(n, tn)
    transfer_s = max(reads / shared_rate, hbm_reads / read_rate)
    drain_s = writes / min(shared_rate, hbm_Bps)
    load_rate = min(spec.mte2_bytes_per_cycle, (wm + wn) * k * waves / (clock * transfer_s))
    store_rate = min(spec.fixpipe_bytes_per_cycle, wm * wn * waves / (clock * drain_s))
    sample_k = k - max(0, slices - 2) * tk
    sample = simulate_tile_pipeline({
        'hardware_name': 'representative core', 'source': 'Synthetic balanced wave projection',
        'dtype': 'fp8', 'matmul': dict(m=wm, n=wn, k=sample_k),
        'tile': dict(m=tm, n=tn, k=tk), 'input_buffers': spec.input_buffers,
        'epilogue_cycles_per_tile': vector['cycles'] if vector else 0,
        'hardware': dict(clock_hz=clock, active_cores=1, cube_ops_per_cycle=peak_flops / clock / spec.active_cores,
                         mte2_bytes_per_cycle=load_rate, mte1_bytes_per_cycle=spec.mte1_bytes_per_cycle,
                         fixpipe_bytes_per_cycle=store_rate, hbm_Bps=clock * max(load_rate, store_rate),
                         l2_Bps=clock * max(load_rate, store_rate), l1_bytes=spec.l1_bytes,
                         l0a_bytes=spec.l0a_bytes, l0b_bytes=spec.l0b_bytes, l0c_bytes=spec.l0c_bytes)})
    # For homogeneous full K slices, the two-slot schedule repeats every
    # max(load, copy, cube) cycles. With one slot, each copy must follow both
    # the next L1 fill and the previous Cube. The actual tail is in the replay.
    load, copy, cube = [e['end_cycle'] - e['start_cycle'] for e in sample['timeline'][:3]]
    interval = max(load, copy, cube) if spec.input_buffers == 2 else copy + max(load, cube)
    wave_cycles = sample['pipeline_cycles'] + max(0, slices - 2) * interval
    executed = 2 * tiles * slices * tm * tn * tk
    duration = max(waves * wave_cycles / clock, executed / peak_flops, transfer_s + drain_s)
    if not isfinite(duration) or duration <= 0:
        raise ValueError('Projected GEMM service must be finite and positive')
    return dict(level=level, shape=dict(m=m, n=n, k=k), service_s=duration,
                logical_flops=2 * m * n * k, executed_flops=executed, hbm_bytes=hbm_reads + writes,
                l2_bytes=reads + writes, output_tiles=tiles, waves=waves, wave_cycles=wave_cycles,
                pipeline_k_slices=min(2, slices), sampled_tiles=cache['sampled_tiles'] if cache else 1,
                sampled_instructions=vector['instructions'] if vector else 0,
                sampled_accesses=cache['sampled_accesses'] if cache else 0,
                cache=cache, vector=vector, controller=controller,
                scope='FP8 packed panels, FP32 accumulation, balanced waves and one representative busy core. '
                      'L3+ cold LRU panel sample, write-through output and vector requantization proxy. '
                      'No instruction trace or device measurement.')
