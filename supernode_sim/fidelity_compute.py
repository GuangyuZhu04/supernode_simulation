"""Fixed-work GEMM probes for homogeneous training projections.

The full shape enters integer multiplicities and addresses only. Replay one
representative output wave, a bounded cold panel window and one vector
requantization tile. None of these allocate the matrices or a per-core graph.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from heapq import heappop, heappush
from math import ceil, gcd, isfinite, isqrt
from typing import Annotated

from pydantic import Field, StrictInt, model_validator

from .config import Spec
from .fidelity_pipeline import ascend_pipeline
from .fidelity_vector import ascend_epilogue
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

    register_bytes: _Positive = 4096
    vector_latency_cycles: _Positive = 4
    vector_ii_cycles: _Positive = 1
    issue_interval_cycles: _Positive = 1
    max_outstanding: _Positive = 16
    noc_Bps: _Rate = 10e12
    dies: _Positive = 1
    inter_die_Bps: _Rate | None = None
    hbm_channels: _Positive = 16
    banks_per_channel: _Positive = 16
    row_bytes: _Positive = 2048
    row_open_cycles: _Positive = 24
    column_interval_cycles: _Positive = 2

    @model_validator(mode='after')
    def bounded_replay(self):
        if self.dies > 1 and (not self.inter_die_Bps or self.active_cores % self.dies
                              or self.hbm_channels % self.dies):
            raise ValueError('Multiple dies require inter_die_Bps and evenly divisible cores and HBM channels')
        if self.row_bytes % self.line_bytes:
            raise ValueError('row_bytes must contain whole cache lines')
        if self.ub_bank_bytes % 4 or self.ub_stride_bytes % self.ub_bank_bytes:
            raise ValueError('UB needs whole FP32 words and ub_stride_bytes aligned to ub_bank_bytes')
        if self.register_bytes < self.vector_lanes * self.ub_bank_bytes:
            raise ValueError('register_bytes must fit one full vector')
        lines = _div(self.tile_m * self.tile_k, self.line_bytes) + _div(self.tile_n * self.tile_k, self.line_bytes)
        if self.sample_tiles * self.sample_k_slices * lines > 65536:
            raise ValueError('Sample exceeds 65536 cache accesses. Reduce sample_tiles or sample_k_slices.')
        if _div(self.tile_m * self.tile_n * 4, self.vector_lanes * self.ub_bank_bytes) > 2048:
            raise ValueError('Tile exceeds 2048 vector groups. Reduce tile_m or tile_n.')
        return self


def _packed_lines(d, k, td, tk, line):
    """Compulsory lines for independently aligned byte panels including edge panels."""
    rows, tail = divmod(d, td)
    slices, final = divmod(k, tk)
    return (rows * slices * _div(td * tk, line) + rows * _div(td * final, line)
            + slices * _div(tail * tk, line) + _div(tail * final, line))


def _line_group(spec, level, m, n, k, input_bytes):
    """Adjacent lines can share one state if every panel touches them together.

    Taking the GCD with the set count keeps each lane in a distinct LRU set
    with an identical access history. At L4, also keep each group inside one
    channel stripe, so bank and open-row histories agree across its lanes.
    Include edge panels and the full pitches even for sub-tile matrices.
    """
    width = gcd(spec.l2_sets, spec.hbm_channels) if level == 4 else spec.l2_sets
    for dim, tile in ((m, spec.tile_m), (n, spec.tile_n)):
        for d in (tile, dim % tile):
            for depth in (spec.tile_k, k % spec.tile_k):
                width = gcd(width, _div(d * depth * input_bytes, spec.line_bytes))
    return width


def _memory(spec, level, m, n, k, rows, cols, slices, hbm_Bps, *, input_bytes=1, reuse=None):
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
    channels, banks = {}, {}
    row_hits = remote = 0
    a_pitch, b_pitch = _div(tm * tk * input_bytes, line), _div(tn * tk * input_bytes, line)
    if nr * nc * ns * (a_pitch + b_pitch) > 65536:
        raise ValueError('Typed GEMM sample exceeds 65536 cache accesses')
    b_base = rows * slices * a_pitch
    width = _line_group(spec, level, m, n, k, input_bytes)
    num_sets = spec.l2_sets // width
    stripes = spec.hbm_channels // width
    dies = spec.dies

    def panel(operand, base, size, requester):
        nonlocal row_hits, remote
        count = _div(size, line)
        accesses[operand] += count
        for addr in range(base // width, (base + count) // width):
            bucket = sets[addr % num_sets]
            if addr in bucket:
                bucket.move_to_end(addr)
                continue
            misses[operand] += width
            if len(bucket) == spec.l2_ways:
                bucket.popitem(last=False)
            bucket[addr] = None
            if level == 4:
                # Stripe lines across channels, then contiguous columns within an open row.
                pos, channel = divmod(addr, stripes)
                # The requesting die owns every dies-th line of the stripe.
                first_local = (requester - channel * width) % dies
                remote += width - _div(width - first_local, dies)
                row, bank = divmod(pos // (spec.row_bytes // line), spec.banks_per_channel)
                key = (channel, bank)
                previous, busy = banks.get(key, (None, 0))
                row_hits += width if previous == row else 0
                busy += spec.column_interval_cycles + (0 if previous == row else spec.row_open_cycles)
                banks[key] = row, busy
                channels[channel] = channels.get(channel, 0) + 1

    # Stratify the sample across K. A short contiguous prefix may visit
    # just one open row per channel, spuriously serializing all later rows.
    for index in range(ns):
        s = index * slices // ns
        kd = min(tk, k - s * tk)
        for i in range(nr):
            for j in range(nc):
                # Output tiles and channels both use round-robin die placement.
                requester = (i * cols + j) % spec.dies
                panel(0, (i * slices + s) * a_pitch, min(tm, m - i * tm) * kd * input_bytes, requester)
                panel(1, b_base + (j * slices + s) * b_pitch, min(tn, n - j * tn) * kd * input_bytes, requester)

    # Estimate A and B misses independently. Every unique panel must be read
    # once even if the sample sees more reuse than the full GEMM permits.
    cold = [_packed_lines(d, k * input_bytes, td, tk * input_bytes, line) for d, td in ((m, tm), (n, tn))]
    fills = sum(max(c, _div(c * peers * miss, reads))
                for c, peers, miss, reads in zip(cold, [cols, rows], misses, accesses))
    cache = dict(sampled_tiles=nr * nc, sampled_k_slices=ns, sampled_accesses=sum(accesses),
                 sampled_misses=sum(misses), hit_fraction=1 - sum(misses) / sum(accesses),
                 compulsory_read_bytes=sum(cold) * line, projected_read_bytes=fills * line)
    if reuse is not None:
        # A block of cooperating cores walks K together. One fill per A/B
        # panel per block. The LRU sample remains a diagnostic, not a knob
        # for adjusting the working set. L2 still serves every core's reads.
        rm, rn = min(rows, reuse[0]), min(cols, reuse[1])
        footprint = (rm * a_pitch + rn * b_pitch) * line * spec.input_buffers
        if rm * rn > spec.active_cores or footprint > spec.l2_sets * spec.l2_ways * line:
            raise ValueError('L2 reuse group exceeds available cores or cache capacity')
        cache.update(reuse_tiles=[rm, rn], resident_panel_bytes=footprint,
                     sampled_projection_bytes=cache['projected_read_bytes'],
                     projected_read_bytes=(cold[0] * _div(cols, rn) + cold[1] * _div(rows, rm)) * line)
    controller = None
    if level == 4:
        # Concurrent banks share the channel bus. The worse of bus demand and
        # the longest bank service is an optimistic throughput bound, not an
        # extra latency added after the HBM service.
        bank_s = max(busy for _, busy in banks.values()) / spec.clock_hz
        channel_s = max(channels.values()) * line * spec.hbm_channels / hbm_Bps
        bridge_s = remote * line / spec.inter_die_Bps if remote else 0.
        read_rate = min(hbm_Bps, sum(misses) * line / max(bank_s, channel_s, bridge_s))
        controller = dict(row_hits=row_hits, row_opens=sum(misses) - row_hits,
                          remote_fills=remote, remote_fraction=remote/sum(misses),
                          bank_s=bank_s, channel_s=channel_s, inter_die_s=bridge_s,
                          sampled_channels=len(channels) * width, sampled_banks=len(banks) * width,
                          effective_read_Bps=read_rate)
    return cache, controller


def _epilogue(spec, level, elements, output_bytes=1):
    """In-order VLD → requantize → VST bundles, with RAW and register reuse edges."""
    granule = spec.ub_bank_bytes
    width = spec.vector_lanes * granule  # FP32 inputs
    groups = _div(4 * elements, width)
    unroll = min(groups, spec.vector_unroll)
    if level == 4:
        unroll = min(unroll, spec.register_bytes // width)
    pipes = dict(load=0, convert=0, store=0)
    inflight = []
    scalar = blocked = conflicts = 0
    registers = [0] * unroll
    # The strided lane sequence repeats after visiting this many banks.
    visited = spec.ub_banks // gcd(spec.ub_banks, spec.ub_stride_bytes // granule)

    def issue(pipe, ready, occupancy, latency):
        nonlocal scalar, blocked
        start = max(ready, pipes[pipe])
        if level == 4:
            start = max(scalar, start)
            while inflight and inflight[0] <= start:
                heappop(inflight)
            if len(inflight) == spec.max_outstanding:
                free = heappop(inflight)
                blocked += free - start
                start = free
            heappush(inflight, start + latency)
            scalar = start + spec.issue_interval_cycles
        pipes[pipe] = start + occupancy
        return start + latency

    for base in range(0, groups, unroll):
        batch = range(min(unroll, groups - base))
        counts = [min(width // 4, elements - (base + i) * (width // 4)) for i in batch]
        for i in batch:
            cycles = _div(4 * counts[i], granule * visited * spec.ub_read_ports)
            conflicts += cycles - 1
            registers[i] = issue('load', registers[i], cycles, cycles)
        for i in batch:
            service = ceil(counts[i] / spec.vector_ops_per_cycle)
            ii = max(service, spec.vector_ii_cycles) if level == 4 else service
            latency = service + spec.vector_latency_cycles - 1 if level == 4 else service
            registers[i] = issue('convert', registers[i], ii, latency)
        for i in batch:
            cycles = _div(counts[i] * output_bytes, spec.ub_banks * granule)
            registers[i] = issue('store', registers[i], cycles, cycles)
    return dict(cycles=max(registers), instructions=3 * groups, bank_conflict_cycles=conflicts,
                effective_unroll=unroll, outstanding_wait_cycles=blocked)


def compute_probe(spec: ComputeSpec, *, level: int, m: int, n: int, k: int,
                  peak_flops: float, hbm_Bps: float, ascend=None, input_bytes=1,
                  output_bytes=1, reuse=None) -> dict:
    """Project one launch-free GEMM. Supply *effective* whole-chip rates."""
    if (type(input_bytes) is not int or input_bytes not in (1, 2) or
            type(output_bytes) is not int or output_bytes not in (1, 2, 4)):
        raise ValueError('Expected one- or two-byte inputs and one-, two- or four-byte outputs')
    if reuse is not None and (len(reuse) != 2 or any(type(v) is not int or v < 1 for v in reuse)):
        raise ValueError('Expected a positive two-dimensional L2 reuse group')
    if type(level) is not int or level not in (2, 3, 4):
        raise ValueError('compute_probe supports levels 2, 3 and 4')
    if any(type(x) is not int or x <= 0 for x in (m, n, k)):
        raise ValueError('m, n, k must be positive integers')
    if any(type(rate) not in (float, int) or not isfinite(rate) or rate <= 0 for rate in (peak_flops, hbm_Bps)):
        raise ValueError('peak_flops and hbm_Bps must be finite and positive')
    tm, tn, tk = spec.tile_m, spec.tile_n, spec.tile_k
    rows, cols, slices = _div(m, tm), _div(n, tn), _div(k, tk)
    tiles = rows * cols
    waves = _div(tiles, spec.active_cores)
    reads = k * (m * cols + n * rows) * input_bytes
    writes = m * n * output_bytes
    hbm_reads, read_rate, shared_rate = reads, hbm_Bps, spec.l2_Bps
    cache = controller = vector = None
    if level >= 3:
        cache, controller = _memory(spec, level, m, n, k, rows, cols, slices, hbm_Bps,
                                    input_bytes=input_bytes, reuse=reuse)
        hbm_reads = cache['projected_read_bytes']
        elements = min(m, tm) * min(n, tn)
        vector = (_epilogue(spec, level, elements, output_bytes) if ascend is None else
                  ascend_epilogue(spec, level=level, elements=elements, vector=ascend.vector,
                                  output_bytes=output_bytes))
        if controller:
            read_rate = controller['effective_read_Bps']
            shared_rate = min(shared_rate, spec.noc_Bps)

    clock = spec.clock_hz
    transfer_s = max(reads / shared_rate, hbm_reads / read_rate)
    drain_s = writes / min(shared_rate, hbm_Bps)
    executed = 2 * tiles * slices * tm * tn * tk
    if ascend is not None:
        # L3+ drains through MTE3 after the vector epilogue's L0C→UB fill.
        output = spec if vector is None else spec.model_copy(update={
            'fixpipe_bytes_per_cycle': vector['active_aivs'] * ascend.mte3_bytes_per_cycle})
        pipeline = ascend_pipeline(
            output, level=level, m=m, n=n, k=k,
            cube_ops_per_cycle=min(ascend.cube_ops_per_cycle, peak_flops / clock / spec.active_cores),
            read_Bps=reads / transfer_s, write_Bps=min(shared_rate, hbm_Bps),
            epilogue_cycles=vector['cycles'] if vector else 0,
            issue_cycles=ascend.matrix_issue_interval_cycles, sync_cycles=ascend.sync_cycles_per_wave,
            tail_fraction=ascend.tail_fraction, input_bytes=input_bytes, output_bytes=output_bytes)
        duration = max(pipeline['pipeline_cycles']/clock, executed/peak_flops, transfer_s + drain_s)
        if not isfinite(duration) or duration <= 0:
            raise ValueError('Invalid Ascend GEMM service')
        pipeline['matrix_instructions_sampled'] = pipeline['sampled_instructions']
        if vector:
            pipeline['sampled_instructions'] += vector['instructions']
            pipeline['sampled_tiles'] += cache['sampled_tiles']
        return dict(**pipeline, level=level, shape=dict(m=m, n=n, k=k), service_s=duration,
                    logical_flops=2*m*n*k, executed_flops=executed, hbm_bytes=hbm_reads+writes,
                    l2_bytes=reads+writes, output_tiles=tiles, cache=cache, controller=controller,
                    vector=vector, sampled_accesses=cache['sampled_accesses'] if cache else 0)

    # One busiest tile per wave. Spread exact valid chip bytes uniformly over
    # waves, while retaining per-core padded compute and finite buffer stalls.
    wm, wn = min(m, tm), min(n, tn)
    load_rate = min(spec.mte2_bytes_per_cycle, (wm + wn) * k * waves * input_bytes / (clock * transfer_s))
    # The generic tile primitive stores its input dtype. Normalize the output
    # path only, retaining the true byte count in the chip-wide drain bound.
    store_rate = min(spec.fixpipe_bytes_per_cycle, wm * wn * waves * output_bytes / (clock * drain_s))
    store_rate *= input_bytes / output_bytes
    sample_k = k - max(0, slices - 2) * tk
    sample = simulate_tile_pipeline({
        'hardware_name': 'representative core', 'source': 'Synthetic balanced wave projection',
        'dtype': 'fp8' if input_bytes == 1 else 'bf16', 'matmul': dict(m=wm, n=wn, k=sample_k),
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
                scope='Packed panels, FP32 accumulation, balanced waves and one representative busy core. '
                      'L3+ cold LRU panel sample, write-through output and vector requantization proxy. '
                      'L4 row service applies to reads. No instruction trace or device measurement.')
