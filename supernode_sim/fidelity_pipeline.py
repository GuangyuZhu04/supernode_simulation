"""Bounded GEMM projection using the operator replay's lockstep wave scheduler."""
from __future__ import annotations

from collections import Counter
from math import ceil, isfinite

from .tile_pipeline import _ceil_div, _cycles, _schedule_wave, _stage_diagnostics


_K_WARMUP = 4
_K_BLOCK = 6  # Preserve both two- and three-slice issue patterns.


def _wave_groups(m, n, tm, tn, cores):
    """Yield multiplicity and (count, valid M, valid N) groups in at most five wave types."""
    rows, rm = divmod(m, tm)
    cols, rn = _ceil_div(n, tn), n % tn
    whole, spill = divmod(rows * cols, cores)
    # Among waves containing only full M rows, the count of N edges
    # differs by at most one. The prefix has floor(whole*cores/cols) edges.
    edges = cores // cols if rn else 0
    extra = whole * cores // cols - whole * edges if rn else 0
    for count, narrow in ((whole - extra, edges), (extra, edges + 1)):
        if count:
            yield count, ((cores - narrow, tm, tn), (narrow, tm, rn))

    remaining = cols if rm else 0
    if spill:
        # Only one wave can straddle the full and partial M rows.
        narrow = _ceil_div(spill, cols) if rn else 0
        take = min(cores - spill, remaining)
        corner = int(bool(rn) and take == cols)
        yield 1, ((spill - narrow, tm, tn), (narrow, tm, rn),
                  (take - corner, rm, tn), (corner, rm, rn))
        remaining -= take
    if remaining:
        # All except the very last wave contain only full N tiles.
        repeat, last = divmod(remaining - 1, cores)
        if repeat:
            yield repeat, ((cores, rm, tn),)
        corner = int(bool(rn))
        yield 1, ((last + 1 - corner, rm, tn), (corner, rm, rn))


def ascend_pipeline(spec, *, m, n, k, cube_ops_per_cycle, read_Bps, write_Bps,
                    epilogue_cycles, level, sync_cycles, issue_cycles, tail_fraction,
                    input_bytes=1, output_bytes=1) -> dict:
    """Project a packed GEMM with FP32 accumulation, excluding host launch.

    Callers supply effective *chip-wide* read/write rates after cache and
    controller modeling. Each transfer contends only with its per-core path.
    L4 dispatches MTE2, MTE1, Cube and output in order, with independent
    execution once issued. Wait counters are diagnostics, never added to
    the makespan a second time.
    """
    if type(input_bytes) is not int or input_bytes not in (1, 2) or (
            type(output_bytes) is not int or output_bytes not in (1, 2, 4)):
        raise ValueError('Invalid GEMM element width')
    if level not in (2, 3, 4) or any(type(v) is not int or v <= 0 for v in (m, n, k)):
        raise ValueError('Expected level 2, 3 or 4 and positive integer GEMM dimensions')
    if any(type(v) not in (int, float) or not isfinite(v) or v <= 0
           for v in (read_Bps, write_Bps, cube_ops_per_cycle)):
        raise ValueError('GEMM rates must be finite and positive')
    if (any(type(v) is not int or v < 0 for v in (epilogue_cycles, sync_cycles, issue_cycles))
            or not isfinite(tail_fraction) or tail_fraction < 0):
        raise ValueError('Cycle counts and tail_fraction must be finite and nonnegative')
    if level < 4:
        sync_cycles = issue_cycles = tail_fraction = 0
    tm, tn, tk = spec.tile_m, spec.tile_n, spec.tile_k
    cores, slots = spec.active_cores, spec.input_buffers
    required = dict(l1_bytes=(tm + tn) * tk * slots * input_bytes, l0a_bytes=tm * tk * slots * input_bytes,
                    l0b_bytes=tn * tk * slots * input_bytes, l0c_bytes=tm * tn * 4)
    for key, amount in required.items():
        if amount > getattr(spec, key):
            raise ValueError(f'{key} needs {amount} bytes per core, capacity is {getattr(spec, key)}')

    tiles = _ceil_div(m, tm) * _ceil_div(n, tn)
    waves = _ceil_div(tiles, cores)
    full, tail = divmod(k, tk)
    # Keep at least four warm-up slices, then repeat a complete six-slice
    # block. Align the actual tail to the same phase as in full replay.
    blocks, remainder = divmod(max(0, full - _K_WARMUP), _K_BLOCK)
    widths = [(tk, 1)] * min(full, _K_WARMUP + remainder)
    if blocks:
        widths.extend([(tk, blocks)] * _K_BLOCK)
    sampled = len(widths)
    if tail:
        widths.append((tail, 1))
    copy = _cycles((tm + tn) * tk * input_bytes, spec.mte1_bytes_per_cycle)
    cube = _cycles(2 * tm * tn * tk, cube_ops_per_cycle)
    read_rate, write_rate = read_Bps / spec.clock_hz, write_Bps / spec.clock_hz
    busy, overlap = Counter(), Counter()
    elapsed = slot_wait = issue_wait = 0
    templates = list(_wave_groups(m, n, tm, tn, cores))
    for repeat, parts in templates:
        active = sum(c for c, _, _ in parts)
        read_sum = sum(c * (a + b) for c, a, b in parts) * input_bytes
        read_max = max(a + b for c, a, b in parts if c) * input_bytes
        write_sum = sum(c * a * b for c, a, b in parts) * output_bytes
        write_max = max(a * b for c, a, b in parts if c) * output_bytes
        loads = ((max(_cycles(read_sum * width, read_rate),
                      _cycles(read_max * width, spec.mte2_bytes_per_cycle)), mult)
                 for width, mult in widths)
        drain = max(_cycles(write_sum, write_rate), _cycles(write_max, spec.fixpipe_bytes_per_cycle))
        replay = _schedule_wave(loads, buffers=slots, copy_cycles=copy, cube_cycles=cube,
                                epilogue_cycles=epilogue_cycles, drain_cycles=drain,
                                issue_cycles=issue_cycles)
        for key, cycles in replay['busy'].items():
            busy[key] += cycles * active * repeat
        for key, cycles in replay['overlap'].items():
            overlap[key] += cycles * active * repeat
        # Only an exposed gap after the drain and barrier can delay the
        # following wave. There is no subsequent dispatch after the last.
        gap = max(0, replay['issue_tail'] - sync_cycles)
        elapsed += (replay['cycles'] + gap) * repeat
        issue_wait += (replay['issue_wait_cycles'] + gap) * repeat
        slot_wait += replay['slot_wait_cycles'] * repeat
    tail_cycles = ceil(replay['cycles'] * tail_fraction)
    elapsed += waves * sync_cycles + tail_cycles - gap
    issue_wait -= gap
    drain_name = 'AIC_FIXP' if level == 2 else 'MODELED_MTE3_OUT'
    diagnostics = _stage_diagnostics(busy, overlap, min(tiles, cores), elapsed, drain_name)
    expanded = len(widths) * len(templates)
    return dict(pipeline_cycles=elapsed, waves=waves, wave_cycles=elapsed / waves,
                stage_diagnostics=diagnostics, sampled_tiles=len(templates),
                pipeline_k_slices=min(2, _ceil_div(k, tk)), expanded_k_slices=expanded,
                sampled_instructions=3 * expanded + len(templates),
                projected_k_slices_per_wave=full - sampled, required_buffer_bytes=required,
                sync_cycles=waves * sync_cycles, issue_wait_cycles=issue_wait,
                slot_wait_cycles=slot_wait, tail_cycles=tail_cycles,
                scope='Lockstep packed wave estimate with FP32 accumulators. Up to 15 full K slices '
                      'plus the K tail per wave type. Longer K extrapolates a six-slice block. '
                      'L4 dispatch and slot waits can overlap. Tail skew extends the final wave once.')
