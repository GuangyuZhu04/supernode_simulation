"""Opt-in synchronous GEMM tile schedule for a scoped operator trace.

One core owns each output tile and accumulates all K slices in L0C. In a
wave, cores issue each stage in lockstep. MTE2 and FixPipe share the chip's
HBM/L2 paths, with the output drain completed before the next wave.
"""
from __future__ import annotations

from collections import deque
import math
from typing import Annotated, Literal

from pydantic import Field, StrictInt

from .config import Spec
from .core import DTYPE_BYTES


_Count = Annotated[StrictInt, Field(gt=0)]
_Rate = Annotated[float, Field(gt=0, strict=True)]
_Label = Annotated[str, Field(pattern=r'\S')]
_TIMELINE_LIMIT = 128


class _Dimensions(Spec):
    m: _Count
    n: _Count
    k: _Count


class _Hardware(Spec):
    clock_hz: _Rate
    active_cores: _Count
    cube_ops_per_cycle: _Rate
    mte2_bytes_per_cycle: _Rate
    mte1_bytes_per_cycle: _Rate
    fixpipe_bytes_per_cycle: _Rate
    hbm_Bps: _Rate
    l2_Bps: _Rate
    l1_bytes: _Count
    l0a_bytes: _Count
    l0b_bytes: _Count
    l0c_bytes: _Count


class _Workload(Spec):
    hardware_name: _Label
    source: _Label
    dtype: Literal['bf16', 'fp16', 'fp32', 'int8', 'fp8']
    matmul: _Dimensions
    tile: _Dimensions
    input_buffers: StrictInt = Field(ge=1, le=2)
    hardware: _Hardware
    epilogue_cycles_per_tile: StrictInt = Field(default=0, ge=0)


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _cycles(work: int, rate: float) -> int:
    duration = work / rate
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Stage duration must be finite and positive')
    return math.ceil(duration)


def _schedule_wave(loads, *, buffers, copy_cycles, cube_cycles, epilogue_cycles,
                   drain_cycles, issue_cycles=0, record=None):
    """Replay one lockstep wave. A repeated load projects its last Cube increment.

    Full replay always uses multiplicity one. The bounded training probe can
    repeat a warmed-up full slice before replaying its distinct final slice.
    """
    l1_free = [0] * buffers
    l0_free = [0] * buffers
    # Load i waits for copy i-B, which waits for Cube i-2B.
    cube_ends = deque(maxlen=2 * buffers - 1)
    load = copy = cube = next_issue = issue_wait = slot_wait = projected = 0
    busy = dict.fromkeys(('mte2', 'mte1', 'cube', 'epilogue', 'fixpipe'), 0)
    overlap = {'mte2': 0, 'mte1': 0, 'fixpipe': 0}

    def stage(name, ready, duration, index=None, repeat=1, slot_free=0):
        nonlocal next_issue, issue_wait
        start = ready
        if issue_cycles and name != 'epilogue':
            # The front end may queue consumers before their data arrives.
            # Reusing an L1/L0 slot bounds the number of slices in flight.
            issued = max(slot_free, next_issue)
            start = max(ready, issued)
            issue_wait += repeat * (start - ready)
            next_issue = issued + issue_cycles
        busy[name] += repeat * duration
        if record is not None:
            record(name, start, duration, index)
        return start, start + duration

    for index, (duration, repeat) in enumerate(loads):
        slot = index % buffers
        ready = max(load, l1_free[slot])
        slot_wait += repeat * (ready - load)
        load_start, load = stage('mte2', ready, duration, index, repeat, l1_free[slot])
        for end in cube_ends:
            if end > load_start and end - cube_cycles < load:
                overlap['mte2'] += repeat * (min(load, end) - max(load_start, end - cube_cycles))
        ready = max(load, copy, l0_free[slot])
        slot_wait += repeat * (ready - max(load, copy))
        copy_start, copy = stage('mte1', ready, copy_cycles, index, repeat, l0_free[slot])
        # At most two slots, so copy cannot start before the previous Cube start.
        if copy_start < cube:
            overlap['mte1'] += repeat * (min(copy, cube) - copy_start)
        l1_free[slot] = copy
        previous = cube
        _, cube = stage('cube', max(copy, cube), cube_cycles, index, repeat)
        projected += (repeat - 1) * (cube - previous)
        cube_ends.append(cube)
        l0_free[slot] = cube
    if epilogue_cycles:
        _, cube = stage('epilogue', cube, epilogue_cycles)
    _, end = stage('fixpipe', cube, drain_cycles)
    return dict(cycles=end + projected, busy=busy, overlap=overlap, issue_tail=max(0, next_issue - end),
                issue_wait_cycles=issue_wait, slot_wait_cycles=slot_wait)


def _stage_diagnostics(core_busy, cube_overlap, used_cores, elapsed, drain_name='AIC_FIXP'):
    # Each pipe is serial. Sum intersections and unions across cores
    # before dividing, including partially occupied waves.
    pipes = {'mte2': 'AIC_MTE2', 'mte1': 'AIC_MTE1', 'cube': 'AIC_CUBE', 'fixpipe': drain_name}
    return {
        'basis': 'lockstep_wave_estimate',
        'modeled_aic_count': used_cores,
        'pipe_utilization': {'pipeline_util_summary': {
            name: {'mean': core_busy[key] / (used_cores * elapsed)} for key, name in pipes.items()
        }},
        'pipeline_overlap': {
            f'{pipes[key]}_vs_AIC_CUBE': overlap / (core_busy[key] + core_busy['cube'] - overlap)
            for key, overlap in cube_overlap.items()
        },
    }


def simulate_tile_pipeline(document: dict) -> dict:
    """Return isolated device service and physical work, excluding launch."""
    spec = _Workload.model_validate(document)
    hw, shape, tile = spec.hardware, spec.matmul, spec.tile
    size, buffers = int(DTYPE_BYTES[spec.dtype]), spec.input_buffers
    a, b = tile.m * tile.k * size, tile.n * tile.k * size
    required = {'l1_bytes': (a + b) * buffers, 'l0a_bytes': a * buffers,
                'l0b_bytes': b * buffers, 'l0c_bytes': tile.m * tile.n * 4}
    for key, amount in required.items():
        if amount > getattr(hw, key):
            raise ValueError(f'{key} needs {amount} bytes per core, capacity is {getattr(hw, key)}')

    rows, cols = _ceil_div(shape.m, tile.m), _ceil_div(shape.n, tile.n)
    slices = _ceil_div(shape.k, tile.k)
    tiles = rows * cols
    waves = _ceil_div(tiles, hw.active_cores)
    if max(tiles, waves * slices) > 1_000_000:
        raise ValueError('Tile replay exceeds 1,000,000 output tiles or wave K slices. Choose a smaller workload.')

    useful = 2 * shape.m * shape.n * shape.k
    ops = 2 * tile.m * tile.n * tile.k
    executed = ops * tiles * slices
    # No inter-tile reuse. The final K slice loads only valid elements.
    reads = size * shape.k * (shape.m * cols + shape.n * rows)
    writes = size * shape.m * shape.n
    local = tiles * slices * (a + b)
    copy_cycles = _cycles(a + b, hw.mte1_bytes_per_cycle)
    cube_cycles = _cycles(ops, hw.cube_ops_per_cycle)
    chip_rate = min(hw.hbm_Bps, hw.l2_Bps) / hw.clock_hz
    if not math.isfinite(chip_rate) or chip_rate <= 0:
        raise ValueError('Chip bandwidth per cycle must be finite and positive')

    busy = dict.fromkeys(('mte2', 'mte1', 'cube', 'epilogue', 'fixpipe'), 0)
    core_busy = dict.fromkeys(busy, 0)
    cube_overlap = {'mte2': 0, 'mte1': 0, 'fixpipe': 0}
    timeline = []

    def record(name, start, duration, k_slice):
        if len(timeline) < _TIMELINE_LIMIT:
            timeline.append({'wave': wave, 'cores': cores, 'k_slice': k_slice,
                             'stage': name, 'start_cycle': now + start, 'end_cycle': now + start + duration})

    now = 0
    for wave in range(waves):
        first = wave * hw.active_cores
        cores = min(hw.active_cores, tiles - first)
        read_sum = read_max = write_sum = write_max = 0
        for index in range(first, first + cores):
            row, col = divmod(index, cols)
            m = min(tile.m, shape.m - row * tile.m)
            n = min(tile.n, shape.n - col * tile.n)
            read_sum += (m + n) * size
            read_max = max(read_max, (m + n) * size)
            write_sum += m * n * size
            write_max = max(write_max, m * n * size)

        widths = (min(tile.k, shape.k - index * tile.k) for index in range(slices))
        loads = ((max(_cycles(read_sum * k, chip_rate), _cycles(read_max * k, hw.mte2_bytes_per_cycle)), 1)
                 for k in widths)
        replay = _schedule_wave(
            loads, buffers=buffers, copy_cycles=copy_cycles, cube_cycles=cube_cycles,
            epilogue_cycles=spec.epilogue_cycles_per_tile,
            drain_cycles=max(_cycles(write_sum, chip_rate), _cycles(write_max, hw.fixpipe_bytes_per_cycle)),
            record=record if len(timeline) < _TIMELINE_LIMIT else None)
        now += replay['cycles']
        for name, cycles in replay['busy'].items():
            busy[name] += cycles
            core_busy[name] += cycles * cores
        for name, cycles in replay['overlap'].items():
            cube_overlap[name] += cycles * cores

    # Normalize actual work by the full assigned capacity. Rounding, tails,
    # buffer stalls and drain bubbles belong to the schedule, not work.
    clock = hw.clock_hz
    core_rate = clock * hw.active_cores
    services = {
        'cube': executed / hw.cube_ops_per_cycle / core_rate,
        'mte2': reads / hw.mte2_bytes_per_cycle / core_rate,
        'mte1': local / hw.mte1_bytes_per_cycle / core_rate,
        'fixpipe': writes / hw.fixpipe_bytes_per_cycle / core_rate,
        'hbm': (reads + writes) / hw.hbm_Bps,
        'l2': (reads + writes) / hw.l2_Bps,
    }
    if spec.epilogue_cycles_per_tile:
        services['epilogue'] = tiles * spec.epilogue_cycles_per_tile / core_rate
    if any(not math.isfinite(s) or s <= 0 for s in [now / clock, *services.values()]):
        raise ValueError('Service durations must be finite and positive')
    diagnostics = _stage_diagnostics(core_busy, cube_overlap, min(tiles, hw.active_cores), now)
    return {
        'model_kind': 'synchronous_gemm_tile_pipeline',
        'workload': spec.model_dump(),
        'accounting': {
            'useful_ops': useful, 'executed_ops': executed, 'padding_ops': executed - useful,
            'hbm_read_bytes': reads, 'hbm_write_bytes': writes, 'hbm_bytes': reads + writes,
            'l2_bytes': reads + writes, 'mte1_bytes': local, 'required_buffer_bytes': required,
            'output_tiles': tiles, 'waves': waves, 'k_tiles_per_output': slices,
        },
        'resource_demands': [
            {'resource': name, 'service_s': seconds,
             'kind': 'compute' if name in ('cube', 'epilogue') else 'memory',
             'source': spec.source, 'evidence_kind': 'assumed'}
            for name, seconds in services.items()
        ],
        'pipeline_cycles': now, 'dependency_floor_s': now / clock,
        'stage_busy_cycles': busy, 'stage_diagnostics': diagnostics, 'timeline': timeline,
        'timeline_truncated': waves * (slices * 3 + 1 + bool(spec.epilogue_cycles_per_tile)) > len(timeline),
        'limitations': [
            'Synchronous row-major output waves, no split-K or prefetch across waves. Timeline groups stages by K slice.',
            'Packed inputs and output share dtype. L1 zero-pads edge tiles, L0C holds 32-bit accumulators.',
            'No cache reuse, bank conflicts, spills or instruction simulation. HBM/L2 see identical valid bytes.',
            'Isolated schedule excludes launch. External contention uses aggregate demands and a fixed schedule floor.',
        ],
    }


def operator_document(result: dict, *, kernel: str, trace_id: str) -> dict:
    """Build one GEMM operation for the scoped operator-trace binder."""
    if not kernel.strip() or not trace_id.strip():
        raise ValueError('kernel and trace_id must be nonempty')
    workload, work = result['workload'], result['accounting']
    return {
        'id': trace_id,
        'source': {'status': 'assumed', 'description': 'Modeled GEMM tile pipeline. ' + workload['source']},
        'operations': [{
            'kernel': kernel, 'matmul': workload['matmul'], 'flops': work['useful_ops'],
            'memory_bytes': work['hbm_bytes'], 'resource_demands': result['resource_demands'],
            'dependency_floor_s': result['dependency_floor_s'],
            'implementation': {'tile_pipeline': workload},
        }],
    }
