"""Fixed-work FP8 GEMM probes for homogeneous training projections.

The full shape enters integer multiplicities and addresses only. Replay one
representative output wave, with at most two K slices. This never allocates the matrices or a per-core graph.
"""
from __future__ import annotations

from math import isfinite
from typing import Annotated

from pydantic import Field, StrictInt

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



def compute_probe(spec: ComputeSpec, *, level: int, m: int, n: int, k: int,
                  peak_flops: float, hbm_Bps: float) -> dict:
    """Project one launch-free FP8 GEMM. Supply *effective* whole-chip rates."""
    if type(level) is not int or level != 2:
        raise ValueError('compute_probe supports level 2')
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
    # One busiest tile per wave. Spread exact valid chip bytes uniformly over
    # waves, while retaining per-core padded compute and finite buffer stalls.
    clock = spec.clock_hz
    wm, wn = min(m, tm), min(n, tn)
    transfer_s = reads / min(spec.l2_Bps, hbm_Bps)
    drain_s = writes / min(spec.l2_Bps, hbm_Bps)
    load_rate = min(spec.mte2_bytes_per_cycle, (wm + wn) * k * waves / (clock * transfer_s))
    store_rate = min(spec.fixpipe_bytes_per_cycle, wm * wn * waves / (clock * drain_s))
    sample_k = k - max(0, slices - 2) * tk
    sample = simulate_tile_pipeline({
        'hardware_name': 'representative core', 'source': 'Synthetic balanced wave projection',
        'dtype': 'fp8', 'matmul': dict(m=wm, n=wn, k=sample_k),
        'tile': dict(m=tm, n=tn, k=tk), 'input_buffers': spec.input_buffers,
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
                logical_flops=2 * m * n * k, executed_flops=executed, hbm_bytes=reads + writes,
                l2_bytes=reads + writes, output_tiles=tiles, waves=waves, wave_cycles=wave_cycles,
                pipeline_k_slices=min(2, slices), sampled_tiles=1,
                sampled_instructions=0, sampled_accesses=0,
                cache=None, vector=None, controller=None,
                scope='FP8 packed panels, FP32 accumulation, balanced waves and one representative busy core. '
                      'No instruction trace or device measurement.')
