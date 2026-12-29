"""Opt-in, shape-scoped training kernels. Time in seconds, byte counts per rank.

Logical work, transferred bytes and measured service floors are independent.
The same estimator supplies the representative step and explicit replay DAGs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from math import isfinite
from statistics import median
from typing import Annotated, Literal

from pydantic import Field, StrictBool, StrictInt, StrictStr, model_validator

from .config import Source, Spec
from .fidelity_ascend import resolve_rates
from .fidelity_compute import ComputeSpec, compute_probe
from .fidelity_gemm import dataflow_probe, fp32_matrix_peak
from .fidelity_shapes import linear_axes
from .training_attention import causal_pairs

Count = Annotated[StrictInt, Field(gt=0)]
Nonnegative = Annotated[StrictInt, Field(ge=0)]
Rate = Annotated[float, Field(strict=True, gt=0)]
Delay = Annotated[float, Field(strict=True, ge=0)]
Efficiency = Annotated[float, Field(strict=True, gt=0, le=1)]
Label = Annotated[StrictStr, Field(pattern=r'\S')]
Precision = Literal['fp8', 'bf16']
Phase = Literal['forward', 'recompute', 'dgrad', 'wgrad']
WIDTH = {'fp8': 1, 'bf16': 2, 'fp32': 4}


class Matrix(Spec):
    m: Count
    n: Count
    k: Count
    dtype: Precision
    output: Literal['fp8', 'bf16', 'fp32'] = 'bf16'
    implementation: Label
    phase: Phase = 'forward'

    def identity(self):
        return (self.implementation, self.phase, self.dtype, self.output, self.m, self.n, self.k)


class MatrixRule(Matrix):
    efficiency: Efficiency
    tile: tuple[Count, Count, Count] | None = None
    reuse: tuple[Count, Count] | None = None
    floor_us: Delay = 0.0


class MatrixObservation(Matrix):
    run: Label
    duration_us: Rate


class Gemm(Matrix):
    kind: Literal['gemm'] = 'gemm'
    dtype: Literal['fp8', 'bf16', 'fp32']


class Flash(Spec):
    kind: Literal['flash'] = 'flash'
    lengths: list[Count] = Field(min_length=1, max_length=65536)
    heads: Count
    kv_heads: Count
    qk_dim: Count
    v_dim: Count
    window: Count | None = None
    phase: Literal['forward', 'backward', 'recompute'] = 'forward'
    dtype: Precision = 'bf16'
    partitions: Count = 1

    @model_validator(mode='after')
    def layout(self):
        if self.heads % self.kv_heads or sum(self.lengths) % self.partitions:
            raise ValueError('Flash requires complete head groups and divisible context')
        return self


class MegaMoE(Spec):
    kind: Literal['megamoe'] = 'megamoe'
    hidden: Count
    intermediate: Count
    rows: list[Nonnegative] = Field(min_length=1, max_length=65536)
    phase: Literal['forward', 'backward', 'recompute'] = 'forward'
    dtype: Precision = 'fp8'


class Auxiliary(Spec):
    kind: Literal['router', 'quantize', 'transpose', 'scatter', 'barrier', 'norm', 'activation']
    elements: Nonnegative = 0
    dtype: Literal['fp8', 'bf16', 'fp32'] = 'bf16'
    # Optional measured or compiler-derived totals replace the analytic estimates.
    bytes_moved: Nonnegative | None = None
    operations: Nonnegative | None = None
    launch_us: Delay = 0.0
    top_k: Count = 1

    @model_validator(mode='after')
    def check_work(self):
        if self.kind == 'barrier':
            if self.elements or self.bytes_moved or self.operations or not self.launch_us:
                raise ValueError('Barrier requires only a positive launch_us')
        elif not self.elements:
            raise ValueError('Auxiliary kernel needs elements')
        if self.kind != 'router' and self.top_k != 1:
            raise ValueError('Only router uses top_k')
        return self


Kernel = Annotated[Gemm | Flash | MegaMoE | Auxiliary, Field(discriminator='kind')]


class FlashOptions(Spec):
    query_tile: Count = 128
    key_tile: Count = 128
    kv_reuse: Count = 1
    efficiency: Efficiency | None = None
    softmax_ops_per_pair: Nonnegative = 5


class ExpertBackward(Spec):
    """Local algorithm choices. No EP sends or elapsed-time corrections."""
    schedule: Literal['pipelined', 'phased'] = 'phased'
    wgrad_dtype: Literal['input', 'bf16'] = 'input'
    split_k: Count = 1
    accumulate: StrictBool = False


class MoEOptions(Spec):
    projection_policy: Literal['pooled', 'grouped', 'dataflow'] = 'pooled'
    # Optionally keep one activation panel live across two forward N tiles.
    panel_policy: Literal['tile', 'paired'] = 'tile'
    gate_cache: Literal['save', 'checkpoint', 'recompute'] = 'save'
    rows_per_tile: Count = 128
    weight_reuse: Count = 1
    efficiency: Efficiency | None = None
    # Zero is a fused intermediate. One spill writes and reloads each activation.
    spill_bytes_per_element: Nonnegative = 0
    launch_us: Delay = 0.0
    rows: list[Nonnegative] | None = Field(default=None, min_length=1, max_length=65536)
    backward: ExpertBackward | None = None


class OperatorModel(Spec):
    source: Source
    fused_policy: Literal['aggregate', 'staged'] = 'aggregate'
    gemm_policy: Literal['fixed', 'dataflow'] = 'fixed'
    gemm_schedule: Literal['estimate', 'replay', 'search'] = 'estimate'
    calibration_scope: dict | None = None
    weight_dtype: Precision = 'fp8'
    gradient_dtype: Literal['bf16', 'fp32'] = 'bf16'
    # Local kernel overrides do not change ZeRO communication precision.
    role_dtype: dict[
        Literal[
            'attention.q',
            'attention.k',
            'attention.v',
            'attention.output',
            'moe.router',
            'moe.shared.gate_up',
            'moe.shared.down',
            'output',
            'flash',
            'megamoe',
        ],
        Literal['fp8', 'bf16', 'fp32'],
    ] = Field(default_factory=dict)
    rules: list[MatrixRule] = Field(default_factory=list, max_length=4096)
    tile: tuple[Count, Count, Count] | None = None
    reuse: tuple[Count, Count] | None = None
    bf16_peak_flops: Rate | None = None
    vector_flops: Rate | None = None
    flash: FlashOptions = Field(default_factory=FlashOptions)
    moe: MoEOptions = Field(default_factory=MoEOptions)
    # Explicit unmodeled work, per layer per training step. The native
    # attention/router projections already include their own GEMMs.
    auxiliary_per_layer: list[Auxiliary] = Field(default_factory=list, max_length=64)
    adam_effective_Bps: Rate | None = None

    @model_validator(mode='after')
    def no_duplicate(self):
        if self.gemm_schedule != 'estimate' and self.gemm_policy != 'dataflow':
            raise ValueError('GEMM wave scheduling requires gemm_policy=dataflow')
        if self.moe.backward and self.fused_policy != 'staged':
            raise ValueError('Explicit expert backward requires fused_policy=staged')
        if self.moe.projection_policy != 'pooled' and self.fused_policy != 'staged':
            raise ValueError('Grouped expert projections require fused_policy=staged')
        if self.moe.panel_policy == 'paired' and self.moe.projection_policy != 'dataflow':
            raise ValueError('Paired expert panels require projection_policy=dataflow')
        if self.gemm_policy == 'dataflow' and (self.rules or self.calibration_scope is not None):
            raise ValueError('GEMM dataflow cannot use fitted rules or calibration_scope')
        for role, dtype in self.role_dtype.items():
            if dtype == 'fp32' and (role != 'moe.router' or self.gemm_policy != 'dataflow'):
                raise ValueError('Strict fp32 role requires moe.router and gemm_policy=dataflow')
        if len({r.identity() for r in self.rules}) != len(self.rules):
            raise ValueError('Duplicate matrix tuning identity')
        return self


def _div(x, y):
    return (x + y - 1) // y


def calibration_scope(study):
    """Local services are independent of fleet size but not clocks or precision."""
    hw, rates, _ = resolve_rates(study)
    return dict(
        compute=study.compute.model_dump(mode='json'),
        ascend=study.ascend.model_dump(mode='json', exclude={'kernels'}) if study.ascend else None,
        fp8_flops=hw.fp8_flops,
        hbm_Bps=hw.hbm_Bps,
        hbm_efficiency=rates.hbm_efficiency,
        fp32_to_fp8_peak=rates.fp32_to_fp8_peak,
        compute_efficiency=rates.compute_efficiency,
    )


def _key_visits(length, tile, window):
    """Sum the key intervals touched by contiguous causal query blocks."""
    blocks = _div(length, tile)
    if window is None:
        return length + tile * blocks * (blocks - 1) // 2
    ramp = min(blocks, _div(window - 1, tile))
    return length + tile * ramp * (ramp - 1) // 2 + (blocks - ramp) * (window - 1)


def _result(kind, flops, hbm, arithmetic, memory, *, floor=0.0, launch=0.0, **extra):
    service = max(arithmetic, memory, floor) + launch
    if not all(isfinite(v) and v >= 0 for v in (flops, hbm, service)) or service <= 0:
        raise ValueError(f'Invalid service for {kind}')
    return dict(
        kind=kind,
        flops=flops,
        hbm_bytes=hbm,
        arithmetic_s=arithmetic,
        memory_s=memory,
        floor_s=floor,
        launch_s=launch,
        service_s=service,
        **extra,
    )


class KernelEstimator:
    """One scoped rate table. No cached timings shared between studies."""

    def __init__(self, study, level=4):
        if type(level) is not int or level not in range(5):
            raise ValueError('Expected a level from 0 to 4')
        hw, rates, chip = resolve_rates(study)
        self.options = study.operator_model or OperatorModel(source=study.source)
        if self.options.gemm_policy == 'dataflow' and (
            self.options.rules or self.options.calibration_scope is not None
        ):
            # Study objects can also be constructed via model_copy(update=...)
            # without running Pydantic validation.
            raise ValueError('GEMM dataflow cannot use fitted rules or calibration_scope')
        if self.options.calibration_scope is not None and self.options.calibration_scope != calibration_scope(
            study
        ):
            raise ValueError('Incompatible local hardware for fitted operator profile')
        self.rules = {r.identity(): r for r in self.options.rules}
        self.level = level
        self.compute = study.compute
        self.ascend = study.ascend
        self.bandwidth = hw.hbm_Bps * rates.hbm_efficiency
        self.efficiency = rates.compute_efficiency
        rated = chip['active_peak_flops'] if chip else hw.fp8_flops
        if chip:
            self.efficiency = rates.compute_efficiency * chip['mfu_peak_flops'] / rated
        self.peak = {'fp8': rated, 'bf16': min(rated / 2, self.options.bf16_peak_flops or rated / 2)}
        if self.options.gemm_policy == 'dataflow':
            self.peak['fp32'] = fp32_matrix_peak(study, hw, rates)
        self.vector = (
            self.options.vector_flops or hw.fp8_flops * rates.fp32_to_fp8_peak * rates.compute_efficiency
        )
        self.cache = {}
        self.probes = {}

    def fitted_rules(self, samples, *, fit_run, candidates):
        """Fit only on the selected run; never use held-out times to choose a tile.

        The achieved throughput is an effective rate proxy. Respect peak,
        capacity, padding and HBM bounds, and flag impossible observations.
        """
        if self.options.gemm_policy == 'dataflow':
            raise ValueError('GEMM dataflow does not support calibration')
        grouped = defaultdict(list)
        for sample in samples:
            if sample.run == fit_run:
                grouped[sample.identity()].append(sample)
        if not grouped:
            raise ValueError('No training samples for the selected run')
        if self.level < 2 or not candidates:
            raise ValueError('Tile selection requires level >= 2 and at least one tile')
        results = []
        for key, items in sorted(grouped.items()):
            g = Gemm(**items[0].model_dump(exclude={'run', 'duration_us'}))
            observed = median(it.duration_us for it in items)
            eff = 2 * g.m * g.n * g.k / (self.peak[g.dtype] * observed * 1e-6)
            alternatives = []
            for tile in candidates:
                # The Cube executes padded tiles. Infer rate from executed
                # work so a narrow edge is not penalized a second time.
                rule = MatrixRule(**g.model_dump(exclude={'kind'}), tile=tile, efficiency=1.0)
                padded = 2
                for dim, width in zip((g.m, g.n, g.k), rule.tile):
                    padded *= _div(dim, width) * width
                required = padded / (self.peak[g.dtype] * observed * 1e-6)
                try:
                    # Solve against the full pipeline, not achieved FLOPs/s
                    # multiplied by the same stalls a second time. Search only
                    # physically possible rates, with immutable byte demands.
                    row = self._trial(rule).gemm(g)
                except ValueError as exc:
                    alternatives.append(dict(tile=list(tile), error=str(exc)))
                    continue
                fastest = row['service_s'] * 1e6
                lo, hi = min(1.0, required), 1.0
                if fastest < observed and lo < hi:
                    for _ in range(9):
                        mid = (lo + hi) / 2
                        option = rule.model_copy(update={'efficiency': mid})
                        check = self._trial(option).gemm(g)
                        if abs(check['service_s'] * 1e6 - observed) < abs(row['service_s'] * 1e6 - observed):
                            row = check
                        if check['service_s'] * 1e6 > observed:
                            lo = mid
                        else:
                            hi = mid
                alternatives.append(
                    dict(
                        tile=list(tile),
                        predicted_us=row['service_s'] * 1e6,
                        required_fraction=required,
                        efficiency=row['efficiency'],
                        fastest_us=fastest,
                        hbm_bytes=row['hbm_bytes'],
                        compulsory_bytes=row['compulsory_bytes'],
                    )
                )
            valid = [v for v in alternatives if 'predicted_us' in v]
            if not valid:
                raise ValueError(f'No feasible candidate for {key}: {alternatives}')
            best = min(valid, key=lambda v: abs(v['predicted_us'] - observed))
            rule = MatrixRule(
                **g.model_dump(exclude={'kind'}), tile=best['tile'], efficiency=best['efficiency']
            )
            results.append(
                dict(
                    rule=rule.model_dump(mode='json'),
                    samples=len(items),
                    observed_us=observed,
                    achieved_fraction=eff,
                    exceeds_peak=best['required_fraction'] > 1,
                    candidates=alternatives,
                    pipeline_floor_exceeds_observation=best['fastest_us'] > observed,
                    memory_floor_exceeds_observation=best['hbm_bytes'] / self.bandwidth > observed * 1e-6,
                    predicted_us=best['predicted_us'],
                )
            )
        return results

    def _trial(self, rule):
        from copy import copy

        other = copy(self)
        other.cache, other.probes = {}, {}
        other.rules = {rule.identity(): rule}
        return other

    def evaluate(self, kernel):
        if isinstance(kernel, Gemm):
            return self.gemm(kernel)
        if isinstance(kernel, Flash):
            return self.flash(kernel)
        if isinstance(kernel, MegaMoE):
            return self.moe(
                kernel.hidden, kernel.intermediate, Counter(kernel.rows), kernel.phase, kernel.dtype
            )
        if isinstance(kernel, Auxiliary):
            return self.auxiliary(kernel)
        raise TypeError('Expected a validated training kernel')

    def gemm(self, g: Gemm):
        dataflow = self.options.gemm_policy == 'dataflow'
        if self.options.gemm_schedule != 'estimate' and not dataflow:
            raise ValueError('GEMM wave scheduling requires gemm_policy=dataflow')
        if g.dtype == 'fp32' and not dataflow:
            raise ValueError('Strict fp32 GEMM requires gemm_policy=dataflow')
        key = g.identity()
        if key in self.cache:
            return self.cache[key]
        rule = self.rules.get(key)
        tile = (rule and rule.tile) or self.options.tile
        reuse = (rule and rule.reuse) or self.options.reuse
        # The dataflow policy derives utilization from occupancy, traffic and
        # pipeline hazards. Its rate is an issue ceiling, not an achieved rate.
        eff = 1.0 if dataflow else (rule.efficiency if rule else self.efficiency)
        rate = self.peak[g.dtype] * eff
        spec = self.compute
        if tile:
            spec = ComputeSpec(**{**spec.model_dump(), **dict(zip(('tile_m', 'tile_n', 'tile_k'), tile))})
        width, out = WIDTH[g.dtype], WIDTH[g.output]
        logical = 2 * g.m * g.n * g.k
        compulsory = (g.m + g.n) * g.k * width + g.m * g.n * out
        hbm, executed, pipeline = compulsory, logical, 0.0
        extra = {}
        selected_tile = [spec.tile_m, spec.tile_n, spec.tile_k]
        if self.level >= 2:
            probe_fn = dataflow_probe if dataflow else compute_probe
            probe = probe_fn(
                spec,
                level=self.level,
                m=g.m,
                n=g.n,
                k=g.k,
                peak_flops=rate,
                hbm_Bps=self.bandwidth,
                ascend=self.ascend,
                input_bytes=width,
                output_bytes=out,
                reuse=reuse,
                **(dict(fixed_tile=tile is not None, schedule=self.options.gemm_schedule) if dataflow else {}),
            )
            if len(self.probes) < 2048:
                self.probes[key] = probe
            hbm = probe['hbm_bytes']
            executed = probe['executed_flops']
            pipeline = probe['service_s']
            extra = dict(
                l2_bytes=probe['l2_bytes'],
                l2_hit_fraction=(probe['cache'] or {}).get('hit_fraction'),
                waves=probe['waves'],
                pipeline_cycles=probe.get('pipeline_cycles', probe['waves'] * probe['wave_cycles']),
                sampled_accesses=probe['sampled_accesses'],
                sampled_tiles=probe['sampled_tiles'],
                sampled_instructions=probe['sampled_instructions'],
                effective_read_Bps=(probe['controller'] or {}).get('effective_read_Bps'),
            )
            if dataflow:
                extra.update(probe['dataflow'])
                selected_tile = extra.pop('selected_tile')
                reuse = probe['dataflow']['core_group']
        empirical = rule.floor_us * 1e-6 if rule and self.level else 0.0
        result = _result(
            'gemm',
            logical,
            hbm,
            executed / rate,
            hbm / self.bandwidth,
            floor=max(empirical, pipeline),
            executed_flops=executed,
            compulsory_bytes=compulsory,
            matched=bool(rule),
            efficiency=eff,
            effective_flops=rate,
            tile=selected_tile,
            reuse=list(reuse) if reuse and self.level >= 3 else None,
            requested_floor_s=empirical,
            **g.model_dump(exclude={'kind'}),
            **extra,
        )
        if dataflow:
            result.update(gemm_policy='dataflow', rate_basis='active_cube_peak',
                          default_compute_efficiency=self.efficiency,
                          modeled_utilization=logical / (rate * result['service_s']))
            if self.options.gemm_schedule != 'estimate':
                result['gemm_schedule'] = self.options.gemm_schedule
        # Bound a long-running trace importer's cache without global state.
        if len(self.cache) < 2048:
            self.cache[key] = result
        return result

    def flash(self, g: Flash):
        opt = self.options.flash
        q, kv = opt.query_tile, opt.key_tile
        width = WIDTH[g.dtype]
        tokens = sum(g.lengths)
        pairs = sum(causal_pairs(length, g.window) for length in g.lengths)
        back = g.phase == 'backward'
        # Q, O, and in backward also dO and dQ. No materialized S x S scores.
        query_bytes = tokens * g.heads * ((g.qk_dim + g.v_dim) * width + 4)  # logsumexp
        if back:
            query_bytes += tokens * g.heads * (g.qk_dim + g.v_dim) * width
        kv_bytes = g.kv_heads * (g.qk_dim + g.v_dim) * width
        # A block of query tiles can share the K/V panel. Backward writes a
        # complete dK/dV once. Additional accumulation spill is not assumed.
        visited = sum(_key_visits(length, q, g.window) for length in g.lengths)
        reads = tokens if self.level < 2 else visited
        if self.level >= 3:
            reads = sum(_key_visits(length, q * opt.kv_reuse, g.window) for length in g.lengths)
            if opt.kv_reuse > self.compute.active_cores:
                raise ValueError('Flash reuse exceeds participating cores')
        scratch = (q * g.qk_dim + kv * (g.qk_dim + g.v_dim)) * width + 4 * q * (g.v_dim + kv + 2)
        if self.level >= 2 and scratch > self.compute.l1_bytes:
            raise ValueError('Flash working tile exceeds L1 capacity')
        if (
            self.level >= 3
            and opt.kv_reuse > 1
            and (
                kv * (g.qk_dim + g.v_dim) * width * self.compute.input_buffers
                > self.compute.l2_sets * self.compute.l2_ways * self.compute.line_bytes
            )
        ):
            raise ValueError('Flash KV reuse exceeds L2 capacity')
        hbm = (query_bytes + (reads + (tokens if back else 0)) * kv_bytes) / g.partitions
        l2 = (query_bytes + (visited + (tokens if back else 0)) * kv_bytes) / g.partitions
        flops = 2 * pairs * g.heads * (g.qk_dim + g.v_dim) * (2 if back else 1) / g.partitions
        vector = pairs * g.heads * opt.softmax_ops_per_pair * (2 if back else 1) / g.partitions
        rate = self.peak[g.dtype] * (opt.efficiency or self.efficiency)
        result = _result(
            'flash',
            flops,
            hbm,
            max(flops / rate, vector / self.vector),
            hbm / self.bandwidth,
            floor=l2 / self.compute.l2_Bps if self.level >= 2 else 0.0,
            pairs=pairs,
            local_pairs_per_head=pairs / g.partitions,
            score_hbm_bytes=0,
            l2_bytes=l2,
            vector_ops=vector,
            scratch_bytes=scratch,
            phase=g.phase,
            dtype=g.dtype,
            kv_rows=reads,
        )
        if self.options.fused_policy == 'staged':
            from .fidelity_fused import flash

            return flash(self, g, result)
        return result

    def moe(self, hidden, intermediate, counts, phase, dtype):
        """Grouped gated MLP; input rows describe the whole local dispatch.

        No dispatch or combine bytes are charged here. They remain on the
        communication DAG. Tile padding changes arithmetic, not routed rows.
        """
        opt = self.options.moe
        rows = sum(m * n for m, n in counts.items())
        experts = sum(n for m, n in counts.items() if m)
        if rows <= 0 or not experts:
            raise ValueError('MegaMoE needs at least one active expert')
        passes = 2 if phase == 'backward' else 1
        block = opt.rows_per_tile
        blocks = sum(_div(m, block) * n for m, n in counts.items())
        if self.level >= 3 and opt.weight_reuse > self.compute.active_cores:
            raise ValueError('Expert reuse exceeds participating cores')
        loads = (
            experts
            if self.level < 2
            else sum(
                _div(m, block * (opt.weight_reuse if self.level >= 3 else 1)) * n for m, n in counts.items()
            )
        )
        padded = rows if self.level < 2 else blocks * block
        width = WIDTH[dtype]
        weights = 3 * hidden * intermediate
        flops = 2 * rows * weights * passes
        executed = 2 * padded * weights * passes
        # Forward and dgrad consume weights; wgrad emits one FP32 gradient.
        # The input and output activations are BF16 at the fusion boundary.
        activation = 4 * rows * hidden * passes
        spill = 2 * rows * intermediate * opt.spill_bytes_per_element * passes
        gradients = 4 * experts * weights if phase == 'backward' else 0
        hbm = loads * weights * width + activation + spill + gradients
        l2 = blocks * weights * width + activation + spill + gradients
        # A gate/up pair and one down-projection panel feed a local chunk
        # of the intermediate. Only a declared spill goes to external HBM.
        tk, tn = min(self.compute.tile_k, hidden), min(self.compute.tile_n, intermediate)
        panels = (block + 2 * tn) * tk * width * self.compute.input_buffers
        acc = block * tn * 4
        if self.level >= 2 and (panels > self.compute.l1_bytes or acc > self.compute.l0c_bytes):
            raise ValueError('MegaMoE working tile exceeds L1 or L0C capacity')
        if (
            self.level >= 3
            and opt.weight_reuse > 1
            and (
                2 * tk * tn * width * self.compute.input_buffers
                > self.compute.l2_sets * self.compute.l2_ways * self.compute.line_bytes
            )
        ):
            raise ValueError('Expert weight reuse exceeds L2 capacity')
        vector = rows * intermediate * 6 * passes
        rate = self.peak[dtype] * (opt.efficiency or self.efficiency)
        result = _result(
            'megamoe',
            flops,
            hbm,
            max(executed / rate, vector / self.vector),
            hbm / self.bandwidth,
            floor=l2 / self.compute.l2_Bps if self.level >= 2 else 0.0,
            launch=opt.launch_us * 1e-6 if self.level else 0.0,
            active_experts=experts,
            rows=rows,
            padded_rows=padded,
            weight_reads=loads,
            spill_bytes=spill,
            l1_panel_bytes=panels,
            accumulator_bytes=acc,
            executed_flops=executed,
            l2_bytes=l2,
            vector_ops=vector,
            phase=phase,
            dtype=dtype,
        )
        if self.options.fused_policy == 'staged':
            from .fidelity_fused import moe

            return moe(self, hidden, intermediate, counts, phase, dtype, result)
        return result

    def auxiliary(self, g: Auxiliary):
        n, width = g.elements, WIDTH[g.dtype]
        # Per-element read/write ledger. Scales per 32 values, 32-bit
        # scatter indices. Explicit overrides support other implementations.
        ops, moved = {
            'router': (n * (2 + g.top_k), n * width * 2),
            'quantize': (3 * n, n * (width + 1) + _div(n, 32)),
            'transpose': (0, n * width * 2),
            'scatter': (n, n * (width * 2 + 4)),
            'norm': (6 * n, n * width * 2),
            'activation': (6 * n, n * width * 2),
            'barrier': (0, 0),
        }[g.kind]
        ops = ops if g.operations is None else g.operations
        moved = moved if g.bytes_moved is None else g.bytes_moved
        return _result(
            g.kind,
            ops,
            moved,
            ops / self.vector,
            moved / self.bandwidth,
            launch=g.launch_us * 1e-6,
            elements=n,
        )


def training_services(study, name, level, work, adam_service):
    """Expand only distinct shapes, still O(1) in the number of cards/layers.

    Keep the native useful FLOPs, communication and mandatory streaming ledger.
    A model family is replaced exactly once. Extra vector work is explicit.
    """
    estimator = KernelEstimator(study, level)
    model = study.models[name]
    local, h, mid = study.local_sequence_length, model.hidden, model.intermediate
    layers, heads = model.layers, h // model.head_dim
    kv_heads = model.kv_heads or heads
    opt = estimator.options
    dense = 'dense_and_shared'
    rows = []

    def add(family, role, calls, kernel, *, extra=False):
        if not calls:
            return
        detail = kernel if isinstance(kernel, dict) else estimator.evaluate(kernel)
        rows.append(dict(family=family, role=role, calls=calls, auxiliary=extra, **detail))

    # Use actual projection shapes and each gradient's own orientation.
    # Shared experts are separate from routed work; routing activation
    # bytes in the EP ledger are not included in the local expert kernels.
    for role, n, k, copies in [
        ('attention.q', h, h, layers),
        ('attention.k', kv_heads * model.head_dim, h, layers),
        ('attention.v', kv_heads * model.head_dim, h, layers),
        ('attention.output', h, h, layers),
        ('moe.router', model.experts, h, layers),
        ('moe.shared.gate_up', 2 * mid, h, layers * model.shared),
        ('moe.shared.down', h, mid, layers * model.shared),
        ('output', model.vocab, h, 1),
    ]:
        for phase in ('forward', 'recompute', 'dgrad', 'wgrad'):
            axes = linear_axes(local, k, n, phase)
            add(
                dense,
                role,
                copies,
                Gemm(
                    implementation=role,
                    phase=phase,
                    m=axes[0],
                    n=axes[1],
                    k=axes[2],
                    dtype=opt.role_dtype.get(role, opt.weight_dtype),
                    output='fp32' if phase == 'wgrad' or opt.role_dtype.get(role) == 'fp32' else 'bf16',
                ),
            )
    active = model.inventory(include_operator_weights=True)['active_params_by_operator'][dense]
    for role in ('word_embeddings', 'pre_norm', 'post_norm', 'final_norm'):
        # Preserve the existing model's forward-equivalent FLOP convention.
        f = int(8 * local * active.get(role, 0))
        if f:
            add(dense, role, 1, Auxiliary(kind='norm', elements=f // 8, operations=f))
    for aux in opt.auxiliary_per_layer:
        if aux.kind != 'barrier' or level:
            add(dense, aux.kind, layers, aux, extra=True)
    experts = model.experts // study.ep
    total = local * model.top_k
    if opt.moe.rows is not None:
        if len(opt.moe.rows) != experts or sum(opt.moe.rows) != total:
            raise ValueError('Expert rows must match local experts and total routed rows')
        counts = Counter(opt.moe.rows)
    else:
        q, r = divmod(total, experts)
        counts = Counter({q: experts - r, q + 1: r})
    for phase in ('forward', 'recompute', 'backward'):
        add(
            'causal_attention',
            'flash',
            layers,
            Flash(
                lengths=[study.sequence_length],
                heads=heads,
                kv_heads=kv_heads,
                qk_dim=model.head_dim,
                v_dim=model.head_dim,
                phase=phase,
                partitions=study.sequence_length // local,
                dtype=opt.role_dtype.get('flash', opt.weight_dtype),
            ),
        )
        add(
            'routed_experts',
            'megamoe',
            layers,
            estimator.moe(h, mid, counts, phase, opt.role_dtype.get('megamoe', opt.weight_dtype)),
        )

    services, compute = {}, {}
    for family, ledger in work.items():
        if family == 'adam':
            hw, rates, _ = resolve_rates(study)
            compute[family] = ledger['flops'] / (
                hw.fp8_flops * rates.compute_efficiency * rates.fp32_to_fp8_peak
            )
            services[family] = max(
                adam_service, ledger['hbm_bytes'] / (opt.adam_effective_Bps or estimator.bandwidth)
            )
            continue
        main = [r for r in rows if r['family'] == family and not r['auxiliary']]
        extra = [r for r in rows if r['family'] == family and r['auxiliary']]

        def total_of(key, items):
            return sum(r[key] * r['calls'] for r in items)

        if abs(total_of('flops', main) - ledger['flops']) > 1e-9 * ledger['flops']:
            raise ValueError(f'Detailed {family} does not cover the analytical work')
        compute[family] = total_of('arithmetic_s', main + extra)
        base = ledger['hbm_bytes']
        ledger.update(
            baseline_hbm_bytes=base,
            auxiliary_ops=total_of('flops', extra),
            hbm_bytes=max(base, total_of('hbm_bytes', main)) + total_of('hbm_bytes', extra),
        )
        services[family] = max(total_of('service_s', main), base / estimator.bandwidth) + total_of(
            'service_s', extra
        )
    return services, compute, rows, estimator.probes
