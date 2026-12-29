"""Rank-local chip resources for the untimed DAG.

The existing isolated kernel and protocol services stay in place. A leg's
work is simultaneous demand on multiple resources, never an additive delay.
Byte rates are effective bytes/s. AIC and AIV work is whole-chip seconds.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from math import ceil, fsum, isclose, isfinite
from typing import Literal

from pydantic import Field, StrictBool, model_validator

from .config import Source, Spec
from .fidelity_kernels import Label, Nonnegative, Rate, WIDTH
from .fidelity_moe_schedule import aiv_exchange_work
from .fidelity_residency import StreamPool, apply_residency


class BoardPlacement(Spec):
    """Equal stripes on each selected die, indexed relative to this rank."""

    engine_dies: list[Nonnegative] | None = Field(default=None, min_length=1)
    read_dies: list[Nonnegative] | None = Field(default=None, min_length=1)
    write_dies: list[Nonnegative] | None = Field(default=None, min_length=1)
    mapping: Literal['local_first', 'interleaved'] = 'local_first'
    path: Literal['auto', 'mte', 'sdma'] = 'auto'

    @model_validator(mode='after')
    def validate_masks(self):
        for mask in (self.engine_dies, self.read_dies, self.write_dies):
            if mask and len(mask) != len(set(mask)):
                raise ValueError('Duplicate die in board placement')
        return self


class BoardPlan(Spec):
    """A board model never accepts measured operator times or scaling factors."""

    source: Source = Field(default_factory=Source)
    rate_scope: Literal['chip', 'die'] = 'chip'
    ascend_out_scope: Literal['chip', 'die'] = 'chip'
    # Named double-buffered AIV programs. Opt in to directional OUT limits.
    streaming_parts: list[Label] = Field(default_factory=list)
    streaming_scope: Literal['program', 'board'] = 'program'
    hbm_Bps: Rate | None = None
    hbm_read_Bps: Rate | None = None
    hbm_write_Bps: Rate | None = None
    l2_Bps: Rate | None = None
    noc_Bps: Rate | None = None
    mte1_Bps: Rate | None = None
    mte2_Bps: Rate | None = None
    mte3_Bps: Rate | None = None
    fixpipe_Bps: Rate | None = None
    sdma_Bps: Rate | None = None
    # The shared bridge cuts across dies. This rate is always chip-wide.
    inter_die_Bps: Rate | None = None
    dma_uses_l2: StrictBool = False
    compute: BoardPlacement = Field(default_factory=BoardPlacement)
    hccl: BoardPlacement = Field(default_factory=BoardPlacement)
    ep: BoardPlacement = Field(default_factory=BoardPlacement)
    operations: dict[Label, BoardPlacement] = Field(default_factory=dict)
    parts: dict[Label, BoardPlacement] = Field(default_factory=dict)
    residency: list[StreamPool] = Field(default_factory=list)

    @model_validator(mode='after')
    def validate_streaming(self):
        if len(set(self.streaming_parts)) != len(self.streaming_parts):
            raise ValueError('Duplicate streaming part')
        if not self.streaming_parts and self.streaming_scope == 'board':
            raise ValueError('Directional board OUT requires streaming parts')
        return self


def board_study(study, plan: BoardPlan):
    """Resolve the analyzer's output scope before estimating local services.

    Keep the input manifest unmodified so a resolved graph can be rerun.
    The original resolve_rates() still enforces the installed chip limit
    and applies the configured efficiency exactly once.
    """
    if plan.ascend_out_scope == 'chip':
        return study
    if study.ascend is None:
        raise ValueError('Per-die Ascend output scope requires an Ascend profile')
    total = study.ascend.out_Bps * study.compute.dies
    if not isfinite(total):
        raise ValueError('Invalid aggregate Ascend output capacity')
    return study.model_copy(update={'ascend': study.ascend.model_copy(update={'out_Bps': total})})


def _memory_limit(compiler, plan):
    if not plan.streaming_parts:
        return compiler.est.bandwidth
    if not compiler.est.ascend or compiler.study.compute.input_buffers < 2:
        raise ValueError('Streaming transfers require Ascend and double buffering')
    # Installed aggregate bandwidth and analyzer OUT are distinct constraints.
    return compiler.study.hardware.hbm_Bps * compiler.study.assumptions.hbm_efficiency


def streaming_service(compiler, part, result):
    """Account for equal row stripes with concurrent MTE reads and writes.

    The first read and final write cannot overlap. For n equal-sized waves,
    the two-stage transfer takes max(R,W) + min(R,W)/n, also subject to
    installed total bandwidth. Board replay separately enforces shared cuts.
    """
    plan = compiler.schedule.board
    k = part.kernel
    if k.kind == 'work' and k.unit == 'vector':
        read, write = k.read_bytes, k.write_bytes
    elif k.kind in ('transpose', 'quantize') and k.bytes_moved is None:
        read = k.elements * WIDTH[k.dtype]
        write = result['hbm_bytes'] - read
    else:
        raise ValueError(f'Streaming part needs known vector I/O: {part.name}')
    installed = _memory_limit(compiler, plan)
    chip, spec = compiler.est.ascend, compiler.study.compute
    lanes = spec.active_cores * chip.vector.aiv_per_core
    # Two equal UB regions for input and output, each ping-ponged.
    chunk = chip.vector.ub_bytes // (2 * spec.input_buffers)
    if not chunk:
        raise ValueError('Insufficient UB for streaming buffers')
    waves = max(1, ceil(max(read, write) / (chunk * lanes)))
    bandwidth = compiler.est.bandwidth
    memory = max((read + write) / installed,
                 (max(read, write) + min(read, write) / waves) / bandwidth)
    return dict(result, memory_s=memory, service_s=max(memory, result['arithmetic_s']),
                streaming_waves=waves, hbm_read_bytes=read, hbm_write_bytes=write)


def _capacities(compiler, plan):
    """Convert explicit rates once. Inherited study rates remain chip-wide."""
    s = compiler.study.compute
    chip = compiler.study.ascend
    dies = s.dies
    issue = s.clock_hz * s.active_cores
    write = chip.mte3_bytes_per_cycle * chip.vector.aiv_per_core if chip else s.mte2_bytes_per_cycle
    physical = getattr(compiler.schedule, 'physical', None)
    endpoint = (
        (physical and physical.endpoint_Bps)
        or compiler.graph.endpoint_Bps
        or fsum(compiler.bandwidth.values())
    )

    def per_die(value, default):
        if value is None:
            return default / dies
        return value if plan.rate_scope == 'die' else value / dies

    aggregate = _memory_limit(compiler, plan)
    hbm = min(per_die(plan.hbm_Bps, aggregate), aggregate / dies)

    def directional(value):
        rate = per_die(value, hbm * dies)
        return min(rate, compiler.est.bandwidth / dies) if plan.streaming_parts else rate

    rates = {
        'AIC': 1.0 / dies,
        'AIV': 1.0 / dies,
        'MTE1': per_die(plan.mte1_Bps, s.mte1_bytes_per_cycle * issue),
        'MTE2': per_die(plan.mte2_Bps, s.mte2_bytes_per_cycle * issue),
        'MTE3': per_die(plan.mte3_Bps, write * issue),
        'FixPipe': per_die(plan.fixpipe_Bps, s.fixpipe_bytes_per_cycle * issue),
        'L2': per_die(plan.l2_Bps, s.l2_Bps),
        'NoC': per_die(plan.noc_Bps, s.noc_Bps),
        'SDMA': per_die(plan.sdma_Bps, 2 * endpoint),
        'HBM': hbm,
        'HBM.R': directional(plan.hbm_read_Bps),
        'HBM.W': directional(plan.hbm_write_Bps),
    }
    if plan.streaming_parts and plan.streaming_scope == 'program':
        rates['OUT'] = compiler.est.bandwidth / dies
    if physical and compiler.schedule.moe_dispatch:
        # Full expansion creates separate source and destination legs.
        # Let simultaneous UB reads and writes use their own ports, just
        # as max(read_service, write_service) does on a balanced endpoint.
        rates['AIV.R'] = rates['AIV.W'] = rates.pop('AIV')
    if not all(isfinite(v) and v > 0 for v in rates.values()):
        raise ValueError('Invalid board resource capacity')
    return rates, plan.inter_die_Bps or s.inter_die_Bps


@dataclass(frozen=True, slots=True)
class _Demand:
    read: float
    write: float
    aic: float = 0.0
    aiv: float = 0.0
    l2_read: float = 0.0
    l2_write: float = 0.0
    mte1: float = 0.0
    fix: float = 0.0
    estimated_split: bool = False


def _local(est, part):
    """Read an already-priced recipe, preserving its actual transfer ledger."""
    k, q = part['kernel'], part['result']
    total = q['hbm_bytes']
    if q.get('stages'):
        for stage in q['stages']:
            aic, aiv = stage['cube_s'], stage['vector_s']
            l2r, l2w = stage['l2_read_bytes'], stage['l2_write_bytes']
            yield _Demand(
                stage['hbm_read_bytes'],
                stage['hbm_write_bytes'],
                aic,
                aiv,
                l2r,
                l2w,
                l2r if aic else 0.0,
                l2w if aic else 0.0,
            )
        return
    if q['kind'] == 'gemm':
        output = q['m'] * q['n'] * WIDTH[q['output']]
        read = total - output
        l2r = q.get('l2_bytes', total) - output
        # A retained L1 panel is reread by each consuming matrix tile.
        panel = l2r
        if est.level >= 2 and q.get('tile'):
            tm, tn, _ = q['tile']
            m, n = q['m'], q['n']
            panel = (m * ((n + tn - 1) // tn) + n * ((m + tm - 1) // tm)) * q['k'] * WIDTH[q['dtype']]
        via_vector = q.get('output_path') == 'vector'
        yield _Demand(
            read,
            output,
            q['arithmetic_s'],
            q['m'] * q['n'] / est.vector if via_vector else 0.0,
            l2r,
            output,
            panel,
            0.0 if via_vector else output,
        )
        return
    if q['kind'] == 'work':
        matrix = k['unit'] != 'vector'
        read, write = k['read_bytes'], k['write_bytes']
        yield _Demand(
            read,
            write,
            q['arithmetic_s'] if matrix else 0.0,
            0.0 if matrix else q['arithmetic_s'],
            read,
            write,
            read if matrix else 0.0,
            write if matrix else 0.0,
        )
        return
    if q['kind'] in ('flash', 'megamoe'):
        # The aggregate baseline lacks per-stage direction. Its original
        # arithmetic used the slower of the matrix and vector demands.
        opt = est.options.flash if q['kind'] == 'flash' else est.options.moe
        rate = est.peak[q['dtype']] * (opt.efficiency or est.efficiency)
        aic = q.get('executed_flops', q['flops']) / rate
        aiv = q['vector_ops'] / est.vector
        half = q['l2_bytes'] / 2
        yield _Demand(total / 2, total / 2, aic, aiv, half, half, half, half, True)
        return
    # Exact split for analytic auxiliary kernels. A manually specified
    # total lacks direction, so retain the total and mark its equal split.
    estimated = k.get('bytes_moved') is not None
    read = total / 2
    if not estimated:
        size = k['elements'] * WIDTH[k['dtype']]
        read = size + (4 * k['elements'] if k['kind'] == 'scatter' else 0)
    yield _Demand(
        read,
        total - read,
        aiv=q['arithmetic_s'],
        l2_read=read,
        l2_write=total - read,
        estimated_split=estimated,
    )


def _project(d, route, dies, dma, cache_dma):
    """Return die-local demands; HBM and bridge bytes cross distinct cuts."""
    if route.path != 'auto':
        dma = route.path == 'sdma'
    if dma and (d.aic or d.aiv):
        raise ValueError('SDMA can move bytes but cannot replace arithmetic')
    engines = route.engine_dies or range(dies)
    out = Counter()

    def stripe(resource, amount):
        if amount:
            for die in engines:
                out[die, resource] += amount / len(engines)

    def memory(resource, amount, homes):
        if not amount:
            return
        share = amount / len(homes)
        for die in homes:
            out[die, resource] += share
            out[die, 'HBM'] += share
            # Local-first matches as much engine and controller demand as
            # possible on each die. Interleaved addresses choose the home
            # independently of where the requester runs.
            local = 0.0
            if die in engines:
                local = (
                    share / len(engines)
                    if route.mapping == 'interleaved'
                    else min(share, amount / len(engines))
                )
            remote = share - local
            if remote:
                out[None, 'D2D'] += remote
                out[die, 'NoC'] += remote

    memory('HBM.R', d.read, route.read_dies or engines)
    memory('HBM.W', d.write, route.write_dies or engines)
    read, write = max(d.l2_read, d.read), max(d.l2_write, d.write)
    stripe('NoC', read + write)
    if not dma or cache_dma:
        stripe('L2', read + write)
    if dma:
        stripe('SDMA', d.read + d.write)
    else:
        stripe('AIC', d.aic)
        stripe('AIV', d.aiv)
        stripe('MTE1', d.mte1)
        stripe('MTE2', read)
        stripe('MTE3', write - d.fix)
        stripe('FixPipe', d.fix)
    if any(v < 0 or not isfinite(v) for v in out.values()):
        raise ValueError('Invalid board demand')
    return out


def _charge_out(fields, dies, waves=1):
    # Unrelated programs, including network DMA, still arbitrate for the
    # original shared cut. Only matched bytes of the same program overlap.
    for die in range(dies):
        read = fields[die, 'HBM.R']
        write = fields[die, 'HBM.W']
        if read or write:
            fields[die, 'OUT'] = max(read, write) + min(read, write) / waves


def _aiv_ports(fields, dies, *, read=True, write=True):
    for die in range(dies):
        if work := fields.pop((die, 'AIV'), 0.0):
            if read:
                fields[die, 'AIV.R'] = work
            if write:
                fields[die, 'AIV.W'] = work


def _compute_legs(compiler, plan, job):
    """Mirror the compiler's grouped, per-part and serial-substage expansion."""
    if job.get('empty_expert_group'):
        return
    dies = compiler.study.compute.dies
    parts = compiler.detail[job['recipe']]
    serial = compiler.level and compiler.policy.part_stages
    grouped = Counter()
    estimated = 0.0
    for index, part in enumerate(parts):
        placement = plan.parts.get(part['name'], plan.operations.get(job['op'], plan.compute))
        demands = list(_local(compiler.est, part))
        if hit := job.get('cached_parts', {}).get(index):
            demands = [replace(demands[0], read=demands[0].read - hit)]
        projected = [_project(d, placement, dies, False, plan.dma_uses_l2) for d in demands]
        if compiler.schedule and compiler.schedule.physical and compiler.schedule.moe_dispatch:
            for fields in projected:
                # Local vector arithmetic competes with either direction.
                _aiv_ports(fields, dies)
        if plan.streaming_parts and plan.streaming_scope == 'program':
            for fields in projected:
                _charge_out(fields, dies, part['result'].get('streaming_waves', 1))
        scale = part['fraction']
        if serial and part['result'].get('serial_stages'):
            for _ in range(part['repeat']):
                for demand, fields in zip(demands, projected, strict=True):
                    yield (
                        {k: v * scale for k, v in fields.items()},
                        (scale * (demand.read + demand.write) if demand.estimated_split else 0.0),
                    )
            continue
        scale *= part['repeat']
        for demand, fields in zip(demands, projected, strict=True):
            if demand.estimated_split:
                estimated += scale * (demand.read + demand.write)
            for k, v in fields.items():
                grouped[k] += scale * v
        if serial:
            yield grouped, estimated
            grouped, estimated = Counter(), 0.0
    if not serial:
        yield grouped, estimated


def _placement_check(compiler, plan, jobs):
    dies = compiler.study.compute.dies
    for route in [plan.compute, plan.ep, plan.hccl, *plan.operations.values(), *plan.parts.values()]:
        for mask in (route.engine_dies, route.read_dies, route.write_dies):
            if mask and max(mask) >= dies:
                raise ValueError('Board placement die outside compute.dies')
    missing = plan.operations.keys() - {j['op'] for j in jobs}
    if missing:
        raise ValueError(f'Unknown board operations: {sorted(missing)}')
    local = {j['recipe'] for j in jobs if j['kind'] == 'compute'}
    names = {part['name'] for key in local for part in compiler.detail[key]}
    if plan.parts.keys() - names:
        raise ValueError(f'Unknown board parts: {sorted(plan.parts.keys() - names)}')
    if missing := set(plan.streaming_parts) - names:
        raise ValueError(f'Unknown streaming parts: {sorted(missing)}')
    if plan.streaming_parts:
        for op, recipe in {(j['op'], j['recipe']) for j in jobs if j['kind'] == 'compute'}:
            for part in compiler.detail[recipe]:
                if part['name'] in plan.streaming_parts:
                    route = plan.parts.get(part['name'], plan.operations.get(op, plan.compute))
                    if route.path == 'sdma' or 'streaming_waves' not in part['result']:
                        raise ValueError('Streaming parts require compiler pricing and an MTE path')


def apply_board(compiler, plan: BoardPlan, jobs, capacities) -> dict:
    """Attach resources after rank expansion and before creating a port audit.

    The original HBM demand is retained under its existing key. AIC and AIV
    replace the shared Compute constraint. Payload, protocol work, private
    duration floors and precedence edges are unchanged.
    """
    if not isinstance(plan, BoardPlan) or not jobs:
        raise ValueError('Expected a board plan and compiled jobs')
    _placement_check(compiler, plan, jobs)
    rates, bridge = _capacities(compiler, plan)
    residency = apply_residency(compiler, plan, jobs, rates)
    dies = compiler.study.compute.dies
    prefixes = {}
    for job in jobs:
        prefix = job.get('resource_prefix', '')
        rank = job.get('rank', compiler.graph.rank)
        if rank != prefixes.setdefault(prefix, rank):
            raise ValueError('Board resources must be rank-local')
    if prefixes.get('') != compiler.graph.rank or len(set(prefixes.values())) != len(prefixes):
        raise ValueError('Expected one board prefix for each rank including the primary')
    resources = {}
    keys = {}
    physical = dict(((i, k), rate) for i in range(dies) for k, rate in rates.items())
    if dies > 1:
        physical[None, 'D2D'] = bridge
    for prefix, rank in prefixes.items():
        names = {}
        for (die, res), cap in physical.items():
            name = prefix + 'board:' + (f'd{die}.' if die is not None else '') + res
            names[die, res] = name
            capacities[name] = cap
            resources[name] = dict(
                rank=rank,
                die=die,
                resource=res,
                capacity=cap,
                unit='chip_s' if res in ('AIC', 'AIV', 'AIV.R', 'AIV.W') else 'bytes',
                demand=0.0,
            )
        keys[prefix] = names
        capacities[prefix + 'HBM'] = rates['HBM'] * dies
    # expand_ranks() may have made a copy of the capacity map. The primary
    # port auditor and exported capacities must use the same constraints.
    if capacities is not compiler.capacities:
        compiler.capacities.update({name: capacities[name] for name in keys[''].values()})
        compiler.capacities['HBM'] = capacities['HBM']

    templates, transfers = {}, {}
    by_prefix = {rank: prefix for prefix, rank in prefixes.items()}
    estimated, counts = Counter(), Counter()

    def transfer_work(prefix, route, read, write, moe):
        token = prefix, id(route), read, write, moe
        if token in transfers:
            return transfers[token]
        aiv = aiv_exchange_work(compiler.study, read, write) if moe else 0.0
        sizes = _project(_Demand(read, write, aiv=aiv), route, dies, True, plan.dma_uses_l2)
        if moe and 'AIV.R' in rates:
            _aiv_ports(sizes, dies, read=bool(read), write=bool(write))
        if 'OUT' in rates:
            _charge_out(sizes, dies)
        values = {keys[prefix][k]: v for k, v in sizes.items()}
        # Many differently sized AllToAllV peer messages can share a DAG.
        # Cache common rounds without retaining one template per transfer.
        if len(transfers) < 8192:
            transfers[token] = values
        return values

    def charge(work, fields, rank):
        work.update(fields)
        counts[rank] += 1
        for name, amount in fields.items():
            resources[name]['demand'] += amount

    for job in jobs:
        prefix = job.get('resource_prefix', '')
        names = keys[prefix]
        rank = prefixes[prefix]
        compute = job['kind'] == 'compute'
        if compute:
            key = prefix, job['op'], job['recipe'], tuple(sorted(job.get('cached_parts', {}).items()))
            if key not in templates:
                templates[key] = [
                    ({names[k]: v for k, v in fields.items()}, split)
                    for fields, split in _compute_legs(compiler, plan, job)
                ]
            projections = templates[key]
            if len(projections) != len(job['legs']):
                raise ValueError(f'Board stages do not match compute recipe {job["recipe"]}')
        else:
            default = plan.ep if job['kind'] == 'ep' else plan.hccl
            route = plan.operations.get(job['op'], default)
            moe = job.get('moe_subtask', False)
        for i, leg in enumerate(job['legs']):
            work = leg['work']
            hbm = work.get(prefix + 'HBM', 0.0)
            if compute:
                fields, split = projections[i]
                estimated[rank] += split
                if not isclose(
                    fsum(fields.get(names[d, 'HBM'], 0.0) for d in range(dies)),
                    hbm,
                    rel_tol=1e-10,
                    abs_tol=1e-7,
                ):
                    raise ValueError(f'Board HBM does not reconcile at {job["op"]} leg {i}')
                work.pop(prefix + 'Compute', None)
            elif 'src' in leg or 'dst' in leg:
                src, dst = leg.get('src'), leg.get('dst')
                if src != rank or dst not in by_prefix or dst == src:
                    raise ValueError('Invalid physical source or destination board')
                peer = by_prefix[dst]
                received = work.get(peer + 'HBM', 0.0)
                if not isclose(hbm, leg['size']) or not isclose(received, leg['size']):
                    raise ValueError('Physical HBM requires one source read and one destination write')
                charge(work, transfer_work(peer, route, 0.0, received, moe), dst)
                fields = transfer_work(prefix, route, hbm, 0.0, moe)
            else:
                # Existing balanced endpoint accounting charges one read and
                # one write for each payload, irrespective of wire overhead.
                fields = transfer_work(prefix, route, hbm / 2, hbm / 2, moe)
            charge(work, fields, rank)

    by_rank = []
    for prefix, rank in prefixes.items():
        names = keys[prefix]
        for name in names.values():
            item = resources[name]
            bound = item['demand'] / item['capacity']
            if not isfinite(bound) or bound < 0:
                raise ValueError('Non-finite board service')
            item['bound_s'] = bound
        limit = max(names.values(), key=lambda k: resources[k]['bound_s'])
        read, write = (
            fsum(resources[names[d, r]]['demand'] for d in range(dies)) for r in ('HBM.R', 'HBM.W')
        )
        by_rank.append(
            dict(
                rank=rank,
                prefix=prefix,
                legs=counts[rank],
                bottleneck=limit,
                bound_s=resources[limit]['bound_s'],
                hbm_read_bytes=read,
                hbm_write_bytes=write,
                estimated_direction_bytes=estimated[rank],
                remote_bytes=resources[names[None, 'D2D']]['demand'] if dies > 1 else 0.0,
            )
        )
        if not prefix:
            if not isclose(read + write, compiler.ledger['HBM'], rel_tol=1e-8, abs_tol=1e-6):
                raise ArithmeticError('Primary board HBM byte ledger differs from compiler')
    # A slow peer may determine the global lower bound even when the
    # primary device finishes first. The payload ledger remains rank-local.
    compiler.bounds['HBM'] = max(
        item['bound_s'] for item in resources.values()
        if item['resource'].startswith('HBM') or item['resource'] == 'OUT'
    )
    compiler.bounds['Compute'] = max(
        item['bound_s'] for item in resources.values()
        if not item['resource'].startswith('HBM') and item['resource'] != 'OUT'
    )
    return dict(
        dies=dies,
        residency=residency,
        rate_scope=plan.rate_scope,
        ascend_out_scope=plan.ascend_out_scope,
        estimated_hbm_Bps=compiler.est.bandwidth,
        effective_hbm_Bps=capacities['HBM'],
        ranks=by_rank,
        resources=resources,
        bound_s=max(row['bound_s'] for row in by_rank),
        source=plan.source.model_dump(mode='json'),
    )


def finish_board(summary: dict, elapsed_s: float) -> dict:
    """Normalize by the global makespan, not the sum of per-rank times."""
    if not isfinite(elapsed_s) or elapsed_s <= 0:
        raise ValueError('Expected positive finite board makespan')
    for name, row in summary['resources'].items():
        bound = row['bound_s']
        if bound > elapsed_s and not isclose(bound, elapsed_s, rel_tol=1e-8, abs_tol=1e-12):
            raise ArithmeticError(f'Board service exceeds makespan for {name}')
        row['utilization'] = bound / elapsed_s
    summary.update(elapsed_s=elapsed_s, peak_utilization=summary['bound_s'] / elapsed_s)
    return summary
