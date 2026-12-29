"""Local, shape-driven FlashAttention and gated expert pipelines.

Stages count matrix work, vector operations, and transfers separately. One
wave traverses stages in order. Subsequent waves can overlap different units
but share each unit's throughput. This is an analytical, balanced pipeline,
not a trace of individual instructions or ranks. No collective traffic or
empirical service times enter these kernels.
"""

from __future__ import annotations

from math import isfinite

from .fidelity_shapes import flash_geometry, forward_panel_width, grouped_geometry


def _ceil(n, d):
    return (n + d - 1) // d


def _stage(
    name, *, logical=0, executed=None, extra=0, vector=0, read=0, write=0, l2_read=None, l2_write=None
):
    """Extra matrix work is excluded from useful and logical model FLOPs."""
    return dict(
        name=name,
        flops=logical,
        recompute_flops=extra,
        executed_flops=(logical if executed is None else executed) + extra,
        vector_ops=vector,
        hbm_read_bytes=read,
        hbm_write_bytes=write,
        l2_read_bytes=read if l2_read is None else l2_read,
        l2_write_bytes=write if l2_write is None else l2_write,
    )


def _pipeline(estimator, base, stages, rate, waves, *, phased=False, **details):
    """Charge fill/drain once, with a common resource limit in steady state."""
    l2_rate = estimator.compute.l2_Bps if estimator.level >= 2 else None
    for s in stages:
        s['hbm_bytes'] = s['hbm_read_bytes'] + s['hbm_write_bytes']
        s['l2_bytes'] = s['l2_read_bytes'] + s['l2_write_bytes']
        s['cube_s'] = s['executed_flops'] / s.get('matrix_rate', rate)
        s['vector_s'] = s['vector_ops'] / estimator.vector
        s['memory_s'] = s['hbm_bytes'] / estimator.bandwidth
        s['l2_s'] = s['l2_bytes'] / l2_rate if l2_rate else 0.0
        s['solo_s'] = max(s['cube_s'], s['vector_s'], s['memory_s'], s['l2_s'], s.get('wave_floor_s', 0))

    totals = {
        k: sum(s[k] for s in stages)
        for k in (
            'executed_flops',
            'recompute_flops',
            'vector_ops',
            'hbm_bytes',
            'l2_bytes',
            'cube_s',
            'vector_s',
            'memory_s',
            'l2_s',
        )
    }
    arithmetic = max(totals['cube_s'], totals['vector_s'])
    wave_floor = sum(s.get('wave_floor_s', 0) for s in stages)
    steady = max(arithmetic, totals['memory_s'], totals['l2_s'], wave_floor)
    # Below tile fidelity only the work and compulsory transfers are known.
    fill = max(0.0, sum(s['solo_s'] for s in stages) - steady) / waves if estimator.level >= 2 else 0.0
    floor = max(totals['l2_s'], wave_floor) if not fill else steady + fill
    service = steady + fill + base['launch_s']
    if phased and estimator.level:
        # The next gradient family waits for the preceding family to drain.
        # Cube and vector can still overlap within each phase.
        arithmetic = sum(max(s['cube_s'], s['vector_s']) for s in stages)
        floor = sum(s['solo_s'] for s in stages)
        fill = 0.0
        service = floor + base['launch_s']
        details.update(serial_stages=True, dependency_penalty_s=max(0.0, floor - steady))
    if not isfinite(service) or service <= 0:
        raise ValueError('Invalid staged kernel service')
    return {
        **base,
        **totals,
        **details,
        'stages': stages,
        'pipeline_waves': waves,
        'fill_drain_s': fill,
        'arithmetic_s': arithmetic,
        'floor_s': floor,
        'service_s': service,
    }


def _panels(length, tile, window):
    """Return query blocks, K/V rows visited and minimal live rectangles.

    A partial final block has fewer query rows. Key intervals are clipped to
    document and sliding-window boundaries before the causal mask is applied.
    The sums are closed-form even for extremely long documents.
    """
    blocks = _ceil(length, tile)
    ramp = blocks if window is None else min(blocks, _ceil(window - 1, tile))
    visits = length + tile * ramp * (ramp - 1) // 2
    if window is not None:
        visits += (blocks - ramp) * (window - 1)
    last = length - (blocks - 1) * tile
    last_keys = length if window is None else min(length, last + window - 1)
    return blocks, visits, tile * visits - (tile - last) * last_keys


def _merges(length, key_tile, window):
    """Online rescales, packing each row's valid keys in key_tile chunks."""
    w = length if window is None else min(window, length)
    blocks, tail = divmod(w, key_tile)
    return key_tile * blocks * (blocks - 1) // 2 + blocks * tail + (length - w) * ((w - 1) // key_tile)


def flash(estimator, g, base):
    """Query-stationary attention. No score or probability matrix in HBM.

    dQ stays local to a query block. dK and dV are reduced in FP32 within
    a reuse group. Across groups each additional contribution reads and
    writes a partial sum, with the final gradient emitted in the input dtype.
    L2 sees the corresponding updates at query-block granularity.
    """
    opt = estimator.options.flash
    tile = opt.query_tile
    width = 2 if g.dtype == 'bf16' else 1
    tokens = sum(g.lengths)
    blocks = count = area = merges = 0
    if estimator.level >= 2:
        for length in g.lengths:
            b, v, a = _panels(length, tile, g.window)
            blocks += b
            count += v
            area += a
            merges += _merges(length, opt.key_tile, g.window)
    else:
        count, area = tokens, base['pairs']
    p = g.partitions
    reads = base['kv_rows']
    valid = base['pairs'] * g.heads / p
    issued = area * g.heads / p
    q_rows = tokens * g.heads / p
    q, v = g.qk_dim, g.v_dim
    query, output, lse = q_rows * q * width, q_rows * v * width, 4 * q_rows
    kv_hbm = reads * g.kv_heads * width / p
    kv_l2 = count * g.kv_heads * width / p
    softmax = valid * opt.softmax_ops_per_pair
    phases = []
    partial = 0
    if g.phase != 'backward':
        phases.append(
            _stage(
                'qk',
                logical=2 * valid * q,
                executed=2 * issued * q,
                read=query + kv_hbm * q,
                l2_read=query + kv_l2 * q,
            )
        )
        phases.append(_stage('online_softmax', vector=softmax + merges * g.heads * (v + 1) / p, write=lse))
        phases.append(
            _stage(
                'pv',
                logical=2 * valid * v,
                executed=2 * issued * v,
                read=kv_hbm * v,
                l2_read=kv_l2 * v,
                write=output,
            )
        )
    else:
        # D_i = dot(O_i, dO_i). Retain dO and D on chip for this block.
        phases.append(_stage('row_dot', vector=q_rows * (2 * v - 1), read=2 * output))
        phases.append(
            _stage('qk_recompute', extra=2 * issued * q, read=query + kv_hbm * q, l2_read=query + kv_l2 * q)
        )
        phases.append(_stage('probability_recompute', vector=softmax, read=lse))
        partial = (reads - tokens) * g.kv_heads * 4 / p
        l2_partial = (count - tokens) * g.kv_heads * 4 / p
        final = tokens * g.kv_heads * width / p
        for name, dim in [('dv', v), ('dp', v), ('ds', 0), ('dq', q), ('dk', q)]:
            if name == 'ds':
                # dS = P * (dP - D)
                phases.append(_stage('ds', vector=2 * valid))
                continue
            if name in ('dv', 'dk'):
                io = dict(
                    read=partial * dim,
                    write=(partial + final) * dim,
                    l2_read=l2_partial * dim,
                    l2_write=(l2_partial + final) * dim,
                )
            elif name == 'dp':
                io = dict(read=kv_hbm * v, l2_read=kv_l2 * v)
            else:
                io = dict(write=query)
            phases.append(_stage(name, logical=2 * valid * dim, executed=2 * issued * dim, **io))
    waves = max(1, _ceil(blocks * g.heads, p * estimator.compute.active_cores))
    for stage in phases:
        if stage['executed_flops']:
            stage['unmasked_shapes'] = flash_geometry(g, stage['name'])
    return _pipeline(
        estimator,
        base,
        phases,
        estimator.peak[g.dtype] * (opt.efficiency or estimator.efficiency),
        waves,
        executed_pairs_per_rank=issued,
        masked_pairs_per_rank=issued - valid,
        dkv_partial_hbm_bytes=2 * partial * (q + v),
    )


def moe(estimator, hidden, intermediate, counts, phase, dtype, base):
    """Grouped gate/up, SiLU gate, and down projection with separate gradients.

    BF16 activations cross the kernel boundary. An output column panel reads
    its input once from L2; gate/up share that panel. HBM assumes the source
    activation is shared across column panels. The two wgrads reduce over
    routed rows, emitting one FP32 result per active expert. Explicit spill
    is in addition to a saved pair of gate and up tensors.
    """
    opt, spec = estimator.options.moe, estimator.compute
    rows, padded = base['rows'], base['padded_rows']
    active = base['active_experts']
    width = 2 if dtype == 'bf16' else 1
    block = opt.rows_per_tile
    tiled = estimator.level >= 2
    blocks = sum(_ceil(m, block) * n for m, n in counts.items())
    h, i = hidden, intermediate
    io = 2 * rows * h
    cache = 2 * 2 * rows * i
    weight = base['weight_reads'] * h * i * width
    l2_weight = (blocks if tiled else active) * h * i * width
    grad = 4 * active * h * i
    logical, executed = 2 * rows * h * i, 2 * padded * h * i
    spill = rows * i * opt.spill_bytes_per_element
    cols = _ceil(i, spec.tile_n) if tiled else 1
    stages = []
    back = phase == 'backward'
    redo = back and opt.gate_cache == 'recompute'
    forward_tiles = {}
    if not back or redo:
        forward_tiles['gate_up'] = forward_panel_width(estimator, blocks, i, dtype, gate_up=True)
    if not back:
        forward_tiles['down'] = forward_panel_width(estimator, blocks, h, dtype, gate_up=False)
    gate_cols = _ceil(i, forward_tiles.get('gate_up', spec.tile_n)) if tiled else 1
    waves = _ceil(blocks * gate_cols, spec.active_cores) if tiled else 1
    save = not back and (
        opt.gate_cache == 'save' or (opt.gate_cache == 'checkpoint' and phase == 'recompute')
    )
    if not back or redo:
        stages.append(
            _stage(
                'gate_up_recompute' if redo else 'gate_up',
                logical=0 if redo else 2 * logical,
                executed=0 if redo else 2 * executed,
                extra=2 * executed if redo else 0,
                read=io + 2 * weight,
                l2_read=io * gate_cols + 2 * l2_weight,
                write=cache if save else 0,
            )
        )
    # One sigmoid (neg, exp, add, reciprocal), SiLU and gate products.
    stages.append(
        _stage(
            'swiglu_recompute' if back else 'swiglu',
            vector=6 * rows * i,
            read=cache if back and not redo else 0,
            write=spill,
        )
    )
    if not back:
        stages.append(
            _stage(
                'down',
                logical=logical,
                executed=executed,
                read=weight + spill,
                l2_read=l2_weight + spill,
                write=io,
            )
        )
    else:
        stages.append(
            _stage(
                'down_dgrad',
                logical=logical,
                executed=executed,
                read=weight + io,
                l2_read=l2_weight + io * cols,
                write=spill,
            )
        )
        stages.append(
            _stage(
                'down_wgrad',
                logical=logical,
                executed=executed,
                read=io + spill,
                l2_read=io * (_ceil(i, spec.tile_m) if tiled else 1) + spill,
                write=grad,
            )
        )
        # dUp=dY*SiLU, dGate=dY*Up*(sigmoid+SiLU*(1-sigmoid)).
        stages.append(_stage('swiglu_grad', vector=6 * rows * i, read=spill))
        stages.append(
            _stage(
                'gate_up_dgrad',
                logical=2 * logical,
                executed=2 * executed,
                read=2 * weight,
                l2_read=2 * l2_weight,
                write=io,
            )
        )
        stages.append(
            _stage(
                'gate_up_wgrad',
                logical=2 * logical,
                executed=2 * executed,
                read=io,
                l2_read=io * cols,
                write=2 * grad,
            )
        )
    backward = opt.backward if back else None
    extra = {}
    for branch, tn in forward_tiles.items():
        if tn == spec.tile_n:
            continue
        panels = (block + (2 if branch == 'gate_up' else 1) * tn) * spec.tile_k * width * spec.input_buffers
        extra['l1_panel_bytes'] = max(extra.get('l1_panel_bytes', base['l1_panel_bytes']), panels)
        extra['accumulator_bytes'] = block * tn * 4
    if backward:
        # dW reduces over routed rows, not over hidden features. Independent
        # row-block partitions emit FP32 partials only for split experts.
        splits = backward.split_k if tiled else 1
        distributed = partials = 0
        for m, count in counts.items():
            pieces = min(splits, _ceil(m, block))
            if pieces > 1:
                distributed += count
                partials += count * pieces
        wtype = dtype if backward.wgrad_dtype == 'input' else backward.wgrad_dtype
        promoted = 0
        expanded = []
        for stage in stages:
            expanded.append(stage)
            if not stage['name'].endswith('_wgrad'):
                continue
            stage.update(matrix_dtype=wtype,
                         matrix_rate=estimator.peak[wtype] * (opt.efficiency or estimator.efficiency))
            if wtype != dtype:
                promoted += stage['executed_flops']
            elems = h * i * (2 if stage['name'].startswith('gate_up') else 1)
            unsplit = active - distributed
            if backward.accumulate:
                stage['vector_ops'] += unsplit * elems
                for key in ('hbm_read_bytes', 'l2_read_bytes'):
                    stage[key] += 4 * unsplit * elems
            if partials:
                for key in ('hbm_write_bytes', 'l2_write_bytes'):
                    stage[key] = 4 * (unsplit + partials) * elems
                prior = distributed if backward.accumulate else 0
                expanded.append(_stage(
                    stage['name'] + '_reduce',
                    vector=(partials - distributed + prior) * elems,
                    read=4 * (partials + prior) * elems, write=4 * distributed * elems,
                ))
        stages = expanded
        extra.update(wgrad_dtype=wtype, promoted_bf16_flops=promoted,
                     split_experts=distributed, partial_gradients=partials,
                     partial_gradient_bytes=4 * 3 * h * i * partials,
                     accumulated_gradient_bytes=3 * grad if backward.accumulate else 0)
    rate = estimator.peak[dtype] * (opt.efficiency or estimator.efficiency)
    if opt.projection_policy in ('grouped', 'dataflow'):
        # With an explicit panel flow the peak is the issue ceiling. Do
        # not multiply it by an aggregate utilization on top of the waves.
        panels = opt.projection_policy == 'dataflow'
        if panels:
            rate = estimator.peak[dtype]
        promoted = 0
        for stage in stages:
            if not stage['executed_flops']:
                continue
            name = stage['name']
            if panels:
                stage['matrix_rate'] = estimator.peak[stage.get('matrix_dtype', dtype)]
            inputs, outputs = (i, h) if name.startswith('down') else (h, 2 * i)
            direction = ('recompute' if name.endswith('_recompute') or phase == 'recompute'
                         else 'wgrad' if name.endswith('_wgrad')
                         else 'dgrad' if name.endswith('_dgrad') else 'forward')
            geom = grouped_geometry(
                estimator, inputs=inputs, outputs=outputs, counts=counts, phase=direction,
                dtype=stage.get('matrix_dtype', dtype), rate=stage.get('matrix_rate', rate),
                split_k=backward.split_k if backward else 1,
                tile_n=forward_tiles.get(name.removesuffix('_recompute')),
            )
            if stage['flops'] and geom['matrix_logical_flops'] != stage['flops']:
                raise ArithmeticError('Expert projection axes changed useful FLOPs')
            stage.update(geom, executed_flops=geom['matrix_executed_flops'])
            if panels and tiled:
                # The fused HBM ledger owns activation lifetimes and
                # materialized buffers. L2 is the same operand traffic in a
                # different view. Take the stronger bound, never add both.
                previous = stage['l2_read_bytes']
                panel_reads = geom['panel_a_bytes'] + geom['panel_b_bytes']
                if backward and backward.accumulate and name.endswith('_wgrad'):
                    # Only nonsplit gradients accumulate in this projection.
                    panel_reads += (active - distributed) * inputs * outputs * 4
                stage['l2_read_bytes'] = max(previous, panel_reads)
                stage['extra_panel_bytes'] = stage['l2_read_bytes'] - previous
            if stage['recompute_flops']:
                stage['recompute_flops'] = stage['executed_flops']
            if stage['matrix_dtype'] != dtype:
                promoted += stage['executed_flops']
        extra.update(promoted_bf16_flops=promoted, projection_policy=opt.projection_policy)
    return _pipeline(
        estimator,
        base,
        stages,
        rate,
        waves,
        phased=bool(backward and backward.schedule == 'phased'),
        **extra,
        gate_cache=opt.gate_cache,
        gate_cache_bytes=cache if save or (back and not redo) else 0,
        gate_up_recomputed=redo,
        weight_reads_total=base['weight_reads'] * (5 if redo else 3),
    )
