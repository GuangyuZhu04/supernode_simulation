"""Training matrix geometry shared by ordinary and grouped projections.

A logical projection Y = X W has X[T,I] and W[I,O]. The graph uses the
logical dW layout [I,O], irrespective of the checkpoint storage order.
"""

from __future__ import annotations

from collections import Counter
from math import ceil


def linear_axes(tokens: int, inputs: int, outputs: int, phase: str) -> tuple[int, int, int]:
    """Return M,N,K for forward, recomputation, dX or dW."""
    if any(type(d) is not int or d < 1 for d in (tokens, inputs, outputs)):
        raise ValueError('Projection dimensions must be positive integers')
    if phase in ('forward', 'recompute'):
        return tokens, outputs, inputs
    if phase == 'dgrad':
        return tokens, inputs, outputs
    if phase == 'wgrad':
        return inputs, outputs, tokens
    raise ValueError(f'Invalid projection phase: {phase}')


def _div(n, d):
    return (n + d - 1) // d


def _row_splits(rows, pieces, block):
    """Balance whole row blocks, retaining the genuine (unpadded) final tail."""
    blocks = _div(rows, block)
    pieces = min(blocks, pieces)
    width, remainder = divmod(blocks, pieces)
    counts = Counter({block * width: pieces - remainder, block * (width + 1): remainder})
    if blocks * block != rows:
        counts[block * width] -= 1
        counts[block * width - (blocks * block - rows)] += 1
    return +counts


def forward_panel_width(estimator, blocks, columns, dtype, *, gate_up):
    """Try two adjacent N tiles per core without extra padding or lost waves.

    The A panel stays local while the core consumes both B panels. Gate/up
    branches share the activation and keep both sets of weights in L1. L0
    holds one branch at a time. Gradient and ordinary GEMMs use their own
    original tiling.
    """
    spec, opt = estimator.compute, estimator.options.moe
    tn, tk, tm = spec.tile_n, spec.tile_k, opt.rows_per_tile
    paired = 2 * tn
    if estimator.level < 2 or opt.panel_policy != 'paired' or columns % paired:
        return tn
    pairs = blocks * (columns // paired)
    if 2 * _div(pairs, spec.active_cores) > _div(2 * pairs, spec.active_cores):
        return tn
    size = tk * (1 if dtype == 'fp8' else 2) * spec.input_buffers
    a, b = tm * size, paired * size
    weights = b * (2 if gate_up else 1)
    if (a > spec.l0a_bytes or b > spec.l0b_bytes or a + weights > spec.l1_bytes
            or 4 * tm * paired > spec.l0c_bytes):
        return tn
    if (estimator.level >= 3 and opt.weight_reuse > 1
            and weights > spec.l2_sets * spec.l2_ways * spec.line_bytes):
        return tn
    return paired


def grouped_geometry(estimator, *, inputs, outputs, counts, phase, dtype, rate, split_k=1, tile_n=None):
    """Issue grouped output tiles by K depth, sharing waves across experts.

    L0/1 preserve exact shapes. From L2 each output tile is assigned to one
    core for its whole reduction. Equal-depth expert tiles share a wave.
    Different depths drain separately. The fused kernel owns HBM/L2 and
    epilogue accounting; this routine does not attach standalone GEMM bytes.
    """
    s = estimator.compute
    detailed = estimator.level >= 2
    tm = s.tile_m if phase == 'wgrad' else estimator.options.moe.rows_per_tile
    tn, tk = tile_n or s.tile_n, s.tile_k
    width = 1 if dtype == 'fp8' else 2
    a = tm * tk * width * s.input_buffers
    b = tn * tk * width * s.input_buffers
    if detailed and (a > s.l0a_bytes or b > s.l0b_bytes or a + b > s.l1_bytes or 4 * tm * tn > s.l0c_bytes):
        raise ValueError('Grouped projection exceeds L0A/L0B, L0C or L1 capacity')
    shapes = []
    depths = Counter()
    issued = logical = read_a = read_b = 0
    for tokens, experts in sorted(counts.items()):
        if not tokens or not experts:
            continue
        if split_k > 1 and phase == 'wgrad' and detailed:
            parts = _row_splits(tokens, split_k, estimator.options.moe.rows_per_tile)
        else:
            parts = {tokens: 1}
        for rows, repeats in sorted(parts.items()):
            m, n, k = linear_axes(rows, inputs, outputs, phase)
            count = repeats * experts
            logical += count * 2 * m * n * k
            shape = dict(m=m, n=n, k=k, experts=experts, count=count, original_rows=tokens)
            if detailed:
                grid = _div(m, tm), _div(n, tn), _div(k, tk)
                tiles = count * grid[0] * grid[1]
                depths[grid[2]] += tiles
                # Each output tile needs both input panels across K. A
                # different output column (row) consumes A (B) again in L2.
                # Only valid elements are loaded from a partial panel.
                read_a += count * m * k * width * grid[1]
                read_b += count * n * k * width * grid[0]
                issued += tiles * grid[2] * (2 * tm * tn * tk)
                shape.update(grid=list(grid), padded=[grid[0] * tm, grid[1] * tn, grid[2] * tk])
            shapes.append(shape)
    if not shapes:
        raise ValueError('No active projection in expert group')
    if not detailed:
        return dict(
            matrix_phase=phase,
            matrix_dtype=dtype,
            matrix_shapes=shapes,
            matrix_logical_flops=logical,
            matrix_executed_flops=logical,
            wave_floor_s=0.0,
        )
    waves = sum(_div(n, s.active_cores) for n in depths.values())
    slices = sum(_div(n, s.active_cores) * depth for depth, n in depths.items())
    cube = ceil(2 * tm * tn * tk * s.active_cores * s.clock_hz / rate)
    copy = ceil((tm + tn) * tk * width / s.mte1_bytes_per_cycle)
    sync = estimator.ascend.sync_cycles_per_wave if estimator.level == 4 and estimator.ascend else 0
    ticks = slices * max(copy, cube) + waves * sync
    return dict(
        matrix_phase=phase,
        matrix_dtype=dtype,
        matrix_shapes=shapes,
        matrix_logical_flops=logical,
        matrix_executed_flops=issued,
        matrix_tile=[tm, tn, tk],
        matrix_waves=waves,
        panel_a_bytes=read_a,
        panel_b_bytes=read_b,
        critical_k_slices=slices,
        matrix_occupancy=sum(depths.values()) / (waves * s.active_cores),
        wave_floor_s=ticks / s.clock_hz,
    )


def flash_geometry(kernel, name):
    """Per-document dense matrix axes *before* applying the causal/window mask.

    The service uses the live rectangles and actual visits in fidelity_fused.
    The dense dimensions are metadata, not another cost or a materialized score.
    """
    rows = []
    for length, count in sorted(Counter(kernel.lengths).items()):
        q, v = kernel.qk_dim, kernel.v_dim
        axes = {
            'qk': (length, length, q),
            'qk_recompute': (length, length, q),
            'pv': (length, v, length),
            'dp': (length, length, v),
            'dv': (length, v, length),
            'dq': (length, q, length),
            'dk': (length, q, length),
        }
        m, n, k = axes[name]
        rows.append(
            dict(
                m=m,
                n=n,
                k=k,
                documents=count,
                heads=kernel.heads,
                partitions=kernel.partitions,
                window=kernel.window,
            )
        )
    return rows
