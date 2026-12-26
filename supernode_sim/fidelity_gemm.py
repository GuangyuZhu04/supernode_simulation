"""Bounded GEMM dataflow exploration without timings or fitted shape rules.

Choose a feasible output tile by resource time, then sample the selected
kernel's cache, memory controller and output path. Each core owns an output
tile throughout K. A group of cores consumes common panels concurrently.
"""

from __future__ import annotations

from math import ceil

from .fidelity_compute import _div, _epilogue, _memory, _packed_lines
from .fidelity_pipeline import _wave_groups
from .fidelity_vector import ascend_epilogue
from .tile_pipeline import _schedule_wave


def fp32_matrix_peak(study, hw, rates, *, installed=False):
    """Strict FP32. See DavidV100 §2.2.1–3 (512 ops/cycle) and NPUSim Roofline."""
    rate = hw.fp8_flops * rates.fp32_to_fp8_peak
    if study.ascend and not installed:
        rate = min(
            rate,
            study.compute.active_cores * study.compute.clock_hz * min(512, study.ascend.cube_ops_per_cycle),
        )
    return rate


def _tiles(s, m, n, k, width, fixed_tile, search):
    if fixed_tile:
        yield s.tile_m, s.tile_n, s.tile_k
        return

    def sides(dim):
        sizes = {16, 32, 64, 128, 256}
        if search:
            # Non-power-of-two tiles can cover narrow or uneven outputs
            # without paying for an additional, mostly empty wave.
            sizes.update(t for t in range(16, 257, 16) if dim % t == 0)
            if dim < 256:
                sizes.add(_div(dim, 16) * 16)
        return [t for t in sorted(sizes) if t < 2 * max(dim, 16)]

    slots = s.input_buffers
    for tm in sides(m):
        for tn in sides(n):
            tk = s.tile_k
            while tk > 1 and (
                tm * tk * width * slots > s.l0a_bytes
                or tn * tk * width * slots > s.l0b_bytes
                or (tm + tn) * tk * width * slots > s.l1_bytes
            ):
                tk //= 2
            yield tm, tn, tk
            if search:
                # Consider 32-byte aligned K panels as well as the configured
                # one. No split-K reduction or extra accumulator is introduced.
                for kd in sorted({32 // width, 64 // width, 128 // width}):
                    if kd < tk and kd <= max(k, 32 // width):
                        yield tm, tn, kd


def _plans(s, m, n, k, width, out, level, reuse, fixed_tile, search=False):
    """Bounded tile set, with optional user-specified tile and L2 group."""
    slots, cores, line = s.input_buffers, s.active_cores, s.line_bytes
    for tm, tn, tk in _tiles(s, m, n, k, width, fixed_tile, search):
        l0a, l0b, acc = tm * tk * width * slots, tn * tk * width * slots, 4 * tm * tn
        if l0a > s.l0a_bytes or l0b > s.l0b_bytes or acc > s.l0c_bytes or l0a + l0b > s.l1_bytes:
            continue
        rows, cols, slices = _div(m, tm), _div(n, tn), _div(k, tk)
        pa, pb = _div(tm * tk * width, line), _div(tn * tk * width, line)
        # Enforce the existing bounded replay budget for typed panels.
        if (
            level >= 3
            and min(rows * cols, s.sample_tiles) * min(slices, s.sample_k_slices) * (pa + pb) > 65536
        ):
            continue
        cold_a, cold_b = (
            _packed_lines(d, k * width, td, tk * width, line) * line for d, td in ((m, tm), (n, tn))
        )
        if level < 3:
            groups = [(1, 1)]
        elif reuse:
            groups = [(min(rows, reuse[0]), min(cols, reuse[1]))]
        else:
            # A fixed number of candidate group geometries even for huge matrices.
            groups = [(i, min(cores // i, cols)) for i in (1, 2, 4, 8, 16, 32) if i <= min(rows, cores)]
        for rm, rn in groups:
            footprint = (pa * rm + pb * rn) * slots * line
            if rm * rn > cores or (level >= 3 and footprint > s.l2_sets * s.l2_ways * line):
                continue
            reads_a, reads_b = m * k * width, n * k * width
            rep_a, rep_b = _div(cols, rn), _div(rows, rm)
            plan = dict(
                tile=(tm, tn, tk),
                group=(rm, rn),
                resident='none',
                l0a=l0a,
                l0b=l0b,
                acc=acc,
                l1=l0a + l0b,
                l2_a=reads_a * cols,
                l2_b=reads_b * rows,
                hbm_a=cold_a * rep_a if level >= 3 else reads_a * cols,
                hbm_b=cold_b * rep_b if level >= 3 else reads_b * rows,
                writes=m * n * out,
                rows=rows,
                cols=cols,
                slices=slices,
            )
            yield plan
            # Only complete groups can retain a panel along a strip of waves.
            # Keep one entire padded K operand per core, including the tail.
            if level < 3 or rm * rn != cores or rows % rm or cols % rn:
                continue
            if rep_a > 1 and (need := pa * slices * line + l0b) <= s.l1_bytes:
                yield dict(plan, resident='A', l1=need, l2_a=reads_a * rn, hbm_a=cold_a)
            if rep_b > 1 and (need := pb * slices * line + l0a) <= s.l1_bytes:
                yield dict(plan, resident='B', l1=need, l2_b=reads_b * rm, hbm_b=cold_b)


def _bounds(s, p, width, peak, bandwidth, l2):
    """Preselect by wave occupancy and byte demand. No fitted latency table."""
    tm, tn, tk = p['tile']
    waves = _div(p['rows'] * p['cols'], s.active_cores)
    # Last partial wave still has a full-tile Cube and L0 copy path.
    cycles = (
        waves
        * p['slices']
        * max(
            ceil(2 * tm * tn * tk * s.active_cores * s.clock_hz / peak),
            ceil((tm + tn) * tk * width / s.mte1_bytes_per_cycle),
        )
    )
    reads = p['l2_a'] + p['l2_b']
    hbm = p['hbm_a'] + p['hbm_b'] + p['writes']
    write_s = max(
        p['writes'] / min(l2, bandwidth),
        p['writes'] / (s.clock_hz * s.active_cores * s.fixpipe_bytes_per_cycle),
    )
    body_s = max(
        cycles / s.clock_hz,
        reads / l2,
        reads / (s.clock_hz * s.active_cores * s.mte2_bytes_per_cycle),
        (hbm - p['writes']) / bandwidth,
    )
    double = 2 * p['acc'] <= s.l0c_bytes
    elapsed = max(
        body_s + (write_s / waves if double else write_s),
        write_s + body_s / waves,
        hbm / bandwidth,
        (reads + p['writes']) / l2,
    )
    return elapsed, hbm, reads, cycles, waves


def _wave(s, p, *, k, width, peak, load_rate, issue, warm, load_width=None):
    """Replay K with finite L1/L0 slots, preserving stage and tail dependencies."""
    tm, tn, tk = p['tile']
    if load_width is None:
        load_width = tm + tn
        if warm:
            load_width -= tm if p['resident'] == 'A' else tn
    full, tail = divmod(k, tk)
    # Same six-slice extrapolation as fidelity_pipeline.ascend_pipeline.
    blocks, rem = divmod(max(0, full - 4), 6)
    lengths = [(tk, 1)] * min(full, 4 + rem)
    if blocks:
        lengths += [(tk, blocks)] * 6
    if tail:
        lengths.append((tail, 1))
    replay = _schedule_wave(
        ((ceil(load_width * kd * width / load_rate), cnt) for kd, cnt in lengths),
        buffers=s.input_buffers,
        copy_cycles=ceil((tm + tn) * tk * width / s.mte1_bytes_per_cycle),
        cube_cycles=ceil(2 * tm * tn * tk * s.active_cores * s.clock_hz / peak),
        issue_cycles=issue,
        epilogue_cycles=0,
        drain_cycles=0,
    )
    return replay, len(lengths)


def _strips(p, m, n, cores):
    """Bounded (strips, [(waves, tile classes, retained)]) multiplicities.

    A class contains its core count and valid output edges. With retention,
    a strip walks the non-resident operand while keeping the other in L1.
    """
    tm, tn, _ = p['tile']
    if p['resident'] == 'none':
        for count, groups in _wave_groups(m, n, tm, tn, cores):
            yield 1, [(count, groups, False)]
        return
    rm, rn = p['group']
    nr, nc = p['rows'] // rm, p['cols'] // rn
    horizontal = p['resident'] == 'A'
    outer, inner = (nr, nc) if horizontal else (nc, nr)
    for copies, last_strip in ((outer - 1, False), (1, True)):
        if not copies:
            continue
        order = []
        for count, warm, last_group in ((1, False, False), (inner - 2, True, False), (1, True, True)):
            if not count:
                continue
            last_m, last_n = (last_strip, last_group) if horizontal else (last_group, last_strip)
            a, b = int(last_m and m % tm != 0), int(last_n and n % tn != 0)
            blocks = (
                ((rm - a) * (rn - b), tm, tn),
                (a * (rn - b), m % tm, tn),
                ((rm - a) * b, tm, n % tn),
                (a * b, m % tm, n % tn),
            )
            order.append((count, blocks, warm))
        yield copies, order


def _output(s, level, ascend, elements, out):
    if level < 3:
        return None
    if not ascend:
        return _epilogue(s, level, elements, out)
    if out == 1 or ascend.vector.access != 'contiguous':
        return ascend_epilogue(s, level=level, elements=elements, vector=ascend.vector, output_bytes=out)
    return dict(path='fixpipe', bank_conflict_cycles=0, outstanding_wait_cycles=0, instructions=0, cycles=0)


def _replay(s, p, *, m, n, k, width, out, peak, bandwidth, read_cap, l2, chip, level, vector):
    """Price every distinct wave, then concatenate equal strips in constant space.

    At a wave boundary the previous Cube can hide one preparation of the
    next K panel in the other input slot. Two L0C slots additionally permit
    the current body to overlap the previous drain, including at strip edges.
    The last drain always remains exposed. The controller is sampled once,
    after selection. Candidate ranking uses the configured bandwidth cap.
    """
    tm, tn, tk = p['tile']
    cores, clock = s.active_cores, s.clock_hz
    sync = chip.sync_cycles_per_wave if chip and level == 4 else 0
    issue = chip.matrix_issue_interval_cycles if chip and level == 4 else 0
    double = p['acc'] * 2 <= s.l0c_bytes and p['rows'] * p['cols'] > cores
    cube = ceil(2 * tm * tn * tk * cores * clock / peak)
    copy = ceil((tm + tn) * tk * width / s.mte1_bytes_per_cycle)
    reads = p['l2_a'] + p['l2_b']
    fills = p['hbm_a'] + p['hbm_b']
    rate = min(l2, read_cap * reads / fills) / clock
    epilogue = vector['cycles'] if vector else 0
    output_rate = (
        vector['active_aivs'] * chip.mte3_bytes_per_cycle if epilogue and chip else s.fixpipe_bytes_per_cycle
    )
    elapsed = slots = issued = sampled = hidden = output_hidden = 0
    last = None
    first_body = None
    wave_types = {}

    def boundary(left, right, count):
        nonlocal hidden, output_hidden
        if not left or not count:
            return
        _, drain, _, free = left
        body, _, head, _ = right
        # No credit across an outstanding front-end issue. One independent
        # input slot is necessary even if two accumulators fit.
        prep = min(free, head) if s.input_buffers == 2 else 0
        hidden += count * prep
        if double:
            output_hidden += count * min(drain, body - prep)

    for copies, group in _strips(p, m, n, cores):
        begin = None
        for count, tiles, warm in group:
            active = [(a, b, c) for a, b, c in tiles if a]
            fields = [
                (
                    num,
                    (r if not warm or p['resident'] != 'A' else 0)
                    + (c if not warm or p['resident'] != 'B' else 0),
                    r * c,
                )
                for num, r, c in active
            ]
            local = max(x for _, x, _ in fields)
            shared = sum(i * x for i, x, _ in fields)
            load_rate = min(s.mte2_bytes_per_cycle, rate * local / shared)
            key = (local, shared, warm)
            if key not in wave_types:
                wave, steps = _wave(
                    s,
                    p,
                    k=k,
                    width=width,
                    peak=peak,
                    load_rate=load_rate,
                    issue=issue,
                    warm=warm,
                    load_width=local,
                )
                wave_types[key] = wave
                sampled += steps
            wave = wave_types[key]
            body = wave['cycles'] + wave['issue_tail'] + sync
            finish = epilogue + ceil(
                max(
                    max(v for _, _, v in fields) * out / output_rate,
                    sum(i * v for i, _, v in fields) * out * clock / min(l2, bandwidth),
                )
            )
            head = ceil(local * min(k, tk) * width / load_rate) + copy
            free = max(0, cube - 2 * issue) if not wave['issue_tail'] else 0
            item = body, finish, head, free
            if first_body is None:
                first_body = body
            if begin is None:
                begin = item
                boundary(last, item, 1)
            else:
                boundary(last, item, copies)
            boundary(item, item, copies * (count - 1))
            last = item
            elapsed += copies * count * (body + finish)
            slots += copies * count * wave['slot_wait_cycles']
            issued += copies * count * (wave['issue_wait_cycles'] + wave['issue_tail'])
        boundary(last, begin, copies - 1)
    tail = ceil(chip.tail_fraction * (body + finish)) if chip and level == 4 else 0
    total = elapsed - hidden - output_hidden + tail
    return dict(
        cycles=total,
        body=body,
        first=first_body,
        drain=finish,
        slots=slots,
        issued=issued,
        sampled=sampled,
        tail=tail,
        wave_types=len(wave_types),
        hidden=hidden,
        output_hidden=output_hidden,
    )


def _select(s, plans, *, level, ascend, m, n, k, width, out, peak, bandwidth, l2):
    """Prune only by mandatory work. Do not sample the memory controller per tile."""
    candidates = []
    for p in plans:
        _, hbm, reads, cycles, waves = _bounds(s, p, width, peak, bandwidth, l2)
        floor = max(hbm / bandwidth, (reads + p['writes']) / l2, cycles / s.clock_hz)
        candidates.append((floor, hbm, reads, waves, p))
    best = None
    vectors = {}
    replayed = 0
    for floor, hbm, reads, waves, p in sorted(candidates, key=lambda e: e[:4]):
        if best and floor > best[0][0]:
            break
        tm, tn, tk = p['tile']
        elements = min(m, tm) * min(n, tn)
        if level >= 3 and _div(4 * elements, s.vector_lanes * s.ub_bank_bytes) > 2048:
            continue
        if elements not in vectors:
            try:
                vectors[elements] = _output(s, level, ascend, elements, out)
            except ValueError as exc:
                if not str(exc).startswith(('UB needs ', 'Ascend tile exceeds ')):
                    raise
                vectors[elements] = False
        if vectors[elements] is False:
            continue
        timing = _replay(
            s,
            p,
            m=m,
            n=n,
            k=k,
            width=width,
            out=out,
            peak=peak,
            bandwidth=bandwidth,
            read_cap=bandwidth,
            l2=l2,
            chip=ascend,
            level=level,
            vector=vectors[elements],
        )
        replayed += 1
        score = (max(timing['cycles'] / s.clock_hz, floor), hbm, reads, waves, -tk)
        if best is None or score < best[0]:
            best = score, p
    if not best:
        raise ValueError('No GEMM tile fits the vector epilogue capacity')
    return best[1], replayed, best[0][0]


def dataflow_probe(
    spec,
    *,
    level,
    m,
    n,
    k,
    peak_flops,
    hbm_Bps,
    ascend,
    input_bytes,
    output_bytes,
    reuse,
    fixed_tile,
    schedule='estimate',
):
    """Model a single shape. All rates are caps for the participating cores."""
    clock, cores = spec.clock_hz, spec.active_cores
    l2 = min(spec.l2_Bps, spec.noc_Bps) if level == 4 else spec.l2_Bps
    plans = list(
        _plans(spec, m, n, k, input_bytes, output_bytes, level, reuse, fixed_tile, schedule == 'search')
    )
    if not plans:
        raise ValueError('No GEMM tile satisfies the L1/L0, reuse-group and sample capacity constraints')
    if schedule == 'estimate':
        p = min(plans, key=lambda plan: _bounds(spec, plan, input_bytes, peak_flops, hbm_Bps, l2))
    elif schedule in ('replay', 'search'):
        p, replayed, preview = _select(
            spec,
            plans,
            level=level,
            ascend=ascend,
            m=m,
            n=n,
            k=k,
            width=input_bytes,
            out=output_bytes,
            peak=peak_flops,
            bandwidth=hbm_Bps,
            l2=l2,
        )
    else:
        raise ValueError('Unknown GEMM schedule')
    tm, tn, tk = p['tile']
    s = spec.model_copy(update=dict(tile_m=tm, tile_n=tn, tile_k=tk))
    tiles = p['rows'] * p['cols']
    waves = _div(tiles, cores)
    width = input_bytes
    writes, reads = p['writes'], p['l2_a'] + p['l2_b']
    fills = p['hbm_a'] + p['hbm_b']
    executed = 2 * tm * tn * tk * tiles * p['slices']
    cache = controller = vector = None
    read_cap = hbm_Bps
    if level >= 3:
        cache, controller = _memory(
            s,
            level,
            m,
            n,
            k,
            p['rows'],
            p['cols'],
            p['slices'],
            hbm_Bps,
            input_bytes=width,
            reuse=p['group'],
        )
        cache.update(before_l1_retention_bytes=cache['projected_read_bytes'], projected_read_bytes=fills)
        if controller:
            read_cap = controller['effective_read_Bps']
        elements = min(m, tm) * min(n, tn)
        # Contiguous BF16/FP32 stores can drain by FixPipe without staging
        # through UB. FP8 and explicitly indexed epilogues still use AIV.
        vector = _output(s, level, ascend, elements, output_bytes)
    epilogue = vector['cycles'] if vector else 0
    sync = ascend.sync_cycles_per_wave if ascend and level == 4 else 0
    double = s.l0c_bytes >= 2 * p['acc'] and waves > 1
    cold = waves
    if p['resident'] == 'A':
        cold = p['rows'] // p['group'][0]
    elif p['resident'] == 'B':
        cold = p['cols'] // p['group'][1]
    diagnostics = {}
    if schedule != 'estimate':
        priced = _replay(
            s,
            p,
            m=m,
            n=n,
            k=k,
            width=width,
            out=output_bytes,
            peak=peak_flops,
            bandwidth=hbm_Bps,
            read_cap=read_cap,
            l2=l2,
            chip=ascend,
            level=level,
            vector=vector,
        )
        elapsed, slots, issued, sampled = (priced[x] for x in ('cycles', 'slots', 'issued', 'sampled'))
        first_body, body, finish, tail = (priced[x] for x in ('first', 'body', 'drain', 'tail'))
        diagnostics = dict(
            replayed_plans=replayed,
            before_controller_s=preview,
            wave_templates=priced['wave_types'],
            prefetch_hidden_cycles=priced['hidden'],
            output_hidden_cycles=priced['output_hidden'],
            final_wave_cores=(tiles - 1) % cores + 1,
        )
    else:
        per_core_write = (
            vector['active_aivs'] * ascend.mte3_bytes_per_cycle
            if epilogue and ascend
            else s.fixpipe_bytes_per_cycle
        )
        finish = epilogue + ceil(
            max(
                min(tm, m) * min(tn, n) * output_bytes / per_core_write,
                writes / waves * clock / min(hbm_Bps, l2),
            )
        )
        # Mean shared bandwidth for a wave, additionally bounded by each local
        # MTE2. Enforce shared read+write occupancy independently below.
        active = min(tiles, cores)
        load_rate = min(s.mte2_bytes_per_cycle, l2 / active / clock, read_cap * reads / fills / active / clock)
        issue = ascend.matrix_issue_interval_cycles if ascend and level == 4 else 0
        fraction = ascend.tail_fraction if ascend and level == 4 else 0.0
        elapsed = slots = issued = sampled = 0
        first_body = None
        for warm, count in ((False, cold), (True, waves - cold)):
            if count == 0:
                continue
            wave, steps = _wave(
                s, p, k=k, width=width, peak=peak_flops, load_rate=load_rate, issue=issue, warm=warm
            )
            body = wave['cycles'] + wave['issue_tail'] + sync
            if first_body is None:
                first_body = body
            # C is ping-ponged only when both FP32 accumulators fit. The last
            # drain cannot overlap a subsequent wave.
            elapsed += count * (max(body, finish) if double else body + finish)
            issued += count * (wave['issue_wait_cycles'] + wave['issue_tail'])
            slots += count * wave['slot_wait_cycles']
            sampled += steps
        if double:
            # Cold and retained waves repeat in identical strips. One strip
            # starts on a cold wave. Recurring output cycles cannot serialize a
            # slower first wave again, but must include the final exposed drain.
            elapsed += min(first_body, finish)
        tail = ceil(fraction * (body + finish))
        elapsed += tail
    limits = dict(
        pipeline=elapsed / clock,
        cube=executed / peak_flops,
        l2=(reads + writes) / l2,
        hbm=fills / read_cap + writes / hbm_Bps,
    )
    service = max(limits.values())
    detail = dict(
        selected_tile=list(p['tile']),
        core_group=list(p['group']),
        resident_operand=p['resident'],
        cold_waves=cold,
        warm_waves=waves - cold,
        accumulator_slots=2 if double else 1,
        l1_required_bytes=p['l1'],
        l0a_required_bytes=p['l0a'],
        l0b_required_bytes=p['l0b'],
        l0c_required_bytes=p['acc'] * (2 if double else 1),
        hbm_a_bytes=p['hbm_a'],
        hbm_b_bytes=p['hbm_b'],
        output_bytes=writes,
        l2_a_bytes=p['l2_a'],
        l2_b_bytes=p['l2_b'],
        tile_plans=len(plans),
        limiting_service=max(limits, key=limits.get),
        output_path='vector' if epilogue else 'fixpipe',
        first_wave_body_cycles=first_body,
        last_wave_body_cycles=body,
        wave_output_cycles=finish,
        cube_occupancy=tiles / (waves * cores),
        **diagnostics,
    )
    return dict(
        level=level,
        shape=dict(m=m, n=n, k=k),
        service_s=service,
        logical_flops=2 * m * n * k,
        executed_flops=executed,
        hbm_bytes=fills + writes,
        l2_bytes=reads + writes,
        output_tiles=tiles,
        waves=waves,
        wave_cycles=elapsed / waves,
        pipeline_cycles=elapsed,
        cache=cache,
        controller=controller,
        vector=vector,
        sync_cycles=sync * waves,
        slot_wait_cycles=slots,
        issue_wait_cycles=issued,
        tail_cycles=tail,
        sampled_accesses=cache['sampled_accesses'] if cache else 0,
        sampled_tiles=cache['sampled_tiles'] if cache else 1,
        sampled_instructions=3 * sampled + (vector['instructions'] if vector else 0),
        dataflow=detail,
        resource_bounds_s=limits,
        scope='Analytical tile search and steady state wave projection. No measured timing.',
    )
