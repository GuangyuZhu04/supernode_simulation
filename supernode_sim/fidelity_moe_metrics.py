"""Rank-local MegaMoE windows derived from scheduled events, never service inputs."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from math import fsum
from operator import itemgetter


def _union(events):
    spans = []
    for start, end in sorted((e['start_s'], e['end_s']) for e in events):
        if spans and start <= spans[-1][1]:
            spans[-1] = spans[-1][0], max(spans[-1][1], end)
        else:
            spans.append((start, end))
    return spans


def _ms(spans):
    return 1000 * fsum(b - a for a, b in spans)


def _overlap_ms(left, right):
    """Intersect two unions, skipping earlier HCCL intervals for each short window."""
    pieces = []
    for a, b in left:
        i = bisect_right(right, a, key=itemgetter(1))
        while i < len(right) and right[i][0] < b:
            x, y = right[i]
            pieces.append(min(b, y) - max(a, x))
            i += 1
    return 1000 * fsum(pieces)


def _expert_work(compiler, compute):
    # One recipe may be shared by many fractional chunks. Count its service
    # ledger once per *use*, not once per stage of a serial backward event.
    phases, reads, writes, tiles = set(), [], [], []
    detailed = bool(compute)
    for event in compute:
        for part in compiler.detail[event['recipe']]:
            result = part['result']
            phases.add(result['phase'])
            scale = part['repeat'] * part['fraction']
            if not result.get('stages') and not result.get('idle'):
                detailed = False
            for stage in result.get('stages', ()):
                reads.append(scale * stage['l2_read_bytes'])
                writes.append(scale * stage['l2_write_bytes'])
                if 'matrix_tile' in stage:
                    tiles.append(stage['matrix_tile'][1])
    direction = next(iter(phases)) if len(phases) == 1 else 'mixed' if phases else 'unknown'
    return dict(
        direction=direction,
        flops=fsum(e['flops'] for e in compute),
        l2_read_bytes=fsum(reads) if detailed else None,
        l2_write_bytes=fsum(writes) if detailed else None,
        paired=2 * compiler.est.compute.tile_n in tiles if tiles else None,
    )


def _hbm(event):
    # Full physical replay represents incoming writes on other ranks' legs.
    if 'received_bytes' in event:
        return fsum(leg['size'] for leg in event['legs']) + event['received_bytes']
    key = event.get('resource_prefix', '') + 'HBM'
    return fsum(leg['work'].get(key, 0) for leg in event['legs'])


def measure_moe(compiler, events) -> list[dict]:
    """One row per primary-rank iteration, phase and layer.

    Use the same admission-to-completion intervals as the DAG's local activity
    ledger. Internal control service and queue sums are diagnostics *within*
    those intervals. L2 reads/writes describe expert kernels only. HCCL may
    overlap across phases, streams or iterations, so intersect the whole
    primary-rank HCCL union. Only rows marked "fused" contain both kinds.
    """
    rank = compiler.graph.rank
    groups = defaultdict(list)
    external = []
    for e in events:
        if e.get('rank', rank) != rank:
            continue
        if e['kind'] == 'hccl':
            external.append(e)
            continue
        if e['kind'] == 'compute':
            parts = compiler.detail[e['recipe']]
            if not parts or any(p['result']['kind'] != 'megamoe' for p in parts):
                continue
        elif e['kind'] != 'ep':
            continue
        groups[e.get('iteration'), e['phase'], e['layer']].append(e)

    hccl = _union(external)
    rows = []
    for (iteration, phase, layer), items in groups.items():
        compute = [e for e in items if e['kind'] == 'compute']
        ep = [e for e in items if e['kind'] == 'ep']
        tasks = [e for e in items if e.get('moe_subtask')]
        local, network, both = _union(compute), _union(ep), _union(items)
        ep_ms, fused = _ms(network), _ms(both)
        overlap = _overlap_ms(local, network)
        start, end = both[0][0], both[-1][1]
        span = (end - start) * 1000
        rows.append(dict(
            rank=rank, iteration=iteration, phase=phase, layer=layer,
            scope='fused' if compute and ep else 'compute_only' if compute else 'ep_only',
            compute_events=len(compute), ep_events=len(ep),
            start_ms=start * 1000, end_ms=end * 1000,
            compute_ms=_ms(local), ep_ms=ep_ms, overlap_ms=overlap,
            ep_only_ms=max(0.0, ep_ms - overlap),
            ep_hidden_pct=100 * (overlap / ep_ms) if ep_ms else None,
            fused_ms=fused, span_ms=span, gap_ms=max(0.0, span - fused),
            hccl_overlap_ms=_overlap_ms(both, hccl),
            aicpu_commands=sum(e['commands'] for e in tasks),
            aicpu_service_ms=1000 * fsum(e['control_s'] for e in tasks),
            aicpu_queue_ms=1000 * fsum(e['control_queue_s'] for e in tasks),
            compute_hbm_bytes=fsum(_hbm(e) for e in compute),
            ep_hbm_bytes=fsum(_hbm(e) for e in ep),
            ep_payload_bytes=fsum(leg['size'] for e in ep for leg in e['legs']),
            **_expert_work(compiler, compute),
        ))
    return sorted(rows, key=itemgetter('start_ms'))
