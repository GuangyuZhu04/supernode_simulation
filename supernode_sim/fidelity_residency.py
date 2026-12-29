"""Declared cross-operation L2 reuse of named whole tensors on one FIFO stream.

Writes are write-through. A hit removes a compulsory HBM read, but not the
L2, NoC, or copy work. The reserved allocation is separate from implicit
cache access estimates inside GEMMs. Untagged tensors never create hits.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from math import ceil

from pydantic import Field

from .config import Spec
from .fidelity_kernels import Count, Label, Nonnegative, WIDTH


class Access(Spec):
    node: Nonnegative
    part: Nonnegative = 0


class Tensor(Spec):
    name: Label
    size: Count
    writer: Access
    readers: list[Access] = Field(min_length=1)


class StreamPool(Spec):
    stream: Label
    capacity_bytes: Count
    tensors: list[Tensor] = Field(min_length=1)


def apply_residency(compiler, plan, jobs, rates):
    """Bounded LRU over static per-stream order; no clock-derived hit ratios."""
    if not plan.residency:
        return []
    if not compiler.policy.part_stages:
        raise ValueError('Named L2 reuse requires part_stages')
    study = compiler.study.compute
    line = study.line_bytes
    capacity = study.l2_sets * study.l2_ways * line
    node_order = {n.id: i for i, n in enumerate(compiler.graph.nodes)}
    fifo = set(compiler.schedule.fifo_streams)
    ranks = defaultdict(dict)
    for j in jobs:
        if j['kind'] == 'compute':
            ranks[j.get('rank', compiler.graph.rank)][j['node']] = j
    if len({p.stream for p in plan.residency}) != len(plan.residency):
        raise ValueError('Declare one L2 allocation per FIFO stream')
    reserved = Counter()
    summary = []
    for rank, local in ranks.items():
        prefix = next(iter(local.values())).get('resource_prefix', '')
        for p in plan.residency:
            if p.stream not in fifo and '*' not in fifo:
                raise ValueError('L2 pool requires a FIFO stream')
            names = set()
            accessed = Counter()
            events = []
            homes = None
            for t in p.tensors:
                if t.name in names:
                    raise ValueError('Duplicate L2 tensor')
                names.add(t.name)
                written = None
                seen = set()
                for kind, ref in [('write', t.writer), *(('read', v) for v in t.readers)]:
                    j = local.get(ref.node)
                    if not j or j['stream'] != prefix + p.stream:
                        raise ValueError('Unknown L2 node or different stream')
                    parts = compiler.detail[j['recipe']]
                    if ref.part >= len(parts):
                        raise ValueError('Unknown L2 part index')
                    part = parts[ref.part]
                    k = part['kernel']
                    if part['repeat'] != 1 or part['fraction'] != 1:
                        raise ValueError('L2 tensor references need unambiguous single-operation transfers')
                    if k['kind'] == 'work':
                        limit = k[kind + '_bytes']
                    elif kind == 'write' and k['kind'] == 'gemm':
                        limit = k['m'] * k['n'] * WIDTH[k['output']]
                    else:
                        raise ValueError('Use a materialized Work consumer and Work/GEMM producer')
                    idx = node_order[ref.node], ref.part
                    if kind == 'write':
                        written = idx
                    elif idx <= written or idx in seen:
                        raise ValueError('L2 consumers must be distinct and follow their producer')
                    seen.add(idx)
                    accessed[idx, kind] += t.size
                    if accessed[idx, kind] > limit:
                        raise ValueError('Named L2 bytes exceed declared part traffic')
                    place = plan.parts.get(part['name'], plan.operations.get(j['op'], plan.compute))
                    dies = tuple(sorted(place.engine_dies or range(study.dies)))
                    if homes is None:
                        homes = dies
                    if dies != homes or (place.path == 'sdma' and not plan.dma_uses_l2):
                        raise ValueError('L2 accesses must share the same cache-visible engine dies')
                    events.append((idx, kind, t, j, part))
            stripes = len(homes)
            # Reserve whole lines on every participating die.
            granularity = stripes * line
            if p.capacity_bytes % granularity:
                raise ValueError('L2 pool must contain whole per-die cache lines')
            for die in homes:
                reserved[rank, die] += p.capacity_bytes // stripes
                if reserved[rank, die] > capacity // study.dies:
                    raise ValueError('L2 pools exceed physical per-die capacity')
            live = OrderedDict()
            held = peak = hits = misses = saved = evictions = 0
            for idx, kind, t, j, part in sorted(events, key=lambda r: (r[0], r[1])):
                required = ceil(t.size / granularity) * granularity
                if kind == 'read':
                    if t.name in live:
                        hits += 1
                        if compiler.level == 0 or compiler.level >= 3:
                            part_idx = idx[1]
                            cache = j.setdefault('cached_parts', {})
                            cache[part_idx] = cache.get(part_idx, 0) + t.size
                            j['cache_hit_bytes'] = j.get('cache_hit_bytes', 0) + t.size
                            stage = 0
                            if compiler.level:
                                for entry in compiler.detail[j['recipe']][:part_idx]:
                                    result = entry['result']
                                    stage += (
                                        entry['repeat'] * len(result['stages'])
                                        if result.get('serial_stages')
                                        else 1
                                    )
                            leg = j['legs'][stage]
                            leg['work'][prefix + 'HBM'] -= t.size
                            if leg['work'][prefix + 'HBM'] < 0:
                                raise ArithmeticError('Negative HBM traffic after L2 retention')
                            if compiler.level:
                                result = part['result']
                                traffic = leg['work'][prefix + 'HBM']
                                if waves := result.get('streaming_waves'):
                                    # A cache hit shortens the read side of the same
                                    # pipeline. Do not revert to a serial read+write.
                                    read = result['hbm_read_bytes'] - cache[part_idx]
                                    write = result['hbm_write_bytes']
                                    traffic = max(read, write) + min(read, write) / waves
                                leg['duration_s'] = max(
                                    result['arithmetic_s'],
                                    traffic / compiler.est.bandwidth,
                                    result['hbm_bytes'] / (rates['L2'] * stripes),
                                )
                            saved += t.size
                        live.move_to_end(t.name)
                        continue
                    misses += 1
                if required <= p.capacity_bytes:
                    while held + required > p.capacity_bytes:
                        _, size = live.popitem(last=False)
                        held -= size
                        evictions += 1
                    live[t.name] = required
                    held += required
                    peak = max(peak, held)
            if rank == compiler.graph.rank:
                compiler.ledger['HBM'] -= saved
            if compiler.physical_detail:
                compiler.physical_detail['rank_work'][str(rank)]['total_hbm_bytes'] -= saved
            summary.append(
                dict(
                    rank=rank,
                    stream=p.stream,
                    capacity_bytes=p.capacity_bytes,
                    peak_bytes=peak,
                    candidate_hits=hits,
                    misses=misses,
                    evictions=evictions,
                    hbm_read_saved_bytes=saved,
                )
            )
    if not summary:
        raise ValueError('L2 pools require local work')
    return summary
