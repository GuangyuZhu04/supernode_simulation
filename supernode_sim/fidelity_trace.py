"""Operator accounting for a single homogeneous training step.

The bounded phase graph represents totals over repeated layers. A segment on
the attribution track owns wall time exactly once. Other tracks can overlap.
L0 only supplies resource bounds, never observations of operator order.
"""
from __future__ import annotations

from math import fsum, isclose, ulp


COMPUTE = {
    'dense_and_shared': '稠密与共享专家',
    'causal_attention': '因果 Attention',
    'routed_experts': 'MoE 路由专家',
    'adam': 'Adam 更新',
}
COMMUNICATION = {
    'cp_kv_and_dkv': 'CP · KV / dKV',
    'ep_dispatch_combine': 'EP · Dispatch / Combine',
    'fsdp_ag_dense': 'FSDP · AllGather 稠密',
    'fsdp_ag_expert': 'FSDP · AllGather 专家',
    'fsdp_rs_dense': 'FSDP · ReduceScatter 稠密',
    'fsdp_rs_expert': 'FSDP · ReduceScatter 专家',
    'dp_gradient_ar': 'DP · AllReduce',
}
LABELS = {**COMPUTE, **COMMUNICATION}
PARTS = {
    'word_embeddings': 'Embedding', 'pre_norm': 'PreNorm', 'post_norm': 'PostNorm',
    'attention.q': 'Q 投影', 'attention.k': 'K 投影', 'attention.v': 'V 投影',
    'attention.output': 'O 投影', 'moe.router': 'MoE Router',
    'moe.shared.gate': '共享专家 Gate', 'moe.shared.up': '共享专家 Up',
    'moe.shared.down': '共享专家 Down', 'final_norm': 'FinalNorm',
    'output': 'LM Head', 'moe.routed.gate': '路由专家 Gate',
    'moe.routed.up': '路由专家 Up', 'moe.routed.down': '路由专家 Down',
    'attention.qk': 'Q × Kᵀ', 'attention.pv': 'P × V',
    'cp.kv': 'CP · KV', 'cp.dkv': 'CP · dKV',
    'ep.dispatch': 'EP · Dispatch', 'ep.combine': 'EP · Combine',
}
RESOURCES = {'compute': '计算', 'hbm': 'HBM', 'su': 'SU', 'so': 'SO'}
GATHER = ('fsdp_ag_dense', 'fsdp_ag_expert')
SCATTER = ('fsdp_rs_dense', 'fsdp_rs_expert')
ACTIVITY = {'compute_only': '仅计算', 'communication_only': '仅通信', 'overlap': '计算与通信重叠'}


def _detail_weights(case):
    # Splits follow the model's FLOP and call formulas. These are display
    # estimates within a parent budget, not additional kernel launches.
    parts = {key: ('active_parameters', weights) for key, weights in
             case['inventory']['active_params_by_operator'].items()}
    parts.update({
        'causal_attention': ('attention_flops', {'attention.qk': 1, 'attention.pv': 1}),
        'cp_kv_and_dkv': ('equal_payload_calls', {'cp.kv': 3, 'cp.dkv': 1}),
        'ep_dispatch_combine': ('equal_payload_calls', {'ep.dispatch': 3, 'ep.combine': 3}),
    })
    return parts


def _split(start, end, weights):
    """Cut a time interval at cumulative weights, keeping endpoints shared."""
    total = fsum(weights.values())
    if total <= 0:
        return
    cursor, cumulative = start, 0.
    positive = [(key, value) for key, value in weights.items() if value > 0]
    for i, (key, value) in enumerate(positive):
        cumulative += value
        right = end if i == len(positive)-1 else min(end, start + (end-start)*(cumulative/total))
        yield key, cursor, right
        cursor = right


def _bound_segments(case):
    # Stacking within each resource is a visualization of demand. All
    # resource lanes start at zero; only the limiting one owns step time.
    for lane, weights in case['resource_service_by_operator_s'].items():
        for key, start, end in _split(0., case['resource_bounds_s'][lane], weights):
            yield dict(operator=key, lane=lane, stage=lane, start_s=start, end_s=end,
                       overlap=None)


def _scheduled_segments(case):
    services = case['comm_service_by_collective_s']
    for stage, node in case['phase_graph'].items():
        if not node['duration_s']:
            continue
        hidden = stage.endswith('_overlap') or stage.startswith('prefetch_')
        if stage == 'gather_exposed' or stage.startswith('prefetch_'):
            # The phase graph combines dense/expert FSDP. Allocate both the
            # exposed and prefetch windows in proportion to the two services.
            names = GATHER
        elif stage == 'reduce_scatter':
            names = SCATTER
        else:
            names = (stage.removesuffix('_exposed').removesuffix('_overlap'),)
        weights = {k: 1. if k in COMPUTE else services[k] for k in names}
        end = case['step_time_s'] if stage == 'adam' else node['end_s']
        for key, left, right in _split(node['start_s'], end, weights):
            yield dict(operator=key, lane='compute' if key in COMPUTE else 'communication',
                       stage=stage, start_s=left, end_s=right, overlap=hidden)


def _activity(case, segments):
    """Partition the step by lane intersection, independently of cost attribution.

    Each lane is serial in the bounded phase graph. A pair of half-open
    intervals meeting at a common boundary has zero overlap.
    """
    step = case['step_time_s']
    bound = case['level'] == 'L0'
    if bound:
        # L0 assumes perfect concurrency. Its independent budget bars have
        # no temporal ordering and cannot identify a pair of operators.
        limits = case['resource_bounds_s']
        compute = max(limits['compute'], limits['hbm'])
        communication = max(limits['su'], limits['so'])
        expected = min(compute, communication)
        segments = [dict(start_s=0., end_s=duration, lane=lane, operator=None)
                    for lane, duration in [('compute', compute), ('communication', communication)]]
    else:
        compute = case['compute_service_s']
        communication = case['comm_service_s']
        expected = fsum(case['overlap_s'].values())

    # Close before opening a new range on the same lane. Coalesce numerical
    # roundoff from the two separately accumulated prefetch/compute clocks.
    boundaries = []
    for s in segments:
        if s['end_s'] > s['start_s']:
            boundaries.append((s['start_s'], True, s['lane'], s['operator']))
            boundaries.append((s['end_s'], False, s['lane'], s['operator']))
    active = {}
    intervals = []
    start = 0.
    tolerance = 8 * ulp(step)
    for time, opening, lane, op in sorted(boundaries):
        if time - start > tolerance:
            if not active:
                raise ValueError('Training schedule contains an unaccounted gap')
            state = 'overlap' if len(active) == 2 else next(iter(active)) + '_only'
            intervals.append(dict(start_s=start, end_s=time, state=state,
                                  compute_operator=active.get('compute'),
                                  communication_operator=active.get('communication')))
            start = time
        if opening:
            active[lane] = op
        elif active.get(lane) == op:
            del active[lane]
    if not intervals or abs(intervals[-1]['end_s']-step) > tolerance:
        raise ValueError('Training schedule does not span the step')
    intervals[-1]['end_s'] = step
    totals = {state: fsum(i['end_s'] - i['start_s'] for i in intervals if i['state'] == state)
              for state in ACTIVITY}
    overlap = totals['overlap']
    for actual, target in [(totals['compute_only']+overlap, compute),
                           (totals['communication_only']+overlap, communication), (overlap, expected)]:
        if not isclose(actual, target, rel_tol=1e-10, abs_tol=64*ulp(step)):
            raise ValueError('Activity intervals disagree with training service budgets')
    return dict(basis='ideal_full_overlap' if bound else 'schedule_intersection',
                totals_s=totals, share_pct={key: 100*t/step for key, t in totals.items()},
                compute_total_s=compute, communication_total_s=communication, intervals=intervals)


def step_trace(case):
    if case['status'] != 'feasible':
        return dict(available=False, reason=case.get('reason', 'step_unavailable'),
                    operators=[], segments=[])
    step = case['step_time_s']
    bound = case['level'] == 'L0'
    limiting = max(RESOURCES, key=case['resource_bounds_s'].get) if bound else None
    segments = list(_bound_segments(case) if bound else _scheduled_segments(case))
    for seg in segments:
        seg['attributed'] = seg['lane'] == limiting if bound else not seg['overlap']
    activity = _activity(case, segments)
    # Relate both sides of each intersection to the original operators.
    # This is service time, distinct from the compute-first cost attribution.
    partners = {key: {} for key in LABELS}
    if not bound:
        for span in activity['intervals']:
            if span['state'] != 'overlap':
                continue
            compute, comm = span['compute_operator'], span['communication_operator']
            for key, other in ((compute, comm), (comm, compute)):
                times = partners[key]
                times[other] = times.get(other, 0.) + (span['end_s']-span['start_s'])
    details = _detail_weights(case)
    rows = []
    for key, label in LABELS.items():
        local = key in COMPUTE
        if bound:
            by_lane = {lane: weights.get(key, 0.) for lane, weights in
                       case['resource_service_by_operator_s'].items()}
            service = max(by_lane.values())
            attributed, overlap = by_lane[limiting], None
        else:
            by_lane = {}
            service = case['operator_service_s' if local else 'comm_service_by_collective_s'][key]
            overlap = fsum(s['end_s']-s['start_s'] for s in segments
                           if s['operator'] == key and s['overlap'])
            overlap = min(service, overlap)
            attributed = service - overlap
        row = dict(operator=key, label=label, kind='compute' if local else 'communication',
                   service_s=service, attributed_s=attributed, overlap_s=overlap,
                   share_pct=100*attributed/step, resource_s=by_lane, parts=[])
        if not bound:
            concurrent = min(service, fsum(partners[key].values()))
            row.update(exclusive_s=service-concurrent, concurrent_s=concurrent,
                       overlap_partners_s=partners[key])
        if key in details:
            method, weights = details[key]
            total = fsum(weights.values())
            for name, amount in weights.items():
                ratio = amount/total
                row['parts'].append(dict(operator=name, label=PARTS[name], method=method,
                    fraction=ratio, service_s=service*ratio, attributed_s=attributed*ratio,
                    overlap_s=None if bound else overlap*ratio, share_pct=row['share_pct']*ratio))
        rows.append(row)
    if not isclose(fsum(row['attributed_s'] for row in rows), step, rel_tol=1e-10):
        raise ValueError('Operator attribution does not cover the modeled step')
    return dict(available=True, step_time_s=step, limiting_resource=limiting,
                basis='resource_lower_bound' if bound else 'representative_schedule',
                operators=rows, segments=segments, activity=activity)


def trace_lanes(trace):
    """One definition of visible tracks for both the browser and Trace Event JSON."""
    bound = trace['limiting_resource']
    # Keep the original operator tracks first, including their thread order.
    if bound:
        for key, name in RESOURCES.items():
            yield key, name + ' 需求' + (' · 限制资源' if key == bound else ''), [
                s for s in trace['segments'] if s['lane'] == key]
    else:
        yield 'attribution', '步时归因 · 100%', [s for s in trace['segments'] if s['attributed']]
        for key, name in [('compute', '计算'), ('communication', '通信 · 含重叠')]:
            yield key, name, [s for s in trace['segments'] if s['lane'] == key]
    # Keep proportional estimates off the modeled service tracks.
    parents = {row['operator']: row for row in trace['operators']}
    detail_lanes = RESOURCES if bound else {'compute': '计算', 'communication': '通信'}
    for lane, title in detail_lanes.items():
        parts = []
        for s in trace['segments']:
            if s['lane'] != lane:
                continue
            parent = parents[s['operator']]
            weights = {p['operator']: p['fraction'] for p in parent['parts']}
            for op, left, right in _split(s['start_s'], s['end_s'], weights):
                parts.append({**s, 'operator': op, 'parent': parent['operator'],
                              'start_s': left, 'end_s': right})
        if parts:
            yield lane+'_detail', title+'细分 · 估算', parts
    # Do not coalesce neighbouring intervals with different operators.
    # Both views reference the same cuts on the same representative clock.
    activity = trace['activity']
    intervals = activity['intervals']
    yield 'activity', '理想构成 · 100%' if bound else '时间构成 · 100%', intervals
    for state, title in [('compute_only', '仅计算'), ('communication_only', '仅通信'),
                         ('overlap', 'Overlap')]:
        title = ('理想' if bound else '') + title
        yield state, f"{title} · {activity['share_pct'][state]:.2f}%", [
            s for s in intervals if s['state'] == state]
