"""Operator accounting for a bounded schedule or the last rank to finish.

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
IDLE = {'idle': '等待与启动间隙'}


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
    if 'kernel_details' in case and case['level'] != 'L0':
        for family in ('dense_and_shared', 'causal_attention', 'routed_experts'):
            weights = {}
            for row in case['kernel_details']:
                if row['family'] == family:
                    role = row['role']
                    weights[role] = weights.get(role, 0.) + row['service_s'] * row['calls']
            parts[family] = 'kernel_service', weights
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


def _partition(step, segments, *, finish_rank=False):
    """Intersect two serial lanes. Keep uncovered time only on the finishing rank."""
    # Close before opening a new range on the same lane. Coalesce numerical
    # roundoff from the two separately accumulated prefetch/compute clocks.
    boundaries = []
    for index, s in enumerate(segments):
        if s['end_s'] > s['start_s']:
            boundaries.append((s['start_s'], True, index))
            boundaries.append((s['end_s'], False, index))
    active = {}
    intervals = []
    start = 0.
    tolerance = 0. if finish_rank else 8 * ulp(step)
    if finish_rank:
        boundaries.append((step, False, -1))
    for time, opening, index in sorted(boundaries):
        if time - start > tolerance:
            if not active and not finish_rank:
                raise ValueError('Training schedule contains an unaccounted gap')
            if len(active) == 1:
                state = next(iter(active)) + '_only'
            else:
                state = 'overlap' if active else 'idle'
            span = dict(start_s=start, end_s=time, state=state,
                        compute_operator=active.get('compute', {}).get('operator'),
                        communication_operator=active.get('communication', {}).get('operator'))
            if finish_rank:
                span.update(compute_stage=active.get('compute', {}).get('stage'),
                            communication_stage=active.get('communication', {}).get('stage'))
            intervals.append(span)
            start = time
        if index == -1:
            continue
        segment = segments[index]
        lane = segment['lane']
        if opening:
            if finish_rank and lane in active:
                raise ValueError(f'MGraph finish rank has simultaneous operations on the {lane} lane')
            active[lane] = segment
        elif active.get(lane) is segment:
            del active[lane]
    if not intervals or abs(intervals[-1]['end_s']-step) > tolerance:
        raise ValueError('Training schedule does not span the step')
    intervals[-1]['end_s'] = step
    states = {**ACTIVITY, **IDLE} if finish_rank else ACTIVITY
    totals = {state: fsum(i['end_s'] - i['start_s'] for i in intervals if i['state'] == state)
              for state in states}
    return dict(totals_s=totals, share_pct={key: 100*t/step for key, t in totals.items()},
                compute_total_s=totals['compute_only'] + totals['overlap'],
                communication_total_s=totals['communication_only'] + totals['overlap'], intervals=intervals)


def finish_activity(finish_events, step_time_s):
    """Keep the body ledger, and also report full collective windows.

    The two ledgers have the same elapsed time. Exposed rendezvous is the
    share of non-compute idle in the body view covered by an arrived call.
    """
    segments = []
    windows = None
    for event in finish_events:
        left, right = event['service_start_s'], event['end_s']
        if not 0 <= event['start_s'] <= left <= right <= step_time_s:
            raise ValueError('MGraph service falls outside its operation or training step')
        segments.append(dict(start_s=left, end_s=right, lane=event['kind'],
                             operator=event['op'], stage=event['id']))
        if event['kind'] == 'communication' and event['start_s'] != left:
            if windows is None:
                windows = segments[:-1]
            windows.append(dict(segments[-1], start_s=event['start_s']))
        elif windows is not None:
            windows.append(segments[-1])
    body = _partition(step_time_s, segments, finish_rank=True)
    whole = body if windows is None else _partition(step_time_s, windows, finish_rank=True)
    exposed = whole['totals_s']['communication_only']
    waits = max(0., exposed - body['totals_s']['communication_only'])
    return dict(basis='finish_rank_intersection', **body, windows=dict(
        communication_s=whole['communication_total_s'], exposed_s=exposed,
        overlap_s=whole['totals_s']['overlap'], idle_s=whole['totals_s']['idle'],
        exposed_rendezvous_s=waits,
        covered_rendezvous_s=max(0., whole['totals_s']['overlap'] - body['totals_s']['overlap'])))


def _finish_segments(events, activity):
    """Keep compute calls whole and split communication only at overlap boundaries."""
    segments = [
        dict(operator=e['op'], lane='compute', stage=e['id'], start_s=e['service_start_s'],
             end_s=e['end_s'], overlap=False)
        for e in events if e['kind'] == 'compute' and e['end_s'] > e['service_start_s']
    ]
    for span in activity['intervals']:
        if span['state'] == 'compute_only':
            continue
        idle = span['state'] == 'idle'
        segments.append(dict(operator='idle' if idle else span['communication_operator'],
                             lane='idle' if idle else 'communication',
                             stage='idle' if idle else span['communication_stage'],
                             start_s=span['start_s'], end_s=span['end_s'], overlap=span['state'] == 'overlap'))
    return sorted(segments, key=lambda s: s['start_s'])


def _activity(case, segments=None, *, finish=None):
    step = case['step_time_s']
    if case['level'] == 'L0':
        # Only resource lower bounds exist, without operator ordering.
        limits = case['resource_bounds_s']
        compute = max(limits['compute'], limits['hbm'])
        communication = max(limits['su'], limits['so'])
        expected = min(compute, communication)
        segments = [dict(start_s=0., end_s=duration, lane=lane, operator=None)
                    for lane, duration in [('compute', compute), ('communication', communication)]]
        activity = dict(basis='ideal_full_overlap', **_partition(step, segments))
    else:
        compute = case['compute_service_s']
        communication = case['comm_service_s']
        expected = fsum(case['overlap_s'].values())
        if case.get('mgraph', {}).get('mode') == 'global':
            activity = finish if finish is not None else finish_activity(case['mgraph']['finish_events'], step)
        else:
            activity = dict(basis='schedule_intersection', **_partition(step, segments))
    checks = [(activity['compute_total_s'], compute), (activity['communication_total_s'], communication),
              (activity['totals_s']['overlap'], expected)]
    if 'idle' in activity['totals_s']:
        checks.append((activity['totals_s']['idle'], case['idle_s']))
    for actual, target in checks:
        if not isclose(actual, target, rel_tol=1e-10, abs_tol=max(64, len(activity['intervals']))*ulp(step)):
            raise ValueError('Activity intervals disagree with training service budgets')
    activity.update(compute_total_s=compute, communication_total_s=communication)
    return activity


def step_trace(case, *, _finish_activity=None):
    if case['status'] != 'feasible':
        return dict(available=False, reason=case.get('reason', 'step_unavailable'),
                    operators=[], segments=[])
    step = case['step_time_s']
    bound = case['level'] == 'L0'
    limiting = max(RESOURCES, key=case['resource_bounds_s'].get) if bound else None
    global_schedule = case.get('mgraph', {}).get('mode') == 'global'
    if global_schedule:
        activity = _activity(case, finish=_finish_activity)
        segments = _finish_segments(case['mgraph']['finish_events'], activity)
    else:
        segments = list(_bound_segments(case) if bound else _scheduled_segments(case))
        activity = _activity(case, segments)
    for seg in segments:
        seg['attributed'] = seg['lane'] == limiting if bound else not seg['overlap']
    # The operation graph already contains individual calls. Re-splitting every
    # chunk by whole-step weights would invent sub-operations within each call.
    details = {} if global_schedule else _detail_weights(case)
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
        if key in details:
            method, weights = details[key]
            total = fsum(weights.values())
            for name, amount in weights.items():
                ratio = amount/total
                row['parts'].append(dict(operator=name, label=PARTS.get(name, name), method=method,
                    fraction=ratio, service_s=service*ratio, attributed_s=attributed*ratio,
                    overlap_s=None if bound else overlap*ratio, share_pct=row['share_pct']*ratio))
        rows.append(row)
    if global_schedule:
        idle = activity['totals_s']['idle']
        rows.append(dict(operator='idle', label=IDLE['idle'], kind='idle', service_s=0., attributed_s=idle,
                         overlap_s=0., share_pct=100*idle/step, resource_s={}, parts=[]))
    if not isclose(fsum(row['attributed_s'] for row in rows), step, rel_tol=1e-10):
        raise ValueError('Operator attribution does not cover the modeled step')
    trace = dict(available=True, step_time_s=step, limiting_resource=limiting,
                 basis='resource_lower_bound' if bound else 'representative_schedule',
                 operators=rows, segments=segments, activity=activity)
    if global_schedule:
        trace.update(basis='mgraph_finish_rank', finish_rank=case['mgraph']['finish_rank'])
    return trace


def trace_lanes(trace):
    """One definition of visible tracks for both the browser and Trace Event JSON."""
    bound = trace['limiting_resource']
    # Merge adjacent identical states for a legible overview. The separate
    # Overlap track retains every intersecting operator pair.
    runs, pairs = [], []
    for interval in trace['activity']['intervals']:
        if runs and runs[-1]['state'] == interval['state']:
            runs[-1]['end_s'] = interval['end_s']
        else:
            runs.append({k: interval[k] for k in ('start_s', 'end_s', 'state')})
        if interval['state'] == 'overlap':
            pairs.append(interval)
    yield 'activity', '理想构成 · 100%' if bound else '时间构成 · 100%', runs
    if bound:
        for key, name in RESOURCES.items():
            yield key, name + ' 需求' + (' · 限制资源' if key == bound else ''), [
                s for s in trace['segments'] if s['lane'] == key]
    else:
        for key, name in [('compute', '计算 · Compute'), ('communication', '通信 · Communication')]:
            yield key, name, [s for s in trace['segments'] if s['lane'] == key]
    yield 'overlap', 'Overlap · 理想重叠' if bound else 'Overlap · 重叠配对', pairs
    if not bound:
        yield 'attribution', '步时归因 · 100%', [s for s in trace['segments'] if s['attributed']]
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
