"""Low-cost screening for native feedback. No estimate here is a feasibility proof."""
from __future__ import annotations

from math import ceil

from .core import DTYPE_BYTES
from .rank_layout import RankLayout


def _graph_screen(config):
    """An optional tighter screen using dependency and resource bounds, never admission."""
    from .analysis import compile_graph, graph_estimate, workload_target_window
    graph = compile_graph(config)
    estimate = graph_estimate(graph)
    duration = estimate['duration_lower_bound_s']
    deadline = workload_target_window(config, graph)
    peaks = estimate['optimistic_schedule_memory_peak_bytes']
    hbm = {pool: amount for pool, amount in peaks.items() if pool.endswith('.hbm')}
    fraction = max((value / graph.memory_caps[pool] for pool, value in hbm.items()), default=0.)
    pressure = max(fraction, duration / deadline if deadline else 0.)
    common = dict(method='graph', hbm_bytes=max(hbm.values(), default=0.), hbm_fraction=fraction,
                  resident_bytes=max((v for k, v in estimate['resident_memory_bytes'].items()
                                      if k.endswith('.hbm')), default=0.),
                  duration_lower_bound_s=duration, dependency_s=estimate['dependency_path_lower_bound_s'],
                  physical_bytes_by_domain=estimate['communication']['physical_bytes_by_domain'])
    if config.workload.scenario == 'training':
        return dict(**common, step_time_s=duration / config.workload.training_steps, pressure=pressure)
    # Differences of optimistic completion times are ranking features only.
    ends = estimate['optimistic_event_completion_s']
    completions = [events for replica in graph.metadata['sequence_token_completion_events'].values()
                   for events in replica.values()]
    first = [ends[events[0]] for events in completions]
    last = [ends[events[-1]] for events in completions]
    window = max(last) - min(first)
    if window <= 0 or duration <= 0:
        raise ValueError('No positive decode window in the analytical graph')
    ttft = max(first)
    tpot = max((b-a) / (len(events)-1) for a, b, events in zip(first, last, completions))
    tokens = sum(map(len, completions))
    return dict(**common, ttft_s=ttft, tpot_s=tpot, throughput_tokens_s=tokens / duration,
                decode_throughput_tokens_s=(tokens - len(first)) / window,
                pressure=max(pressure, ttft / config.targets.ttft_s, tpot / config.targets.tpot_s))


def estimate_candidate(config, method='roofline'):
    """Balanced, representative-stage roofline, without materializing an event graph."""
    if method == 'graph':
        return _graph_screen(config)
    m, e, h, w = config.model, config.execution, config.hardware, config.workload
    p, f = e.precision, e.features
    training = w.scenario == 'training'
    copies = 2 if f.prefill_decode_disaggregation.enabled else 1
    mesh = RankLayout.resolve(e.model_dump(), h.npu_count // copies)
    layers = ceil(m.layers / e.pp)
    share = layers / m.layers
    batch = ceil(w.batch_size / mesh.attention_dp)
    length = w.sequence_length if training else w.input_lengths[0]
    horizon = 1 if training else w.output_lengths[0]
    dense = m.total_params * (1 - m.expert_parameter_fraction) * share / mesh.tp
    expert = m.total_params * m.expert_parameter_fraction * share / (mesh.ep * mesh.expert_tp)
    dense_bytes = dense * DTYPE_BYTES[p.weight]
    expert_bytes = expert * DTYPE_BYTES[p.routed_expert_weight or p.weight]

    domains = {}
    dense_degree = expert_degree = e.fsdp
    if e.fsdp_domain is not None:
        from .fsdp import resolve_domains
        domains = resolve_domains(mesh, e.model_dump())
        dense_degree, expert_degree = domains['dense'].degree, domains['expert'].degree
    resident_params = dense / dense_degree + expert / expert_degree
    resident = h.npu.runtime_bytes + h.npu.workspace_bytes + dense_bytes / dense_degree + expert_bytes / expert_degree
    hidden_row = m.hidden_dim * DTYPE_BYTES[p.activation]
    kv_row = 2 * max(1, ceil(m.kv_heads / mesh.tp)) * m.head_dim * DTYPE_BYTES[p.kv]
    if training:
        state_width = DTYPE_BYTES[p.gradient]
        if not f.optimizer_offload:
            state_width += DTYPE_BYTES[p.master] + (1 if e.optimizer.kind == 'muon' else 2) * DTYPE_BYTES[p.optimizer]
        resident += state_width * resident_params
        saved = 1 if f.activation_checkpointing else 4
        transient = saved * layers * hidden_row * batch * ceil(length / mesh.cp) * min(e.pp, w.gradient_accumulation)
        transient += ((dense_bytes if dense_degree > 1 else 0) + (expert_bytes if expert_degree > 1 else 0)) * (
            min(layers, 1 + (e.prefetch_layers if e.prefetch_layers is not None else int(e.prefetch))) / layers)
    else:
        local_kv = 1 - f.kv_offload_fraction if f.kv_offload != 'none' else 1
        resident += local_kv * layers * kv_row * batch * ceil((length + horizon - 1) / mesh.cp)
        transient = 3 * hidden_row * batch * ceil(length / mesh.cp) / (mesh.tp if e.sequence_parallel else 1)
    cap = h.npu.hbm_bytes * (e.training_hbm_fraction if training else 1)
    peak = resident + transient
    flops_s = h.npu.flops[p.compute] * h.npu.efficiency
    link_bytes, routes = {}, {}

    def ring(role, degree, volume, span, calls=1, phases=1):
        if degree <= 1 or not volume:
            return 0.
        link = h.scale_up if span <= h.su_size else h.scale_out
        routes[role] = 'SU' if span <= h.su_size else 'SO'
        sent = volume * (degree - 1) / degree * phases
        link_bytes[role] = link_bytes.get(role, 0) + sent
        return sent / (link.bandwidth_Bps * link.efficiency) + calls * phases * (degree - 1) * link.latency_s

    def forward(tokens, total, pairs, context, label):
        # Numbers are per busiest attention lane, with balanced expert routing.
        choices = m.top_k * total / mesh.expert_dp
        expert_frac = min(1., choices / m.num_experts)
        expert_work = choices / m.num_experts
        flops = 2 * (dense * tokens + expert * expert_work)
        flops += 4 * pairs * layers * m.num_heads * m.head_dim / mesh.tp
        hbm = dense_bytes + expert_bytes * expert_frac + tokens * hidden_row * 4 * layers
        hbm += context * kv_row * layers
        tp = ring(label + '_tp', mesh.tp, 2 * layers * tokens * hidden_row, mesh.tp, 2 * layers, 2)
        cp = ring(label + '_cp', mesh.cp, layers * context * kv_row, mesh.tp * mesh.cp, layers)
        moe = layers * m.moe_layer_fraction
        route = 2 * moe * choices / mesh.ep * hidden_row
        ep = ring(label + '_dispatch_combine', mesh.ep, route, mesh.ep * mesh.expert_tp, 2 * moe)
        etp = ring(label + '_expert_tp', mesh.expert_tp, route / 2, mesh.expert_tp, moe, 2)
        pp = ring(label + '_pipeline', 2, 2 * tokens * hidden_row, mesh.width * 2) if e.pp > 1 else 0.
        return max(flops / flops_s, hbm / h.npu.hbm_Bps, tp + cp + ep + etp) + pp

    tokens = batch * ceil(length / mesh.cp)
    prefill = forward(tokens, w.batch_size * length, batch * ceil(length * (length + 1) / (2 * mesh.cp)),
                      tokens, 'forward' if training else 'prefill')
    common = dict(method='roofline', hbm_bytes=peak, hbm_fraction=peak / cap, resident_bytes=resident,
                  wire_bytes_by_class=link_bytes, network_domain_by_class=routes)
    if not training:
        context = length + horizon / 2
        decode = forward(batch, w.batch_size, batch * context, batch * ceil(context / mesh.cp), 'decode')
        ttft, tpot = prefill * e.pp, decode * e.pp
        throughput = w.batch_size * e.dp / tpot
        overall = w.batch_size * e.dp * horizon / (ttft + (horizon - 1) * tpot)
        ratios = [peak / cap, ttft / config.targets.ttft_s, tpot / config.targets.tpot_s,
                  (config.targets.throughput_tokens_s or 0) / overall]
        return dict(**common, ttft_s=ttft, tpot_s=tpot, decode_throughput_tokens_s=throughput,
                    throughput_tokens_s=overall, pressure=max(ratios))

    accumulation = w.gradient_accumulation
    passes = 3 + int(f.activation_checkpointing)
    gather_count = 1 + int(e.reshard_after_forward)
    def scope(groups):
        for stage in groups:
            for ranks in stage:
                if len({int(rank[3:]) // h.su_size for rank in ranks}) > 1:
                    return h.su_size + 1
        return h.su_size

    gather = gradient = 0.
    for family, elements, degree, replicas in (
            ('dense', dense, dense_degree, mesh.attention_dp * mesh.cp * mesh.dp),
            ('expert', expert, expert_degree, mesh.expert_dp * mesh.dp)):
        if not elements:
            continue
        weight = elements * DTYPE_BYTES[p.weight_transfer]
        grad = elements * DTYPE_BYTES[p.gradient]
        if domains:
            shard_span = scope(domains[family].shards)
            replica_span = scope(domains[family].replicas)
        else:
            # Scalar FSDP groups corresponding stage-local slots across outer DP.
            stride = mesh.width * e.pp
            shard_span, replica_span = stride * degree, stride * e.dp
            if e.rank_order and degree > 1:
                from .fsdp import legacy_domains
                stages = legacy_domains(mesh, degree)[family]['stages']
                shard_span = scope(s['shard_groups'] for s in stages)
                replica_span = scope(s['replica_groups'] for s in stages)
        gather += ring(family + '_weight_ag', degree, weight * gather_count * accumulation, shard_span,
                       layers * gather_count * accumulation)
        sync = accumulation if e.sync_each_microbatch else 1
        gradient += ring(family + '_grad_rs', degree, grad * sync, shard_span, layers * sync)
        gradient += ring(family + '_grad_ar', replicas // degree, grad * sync / degree, replica_span, layers * sync, 2)
    body = prefill * passes * (accumulation + e.pp - 1)
    distance = e.prefetch_layers if e.prefetch_layers is not None else int(e.prefetch)
    exposed_gather = gather if not distance else max(gather / layers, gather - body, 0.)
    exposed_grad = gradient if not e.overlap_gradient_sync else max(gradient / layers, gradient - 2 * prefill, 0.)
    optimizer = resident_params * 14 / flops_s
    step = body + exposed_gather + exposed_grad + optimizer
    ratios = [peak / cap, step / config.targets.step_time_s if config.targets.step_time_s else 0,
              (config.targets.throughput_tokens_s or 0) * step / (w.batch_size * length * accumulation * e.dp)]
    return dict(**common, step_time_s=step, body_s=body, gather_s=gather, gradient_s=gradient,
                exposed_gather_s=exposed_gather, exposed_gradient_s=exposed_grad, pressure=max(ratios))


def shortlist(rows, top_k, *, training=False, diverse=True, baseline_id=None):
    """Keep analytical leaders, the reference and a contrasting memory/time tradeoff."""
    def rank(row):
        est = row['estimate']
        score = est['step_time_s'] if training else -est['decode_throughput_tokens_s']
        return max(1., est['pressure']), score, est['hbm_bytes'], row['id']

    ranked = sorted((r for r in rows if r.get('estimate')), key=rank)
    chosen = set()
    for i, row in enumerate(ranked, 1):
        row['estimated_rank'] = i
        row['selection'] = []
        if i <= top_k:
            row['selection'].append('top_k')
        if row['id'] == baseline_id:
            row['selection'].append('baseline')
        if row['selection']:
            chosen.add(row['id'])

    def family(row):
        p = row['parameters']
        return tuple(p.get(k) for k in ('tp', 'cp', 'ep', 'expert_tp', 'pp', 'dp', 'fsdp',
                                        'dense_degree', 'expert_degree', 'sequence_parallel', 'su_size', 'mapping'))

    # Within estimated constraint violation order, a row is on the
    # score/memory frontier iff no preceding row uses as little memory.
    seen = {family(r) for r in ranked if r['id'] in chosen}
    best_memory = float('inf')
    frontier_point = None
    for row in ranked:
        memory = row['estimate']['hbm_bytes']
        point = rank(row)[:-1]
        if memory < best_memory:
            best_memory, frontier_point = memory, point
        row['screen_frontier'] = point == frontier_point
    if diverse:
        remaining = [row for row in ranked if row['id'] not in chosen]
        if remaining:
            def difference(row):
                return (not row['screen_frontier'], family(row) in seen, row['estimated_rank'])
            extra = min(remaining, key=difference)
            extra['selection'].append('diverse')
            chosen.add(extra['id'])
    return chosen


def include_audit(rows, chosen):
    """Replay the rest of the declared grid without changing the initial selection."""
    for row in rows:
        if row.get('estimate') and row['id'] not in chosen:
            row['selection'] = ['audit']
            chosen.add(row['id'])


def screen_audit(rows, objective, complete):
    """Compare the shortlist to the full ranking only when all outcomes are known."""
    eligible = [r for r in rows if r.get('verified_rank')]
    leader = min(eligible, key=lambda r: r['verified_rank'], default=None)
    shortlisted = [r for r in eligible if 'audit' not in r['selection']]
    selected = min(shortlisted, key=lambda r: r['verified_rank'], default=None)
    gap = None
    if complete and selected:
        optimum = leader['metrics'][objective]
        value = selected['metrics'][objective]
        if optimum:
            gap = abs(value - optimum) / abs(optimum)
        elif value == optimum:
            gap = 0.
    return dict(full_grid=complete, shortlist_best_id=selected and selected['id'],
                grid_best_id=leader['id'] if leader and complete else None,
                relative_gap=gap,
                shortlisted=sum(bool(r.get('selection')) and 'audit' not in r['selection'] for r in rows),
                extra_checks=sum('audit' in r.get('selection', ()) for r in rows))
