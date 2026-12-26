"""Homogeneous rank screening model. All traffic is sent payload, per active rank and step."""
from __future__ import annotations

from functools import lru_cache
from math import ceil, gcd, log2


def _floor_moments(n, a, m, b=0):
    """Return sums of q, i*q and q² for q=floor((a*i+b)/m), 0 <= i < n.

    Strip the integral linear part, then transpose the remaining lattice
    under the line. Each recursive call is one Euclidean algorithm step.
    """
    slope, a = divmod(a, m)
    offset, b = divmod(b, m)
    first = n * (n - 1) // 2
    second = first * (2 * n - 1) // 3
    height = (a * (n - 1) + b) // m
    total = weighted = squares = 0
    if height:
        # For level j+1, the first contributing i is ceil(((j+1)*m-b)/a).
        cuts, indexed, squared = _floor_moments(height, m, a, m - b + a - 1)
        total = n * height - cuts
        weighted = first * height - (squared - cuts) // 2
        squares = n * height**2 - 2 * indexed - cuts
    return (total + slope * first + offset * n,
            weighted + slope * second + offset * first,
            squares + 2 * slope * weighted + 2 * offset * total
            + slope**2 * second + 2 * slope * offset * first + offset**2 * n)


def _pairs(length, stride):
    """Ordered pairs in equal-stride lanes of a contiguous interval."""
    whole, extra = divmod(length, stride)
    return whole * (stride * (whole - 1) + 2 * extra)


@lru_cache(maxsize=4096)
def local_peer_fraction(size, stride, su, cards):
    """Exact same-SU fraction of ordered peer pairs for periodic, strided, equal groups."""
    if size == 1 or stride >= su:
        return 0.
    span = size * stride
    if su % span == 0:
        return 1.
    # Each interval between SU/group boundaries contains exactly the local
    # peer pairs that share a lane modulo stride. Within one LCM period,
    # each large-block boundary splits at most one small block. The offsets
    # are a permutation of g, 2g, ..., small-g. Sum their pair counts
    # algebraically rather than enumerating ranks, spans or the LCM period.
    small, large = sorted((su, span))
    g = gcd(small, large)
    cycles, tail = divmod(cards, (small // g) * large)
    same = 0
    if cycles:
        count = small // g
        total, weighted, squares = _floor_moments(count, g, stride)
        # pairs(i*g) = 2*i*g*q - stride*(q²+q), q=floor(i*g/stride).
        halves = 2 * g * weighted - stride * (squares + total)
        unsplit = large // g - (count - 1)
        same = cycles * (unsplit * _pairs(small, stride) + 2 * halves)
    if tail:
        # Legacy reserve-card studies can end inside an SU. Only inspect
        # large-block cuts in the remainder, fewer than min(small/g, cards/large)
        # up to rounding, hence at most sqrt(cards). Complete layouts skip it.
        whole, last = divmod(tail, small)
        same += whole * _pairs(small, stride) + _pairs(last, stride)
        for cut in range(large, tail, large):
            left = cut % small
            right = min(tail - cut, small - left)
            same += _pairs(left, stride) + _pairs(right, stride) - _pairs(left + right, stride)
    return same / (cards * (size - 1))


def overlap_budget(schedule, layers, tile, chunks, operator, services):
    """Hidden service in the bounded homogeneous approximation only."""
    qos = schedule.overlap_efficiency
    cp = qos*(1-1/tile)*min(services['cp_kv_and_dkv'], operator['causal_attention'])
    ep = qos*(1-1/chunks)*min(services['ep_dispatch_combine'], operator['routed_experts'])
    ag = sum(value for key, value in services.items() if key.startswith('fsdp_ag'))
    window = max(0., sum(operator.values())-operator['adam']-cp-ep)
    fsdp = qos*(1-1/layers)*min(ag, window) if schedule.prefetch_layers else 0.
    return dict(cp=cp, ep=ep, fsdp=fsdp)


def healthy(model, inv, hw, assumptions, schedule, work, *, cards, su, rtt_us, ep, fsdp,
            mapping, ddr=False, hbm_limit=None, aggregate_only=False, describe_templates=False, probes=None,
            weight_dtype='fp8', gradient_dtype='bf16', scheduler=None):
    """Useful model FLOPs, roofline operators, collective service and simultaneous reserved buffers."""
    layers, h = model.layers, model.hidden
    cp = work['cp']
    local = work['processed_tokens'] / cards
    valid = work['effective_tokens'] / cards
    pairs = work['processed_pairs'] / cards
    act, routed = inv['active_params'], inv['routed_params']
    active_expert = routed * model.top_k / model.experts
    dense = inv['total_params'] - routed
    owned = inv['total_params'] / fsdp
    expert_degree = fsdp // ep
    gather_layer = ((inv['max_dense_layer_params'] if fsdp > 1 else 0) +
                    (routed/(ep*layers) if expert_degree > 1 else 0))
    tile, chunks = min(schedule.attention_tiles, work['local_sequence_length']), min(schedule.moe_chunks, max(1, int(local)))
    kv = 4 * inv['kv_width'] * work['sequence_length']
    weight_width = {'fp8': 1, 'bf16': 2}[weight_dtype]
    gradient_width = {'bf16': 2, 'fp32': 4}[gradient_dtype]
    gather_width = weight_width + (1/32 if weight_dtype == 'fp8' else 0)
    resident = {weight_dtype+'_weights': weight_width*owned,
                'fp8_block_scales': owned/32 if weight_dtype == 'fp8' else 0,
                gradient_dtype+'_gradients': gradient_width*owned,
                'master_fp32': 0 if ddr else 4*owned, 'adam_m_v': 0 if ddr else 8*owned,
                'runtime_workspace': assumptions.runtime_bytes,
                'gather_and_prefetch': min(layers, 1+schedule.prefetch_layers)*gather_layer*gather_width,
                'unsharded_gradient': gradient_width*gather_layer,
                'layer_checkpoint_inputs': layers*local*h*2,
                'attention_kv_panels': kv*min(2,tile)/tile,
                'attention_q_output': local*h*4,
                'moe_routing_and_intermediates': local*model.top_k*(4*h+6*model.intermediate)*min(2,chunks)/chunks,
                'ddr_state_staging': 12*(inv['max_dense_layer_params']+routed/layers)/fsdp if ddr else 0.}
    peak = sum(resident.values())
    limit = (hbm_limit or assumptions.hbm_limit) * hw.hbm_bytes
    result = dict(hbm_peak_bytes=peak, hbm_limit_bytes=limit, hbm_components_bytes=resident,
                  ddr_resident_bytes=12*owned if ddr else 0)
    if peak > limit or result['ddr_resident_bytes'] > assumptions.ddr_bytes_per_card:
        return dict(result, status='infeasible', reason='HBM capacity' if peak > limit else 'DDR capacity'), None

    flops_rate = hw.fp8_flops*assumptions.compute_efficiency
    hbm_rate = hw.hbm_Bps*assumptions.hbm_efficiency
    # Full layer activation checkpointing adds one forward replay. Only useful F+B enters MFU.
    parameter_io = 2*weight_width + gradient_width
    demands = {
        'dense_and_shared': (8*(act-active_expert)*local, parameter_io*dense + 8*layers*local*h),
        'causal_attention': (16*h*layers*pairs, 4*layers*(kv+local*h*4)),
        'routed_experts': (8*active_expert*local, parameter_io*routed/ep + 16*layers*local*model.top_k*(h+model.intermediate)),
        'adam': (15*owned, 28*owned)}
    compute_s = {name: flops/(flops_rate*(assumptions.fp32_to_fp8_peak if name == 'adam' else 1))
                 for name, (flops, _) in demands.items()}
    operator = {name: max(compute_s[name], size/hbm_rate) for name, (_, size) in demands.items()}
    useful_flops = 6*act*valid + 12*h*layers*work['useful_pairs']/cards
    gradient_bytes = gradient_width*owned
    ep_stride = 1 if mapping == 'contiguous_ep' else expert_degree
    expert_stride = ep if mapping == 'contiguous_ep' else 1
    traffic = {}

    def collective(name, group, stride, full_payload, calls, phases=1):
        amount = phases*full_payload*calls*(group-1)/group
        inside = local_peer_fraction(group, stride, su, cards)
        rounds = ceil(log2(group)) if group > 1 else 0
        # Uniform peer exchange, idealized logarithmic startup. The RTT is converted to one-way latency.
        latency = (rtt_us if inside == 1 else max(rtt_us, assumptions.so_rtt_us))*0.5e-6
        traffic[name] = dict(su_bytes=amount*inside, so_bytes=amount*(1-inside),
                             startup_s=calls*phases*rounds*latency)
        if describe_templates or probes is not None:
            traffic[name].update(group=group, stride=stride, local_peer_fraction=inside,
                                 calls=calls, phases=phases, rounds=rounds)

    # Forward + forward replay + backward need KV. Backward also returns dKV.
    collective('cp_kv_and_dkv', cp, 1, kv/tile, 4*layers*tile)
    # Forward, replay and backward each dispatch and combine distinct routed rows.
    collective('ep_dispatch_combine', ep, ep_stride, 2*local*model.top_k*h/chunks, 6*layers*chunks)
    for family, group, stride, params in [('dense', fsdp, 1, dense), ('expert', expert_degree, expert_stride, routed/ep)]:
        # A backward gather serves both replay and backward.
        collective('fsdp_ag_'+family, group, stride, params/layers*gather_width, 2*layers)
        collective('fsdp_rs_'+family, group, stride, gradient_width*params/layers, layers)
    collective('dp_gradient_ar', cards//fsdp, fsdp, gradient_bytes, 1, phases=2)
    host_time = 24*owned/assumptions.ddr_Bps_per_card if ddr else 0.
    su_total = sum(t['su_bytes'] for t in traffic.values())
    so_total = sum(t['so_bytes'] for t in traffic.values())
    if describe_templates or probes is not None:
        result['operator_work_per_rank'] = {
            key: dict(flops=f, hbm_bytes=size) for key, (f, size) in demands.items()}
    if aggregate_only:
        hbm_bytes = sum(size for _, size in demands.values())
        bounds = dict(compute=sum(compute_s.values()), hbm=hbm_bytes/hbm_rate,
                      su=su_total/(hw.su_Bps*assumptions.su_efficiency),
                      so=so_total/(hw.so_Bps*assumptions.so_efficiency), ddr=host_time)
        step = max(bounds.values())
        if describe_templates:
            # L0 has four independent budgets, no scheduled start times.
            result['resource_service_by_operator_s'] = {
                'compute': compute_s,
                'hbm': {key: size/hbm_rate for key, (_, size) in demands.items()},
                'su': {key: t['su_bytes']/(hw.su_Bps*assumptions.su_efficiency) for key, t in traffic.items()},
                'so': {key: t['so_bytes']/(hw.so_Bps*assumptions.so_efficiency) for key, t in traffic.items()},
            }
        return dict(result, status='feasible', resource_bounds_s=bounds, step_time_s=step,
                    hbm_access_bytes=hbm_bytes, su_sent_bytes=su_total, so_sent_bytes=so_total,
                    mfu=useful_flops/(hw.fp8_flops*step), training_flops_per_step=useful_flops*cards,
                    executed_model_flops_per_step=(8*act*work['processed_tokens']+
                                                   16*h*layers*work['processed_pairs'])), None
    if probes is not None:
        operator = probes.operators(result['operator_work_per_rank'], operator, flops_rate, hbm_rate)
    result.update(status='feasible', useful_flops_per_rank=useful_flops,
                  training_flops_per_step=useful_flops*cards, operator_service_s=operator,
                  executed_model_flops_per_step=(8*act*work['processed_tokens']+
                                                 16*h*layers*work['processed_pairs']),
                  comm_by_collective=traffic, ddr_transfer_s=host_time)

    def timing(so_fraction=1.):
        su_rate = hw.su_Bps * assumptions.su_efficiency
        so_rate = hw.so_Bps * assumptions.so_efficiency * so_fraction
        if probes is not None:
            services = probes.transfers(traffic, su_rate, so_rate, rtt_us, assumptions.so_rtt_us)
        else:
            services = {key: t['startup_s'] + t['su_bytes']/su_rate + t['so_bytes']/so_rate
                        for key, t in traffic.items()}
        if scheduler is not None:
            return scheduler(operator, services, traffic, tile, chunks)
        overlap = overlap_budget(schedule, layers, tile, chunks, operator, services)
        compute = sum(operator.values())
        service = sum(services.values())
        exposed = service-overlap['cp']-overlap['ep']-overlap['fsdp']
        step = compute+exposed+host_time
        return dict(step_time_s=step, compute_service_s=compute, comm_service_s=service,
                    comm_exposed_s=exposed, comm_exposed_fraction=exposed/step,
                    comm_service_by_collective_s=services,
                    overlap_s=overlap)

    result.update(timing())
    traffic_by_axis = {}
    for axis in ('cp', 'ep', 'fsdp', 'dp'):
        entries = [t for key,t in traffic.items() if key.startswith(axis+'_')]
        service = sum(s for key,s in result['comm_service_by_collective_s'].items() if key.startswith(axis+'_'))
        traffic_by_axis[axis] = dict(su_bytes=sum(t['su_bytes'] for t in entries),
                                     so_bytes=sum(t['so_bytes'] for t in entries), service_s=service,
                                     exposed_s=service-result['overlap_s'].get(axis, 0.))
    result.update(traffic_by_axis=traffic_by_axis, su_sent_bytes=su_total, so_sent_bytes=so_total,
                  so_payload_fraction=so_total/(su_total+so_total) if su_total+so_total else None,
                  su_transfer_s=su_total/(hw.su_Bps*assumptions.su_efficiency),
                  so_transfer_s=so_total/(hw.so_Bps*assumptions.so_efficiency),
                  comm_service_over_step=result['comm_service_s']/result['step_time_s'])
    result['operator_compute_shares'] = {key: value/result['compute_service_s']
                                         for key, value in result['operator_service_s'].items()}
    result['mfu'] = useful_flops/(hw.fp8_flops*result['step_time_s'])
    # Re-evaluate the same operator schedule under a common SO bandwidth impairment.
    return result, timing
