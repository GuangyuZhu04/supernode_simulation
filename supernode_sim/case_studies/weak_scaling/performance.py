"""Homogeneous rank screening model. All traffic is sent payload, per active rank and step."""
from __future__ import annotations

from functools import lru_cache
from math import ceil, lcm, log2


@lru_cache(maxsize=4096)
def local_peer_fraction(size, stride, su, cards):
    """Exact same-SU fraction of ordered peer pairs for periodic, strided, equal groups."""
    if size == 1 or stride >= su:
        return 0.
    span = size * stride
    if su % span == 0:
        return 1.
    period = lcm(su, span)
    def same_pairs(length):
        same = 0
        for start in range(0, length, span):
            pos = start
            while pos < start + span:
                end = min(start+span, (pos//su+1)*su)
                whole, extra = divmod(end-pos, stride)
                same += stride*whole*(whole-1) + 2*extra*whole
                pos = end
        return same
    cycles, tail = divmod(cards, period)
    same = cycles*same_pairs(period) if cycles else 0
    return (same+same_pairs(tail)) / (cards*(size-1))


def healthy(model, inv, hw, assumptions, schedule, work, *, cards, su, rtt_us, ep, fsdp,
            mapping, ddr=False, hbm_limit=None):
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
    resident = {'fp8_weights': owned, 'fp8_block_scales': owned/32, 'bf16_gradients': 2*owned,
                'master_fp32': 0 if ddr else 4*owned, 'adam_m_v': 0 if ddr else 8*owned,
                'runtime_workspace': assumptions.runtime_bytes,
                'gather_and_prefetch': min(layers, 1+schedule.prefetch_layers)*gather_layer*(1+1/32),
                'unsharded_gradient': 2*gather_layer,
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
    operator = {
        'dense_and_shared': max(8*(act-active_expert)*local/flops_rate,
                                (4*dense + 8*layers*local*h)/hbm_rate),
        'causal_attention': max(16*h*layers*pairs/flops_rate, 4*layers*(kv+local*h*4)/hbm_rate),
        'routed_experts': max(8*active_expert*local/flops_rate,
                              (4*routed/ep + 16*layers*local*model.top_k*(h+model.intermediate))/hbm_rate),
        'adam': max(15*owned/(flops_rate*assumptions.fp32_to_fp8_peak), 28*owned/hbm_rate)}
    useful_flops = 6*act*valid + 12*h*layers*work['useful_pairs']/cards
    gradient_bytes = 2*owned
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

    # Forward + forward replay + backward need KV. Backward also returns dKV.
    collective('cp_kv_and_dkv', cp, 1, kv/tile, 4*layers*tile)
    # Forward, replay and backward each dispatch and combine distinct routed rows.
    collective('ep_dispatch_combine', ep, ep_stride, 2*local*model.top_k*h/chunks, 6*layers*chunks)
    for family, group, stride, params in [('dense', fsdp, 1, dense), ('expert', expert_degree, expert_stride, routed/ep)]:
        # A backward gather serves both replay and backward. Gradients use BF16.
        collective('fsdp_ag_'+family, group, stride, params/layers*(1+1/32), 2*layers)
        collective('fsdp_rs_'+family, group, stride, 2*params/layers, layers)
    collective('dp_gradient_ar', cards//fsdp, fsdp, gradient_bytes, 1, phases=2)
    host_time = 24*owned/assumptions.ddr_Bps_per_card if ddr else 0.
    result.update(status='feasible', useful_flops_per_rank=useful_flops,
                  training_flops_per_step=useful_flops*cards, operator_service_s=operator,
                  executed_model_flops_per_step=(8*act*work['processed_tokens']+
                                                 16*h*layers*work['processed_pairs']),
                  comm_by_collective=traffic, ddr_transfer_s=host_time)

    def timing(so_fraction=1.):
        su_rate = hw.su_Bps * assumptions.su_efficiency
        so_rate = hw.so_Bps * assumptions.so_efficiency * so_fraction
        services = {key: t['startup_s'] + t['su_bytes']/su_rate + t['so_bytes']/so_rate
                    for key, t in traffic.items()}
        # For n equal chunks the two-stage pipeline hides (n-1)/n of the shorter service.
        qos = schedule.overlap_efficiency
        cp_hidden = qos*(1-1/tile)*min(services['cp_kv_and_dkv'], operator['causal_attention'])
        ep_hidden = qos*(1-1/chunks)*min(services['ep_dispatch_combine'], operator['routed_experts'])
        ag = sum(value for key, value in services.items() if key.startswith('fsdp_ag'))
        compute = sum(operator.values())
        # A homogeneous layer pipeline has one cold gather per pass. With finite lookahead the
        # next layer can consume only an unused compute window. RS and the final AR stay exposed.
        window = max(0., compute-operator['adam']-cp_hidden-ep_hidden)
        ag_hidden = (qos*(1-1/layers)*min(ag, window) if schedule.prefetch_layers else 0.)
        service = sum(services.values())
        exposed = service-cp_hidden-ep_hidden-ag_hidden
        step = compute+exposed+host_time
        return dict(step_time_s=step, compute_service_s=compute, comm_service_s=service,
                    comm_exposed_s=exposed, comm_exposed_fraction=exposed/step,
                    comm_service_by_collective_s=services,
                    overlap_s={'cp': cp_hidden, 'ep': ep_hidden, 'fsdp': ag_hidden})

    result.update(timing())
    traffic_by_axis = {}
    for axis in ('cp', 'ep', 'fsdp', 'dp'):
        entries = [t for key,t in traffic.items() if key.startswith(axis+'_')]
        service = sum(s for key,s in result['comm_service_by_collective_s'].items() if key.startswith(axis+'_'))
        traffic_by_axis[axis] = dict(su_bytes=sum(t['su_bytes'] for t in entries),
                                     so_bytes=sum(t['so_bytes'] for t in entries), service_s=service,
                                     exposed_s=service-result['overlap_s'].get(axis, 0.))
    su_total = sum(t['su_bytes'] for t in traffic.values())
    so_total = sum(t['so_bytes'] for t in traffic.values())
    result.update(traffic_by_axis=traffic_by_axis, su_sent_bytes=su_total, so_sent_bytes=so_total,
                  so_payload_fraction=so_total/(su_total+so_total) if su_total+so_total else None,
                  su_transfer_s=su_total/(hw.su_Bps*assumptions.su_efficiency),
                  so_transfer_s=so_total/(hw.so_Bps*assumptions.so_efficiency),
                  comm_service_over_step=result['comm_service_s']/result['step_time_s'])
    result['operator_compute_shares'] = {key: value/result['compute_service_s'] for key, value in operator.items()}
    result['mfu'] = useful_flops/(hw.fp8_flops*result['step_time_s'])
    # Re-evaluate the same operator schedule under a common SO bandwidth impairment.
    return result, timing
