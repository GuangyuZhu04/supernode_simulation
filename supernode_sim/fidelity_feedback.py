"""Bind an explicit multirank interval to matching work, without appending it."""

from __future__ import annotations

from copy import deepcopy
from math import fsum, isclose
from .fidelity_ascend import resolve_rates
from .fidelity_replay_fabric import StepFeedback

_KINDS = {
    'fsdp_ag_dense': 'allgather',
    'fsdp_ag_expert': 'allgather',
    'fsdp_rs_dense': 'reducescatter',
    'fsdp_rs_expert': 'reducescatter',
    'dp_gradient_ar': 'allreduce',
    'ep_dispatch_combine': 'alltoallv',
    'cp_kv_and_dkv': 'alltoallv',
}


def _selected(window, rank, names):
    selected = set(names)
    ops = sorted(
        (op for op in window['operations'] if op['rank'] == rank and op['op'] in selected),
        key=lambda op: op['start_s'],
    )
    if len(ops) != len(selected) or not ops or len(selected) != len(names):
        raise ValueError('Missing or duplicate feedback operation at the selected rank')
    if any(a['end_s'] > b['start_s'] for a, b in zip(ops, ops[1:])):
        raise ValueError('Cannot add overlapping operations into one service slot')
    if any(op['sent_bytes'] <= 0 for op in ops):
        raise ValueError('Feedback requires nonzero outgoing communication work')
    return ops


def aggregate_binding(case, window):
    """Interpret the selected rank as a sample for the covered byte fraction.

    Do not charge the producer, the whole window, gaps, or the consumer wait.
    Uncovered service and wire traffic retain the original projection.
    """
    binding = StepFeedback.model_validate(window['config']['step_feedback'])
    name, rank = binding.target, binding.rank
    target = case['comm_by_collective'][name]
    ops = _selected(window, rank, binding.operations)
    configs = {op['name']: op for op in window['config']['operations']}
    for op in ops:
        group = sorted(configs[op['op']]['ranks'])
        if op['kind'] != _KINDS[name] or len(group) != target['group']:
            raise ValueError('Replay operation kind or group size does not match the step')
        stride = target['stride']
        origin = rank // (stride * len(group)) * stride * len(group) + rank % stride
        if group != list(range(origin, origin + len(group) * stride, stride)):
            raise ValueError('Replay rank group does not match the step layout')
    total = target['su_bytes'] + target['so_bytes']
    covered = sum(op['sent_bytes'] for op in ops) * binding.repeats
    if not total or covered > total * (1 + 1e-12):
        raise ValueError('Replay coverage exceeds communication payload in the step')
    fraction = min(1.0, covered / total)
    duration = fsum(op['end_s'] - op['start_s'] for op in ops) * binding.repeats
    messages = [m for m in window['messages'] if m['src'] == rank and m['op'] in binding.operations]
    if sum(m['payload_bytes'] for m in messages) * binding.repeats != covered:
        raise ValueError('Replay message ledger disagrees with selected work')
    domain = window['rates']['su_size']
    local = sum(m['payload_bytes'] for m in messages if m['dst'] // domain == rank // domain)
    return dict(
        **binding.model_dump(),
        covered_bytes=covered,
        coverage=fraction,
        reference_su_bytes=target['su_bytes'],
        reference_so_bytes=target['so_bytes'],
        covered_su_bytes=local * binding.repeats,
        covered_so_bytes=covered - local * binding.repeats,
        reference_service_s=case['comm_service_by_collective_s'][name],
        replacement_s=duration,
        reference_step_s=case['step_time_s'],
        sampled_packets=sum(m['packets'] for m in messages) * binding.repeats,
        sampled_wire_byte_hops=sum(m['wire_byte_hops'] for m in messages) * binding.repeats,
    )


def reconcile_traffic(study, case, info):
    """Update projected packet and byte-hop counts after a partial replacement."""
    target = case['comm_by_collective'][info['target']]
    axis = case['traffic_by_axis'][info['target'].split('_')[0]]
    hw, rates, _ = resolve_rates(study)
    for domain in ('su', 'so'):
        field = domain + '_bytes'
        delta = info['covered_' + field] - target[field] * info['coverage']
        target[field] += delta
        axis[field] += delta
        case[domain + '_sent_bytes'] += delta
        case[domain + '_transfer_s'] = case[domain + '_sent_bytes'] / (
            getattr(hw, domain + '_Bps') * getattr(rates, domain + '_efficiency')
        )
    case['so_payload_fraction'] = case['so_sent_bytes'] / (case['so_sent_bytes'] + case['su_sent_bytes'])
    target['scheduled_su_fraction'] = target['su_bytes'] / (target['su_bytes'] + target['so_bytes'])
    for field, source, measured in [
        ('projected_packets', 'packet_count', 'sampled_packets'),
        ('projected_wire_bytes', 'wire_bytes', 'sampled_wire_byte_hops'),
    ]:
        before = sum(
            v[source] * v['rounds']
            for k, v in case['network_probes'].items()
            if k.split('.')[0] == info['target']
        )
        case[field] = case[field] - round(before * info['coverage']) + info[measured]
    case['replay_feedback'] = {
        **info,
        'adjusted_step_s': case['step_time_s'],
        'delta_s': case['step_time_s'] - info['reference_step_s'],
    }


def bind_dag(events, window, rank, bindings):
    """Supply multirank service floors to a representative contention DAG.

    bindings maps an event id to names of the exact collective(s) it replaces.
    Use a single shared timing leg to span the whole logical event. Transport
    legs retain their independent work and endpoint HBM demands. The floor is
    concurrent with their service, not another charge on the network.
    """
    jobs = deepcopy(events)
    by_id = {e['id']: e for e in jobs}
    if not bindings or len(by_id) != len(jobs):
        raise ValueError('Expected unique DAG ids and at least one binding')
    used = set()
    for key, names in bindings.items():
        if key not in by_id or set(names) & used:
            raise ValueError('Missing DAG target or repeated replay operation')
        job = by_id[key]
        if 'window_floor_s' in job or not job['legs']:
            raise ValueError('A binding requires an unbound nonempty DAG event')
        ops = _selected(window, rank, names)
        if not isclose(
            sum(o['sent_bytes'] for o in ops),
            fsum(leg['size'] for leg in job['legs']),
            rel_tol=1e-12,
            abs_tol=1e-6,
        ):
            raise ValueError('Replay volume must match DAG sent bytes exactly')
        if any(o['kind'] != job['collective'] for o in ops):
            raise ValueError('Replay kind does not match DAG collective')
        if any(
            set(c['ranks']) != set(job['ranks']) for c in window['config']['operations'] if c['name'] in names
        ):
            raise ValueError('Replay rank group does not match DAG collective')
        duration = fsum(op['end_s'] - op['start_s'] for op in ops)
        floor = duration - job['startup_s']
        if floor > 0:
            job['legs'].append(dict(duration_s=floor, work={}, size=0, lane='window'))
        job.update(window_floor_s=duration, window_ops=list(names), window_rank=rank)
        used.update(names)
    return jobs
