"""Bind an explicit multirank interval to matching work, without appending it."""

from __future__ import annotations

from collections import Counter, defaultdict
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


def _collective_profile(name, participants, messages):
    """Split each local window at the last active arrival, without imposing a barrier.

    A sparse AllToAllV may have idle members or even finish on one peer before
    another pair starts. Only a message endpoint can delay actual transfers.
    Use message lifetimes, independent of any truncation of the hop trace.
    """
    active = [p for p in participants if p['sent_bytes'] or p['received_bytes']]
    if not active:
        raise ValueError('Feedback requires nonzero communication work')
    rho = max(p['start_s'] for p in active)
    end = max(p['end_s'] for p in active)
    early = defaultdict(list)
    sent = Counter()
    count = 0
    for message in messages:
        sent[message['src']] += message['payload_bytes']
        start = message['first_tx_s']
        if start < rho:
            count += 1
            interval = start, min(rho, message['end_s'])
            early[message['src']].append(interval)
            early[message['dst']].append(interval)

    rows = []
    for p in participants:
        rank = p['rank']
        if sent[rank] != p['sent_bytes']:
            raise ValueError('Replay message ledger disagrees with selected work')
        # Merge intersecting send and receive windows. In-flight time includes
        # propagation and queueing and is not serializer busy time.
        cursor = p['start_s']
        inflight = 0.0
        for left, right in sorted(early[rank]):
            inflight += max(0.0, right - max(cursor, left))
            cursor = max(cursor, right)
        duration = p['end_s'] - p['start_s']
        body = max(0.0, p['end_s'] - max(rho, p['start_s']))
        before = duration - body
        rows.append(dict(
            rank=rank, start_s=p['start_s'], end_s=p['end_s'], rank_window_s=duration,
            sent_bytes=p['sent_bytes'], received_bytes=p['received_bytes'],
            pre_rendezvous_s=before, early_inflight_s=min(before, inflight),
            wait_s=max(0.0, before - inflight), body_s=body,
        ))
    return dict(
        op=name, rendezvous_s=rho, end_s=end, body_s=end - rho,
        last_arrival_ranks=[p['rank'] for p in active if p['start_s'] == rho],
        pre_rendezvous_messages=count, participants=rows,
    )


def aggregate_binding(case, window):
    """Replace covered per-rank work by a call's post-arrival critical tail.

    Group-average the traffic ledger over the same participants as the step.
    The legacy rank_window mode samples one endpoint including its early wait.
    """
    binding = StepFeedback.model_validate(window['config']['step_feedback'])
    name, rank = binding.target, binding.rank
    target = case['comm_by_collective'][name]
    configs = {op['name']: op for op in window['config']['operations']}
    members = defaultdict(list)
    by_call = defaultdict(list)
    for op in window['operations']:
        members[op['op']].append(op)
    for m in window['messages']:
        by_call[m['op']].append(m)
    calls = []
    for key in binding.operations:
        group = sorted(configs[key]['ranks'])
        rows = sorted(members[key], key=lambda p: p['rank'])
        if [p['rank'] for p in rows] != group or rank not in group:
            raise ValueError('Missing or duplicate feedback participant')
        if len(group) != target['group'] or any(p['kind'] != _KINDS[name] for p in rows):
            raise ValueError('Replay operation kind or group size does not match the step')
        stride = target['stride']
        origin = rank // (stride * len(group)) * stride * len(group) + rank % stride
        if group != list(range(origin, origin + len(group) * stride, stride)):
            raise ValueError('Replay rank group does not match the step layout')
        calls.append(_collective_profile(key, rows, by_call[key]))
    messages = [m for key in binding.operations for m in by_call[key]]
    if binding.mode == 'rank_window':
        ops = _selected(window, rank, binding.operations)
        duration = fsum(op['end_s'] - op['start_s'] for op in ops)
        messages = [m for m in messages if m['src'] == rank]
        divisor = 1
    else:
        calls.sort(key=lambda c: c['rendezvous_s'])
        if any(a['end_s'] > b['rendezvous_s'] for a, b in zip(calls, calls[1:])):
            raise ValueError('Cannot add overlapping collective bodies into one service slot')
        duration = fsum(c['body_s'] for c in calls)
        divisor = target['group']

    def projected(field, rows):
        amount = sum(m[field] for m in rows) * binding.repeats
        return amount // divisor if amount % divisor == 0 else amount / divisor

    total = target['su_bytes'] + target['so_bytes']
    covered = projected('payload_bytes', messages)
    if not total or covered > total * (1 + 1e-12):
        raise ValueError('Replay coverage exceeds communication payload in the step')
    fraction = min(1.0, covered / total)
    domain = window['rates']['su_size']
    local = projected('payload_bytes', (m for m in messages if m['dst'] // domain == m['src'] // domain))
    return dict(
        **binding.model_dump(),
        calls=calls,
        covered_bytes=covered,
        coverage=fraction,
        reference_su_bytes=target['su_bytes'],
        reference_so_bytes=target['so_bytes'],
        covered_su_bytes=local,
        covered_so_bytes=covered - local,
        reference_service_s=case.get('mgraph', {}).get('modeled_collective_s',
                                                       case['comm_service_by_collective_s'])[name],
        replacement_s=duration * binding.repeats,
        reference_step_s=case['step_time_s'],
        sampled_packets=projected('packets', messages),
        sampled_wire_byte_hops=projected('wire_byte_hops', messages),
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
            # deepcopy preserves aliases, including legs shared by repeated calls.
            job['legs'] = [*job['legs'], dict(duration_s=floor, work={}, size=0, lane='window')]
        job.update(window_floor_s=duration, window_ops=list(names), window_rank=rank)
        used.update(names)
    return jobs
