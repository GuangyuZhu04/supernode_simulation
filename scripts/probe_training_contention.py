"""Synthetic 8-rank ring sweep for path sharing and readiness, without hardware data.

Each pair of logical ranks shares a frame. L4 prices one isolated transfer.
Replay shares per-domain TX and RX service, per-direction injection and HBM.
No physical switch map or persistent inter-message credit state is inferred.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import cache
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supernode_sim.fidelity_contention import replay
from supernode_sim.fidelity_network import NetworkSpec, network_probe


RINGS = {'paired': tuple(range(8)), 'alternating': (0, 2, 4, 6, 1, 3, 5, 7)}
ELEMENTS = (3584 * 3584, 3584 * 1792)
WIDTH = {'AG': 2, 'RS': 4}
PATH_BPS = 400e9
HBM_BPS = 1.31072e12
LATENCY_S = 2.1e-6
NETWORK = NetworkSpec(su_hops=4, so_hops=4, sample_packets=128, credit_flits=512,
                      buffer_bytes=131072, flit_bytes=256, l4_credit_domains=['SU', 'SO'])


@cache
def transport_s(domain, payload):
    probe = network_probe(NETWORK, level=4, domain=domain, payload_bytes=payload,
                          bandwidth_Bps=PATH_BPS, latency_s=LATENCY_S, peers=1)
    # Propagation is charged once as startup, outside the shared bandwidth budget.
    return probe['service_s'] - LATENCY_S


def scenario(order, rs_direction, rank2_ready_ms=0, rs_offset_ms=0):
    ranks = RINGS[order]
    size = len(ranks)
    directions = {'AG': 1}
    if rs_direction != 'off':
        directions['RS'] = {'same': 1, 'reverse': -1}[rs_direction]
    jobs, capacities = [], {}

    def submit(op, src, deps, delay, legs, **metadata):
        eid = len(jobs)
        jobs.append(dict(id=eid, op=op, src=src, stream=f'{op}:{src}', deps=sorted(set(deps)),
                         startup_s=delay, legs=legs, **metadata))
        return eid

    for op, direction in directions.items():
        prior = {r: [] for r in ranks}
        for r in ranks:
            delay_ms = rs_offset_ms if op == 'RS' else (rank2_ready_ms if r == 2 else 0)
            if delay_ms:
                prior[r].append(submit(op, r, [], delay_ms / 1000, []))
        for bucket, elements in enumerate(ELEMENTS, 1):
            payload = elements * WIDTH[op]
            for step in range(1, size):
                after = {r: [] for r in ranks}
                for index, src in enumerate(ranks):
                    dst = ranks[(index + direction) % size]
                    domain = 'SU' if src // 2 == dst // 2 else 'SO'
                    service = transport_s(domain, payload)
                    work = {}
                    for rank, side in ((src, 'tx'), (dst, 'rx')):
                        port, card, hbm = f'{side}:{domain}:{rank}', f'{side}:all:{rank}', f'hbm:{rank}'
                        # Port work is seconds of isolated service. Card and HBM work are bytes.
                        capacities.update({port: 1., card: 2 * PATH_BPS, hbm: HBM_BPS})
                        work.update({port: service, card: payload, hbm: payload})
                    # Require both endpoints at bucket entry, then the sender's
                    # previous local send and receive. No global round barrier.
                    deps = prior[src] + (prior[dst] if step == 1 else [])
                    eid = submit(op, src, deps, LATENCY_S, [dict(duration_s=service, work=work)],
                                 bucket=bucket, step=step, dst=dst, domain=domain, payload=payload)
                    after[src].append(eid)
                    after[dst].append(eid)
                prior = after

    progress = Counter()

    def check_interval(start, end, rates):
        load = Counter()
        for (eid, leg), rate in rates.items():
            progress[eid] += (end - start) * rate
            for key, amount in jobs[eid]['legs'][leg]['work'].items():
                load[key] += rate * amount
        if any(value > capacities[key] * (1 + 1e-9) for key, value in load.items()):
            raise ArithmeticError('Resource capacity exceeded')

    rows = replay(jobs, capacities, on_interval=check_interval)
    moves = [x for x in rows if x['legs']]
    if any(abs(progress[x['id']] - 1) > 1e-8 for x in moves):
        raise ArithmeticError('Incomplete ring transfer')
    if any(rows[d]['end_s'] > x['start_s'] for x in rows for d in x['deps']):
        raise ArithmeticError('Ring dependency violated')
    expected = {(op, r): sum(ELEMENTS) * WIDTH[op] * (size - 1) for r in ranks for op in directions}
    for side in ('src', 'dst'):
        actual = Counter()
        for x in moves:
            actual[x['op'], x[side]] += x['payload']
        if actual != expected:
            raise ArithmeticError(f'Unexpected payload at {side}')

    ag = [x for x in moves if x['op'] == 'AG']
    times = [max(x['end_s'] for x in ag if x['bucket'] == b and 0 in (x['src'], x['dst'])) * 1000
             for b in (1, 2)]
    ports = {op: {(x['src'], x['domain']) for x in moves if x['op'] == op} for op in WIDTH}
    # This counts common TX resources, even if the start offsets prevent temporal overlap.
    summary = dict(order=order, rs_direction=rs_direction, rank2_ready_ms=rank2_ready_ms,
                   rs_offset_ms=rs_offset_ms, ag1_end_ms=times[0], ag2_increment_ms=times[1] - times[0],
                   rank0_finish_ms=times[1], group_finish_ms=max(x['end_s'] for x in ag) * 1000,
                   ag_cross_pct=100 * sum(x['payload'] for x in ag if x['domain'] == 'SO')
                   / sum(x['payload'] for x in ag), shared_tx_pairs=len(ports['AG'] & ports['RS']),
                   source='synthetic')
    return summary, rows


def trace_events(pid, summary, rows):
    desc = (f"Synthetic {summary['order']} / RS {summary['rs_direction']} / "
            f"rank 2 +{summary['rank2_ready_ms']} ms")
    yield dict(ph='M', name='process_name', pid=pid, tid=0, args=dict(name=desc))
    tracks = {}
    for x in rows:
        stream = x['stream']
        if stream not in tracks:
            tracks[stream] = len(tracks) + 1
            yield dict(ph='M', name='thread_name', pid=pid, tid=tracks[stream], args=dict(name=stream))
        duration = x['end_s'] - x['start_s']
        name = (f"{x['op']}{x['bucket']} round {x['step']} · {x['src']}→{x['dst']} {x['domain']}"
                if x['legs'] else 'Ready offset')
        yield dict(ph='X', name=name, cat='ring.' + x['op'] if x['legs'] else 'ready_offset',
                   pid=pid, tid=tracks[stream], ts=x['start_s'] * 1e6, dur=duration * 1e6,
                   args=dict(sender=x['src'], receiver=x.get('dst'), bytes=x.get('payload', 0),
                             resource_delta_us=max(0., duration - x['solo_s']) * 1e6))


def sweep():
    results, trace = [], []
    for order in RINGS:
        for rs in ('off', 'same', 'reverse'):
            for delay in (0, 1, 4, 8, 16):
                for offset in ((0,) if rs == 'off' else (0, .25, 1, 2)):
                    row, events = scenario(order, rs, delay, offset)
                    results.append(row)
                    baseline = delay == 0 and (order == 'paired' or rs == 'reverse')
                    late = order == 'paired' and rs == 'off' and delay in (8, 16)
                    if offset == 0 and (baseline or late):
                        trace.extend(trace_events(len(results), row, events))
    return results, dict(traceEvents=trace, displayTimeUnit='ms', source='synthetic')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-o', '--output', type=Path, required=True)
    out = parser.parse_args().output
    rows, trace = sweep()
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'sweep.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / 'ring.trace.json').write_text(json.dumps(trace, ensure_ascii=False, allow_nan=False),
                                         encoding='utf-8')
    print(f'{len(rows)} synthetic ring scenarios written to {out}')


if __name__ == '__main__':
    main()
