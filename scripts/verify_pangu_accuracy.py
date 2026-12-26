"""Audit frozen structural predictions independently of accuracy labels."""

from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import csv
import gzip
import hashlib
import json
from math import fsum, isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'outputs' / 'pangu-accuracy-v2'
PRIMARY = {'matched': 'panels-replay-four', 'issue6': 'panels-replay'}


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def check(a, b, label, *, absolute=2e-10):
    if not isclose(a, b, rel_tol=1e-9, abs_tol=absolute):
        raise ArithmeticError(f'{label} differs: {a} vs {b}')


def check_level(folder, baseline):
    manifest = read(folder / 'frozen.json')
    for name, digest in manifest['outputs'].items():
        path = folder / name
        if (
            path.name != name
            or path.is_symlink()
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError(f'Frozen output mismatch: {name}')
    result = read(folder / 'summary.json')
    events = read(folder / 'events.json.gz')
    path = read(folder / 'path.json.gz')
    arrivals = read(folder / 'arrivals.json.gz')
    level = result['level']
    if len(events) != result['events'] or level != folder.name:
        raise ValueError('Event count or level mismatch')
    for resource in ['SU', 'SO']:
        check(result['work'][resource], baseline['work'][resource], f'{resource} bytes')
    check(result['positions'], baseline['positions'], 'positions')
    step = result['step_s']
    end = result.get('global_step_s', step)
    floor = max(result['resource_bounds_s'].values())
    if step + 1e-10 < floor:
        raise ArithmeticError('Schedule below resource bound')
    base = dict(
        dataset=manifest['dataset'],
        variant=manifest['step'],
        level=level,
        primary_ms=step * 1000,
        global_ms=end * 1000,
        lower_bound_ms=floor * 1000,
        events=len(events),
        su_bytes=result['work']['SU'],
        so_bytes=result['work']['SO'],
        hbm_bytes=result['work']['HBM'],
        operations=result['work']['flops'],
    )
    if level == 'L0':
        if events or path or arrivals:
            raise ValueError('Timed output at L0')
        check(step, floor, 'L0 resource bound')
        return base
    check(result['device_s'] + result['idle_s'], step, 'elapsed activity')
    check(result['compute_s'] + result['exposed_s'], result['device_s'], 'device')
    check(result['overlap_s'] + result['exposed_s'], result['comm_s'], 'comm')
    check(fsum(p['service_s'] for p in path), end, 'global critical chain')
    check(result['mgraph_max_error_s'], 0, 'MGraph clocks')
    for unit in ['SU', 'SO', 'HBM']:
        check(fsum(row[unit.lower() + '_bytes'] for row in events), result['work'][unit], unit)
    check(fsum(row.get('flops', 0) for row in events), result['work']['flops'], 'work')
    by = {e['id']: e for e in events}
    prior = defaultdict(float)
    calls = Counter()
    for e in sorted(events, key=lambda row: (row['start_s'], row['id'])):
        start = e['start_s']
        body = e.get('body_start_s', start)
        if not (prior[e['stream']] <= start <= body <= e['active_s'] <= e['end_s']):
            raise ValueError(f'Unordered events on {e["stream"]}')
        prior[e['stream']] = e['end_s']
        times = [by[i]['end_s'] for i in json.loads(e['deps'])]
        for src, edge, lag in json.loads(e.get('signals', '[]')):
            times.append(by[src][edge + '_s'] + lag)
        check(e['ready_s'], max(times, default=0), 'ready')
        if start < e['ready_s']:
            raise ValueError('Admitted before all releases')
        check(body - start, e.get('rendezvous_wait_s', 0), 'wait')
        check(
            body + e.get('control_queue_s', 0) + e.get('control_s', 0) + e['startup_s'],
            e['active_s'],
            'protocol launch',
        )
        check(
            e['duration_s'],
            e['solo_s'] + e['contention_s'] + e.get('rendezvous_wait_s', 0) + e.get('control_queue_s', 0),
            'call decomposition',
        )
        if e['kind'] != 'compute':
            calls[e['op']] += e['calls']
    groups = defaultdict(list)
    for eid, rank, group, start, body, stop in arrivals:
        if not 0 <= start <= body <= stop <= end:
            raise ValueError('Invalid rank clock')
        groups[group].append((rank, start, body))
    for key, group in groups.items():
        if len(group) < 2 or len({x[0] for x in group}) != len(group):
            raise ValueError(f'Invalid rank set {key}')
        last = max(x[1] for x in group)
        for _, _, rho in group:
            check(last, rho, 'rendezvous')
    if not 0 <= result['wait_only_s'] <= result['exposed_wait_s'] <= result['waiting_s']:
        raise ValueError('Wait intervals inconsistent')
    check(result['rank_wait_sum_s'], fsum(e.get('rendezvous_wait_s', 0) for e in events), 'rank wait')
    if level == 'L4':
        audit = result['port_summary']
        check(audit['payload_bytes'], audit['integrated_payload_bytes'], 'port integral')
        check(audit['payload_bytes'], base['su_bytes'] + base['so_bytes'], 'traffic')
        if audit['weight_activation_saturated_port_s'] > audit['weight_activation_shared_port_s'] + 1e-9:
            raise ValueError('Port saturation exceeds shared transmission time')
        trace = read(folder / 'dag/traces/L4.trace.json')['traceEvents']
        check(
            fsum(
                e.get('dur', e['args'].get('duration_s', 0) * 1e6)
                for e in trace
                if e.get('cat') == 'training.activity'
            ),
            step * 1e6,
            'Perfetto coverage',
        )
        base.update(
            port_intervals=audit['intervals'],
            integrated_bytes=audit['integrated_payload_bytes'],
            port_max_error_bytes=audit['max_integral_error_bytes'],
        )
    base.update(
        rank_classes=len(result['rank_classes']),
        groups=len(groups),
        critical_hops=len(path),
        critical_ms=1000 * fsum(p['service_s'] for p in path),
        mgraph_error_ns=result['mgraph_max_error_s'] * 1e9,
        **{
            key + '_ms': result[key + '_s'] * 1e3
            for key in (
                'device',
                'compute',
                'exposed',
                'overlap',
                'comm',
                'idle',
                'waiting',
                'exposed_wait',
                'wait_only',
                'control_sum',
                'control_queue_sum',
            )
        },
    )
    return base, calls


def verify(root=OUTPUT):
    rows = []
    for dataset, variant in PRIMARY.items():
        folder = root / dataset
        baseline = read(folder / 'base/L4/summary.json')
        counts = Counter()
        for e in read(folder / 'base/L4/events.json.gz'):
            if e['kind'] != 'compute':
                counts[e['op']] += e['calls']
        rows.append(check_level(folder / variant / 'L0', baseline))
        for i in range(1, 5):
            row, calls = check_level(folder / variant / f'L{i}', baseline)
            if calls != counts:
                raise ValueError(f'Transfer calls changed in {dataset}, L{i}')
            rows.append(row)
    for dataset in PRIMARY:
        selected = [row for row in rows if row['dataset'] == dataset]
        for r in selected[1:]:
            check(r['operations'], selected[0]['operations'], 'logical work by level')
    with (root / 'levels.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    (root / 'checks.json').write_text(
        json.dumps(dict(primary=PRIMARY, verified=rows), indent=2, ensure_ascii=False), encoding='utf8'
    )
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, default=OUTPUT)
    print(f'{len(verify(p.parse_args().runs))} levels passed structural and temporal checks.')
