"""Independent schedule checks and scores. Run only on frozen predictions."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from math import fsum, isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import score_pangu_accuracy as score


def records(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path}')
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def read(p):
    raw = p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix == '.gz' else raw)


def check(left, right, label):
    if not isclose(left, right, abs_tol=2e-9, rel_tol=1e-9):
        raise ArithmeticError(f'{label}: {left} != {right}')


def fusion(events):
    """Count intersections with fusion unions, excluding holes and internal EP."""
    spans = defaultdict(list)
    transfers = []
    for x in events:
        if x['kind'] == 'hccl':
            transfers.append(x)
        elif x['phase'].startswith('B') and (x['kind'] == 'ep' or x['op'] in ('共享专家', '路由专家')):
            spans[x['phase'], x['layer']].append((x['start_s'], x['end_s']))
    transfers.sort(key=lambda x: x['start_s'])
    result = Counter()
    for key, parts in spans.items():
        runs = []
        for a, b in sorted(parts):
            if runs and runs[-1][1] >= a:
                runs[-1][1] = max(runs[-1][1], b)
            else:
                runs.append([a, b])
        result['windows'] += 1
        sums = Counter()
        for a, b in runs:
            ends = {k: a for k in ('s46', 's47', 's56', 'hccl')}
            sums['body'] += b - a
            for t in transfers:
                if t['start_s'] >= b:
                    break
                if t['end_s'] <= a:
                    continue
                for k in ('hccl', t['stream']):
                    if k in ends:
                        right = min(t['end_s'], b)
                        sums[k] += max(0.0, right - max(t['start_s'], ends[k]))
                        ends[k] = max(ends[k], right)
        for k in ('s46', 's47', 's56', 'hccl', 'body'):
            result[k + '_ms'] += sums[k] * 1000
            result[k + '_hits'] += sums[k] > 1e-12
    return dict(result)


def split_error(calc, reference, run):
    a = reference[run]
    den = a['device']
    real = a['compute'] - a['overlap'], a['overlap'], a['one'], a['multi_exposed']
    sim = (
        calc['compute_ms'] - calc['overlap_ms'],
        calc['overlap_ms'],
        calc['one_ms'],
        calc['multi_exposed_ms'],
    )
    check(fsum(real), den, 'measured partition')
    check(fsum(sim), calc['device_ms'], 'predicted partition')
    return fsum(abs(x - y) for x, y in zip(sim, real)) / den * 100


def frozen(folder):
    m = read(folder / 'frozen.json')
    required = {
        'events.json.gz',
        'experiment.json',
        'graph.json.gz',
        'group_coverage.csv',
        'matrix_shapes.csv',
        'path.json.gz',
        'ports.json',
        'recipes.json.gz',
        'schedule.json',
        'study.json',
        'summary.json',
    }
    if not required.issubset(m['outputs']):
        raise ValueError(f'Incomplete frozen run: {folder}')
    for filename, signature in m['outputs'].items():
        p = folder / filename
        if p.name != filename or p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest() != signature:
            raise ValueError(f'Invalid frozen result {filename}')
    if (
        folder.name != f'L{m["level"]}'
        or folder.parent.name != m['step']
        or folder.parents[1].name != m['dataset']
    ):
        raise ValueError('Mismatched run identity')
    return read(folder / 'summary.json'), read(folder / 'events.json.gz')


def audit(folder, summary, events):
    if not events:
        if summary['level'] != 'L0':
            raise ValueError('Missing scheduled events')
        check(summary['step_s'], max(summary['resource_bounds_s'].values()), 'L0')
        return
    check(len(events), summary['events'], 'events')
    for field in ['SU', 'SO', 'HBM']:
        check(fsum(x[field.lower() + '_bytes'] for x in events), summary['work'][field], field)
    check(fsum(x.get('flops', 0) for x in events), summary['work']['flops'], 'logical work')
    check(summary['mgraph_max_error_s'], 0, 'clock residual')
    check(
        fsum(p['service_s'] for p in read(folder / 'path.json.gz')),
        summary['global_step_s'],
        'critical chain',
    )
    check(summary['single_exposed_s'] + summary['multi_exposed_s'], summary['exposed_s'], 'exposed')
    check(summary['compute_s'] + summary['exposed_s'] + summary['idle_s'], summary['step_s'], 'step')
    if max(summary['resource_bounds_s'].values()) > summary['global_step_s'] + 1e-9:
        raise ArithmeticError('Above the global resource limit')
    by = {e['id']: e for e in events}
    previous = defaultdict(float)
    if len(by) != len(events):
        raise ValueError('Duplicate event ID')
    for e in sorted(events, key=lambda t: (t['start_s'], t.get('admission_index', t['id']))):
        t = e['start_s']
        if not previous[e['stream']] <= t <= e['active_s'] <= e['end_s']:
            raise ValueError(f'Invalid stream order on {e["stream"]}')
        previous[e['stream']] = e['end_s']
        lower = [by[k]['end_s'] for k in json.loads(e['deps'])] + [e.get('host_ready_s', 0)]
        for source, edge, delay in json.loads(e.get('signals', '[]')):
            if edge.startswith('part:'):
                stage = edge[5:]
                if stage not in json.loads(by[source]['part_records']):
                    raise ValueError('Missing milestone from producer')
                emitted = json.loads(by[source].get('part_record_s', '{}')).get(stage)
                if emitted is None or not by[source]['start_s'] <= emitted <= by[source]['end_s']:
                    raise ValueError('Missing or invalid part completion time')
                lower.append(emitted + delay)
            else:
                lower.append(by[source][edge + '_s'] + delay)
        if max(lower) > e['ready_s'] + 1e-11:
            raise ValueError('Bypassed a data or submission edge')
        check(
            e['end_s'] - t,
            e['solo_s']
            + e['contention_s']
            + e.get('rendezvous_wait_s', 0)
            + e.get('control_queue_s', 0)
            + e.get('phase_wait_s', 0),
            'event decomposition',
        )
        check(
            e['active_s'],
            t
            + e.get('rendezvous_wait_s', 0)
            + e.get('control_s', 0)
            + e.get('control_queue_s', 0)
            + e['startup_s'],
            'network start',
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, default=ROOT / 'outputs/pangu-schedule-v3')
    p.add_argument('--reference', type=Path, default=ROOT / 'outputs/pangu-trace-comparison')
    p.add_argument('--windows', type=Path, default=ROOT / 'outputs/pangu-next-review')
    a = p.parse_args()
    ref = score.references(a.reference)
    reference = {
        n: {r['metric']: float(r[f'exp{n}_ms']) for r in ref['step'] if r[f'exp{n}_ms']} for n in ('8', '9')
    }
    expected = [x for x in records(a.windows / 'fusion_comparison.csv') if x['direction'] == 'B']
    trace = {k['metric']: k for k in expected}
    measured = records(a.windows / 'handoff.csv')
    summaries = []
    details = []
    overlaps = []
    exposures = []
    handoffs = []
    levels = []
    for folder in score.discover(a.runs):
        q, ev = frozen(folder)
        audit(folder, q, ev)
        summary, rows = score.score(folder, ref)
        tag = {'dataset': summary['dataset'], 'step': summary['step']}
        details.extend(rows)
        coverage = records(folder / 'group_coverage.csv')
        summary.update(
            mgraph_max_error_ns=q['mgraph_max_error_s'] * 1e9,
            representative_states=len(q['rank_classes']),
            one_class_calls=sum(int(r['calls']) for r in coverage if r['mode'] == 'one_class'),
            host_blocked_ms=1000 * q.get('host', {}).get('host_blocked_union_s', 0),
            hbm_Bps=q['capacities']['HBM'],
            hbm_TB=q['work']['HBM'] / 1e12,
            aggregate_endpoint_GB=(q['work']['SU'] + q['work']['SO']) / 1e9,
        )
        if summary['dataset'] == 'matched':
            values = fusion(ev)
            check(values['body_ms'], summary['moe_b_ms'], 'fusion activation')
            for lane, key in [('hccl', 'comm_ms'), ('s46', 's46'), ('s47', 's47'), ('s56', 's56')]:
                record = trace[key]
                overlaps.append(
                    dict(
                        **tag,
                        axis=lane,
                        exp8_ms=float(record['exp8_ms']),
                        exp9_ms=float(record['exp9_ms']),
                        simulated_ms=values[lane + '_ms'],
                        windows=values['windows'],
                        observed9_hits=int(record['exp9_n']),
                        simulated_hits=values[lane + '_hits'],
                    )
                )
                summary['bwd_' + lane + '_ms'] = values[lane + '_ms']
            summary['bwd_hccl_hits'] = values['hccl_hits']
            for n in ('8', '9'):
                summary['split_error' + n + '_pct'] = split_error(summary, reference, n)
            rs = [
                x
                for x in ev
                if x['op'] == '稠密 RS' and x['layer'] == -1 and x['phase'] in ('B1', 'B2', 'B3')
            ]
            if len(rs) != 3:
                raise ValueError('Expected three vocabulary handoffs')
            for x in rs:
                row = dict(
                    **tag,
                    phase=x['phase'],
                    sent_bytes=x['su_bytes'] + x['so_bytes'],
                    algorithm=x['algorithm'],
                    rounds=x['rounds'],
                    simulated_ms=x['duration_s'] * 1e3,
                    command_ms=x.get('control_s', 0) * 1e3,
                    rank_wait_ms=x.get('rendezvous_wait_s', 0) * 1e3,
                )
                for n in ('8', '9'):
                    (obs,) = [z for z in measured if z['phase'] == x['phase'] and z['run'] == n]
                    check(float(obs['sent_bytes']), row['sent_bytes'], 'handoff payload')
                    row['exp' + n + '_ms'] = float(obs['observed_ms'])
                handoffs.append(row)
            summary['handoff_ms'] = 1000 * fsum(e['duration_s'] for e in rs)
            for x in rows:
                if x['kind'] == 'comm' and x['metric'] == 'only_exposed' and x['pred'] is not None:
                    exposures.append(
                        dict(
                            **tag,
                            op=x['name'],
                            simulated_ms=x['pred'],
                            exp8_ms=x['real8'],
                            exp9_ms=x['real9'],
                        )
                    )
        summaries.append(summary)
    for dataset in ('matched', 'issue6'):
        reference_jobs = {x['step']: x for x in summaries if x['dataset'] == dataset}
        base = reference_jobs['reference']
        old = read(a.runs / dataset / 'reference/L4/summary.json')['work']
        for key in ['compute_ms', 'exposed_ms', 'device_ms', 'global_step_ms', 'comm_ms', 'waiting_ms']:
            check(base[key], reference_jobs['classes'][key], key)
        for name, case in reference_jobs.items():
            work = read(a.runs / dataset / name / 'L4/summary.json')['work']
            check(old['SU'] + old['SO'], work['SU'] + work['SO'], 'total endpoint bytes')
            check(old['flops'], work['flops'], 'logical work between variants')
        for level in range(5):
            folder = a.runs / dataset / 'selected' / f'L{level}'
            q, ev = frozen(folder)
            audit(folder, q, ev)
            levels.append(
                dict(
                    dataset=dataset,
                    level=level,
                    events=len(ev),
                    primary_ms=q['step_s'] * 1000,
                    global_ms=q.get('global_step_s', q['step_s']) * 1000,
                    lower_bound_ms=max(q['resource_bounds_s'].values()) * 1000,
                    clock_error_ns=None if not level else q['mgraph_max_error_s'] * 1e9,
                )
            )
    dest = a.runs / 'scores'
    dest.mkdir(exist_ok=True, parents=True)
    for name, payload in [
        ('summary', summaries),
        ('details', details),
        ('fusion', overlaps),
        ('exclusive', exposures),
        ('handoffs', handoffs),
        ('levels', levels),
    ]:
        write(dest / (name + '.csv'), payload)
        (dest / (name + '.json')).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8'
        )
    print(f'Checked {len(summaries)} L4 scenarios, {len(levels)} levels and {len(details)} comparisons.')
    for x in summaries:
        if x['step'] in ('selected', 'classes', 'per_call', 'visual_tree', 'striped', 'vision', 'adaptive'):
            print(
                x['dataset'],
                x['step'],
                *[
                    round(x[k], 3) if x.get(k) is not None else '-'
                    for k in (
                        'device_ms',
                        'exposed_ms',
                        'split_error9_pct',
                        'comm_wape9_pct',
                        'bwd_s56_ms',
                        'bwd_s46_ms',
                        'handoff_ms',
                        'host_err_pct',
                    )
                ],
            )


if __name__ == '__main__':
    main()
