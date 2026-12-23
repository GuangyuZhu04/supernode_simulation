#!/usr/bin/env python3
"""Replay a single-rank training DAG or audit normalized Chrome X spans.

See references/training-fit.md for the timing contract. Never estimate link
utilization from HCCL wall times. Comparison inputs cannot change scheduling.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[3]
if (ROOT / 'supernode_sim').is_dir():
    sys.path.insert(0, str(ROOT))

from supernode_sim.fidelity_contention import replay


CATEGORIES = {'training.compute', 'training.ep', 'training.hccl', 'training.wait'}
METRICS = ('device', 'compute', 'communication', 'overlap', 'exposed', 'multi', 'multi_exposed')


def label(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Expected a nonempty name')
    return value


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f'Expected a nonnegative finite number, got {value!r}')
    return value


def pair(a, b):
    if label(a) == label(b):
        raise ValueError('Specify two distinct communication families')
    return tuple(sorted((a, b)))


def trace_metrics(rows):
    """Count logical operations, but use interval unions for family intersections."""
    ticks = defaultdict(list)
    pids, families, compute = set(), set(), False
    for row in rows:
        if row.get('ph') != 'X' or row.get('cat') not in CATEGORIES:
            continue
        if row.get('pid') is None or row.get('tid') is None:
            raise ValueError('Missing pid or tid')
        pids.add(row['pid'])
        start, duration = number(row['ts']), number(row['dur'])
        # Use integer ns, including when adjacent Chrome timestamps were floats.
        lo, hi = round(start * 1000), round(number(start + duration) * 1000)
        if hi <= lo:
            raise ValueError('Expected positive spans at nanosecond resolution')
        kind, name = row['cat'], label(row['name'])
        if kind == 'training.hccl':
            families.add(name)
        if kind in ('training.compute', 'training.ep'):
            compute = True
        ticks[lo].append((1, row['tid'], kind, name))
        ticks[hi].append((-1, row['tid'], kind, name))
    if len(pids) != 1 or not compute or not families:
        raise ValueError('Select one pid with training.compute or training.ep and training.hccl spans')
    active, totals, degree, pairs = {}, Counter(), Counter(), Counter()
    prev = min(ticks)
    for now, changes in sorted(ticks.items()):
        if prev < now:
            dt = now - prev
            comm = [n for k, n in active.values() if k == 'training.hccl']
            local = any(k in ('training.compute', 'training.ep') for k, _ in active.values())
            degree[len(comm)] += dt
            totals['device'] += dt if comm or local else 0
            totals['compute'] += dt if local else 0
            totals['communication'] += dt if comm else 0
            totals['overlap'] += dt if local and comm else 0
            totals['exposed'] += dt if comm and not local else 0
            totals['multi'] += dt if len(comm) >= 2 else 0
            totals['multi_exposed'] += dt if len(comm) >= 2 and not local else 0
            for names in combinations(sorted(set(comm)), 2):
                pairs[names] += dt
        # Ends precede starts at the same timestamp.
        for sign, tid, kind, name in sorted(changes, key=lambda c: c[0]):
            if sign < 0:
                del active[tid]
            elif tid in active:
                raise ValueError(f'Overlapping operations on tid {tid!r}. Normalize to one row per operation.')
            else:
                active[tid] = kind, name
        prev = now
    extent = max(ticks) - min(ticks)
    return dict(activity_ms={k: totals[k] / 1e6 for k in METRICS},
                unclassified_ms=(extent - totals['device']) / 1e6,
                peak=max(degree), degree_ms={k: v / 1e6 for k, v in sorted(degree.items())},
                families=sorted(families), pairs=[dict(a=a, b=b, overlap_ms=t / 1e6)
                                                  for (a, b), t in sorted(pairs.items())])


def simulate(document):
    """Record actual allocated load separately from operation admission and waiting."""
    caps = document['capacities']
    paths = document['network_resources']
    if not isinstance(paths, list) or not paths or not set(paths) <= caps.keys():
        raise ValueError('network_resources must name at least one declared capacity')
    jobs = document['events']
    by_id = {job['id']: job for job in jobs}
    for job in jobs:
        label(job['name'])
        if 'training.' + job['kind'] not in CATEGORIES:
            raise ValueError('kind must be compute, ep, hccl or wait')
        if (job['kind'] == 'wait') != (not job['legs']):
            raise ValueError('Only a pure wait has no legs')
    counters, progress, rounding = [], Counter(), Counter()
    resources = {label(key): dict(capacity_per_s=capacity, work=0., peak_fraction=0.,
                                  saturated_ms=0., shared_ms=0., shared_saturated_ms=0.)
                 for key, capacity in caps.items()}
    network = Counter(shared_ms=0, shared_saturated_ms=0)

    def record(start, end, rates):
        dt = end - start
        loads, users = Counter(), defaultdict(set)
        for (eid, index), rate in rates.items():
            progress[eid, index] += rate * dt
            # Sub-nanosecond control transfers late in a step can lose several
            # significant digits when subtracting absolute timestamps.
            rounding[eid, index] += 3 * math.ulp(end) * rate
            for key, amount in by_id[eid]['legs'][index]['work'].items():
                if amount > 0:
                    users[key].add(eid)
                    loads[key] += rate * amount / caps[key]
        shared, saturated = set(), set()
        for key, fraction in loads.items():
            if fraction > 1 + 1e-8:
                raise ArithmeticError(f'Exceeded capacity of {key}')
            stats = resources[key]
            stats['peak_fraction'] = max(stats['peak_fraction'], fraction)
            if fraction >= 1 - 1e-8:
                stats['saturated_ms'] += dt * 1000
            if len(users[key]) >= 2:
                shared.add(key)
                stats['shared_ms'] += dt * 1000
                if fraction >= 1 - 1e-8:
                    saturated.add(key)
                    stats['shared_saturated_ms'] += dt * 1000
        if shared.intersection(paths):
            network['shared_ms'] += dt * 1000
        if saturated.intersection(paths):
            network['shared_saturated_ms'] += dt * 1000
        counters.append(dict(ph='C', name='Resource utilization', pid=1, tid=0, ts=start * 1e6,
                             args={k: loads[k] for k in caps}))

    scheduled = replay(jobs, caps, on_interval=record)
    tids, spans = {}, []
    bounded = 0
    for job in scheduled:
        for leg in job['legs']:
            if leg['solo_s'] > leg['duration_s'] * (1 + 1e-10):
                bounded += 1
            for key, amount in leg['work'].items():
                resources[key]['work'] += amount
        tid = tids.setdefault(job['stream'], len(tids) + 1)
        queue = job['start_s'] - job['ready_s']
        elapsed = job['end_s'] - job['start_s']
        args = dict(id=job['id'], stream=job['stream'], queue_us=queue * 1e6,
                    startup_us=job['startup_s'] * 1e6, solo_us=job['solo_s'] * 1e6,
                    slowdown_us=max(0., elapsed - job['solo_s']) * 1e6)
        spans.append(dict(ph='X', cat='training.' + job['kind'], pid=1, tid=tid, name=job['name'],
                          ts=job['start_s'] * 1e6, dur=elapsed * 1e6, args=args))
    metrics = trace_metrics(spans)
    errors = {(e['id'], j): abs(progress[e['id'], j] - 1)
              for e in jobs for j in range(len(e['legs']))}
    if any(err > 1e-9 + rounding[key] for key, err in errors.items()):
        raise ArithmeticError('Leg progress failed conservation. Check time resolution.')
    metrics.update(network=network, resources=resources, resource_bound_legs=bounded,
                   max_progress_error=max(errors.values()))
    counters.append(dict(ph='C', name='Resource utilization', pid=1, tid=0,
                         ts=max(e['end_s'] for e in scheduled) * 1e6, args=dict.fromkeys(caps, 0)))
    tracks = [dict(ph='M', name='thread_name', pid=1, tid=t, args={'name': k}) for k, t in tids.items()]
    timeline = tracks + sorted(spans + counters, key=lambda x: x['ts'])
    return metrics, dict(source=document.get('source', 'simulated'), traceEvents=timeline)


def read_case(path):
    raw = path.read_bytes()
    doc = json.loads(raw.decode('utf-8-sig'))
    if not isinstance(doc, dict) or sum(k in doc for k in ('events', 'traceEvents', 'activity_ms')) != 1:
        raise ValueError('Supply one DAG, normalized Chrome trace, or activity summary')
    trace = None
    if 'events' in doc:
        result, trace = simulate(doc)
    elif 'traceEvents' in doc:
        result = trace_metrics(doc['traceEvents'])
    else:
        # A partial pair table cannot establish zero for an unreported pair.
        result = dict(activity_ms={k: number(doc['activity_ms'][k]) for k in METRICS},
                      pairs=doc.get('pairs', []))
    result.update(source=label(doc.get('source', path.name)), sha256=hashlib.sha256(raw).hexdigest())
    a = result['activity_ms']
    if (not math.isclose(a['device'], a['compute'] + a['exposed'], abs_tol=1e-5)
            or not math.isclose(a['communication'], a['overlap'] + a['exposed'], abs_tol=1e-5)
            or a['multi_exposed'] > min(a['exposed'], a['multi']) + 1e-5
            or a['multi'] - a['multi_exposed'] > a['overlap'] + 1e-5
            or a['multi'] > a['communication'] + 1e-5 or a['overlap'] > a['compute'] + 1e-5):
        raise ValueError('Inconsistent activity boundaries')
    return result, trace


def evaluate(model, reference=None, baseline=None, pairs=()):
    if baseline and not reference:
        raise ValueError('A baseline comparison requires a reference')
    inputs = dict(model=model, reference=reference, baseline=baseline)
    cases, trace = {}, None
    for role, path in inputs.items():
        if path:
            cases[role], timeline = read_case(path)
            if role == 'model':
                trace = timeline
    selected = sorted({pair(*names) for names in pairs})
    for case in cases.values():
        known = {}
        for row in case['pairs']:
            key = pair(row['a'], row['b'])
            value = number(row['overlap_ms'])
            if key in known or value > case['activity_ms']['multi'] + 1e-5:
                raise ValueError(f'Duplicate or inconsistent pair {key}')
            known[key] = value
        for key in selected:
            if key not in known and not set(key) <= set(case.get('families', ())):
                raise ValueError(f'No coverage for pair {key}')
            known.setdefault(key, 0.)
        case['selected_ms'] = [known[k] for k in selected]
    if reference:
        target = cases['reference']
        for role in ('model', 'baseline'):
            if role not in cases:
                continue
            case = cases[role]
            case['error_ms'] = {k: case['activity_ms'][k] - target['activity_ms'][k] for k in METRICS}
            if selected:
                case['pair_mae_ms'] = mean(abs(x-y) for x, y in zip(case['selected_ms'], target['selected_ms']))
    return dict(cases=cases, selected_pairs=selected), trace


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--pair', nargs=2, action='append', default=[], metavar=('A', 'B'))
    parser.add_argument('-o', '--output', type=Path, required=True, help='JSON report file')
    parser.add_argument('--trace-output', type=Path, help='Chrome trace for a replay DAG')
    args = parser.parse_args(argv)
    try:
        inputs = {p.resolve() for p in (args.model, args.baseline, args.reference) if p}
        outputs = [p.resolve() for p in (args.output, args.trace_output) if p]
        if len(set(outputs)) != len(outputs) or inputs.intersection(outputs):
            raise ValueError('Select distinct inputs and outputs')
        result, trace = evaluate(args.model, args.reference, args.baseline, args.pair)
        if args.trace_output and trace is None:
            raise ValueError('--trace-output requires a replay DAG as the model')
        for path, doc in [(args.output, result), (args.trace_output, trace)]:
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                                encoding='utf-8')
    except (OSError, TypeError, ValueError, KeyError, AttributeError, ArithmeticError) as exc:
        parser.exit(2, f'Training contention: {exc}\n')


if __name__ == '__main__':
    main()
