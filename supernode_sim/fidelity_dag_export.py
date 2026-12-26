"""Transparent ledgers and Chrome Trace Event files for an untimed training DAG.

All CSV durations are seconds. Trace timestamps and durations are microseconds.
One process is one fidelity level; each process has its own zero origin.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import asdict
import gzip
import hashlib
from itertools import count
import json
from math import fsum, isclose
from pathlib import Path


_EVENT_COLUMNS = (
    'id',
    'node',
    'recipe',
    'phase',
    'layer',
    'op',
    'kind',
    'stream',
    'bucket',
    'deps',
    'ready_s',
    'start_s',
    'active_s',
    'end_s',
    'duration_s',
    'queue_s',
    'startup_s',
    'solo_s',
    'contention_s',
    'flops',
    'arithmetic_s',
    'hbm_bytes',
    'su_bytes',
    'so_bytes',
    'calls',
    'group',
    'collective',
    'algorithm',
    'rounds',
    'window_floor_s',
    'window_ops',
    'family',
    'port_class',
    'phase_delay_s',
    'fifo_after',
    'signals',
    'body_start_s',
    'rendezvous_wait_s',
    'last_arrival_rank',
    'last_arrival_id',
    'last_arrival_class',
    'cohort',
    'rank',
    'fsdp_queue',
    'fsdp_unit',
    'reserved_bytes',
    'release_event',
    'command_rule',
    'commands',
    'control_s',
    'control_queue_s',
    'control_start_s',
    'control_end_s',
    'controller',
    'controller_after',
)
_LEG_COLUMNS = (
    'id',
    'leg',
    'lane',
    'size',
    'active_s',
    'end_s',
    'duration_s',
    'solo_s',
    'hbm_bytes',
    'injection_bytes',
    'shared_lane_work_s',
    'stage',
    'step',
    'wire_bytes',
    'port_work_B',
)
_SHAPE_COLUMNS = (
    'recipe', 'part', 'name', 'section', 'kind', 'direction', 'm', 'n', 'k',
    'dtype', 'output', 'repeat', 'fraction', 'matrices', 'original_rows', 'partitions',
    'window', 'tile', 'padded', 'waves', 'service_scope', 'service_s',
)


def _encode(value):
    return json.dumps(value, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def _csv(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _event_row(e):
    dt = e['end_s'] - e['start_s']
    legs = e['legs']
    row = {key: e[key] for key in _EVENT_COLUMNS if key in e}
    row.update(
        deps=_encode(e['deps']),
        duration_s=dt,
        queue_s=e['start_s'] - e['ready_s'],
        contention_s=max(0.0, dt - e['solo_s'] - e.get('rendezvous_wait_s', 0) - e.get('control_queue_s', 0)),
        hbm_bytes=fsum(x['work'].get(e.get('resource_prefix', '') + 'HBM', 0) for x in legs),
        su_bytes=fsum(x['size'] for x in legs if x['lane'] == 'SU'),
        so_bytes=fsum(x['size'] for x in legs if x['lane'] == 'SO'),
    )
    if 'window_ops' in row:
        row['window_ops'] = _encode(row['window_ops'])
    if 'signals' in row:
        row['signals'] = _encode(row['signals'])
    if 'phase_delays_s' in e:
        row['phase_delay_s'] = fsum(e['phase_delays_s'])
    return row


def _legs(events):
    for e in events:
        for index, leg in enumerate(e['legs']):
            work = leg['work']
            yield dict(
                id=e['id'],
                leg=index,
                lane=leg['lane'],
                size=leg['size'],
                active_s=leg.get('start_s', e['active_s']),
                end_s=leg['end_s'],
                duration_s=leg['duration_s'],
                solo_s=leg['solo_s'],
                hbm_bytes=work.get('HBM', 0),
                injection_bytes=work.get('inject', leg.get('wire_bytes', 0)),
                shared_lane_work_s=work.get(leg['lane'], 0),
                stage=leg.get('stage'),
                step=leg.get('step'),
                wire_bytes=leg.get('wire_bytes'),
                port_work_B=_encode({k: v for k, v in work.items() if k.startswith('port:')})
                if 'wire_bytes' in leg
                else None,
            )


def matrix_shapes(recipes):
    """Export projection geometry without multiplying a fused stage by its groups.

    A fused stage's service is carried only by the first shape. It is a
    resource demand, not a measured subkernel time or an additive step cost.
    """
    for key, parts in recipes.items():
        for index, part in enumerate(parts):
            if 'result' not in part:
                continue
            result = part['result']
            k = part['kernel']
            base = dict(recipe=key, part=index, name=part['name'], kind=result['kind'],
                        repeat=part['repeat'], fraction=part['fraction'])
            if result['kind'] == 'gemm':
                yield dict(base, section=k['implementation'], direction=result['phase'],
                           m=result['m'], n=result['n'], k=result['k'], dtype=result['dtype'],
                           output=result['output'], matrices=1, tile=_encode(result['tile']),
                           waves=result.get('waves'), service_scope='one_matrix',
                           service_s=result['service_s'])
            for stage in result.get('stages', ()):
                expert = 'matrix_shapes' in stage
                groups = stage.get('matrix_shapes', stage.get('unmasked_shapes', ()))
                for i, g in enumerate(groups):
                    dtype = stage.get('matrix_dtype', k['dtype'])
                    phase = stage.get('matrix_phase', k['phase'])
                    yield dict(
                        base, section=stage['name'], direction=phase, dtype=dtype,
                        output='fp32' if phase == 'wgrad' else None,
                        m=g['m'], n=g['n'], k=g['k'], original_rows=g.get('original_rows'),
                        matrices=g['count'] if expert else g['heads'] * g['documents'],
                        partitions=g.get('partitions'), window=g.get('window'),
                        tile=_encode(stage['matrix_tile']) if 'matrix_tile' in stage else None,
                        padded=_encode(g['padded']) if 'padded' in g else None,
                        waves=stage.get('matrix_waves'),
                        service_scope='expert_stage' if expert else 'masked_stage_unmasked_axes',
                        service_s=stage['solo_s'] if i == 0 else None,
                    )


def _intervals(summary, events):
    """Partition the step once. Internal EP activity belongs to the local side."""
    if not events:
        both = summary['overlap_s']
        if both:
            yield 0.0, both, 'overlap', (), ()
        if both < summary['step_s']:
            state = 'communication_only' if summary['exposed_s'] else 'compute_only'
            yield both, summary['step_s'], state, (), ()
        return
    edges = defaultdict(list)
    for e in events:
        edges[e['start_s']].append((True, e))
        edges[e['end_s']].append((False, e))
    local, external = {}, {}
    prev = 0.0
    for t, changes in sorted(edges.items()):
        if t > prev:
            state = 'overlap' if local and external else 'compute_only' if local else 'communication_only'
            if not local and not external:
                state = 'idle'
            yield prev, t, state, tuple(local.values()), tuple(external.values())
        for add, e in changes:
            bucket = external if e['kind'] == 'hccl' else local
            if add:
                bucket[e['id']] = e['op']
            else:
                del bucket[e['id']]
        prev = t


def _trace(pid, thread_ids, summary, events):
    level = summary['level']
    result = [
        dict(
            ph='M',
            pid=pid,
            tid=0,
            name='process_name',
            args=dict(name=f'{level} · rank {summary["rank"]} · {summary["basis"]}'),
        )
    ]
    slices = []

    def lane(name):
        tid = next(thread_ids)
        result.append(dict(ph='M', pid=pid, tid=tid, name='thread_name', args=dict(name=name)))
        return tid

    def add(tid, cat, name, start, end, **args):
        if end <= start:
            raise ValueError('Non-positive DAG span')
        event = dict(pid=pid, tid=tid, cat='training.' + cat, name=name, ts=start * 1e6, args=args)
        if round(end * 1e9) == round(start * 1e9):
            # Perfetto has integer ns timestamps. Preserve exact sub-ns durations in args.
            event.update(ph='i', s='t')
            args['duration_s'] = end - start
        else:
            event.update(ph='X', dur=(end - start) * 1e6)
        slices.append(event)

    if not events:
        for resource, duration in summary['resource_bounds_s'].items():
            if duration > 0:
                add(
                    lane(resource),
                    'resource',
                    resource,
                    0.0,
                    duration,
                    resource=resource,
                    basis='independent_lower_bound',
                )
    else:
        tids = {s: lane(s) for s in sorted({e['stream'] for e in events})}
        waits = {s: lane(f'汇合等待 · {s}') for s in sorted({
            e['stream'] for e in events if e.get('rendezvous_wait_s', 0)
        })}
        cpus = {i: lane(f'通信控制 · {i}') for i in sorted({
            e['controller'] for e in events if 'controller' in e
        })}
        for e in events:
            details = _event_row(e)
            for key in ('op', 'kind', 'start_s', 'end_s', 'deps'):
                del details[key]
            add(tids[e['stream']], e['kind'], e['op'], e['start_s'], e['end_s'], **details)
            if e.get('rendezvous_wait_s', 0):
                add(waits[e['stream']], 'rendezvous', e['op'], e['start_s'], e['body_start_s'],
                    last_arrival_rank=e['last_arrival_rank'], cohort=e['cohort'])
            if 'controller' in e:
                add(cpus[e['controller']], 'control', e['op'], e['control_start_s'], e['control_end_s'],
                    commands=e['commands'], queue_s=e['control_queue_s'])
    track = lane('计算与通信' if events else '完全重叠假设')
    pair_track = lane('重叠操作') if events else None
    totals = defaultdict(float)
    runs = []
    for start, end, state, local, external in _intervals(summary, events):
        totals[state] += end - start
        if runs and runs[-1][2] == state:
            runs[-1][1] = end
        else:
            runs.append([start, end, state])
        if state == 'overlap' and events:
            add(
                pair_track,
                'overlap',
                ' ∩ '.join((' | '.join(local), ' | '.join(external))),
                start,
                end,
                compute_operator=' | '.join(local),
                communication_operator=' | '.join(external),
            )
    for start, end, state in runs:
        add(track, 'activity', state, start, end, state=state, basis=summary['basis'])
    for actual, expected in [
        (sum(totals.values()), summary['step_s']),
        (totals['overlap'], summary['overlap_s']),
        (totals['communication_only'], summary['exposed_s']),
        (totals['idle'], summary.get('idle_s', 0.0)),
    ]:
        if not isclose(actual, expected, abs_tol=1e-10):
            raise ValueError('DAG trace time does not reconcile with summary')
    return result + sorted(slices, key=lambda x: x['ts'])


def write_dag_report(output, results):
    """Export (compiler, summary, events) tuples, one per level, without re-simulation."""
    results = list(results)
    if not results:
        raise ValueError('Expected at least one compiled DAG result')
    graph = results[0][0].graph
    levels = set()
    for compiler, summary, events in results:
        key = summary['level']
        if key not in {'L0', 'L1', 'L2', 'L3', 'L4'} or key in levels or key != f'L{compiler.level}':
            raise ValueError('Expected distinct, consistent levels L0 through L4')
        if (
            compiler.graph != graph or compiler.schedule != results[0][0].schedule
            or len(events) != summary['events']
            or bool(events) != bool(compiler.level)
        ):
            raise ValueError('Inconsistent graph or events')
        levels.add(key)
    out = Path(output)
    (out / 'traces').mkdir(parents=True, exist_ok=True)
    encoded = graph.model_dump_json().encode('utf-8')
    (out / 'graph.resolved.json.gz').write_bytes(gzip.compress(encoded, mtime=0))
    config = results[0][0].schedule
    if config is not None:
        (out / 'schedule.resolved.json').write_text(config.model_dump_json(indent=2), encoding='utf8')
    cases, rows, tids = [], [], count(1)
    with (out / 'timeline.json').open('w', encoding='utf8') as timeline:
        timeline.write('{"displayTimeUnit":"ms","traceEvents":[')
        for pid, (compiler, summary, events) in enumerate(results, 1):
            level = summary['level']
            directory = out / level
            directory.mkdir(exist_ok=True)
            case = dict(
                summary,
                cards=graph.cards,
                rank=graph.rank,
                policy=asdict(compiler.policy),
                trace_file=f'traces/{level}.trace.json',
                events_file=f'{level}/events.csv',
            )
            cases.append(case)
            row = {k: v for k, v in case.items() if isinstance(v, (str, float, int))}
            row.update(
                compute_only_s=case['compute_s'] - case['overlap_s'],
                su_bytes=case['work'].get('SU', 0),
                so_bytes=case['work'].get('SO', 0),
                hbm_bytes=case['work'].get('HBM', 0),
                flops=case['work'].get('flops', 0),
                **case['policy'],
            )
            rows.append(row)
            (directory / 'study.json').write_text(compiler.study.model_dump_json(indent=2), encoding='utf8')
            (directory / 'recipes.json').write_text(_encode(compiler.detail), encoding='utf8')
            _csv(directory / 'events.csv', _EVENT_COLUMNS, map(_event_row, events))
            _csv(directory / 'legs.csv', _LEG_COLUMNS, _legs(events))
            _csv(directory / 'matrix_shapes.csv', _SHAPE_COLUMNS, matrix_shapes(compiler.detail))
            if compiler.critical_path:
                _csv(directory / 'mgraph_path.csv', list(compiler.critical_path[0]), compiler.critical_path)
            if compiler.rank_events:
                _csv(directory / 'rank_events.csv', _EVENT_COLUMNS, map(_event_row, compiler.rank_events))
            if compiler.port_audit is not None:
                from .fidelity_port_audit import write_port_audit

                write_port_audit(directory / 'ports', compiler.port_audit)
            spans = _trace(pid, tids, case, events)
            text = _encode(spans)
            (out / case['trace_file']).write_text(
                '{"displayTimeUnit":"ms","traceEvents":' + text + '}', encoding='utf8'
            )
            if pid > 1:
                timeline.write(',')
            timeline.write(text[1:-1])
        timeline.write(']}')
    _csv(out / 'cases.csv', list(dict.fromkeys(k for r in rows for k in r)), rows)
    report = dict(
        source=graph.source.model_dump(mode='json'),
        graph_sha256=hashlib.sha256(encoded).hexdigest(),
        schedule_file='schedule.resolved.json' if config else None,
        rank=graph.rank,
        cards=graph.cards,
        nodes=len(graph.nodes),
        cases=cases,
        timing='Seconds in CSV, microseconds in trace events. L0 is an independent resource bound. '
        'Fused EP is local activity. Startup is equivalent non-transmission service.',
    )
    (out / 'summary.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8'
    )
    return report
