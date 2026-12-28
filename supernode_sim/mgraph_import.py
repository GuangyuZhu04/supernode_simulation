"""Bind simulated operation windows to their dependency graphs for what-if replay.

The imported timestamps remain simulated. No event is treated as a measurement
or used to calibrate the duration-free training DAG.
"""

from __future__ import annotations

import csv
import json
from math import isfinite
from pathlib import Path

from .config import read_data
from .fidelity_replay_export import _cell as _exported_label
from .fidelity_replay_fabric import ReplaySpec


def _rows(path, *extra):
    required = {'op', 'kind', 'stream', 'start_s', 'end_s', *extra}
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        try:
            reader = csv.DictReader(handle, strict=True)
            header = reader.fieldnames or []
            if len(set(header)) != len(header) or required.difference(header):
                raise ValueError(f'{path}: duplicate or missing CSV columns, expected {sorted(required)}')
            for row in reader:
                if None in row or None in row.values() or any(not row[k].strip() for k in required):
                    raise ValueError(f'{path}:{reader.line_num}: incomplete or malformed operation')
                start, end = float(row['start_s']) * 1e6, float(row['end_s']) * 1e6
                if not (0 <= start <= end and isfinite(end)):
                    raise ValueError(f'{path}:{reader.line_num}: invalid operation interval')
                yield row, start, end
        except csv.Error as exc:
            raise ValueError(f'{path}: invalid CSV: {exc}') from exc


def _index(value: str) -> int:
    if not value.isascii() or not value.isdecimal() or str(int(value)) != value:
        raise ValueError(f'Expected a nonnegative integer ID or rank, got {value!r}')
    return int(value)


def _execution(description, nodes, collectives):
    if not nodes:
        raise ValueError('No operation windows to replay (L0 has only resource bounds)')
    finished = {}
    streams = {}
    for node in nodes:
        key = node['rank'], node['stream']
        if node['id'] in finished:
            raise ValueError(f"Duplicate operation {node['id']}")
        if streams.get(key, 0) > node['start_us']:
            raise ValueError(f"Overlapping or out-of-order stream at {node['id']}")
        for dep in node['deps']:
            if dep not in finished or finished[dep] > node['start_us']:
                raise ValueError(f"Missing or unfinished dependency {dep} for {node['id']}")
        streams[key] = finished[node['id']] = node['end_us']
    return dict(source=dict(status='assumed', description=description), nodes=nodes, collectives=collectives)


def from_dag(path: Path, rank: int) -> dict:
    """Import run_training_dag's events.csv. One event ID identifies one bucket."""
    if type(rank) is not int or rank < 0:
        raise ValueError('Expected a nonnegative integer rank')
    kinds = {'compute': 'compute', 'ep': 'compute', 'hccl': 'communication'}
    nodes = []
    order = {}
    for row, start, end in _rows(path, 'id', 'deps'):
        eid = row['id']
        _index(eid)
        instant = (row.get('empty_expert_group') == 'True' and row['kind']=='compute') or (
            row.get('phase_group') and row['kind'] in ('hccl','ep'))
        if row['kind'] not in kinds or (start == end and not instant):
            raise ValueError(f'Invalid DAG kind or duration at {eid}')
        order[eid] = _index(row['admission_index']) if row.get('admission_index') else len(nodes)
        deps = json.loads(row['deps'])
        if (not isinstance(deps, list) or any(type(i) is not int or i < 0 for i in deps)
                or len(set(deps)) != len(deps)):
            raise ValueError(f'Expected distinct nonnegative DAG dependency IDs at {eid}')
        nodes.append(dict(id=eid, rank=rank, op=row['op'], stream=row['stream'], kind=kinds[row['kind']],
                          deps=list(map(str, deps)), start_us=start, end_us=end))
    # The DAG scheduler admits ready operations, so export ID order can differ
    # from actual stream order. Never infer cross-stream edges from timestamps.
    nodes.sort(key=lambda node: (node['start_us'],order[node['id']]))
    return _execution(
        f'Simulated training DAG, rank {rank}. Stream order frozen at admission. '
        'Fused EP counts as compute. No peer arrivals available.',
        nodes, {},
    )


def from_l4(path: Path, spec_path: Path) -> dict:
    """Import operations.csv with the exact L4 manifest supplying groups and order."""
    spec = ReplaySpec.model_validate(read_data(spec_path))
    # CSV labels can be escaped for spreadsheet safety. Match the serialized
    # value but keep the original manifest name for all semantic identities.
    names = {_exported_label(op.name): op for op in spec.operations}
    if len(names) != len(spec.operations):
        raise ValueError('Ambiguous L4 operation names after CSV escaping')
    intervals = {}
    for row, start, end in _rows(path, 'rank'):
        rank = _index(row['rank'])
        op = names.get(row['op'])
        if op is None or row['kind'] != op.kind or row['stream'] != _exported_label(op.stream):
            raise ValueError(f"L4 operation does not match manifest: {row['op']}@{rank}")
        key = op.name, rank
        if key in intervals:
            raise ValueError(f'Duplicate L4 operation {op.name}@{rank}')
        if spec.cards is not None and rank >= spec.cards:
            raise ValueError(f'L4 rank {rank} outside declared fleet')
        ready_s = op.ready_us.get(rank, 0.) * 1e-6
        if start < ready_s * 1e6 or ('ready_s' in row and float(row['ready_s']) != ready_s):
            raise ValueError(f'L4 release does not match manifest at {op.name}@{rank}')
        if op.kind == 'compute' and start == end:
            raise ValueError(f'Empty L4 compute interval at {op.name}@{rank}')
        intervals[key] = start, end

    nodes, collectives = [], {}
    for op in spec.operations:
        members = []
        for rank in op.ranks:
            interval = intervals.pop((op.name, rank), None)
            if interval is None:
                raise ValueError(f'Missing L4 operation {op.name}@{rank}')
            node = dict(id=f'{op.name}@{rank}', rank=rank, op=op.name, stream=op.stream,
                        kind='compute' if op.kind == 'compute' else 'communication',
                        deps=[f'{dep}@{rank}' for dep in op.after],
                        start_us=interval[0], end_us=interval[1])
            if op.ready_us.get(rank, 0) > 0:
                node['release'] = dict(offset_us=op.ready_us[rank])
            members.append(node)
        if op.kind != 'compute':
            arrival = max(node['start_us'] for node in members)
            if any(node['end_us'] < arrival for node in members):
                raise ValueError(f'Asynchronous L4 group {op.name} finishes before last arrival')
            if op.kind == 'barrier' and any(node['end_us'] != arrival for node in members):
                raise ValueError(f'Invalid L4 barrier release at {op.name}')
            collectives[op.name] = op.ranks
            for node in members:
                node['collective'] = op.name
        nodes.extend(members)
    if intervals:
        raise ValueError(f'Unexpected L4 member {next(iter(intervals))}')
    return _execution(
        'Simulated L4 window. Manifest order and local dependencies retained. '
        'Collectives approximated by a synchronous rendezvous, without packet rescheduling.',
        nodes, collectives,
    )
