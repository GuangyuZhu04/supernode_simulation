"""Structural launch rules for a heterogeneous, untimed training DAG.

Only program order, record/wait edges and hardware cycles enter the launch
model. MGraph checks the resulting stream, signal and rendezvous equations
using contention-adjusted services, never measured event clocks.
"""

from __future__ import annotations

from math import isclose
from typing import Literal

from pydantic import Field, model_serializer, model_validator

from .config import Source, Spec
from .fidelity_control import ControlPlan
from .fidelity_fsdp import PrefetchQueue, ReductionQueue, attach_queues
from .fidelity_board import BoardPlan
from .fidelity_host import HostPlan
from .fidelity_moe_schedule import MoeDispatch
from .fidelity_physical import PhysicalPlan
from .fidelity_offload import IOPlan
from .fidelity_dag_window import CollectiveWindow
from .fidelity_workload import WorkloadPlan
from .fidelity_iterations import Iterations
from .fidelity_ranks import RankMesh, RankVariant as RankVariant
from .fidelity_kernels import Count, Label, Nonnegative
from .mgraph import Operation, schedule, stream_predecessors


class Signal(Spec):
    producer: Nonnegative
    consumer: Nonnegative
    at: Literal['start', 'end'] = 'end'
    # Default to the first launch or the final completed bucket.
    producer_bucket: Nonnegative | None = None
    consumer_bucket: Nonnegative = 0
    notify_cycles: Nonnegative = 0
    after_part: Label | None = None
    occurrence: Count = 1

    @model_validator(mode='after')
    def validate_part(self):
        if self.after_part and (self.at != 'end' or self.producer_bucket is not None):
            raise ValueError('A part records completion of a compute part, not a bucket or initial launch')
        if not self.after_part and self.occurrence != 1:
            raise ValueError('Occurrence requires a named part')
        return self


class DagSchedule(Spec):
    source: Source
    fifo_streams: list[Label] = Field(default_factory=list)
    signals: list[Signal] = Field(default_factory=list)
    ranks: RankMesh | None = None
    prefetch: list[PrefetchQueue] = Field(default_factory=list)
    reductions: list[ReductionQueue] = Field(default_factory=list)
    control: ControlPlan | None = None
    moe_dispatch: MoeDispatch | None = None
    board: BoardPlan | None = None
    host: HostPlan | None = None
    physical: PhysicalPlan | None = None
    workload: WorkloadPlan | None = None
    iterations: Iterations | None = None
    io: IOPlan | None = None
    windows: list[CollectiveWindow] = Field(default_factory=list)

    @model_serializer(mode='wrap')
    def serialize_schedule(self, handler):
        data = handler(self)
        if self.moe_dispatch is None:
            data.pop('moe_dispatch', None)
        return data

    @model_validator(mode='after')
    def validate_lists(self):
        if self.control and not self.control.rules and not self.moe_dispatch:
            raise ValueError('Empty control rules require a fused MoE dispatch plan')
        if self.windows and self.physical:
            raise ValueError('Choose either selected physical windows or the full physical graph')
        if self.physical and (not self.ranks or self.ranks.mode != 'full'):
            raise ValueError('Explicit physical fabric requires ranks.mode=full')
        if self.control and not self.host and any(rule.prepare_commands for rule in self.control.rules):
            raise ValueError('Advance command preparation requires a host plan')
        if len(set(self.fifo_streams)) != len(self.fifo_streams):
            raise ValueError('Duplicate FIFO stream')
        if '*' in self.fifo_streams and len(self.fifo_streams) > 1:
            raise ValueError('Select * or a list of FIFO streams')
        return self


def expand_ranks(compiler, jobs, capacities):
    """Materialize one rank per stable class. Remap all program edges."""
    mesh = compiler.schedule.ranks
    layout = compiler.rank_layout
    all_jobs, all_caps = [], capacities.copy()
    sync = set(mesh.sync_ops)
    specific = set(mesh.sync_nodes)
    templates = {}
    used_legs = 0
    leaders = {}
    for rank in layout.representatives:
        offset = len(all_jobs)
        prefix = f'peer{rank}/' if offset else ''
        names = {k: prefix + k for k in capacities}
        change = layout.variants.get(rank)
        if offset:
            if any(x['stream'].startswith(prefix) for x in jobs) or capacities.keys() & set(names.values()):
                raise ValueError(f'Reserved peer prefix {prefix} already used')
            all_caps.update({names[k]: v for k, v in capacities.items()})
        repriced = {}
        for original in jobs:
            j = dict(original, rank=rank)
            if 'group' in j:
                group = j['group']
                j['ranks'] = layout.members[rank][group]
                if j['op'] in sync or j['node'] in specific:
                    choices = layout.peers[rank][group]
                    if id(choices) not in leaders:
                        leaders[id(choices)] = min(choices)
                    j['cohort'] = f'{j["id"]}@{leaders[id(choices)]}'
                    j['witnesses'] = choices
                if group in layout.different.get(rank, ()) and not compiler.schedule.physical:
                    compiler.reprice(j, rank, repriced, names, all_caps, prefix)
            if offset:
                j.update(
                    id=offset + j['id'],
                    stream=prefix + j['stream'],
                    resource_prefix=prefix,
                    deps=[i + offset for i in j['deps']],
                )
                if 'signals' in j:
                    j['signals'] = [(i + offset, edge, delay) for i, edge, delay in j['signals']]
                if 'fifo_after' in j:
                    j['fifo_after'] += offset
                if 'release_event' in j:
                    j['release_event'] += offset
                if 'release_events' in j:
                    j['release_events'] = [idx + offset for idx in j['release_events']]
                key = change.by_node.get(j['node'], change.replace.get(j['recipe'])) if change else None
                if key:
                    if key not in templates:
                        (templates[key],) = compiler._compute(key, compiler.graph.recipes[key])
                    j.pop('phase_delays_s', None)
                    j.pop('empty_expert_group', None)
                    j.pop('part_ends', None)
                    j.update(templates[key], recipe=key)
                    for stage, expected in original.get('part_records', {}).items():
                        positions = j.get('part_ends', {}).get(expected[0], ())
                        if len(positions) < expected[1] or positions[expected[1] - 1] != stage:
                            raise ValueError('Rank variant changed a notification milestone')
                j['legs'] = [dict(x, work={names[k]: v for k, v in x['work'].items()}) for x in j['legs']]
            used_legs += len(j['legs'])
            if used_legs > mesh.max_legs:
                raise ValueError('Rank variants exceed max_legs')
            all_jobs.append(j)
    return all_jobs, all_caps, layout.representatives


def attach(config, graph, jobs, first, last, hz):
    """Append edges only. Never remove a data or ordered-after dependency."""
    selected = set(config.fifo_streams)
    if '*' in selected:
        selected = {n.stream for n in graph.nodes}
    missing = selected - {n.stream for n in graph.nodes}
    if missing:
        raise ValueError(f'Unknown FIFO streams: {sorted(missing)}')
    entries = (
        (i, graph.rank, n.stream)
        for n in graph.nodes
        if n.stream in selected
        for i in range(first[n.id], last[n.id] + 1)
    )
    for current, prior in stream_predecessors(entries):
        jobs[current]['fifo_after'] = prior
        if prior not in jobs[current]['deps']:
            jobs[current]['deps'].append(prior)

    def bucket(node, index):
        if node not in first or first[node] + index > last[node]:
            raise ValueError(f'Unknown node or bucket {node}/{index}')
        return first[node] + index

    signals = set()
    for edge in config.signals:
        src = bucket(edge.producer, edge.producer_bucket or 0)
        if edge.producer_bucket is None and edge.at == 'end':
            src = last[edge.producer]
        dst = bucket(edge.consumer, edge.consumer_bucket)
        marker = edge.at
        if edge.after_part:
            desc = (edge.after_part, edge.occurrence)
            positions = jobs[src].get('part_ends', {}).get(edge.after_part, ())
            if len(positions) < edge.occurrence:
                raise ValueError(f'Unknown or unstaged compute part {desc} at {edge.producer}')
            stage = positions[edge.occurrence - 1]
            jobs[src].setdefault('part_records', {})[stage] = desc
            marker = f'part:{stage}'
        key = src, dst, marker
        if src == dst or key in signals:
            raise ValueError('Self or duplicate signal')
        signals.add(key)
        jobs[dst].setdefault('signals', []).append((src, marker, edge.notify_cycles / hz))
    attach_queues(config, jobs, first, last)


def audit_schedule(events, rank):
    """Re-solve each launch and finish, including the actual stream arbitration.

    Split each call into a zero-time admission and its contended body so a
    start notification can release other streams even before rendezvous.
    Explicit signal vertices carry the notification cost once. Each body
    has its own lane as FIFO edges are already explicit on the admissions.
    Command preparation, dispatch and queue-credit predecessors are priced
    independently. A physical round is a local send followed by a zero-cost
    group vertex. The latter transfers the critical path to the last sender.
    """
    from .fidelity_host import host_vertices

    by_id = {e['id']: e for e in events}
    ordered = sorted(events, key=lambda e: (e['start_s'], e.get('admission_index', e['id'])))
    prior = dict(stream_predecessors((e['id'], e.get('rank', rank), e['stream']) for e in ordered))
    ops = []
    for e in events:
        i = e['id']
        local = e.get('rank', rank)
        admission, body = f'a{i}', f'b{i}'
        parents = list(dict.fromkeys([*e['deps'], *([prior[i]] if i in prior else [])]))
        deps = [f'b{p}' for p in parents]
        for j, (producer, edge, seconds) in enumerate(e.get('signals', ())):
            src = (
                f'm{producer}.{edge[5:]}'
                if edge.startswith('part:')
                else ('a' if edge == 'start' else 'b') + str(producer)
            )
            key = f's{i}.{j}'
            ops.append(Operation(key, local, key, 'notify', 'wait', seconds, (src,)))
            deps.append(key)
        if 'host_order' in e:
            upstream = host_vertices(e, local)
            ops.extend(upstream)
            deps.append(upstream[-1].id)
        ops.append(Operation(admission, local, admission, e['op'], 'wait', 0.0, tuple(deps)))
        kind = 'compute' if e['kind'] == 'compute' else 'communication'
        cohort = e.get('cohort')
        duration = e['end_s'] - e.get('body_start_s', e['start_s'])
        if 'control_s' in e:
            ready, command = f'r{i}', f'c{i}'
            ops.append(Operation(ready, local, ready, e['op'], kind, 0.0, (admission,), cohort))
            after = e['controller_after']
            parents = (ready,) if after is None else (ready, f'c{after}')
            ops.append(Operation(command, local, command, 'control', 'wait', e['control_s'], parents))
            duration = e['end_s'] - e['control_end_s']
            admission, cohort = command, None
        if 'part_records' in e:
            # Publish a milestone without returning the stream or allowing
            # consumers of the whole node to run before the last part.
            if 'control_s' in e:
                entry, at = admission, e['control_end_s']
            else:
                entry = f'r{i}'
                ops.append(Operation(entry, local, entry, e['op'], kind, 0.0, (admission,)))
                at = e['start_s']
            for stage in sorted(e['part_records']):
                boundary = e['legs'][stage]['end_s']
                mark = f'm{i}.{stage}'
                ops.append(Operation(mark, local, mark, e['op'], kind, boundary - at, (entry,)))
                entry, at = mark, boundary
            ops.append(Operation(body, local, body, e['op'], kind, e['end_s'] - at, (entry,)))
        elif 'phase_group' in e:
            if 'control_s' not in e:
                ops.append(Operation(f'r{i}', local, f'r{i}', e['op'], kind, 0.0, (admission,), cohort))
                admission = f'r{i}'
            gaps = [e['startup_s'], *e.get('phase_delays_s', ())]
            busy = [0.0] * len(gaps)
            for leg in e['legs']:
                stage = leg.get('stage', 0)
                busy[stage] = max(busy[stage], leg['end_s'] - leg.get('start_s', e['active_s']))
            for k, (gap, span) in enumerate(zip(gaps, busy)):
                packet = f'x{i}.{k}'
                gate = body if k == len(gaps) - 1 else f'z{i}.{k}'
                ops.append(Operation(packet, local, packet, e['op'], kind, gap + span, (admission,)))
                ops.append(
                    Operation(gate, local, gate, e['op'], kind, 0.0, (packet,), f'{e["phase_group"]}:{k}')
                )
                admission = gate
        else:
            ops.append(Operation(body, local, body, e['op'], kind, duration, (admission,), cohort))
    result = schedule(ops)
    residual = 0.0
    for i, e in by_id.items():
        finish = result.events[f'b{i}']
        row = result.events.get(f'r{i}', finish)
        for stage in e.get('part_records', {}):
            residual = max(residual, abs(result.events[f'm{i}.{stage}']['end'] - e['legs'][stage]['end_s']))
        if 'phase_group' in e:
            residual = max(
                residual, abs(result.events[f'x{i}.0']['start'] + e['startup_s'] - e['active_s'])
            )
            waiting = finish['wait'] + sum(
                result.events[f'z{i}.{k}']['wait'] for k in range(len(e.get('phase_delays_s', ())))
            )
            residual = max(residual, abs(waiting - e.get('phase_wait_s', 0)))
            for leg in e['legs']:
                stage = leg.get('stage', 0)
                gap = e['phase_delays_s'][stage - 1] if stage else e['startup_s']
                residual = max(
                    residual,
                    abs(result.events[f'x{i}.{stage}']['start'] + gap - leg.get('start_s', e['active_s'])),
                )
        elif 'control_s' in e:
            residual = max(residual, abs(result.events[f'c{i}']['end'] - e['control_end_s']))
        if 'host_order' in e:
            for vertex, name in [('h', 'host'), ('t', 'runtime'), ('p', 'prepare')]:
                if name == 'prepare' and 'prepare_s' not in e:
                    continue
                check = result.events[f'{vertex}{i}']
                residual = max(
                    residual,
                    abs(check['start'] - e[name + '_start_s']),
                    abs(check['end'] - e[name + '_end_s']),
                )
            final = 'p' if 'prepare_s' in e else 't'
            residual = max(residual, abs(result.events[f'{final}{i}']['end'] - e['host_ready_s']))
        residual = max(
            residual,
            abs(row['start'] - e['start_s']),
            abs(row['service_start'] - e.get('body_start_s', e['start_s'])),
            abs(finish['end'] - e['end_s']),
        )
    if residual > 1e-11 or not isclose(result.step, max(e['end_s'] for e in events), abs_tol=1e-11):
        raise ArithmeticError(f'MGraph DAG clock mismatch: {residual:g} s')
    path = []
    for row in result.critical_path:
        # Omit zero-cost admissions, preserving cross-rank and signal causes.
        if row['id'][0] in ('a', 'q'):
            continue
        idx = int(row['id'][1:].split('.')[0])
        event = by_id[idx]
        path.append(
            dict(
                vertex=row['id'],
                event=idx,
                node=event['node'],
                bucket=event['bucket'],
                phase=event['phase'],
                protocol_stage=(int(row['id'].split('.')[1]) if row['id'][0] in ('x', 'z') else None),
                layer=event['layer'],
                rank=row['rank'],
                arrival_rank=row['arrival_rank'],
                op=row['op'],
                kind=row['kind'],
                arrival_id=row['arrival_id'],
                blocker_id=row['blocker_id'],
                service_s=row['service'],
                end_s=row['end'],
            )
        )
    return path, residual
