"""Compile the homogeneous MoE workload once and bind L1–L4 service budgets in seconds."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import fsum
from typing import Literal

from pydantic import Field, StrictBool, StrictInt, model_validator

from .case_studies.weak_scaling.performance import overlap_budget
from .config import Source, Spec
from .mgraph import Label, Nonnegative, Operation, Rank, _compile_prediction, schedule


class Adjustment(Spec):
    """Per invocation. A relative launch delay and an absolute release have distinct meanings."""

    op: Label
    ranks: list[Rank] | None = Field(default=None, min_length=1)
    layer: Rank | None = None
    phase: Literal['forward', 'recompute', 'backward', 'optimizer'] | None = None
    chunk: Rank | None = None
    service_scale: float = Field(default=1., strict=True, gt=0)
    gap_us: Nonnegative = 0.
    release_us: Nonnegative | None = None

    @model_validator(mode='after')
    def validate_edit(self):
        if self.ranks and len(self.ranks) != len(set(self.ranks)):
            raise ValueError('Duplicate MGraph rank')
        if self.service_scale == 1 and not self.gap_us and self.release_us is None:
            raise ValueError('Empty MGraph adjustment')
        return self


class MGraphSpec(Spec):
    source: Source = Field(default_factory=Source)
    adjustments: list[Adjustment] = Field(default_factory=list)
    trace_ranks: list[Rank] = Field(default_factory=list)
    compute_to_comm_cycles: Rank = 0
    comm_to_compute_cycles: Rank = 0
    reuse_rank_states: StrictBool = True
    max_events: StrictInt = Field(default=250_000, gt=0)
    max_partition_ranks: StrictInt = Field(default=1_000_000, gt=0)


def _summary(result, mode, **fields):
    path = result.critical_path
    return dict(engine='mgraph', mode=mode, step_s=result.step,
                critical_compute_s=fsum(p['service'] for p in path if p['kind'] == 'compute'),
                critical_comm_s=fsum(p['service'] for p in path if p['kind'] == 'communication'),
                critical_delay_s=fsum(p['delay'] for p in path),
                materialized_nodes=len(result.events), **fields)


def _timing(result, op, comm, overlap, info, **fields):
    service = sum(comm.values())
    exposed = max(0., service - fsum(overlap.values()))
    return dict(step_time_s=result.step, compute_service_s=sum(op.values()), comm_service_s=service,
                comm_exposed_s=exposed, comm_exposed_fraction=exposed/result.step,
                operator_service_s=op, comm_service_by_collective_s=comm, overlap_s=overlap,
                mgraph=info, **fields)


def bounded_timing(op, comm, overlap):
    """Same compact service split as the screening study, timed by the shared DAG solver."""
    nodes = []

    def stage(key, duration, *deps, kind='communication'):
        nodes.append(Operation(key, 0, kind, key, kind, duration, deps))
        return key

    remaining = overlap['fsdp']
    tail = stage('gather_exposed', comm['fsdp_ag_dense'] + comm['fsdp_ag_expert'] - remaining)
    for key, axis, transfer in [('dense_and_shared', None, None),
                                ('causal_attention', 'cp', 'cp_kv_and_dkv'),
                                ('routed_experts', 'ep', 'ep_dispatch_combine')]:
        hidden = overlap.get(axis, 0.)
        if transfer:
            tail = stage(transfer + '_exposed', comm[transfer]-hidden, tail)
        parallel = stage(key, op[key], tail, kind='compute')
        if transfer:
            tail = stage(transfer + '_overlap', hidden, tail)
        prefetch = min(remaining, op[key]-hidden)
        remaining -= prefetch
        load = stage('prefetch_' + key, prefetch, tail)
        tail = stage('join_' + key, 0., parallel, load, kind='wait')
    tail = stage('reduce_scatter', comm['fsdp_rs_dense'] + comm['fsdp_rs_expert'], tail)
    tail = stage('dp_gradient_ar', comm['dp_gradient_ar'], tail)
    stage('adam', op['adam'], tail, kind='compute')
    result = schedule(nodes)
    graph = {}
    # Preserve the public phase order for interval attribution.
    for node in nodes:
        row = result.events[node.id]
        graph[node.id] = dict(deps=list(row['deps']), start_s=row['start'], end_s=row['end'],
                              duration_s=row['service'], blocker_id=row['blocker_id'])
    path = [dict(id=p['id'], kind=p['kind'], blocker_id=p['blocker_id'],
                 delay_s=p['delay'], service_s=p['service'], end_s=p['end'])
            for p in result.critical_path]
    info = _summary(result, 'bounded', critical_path=path)
    return _timing(result, op, comm, overlap, info, phase_graph=graph)


@dataclass(frozen=True, slots=True)
class Call:
    key: str
    name: str
    family: str
    phase: str
    layer: int | None
    chunk: int | None
    deps: tuple[str, ...]

    def matches(self, edit):
        return edit.op in (self.name, self.family) and all(
            getattr(edit, field) in (None, getattr(self, field)) for field in ('phase', 'layer', 'chunk'))


def _template(layers, tiles, chunks, prefetch, groups, limit):
    """One rank's static program. Streams impose the other edges at binding time."""
    if 3 * layers * (1 + tiles + chunks) + 1 > limit:
        raise ValueError('MGraph template exceeds max_events')
    calls = []

    def add(name, *deps, family=None, chunk=None):
        if len(calls) >= limit:
            raise ValueError('MGraph template exceeds max_events')
        key = f'{phase}.{layer}.{name}' if layer is not None else name
        if chunk is not None:
            key += f'.{chunk}'
        calls.append(Call(key, name, family or name, phase, layer, chunk,
                          tuple(dict.fromkeys(k for k in deps if k))))
        return key

    def attention(prev):
        for i in range(tiles):
            kv = add('cp_kv', prev, family='cp_kv_and_dkv', chunk=i) if cp else prev
            out = add('causal_attention', kv, chunk=i)
            if cp and phase == 'backward':
                out = add('cp_dkv', out, family='cp_kv_and_dkv', chunk=i)
        return out

    def experts(prev):
        # One-chunk lookahead: issue dispatch i+1 while expert i computes.
        family = 'ep_dispatch_combine'
        out = None
        for i in range(chunks):
            ready = add('dispatch', prev, family=family, chunk=i) if ep else prev
            if ep and out:
                add('combine', out, family=family, chunk=i-1)
            out = add('routed_experts', ready, chunk=i)
        return add('combine', out, family=family, chunk=chunks-1) if ep else out

    cp = 'cp_kv_and_dkv' in groups
    ep = 'ep_dispatch_combine' in groups
    tail = None
    for phase_order, order in [('forward', range(layers)), ('recompute', range(layers-1, -1, -1))]:
        # Prefetch once for recompute + backward. Each next layer waits for its
        # inputs and its own gather, not the entire prefetch queue.
        gathered = {}
        issued = 0
        for index, current in enumerate(order):
            phase = phase_order
            while issued < min(layers, index + prefetch + 1):
                layer = order[issued]
                done = None
                for name in ('fsdp_ag_dense', 'fsdp_ag_expert'):
                    if name in groups:
                        done = add(name, tail)
                gathered[layer] = done
                issued += 1
            layer = current
            tail = add('dense_and_shared', tail, gathered.pop(layer))
            tail = experts(attention(tail))
            if phase == 'recompute':
                phase = 'backward'
                tail = add('dense_and_shared', attention(experts(tail)))
                for name in ('fsdp_rs_dense', 'fsdp_rs_expert'):
                    if name in groups:
                        tail = add(name, tail)
    phase, layer = 'optimizer', None
    if 'dp_gradient_ar' in groups:
        tail = add('dp_gradient_ar', tail)
    add('adam', tail)
    return calls


def _members(rank, size, stride):
    origin = rank // (size * stride) * size * stride + rank % stride
    return range(origin, origin + size * stride, stride)


def _partition(cards, geometries, spec):
    """Coarsen equal rank programs under max rendezvous, without changing any timestamp.

    A class must have the same edits and see the same set of peer classes in
    every group. Multiplicity is irrelevant to max, but retained in totals.
    Refinement only splits classes. Labels are the smallest physical rank.
    """
    if not spec.reuse_rank_states:
        return range(cards)
    changes = defaultdict(list)
    for i, edit in enumerate(spec.adjustments):
        if edit.ranks:
            for rank in edit.ranks:
                changes[rank].append(i)
    if not changes:
        return None  # Uniform program, no rank-sized array.
    if cards > spec.max_partition_ranks:
        raise ValueError('MGraph nonuniform layout exceeds max_partition_ranks')
    labels = {}
    colors = [labels.setdefault(tuple(changes.get(r, ())), r) for r in range(cards)]
    while True:
        changed = False
        for size, stride in geometries:
            # Intern each communicator signature once, including strided EP/DP.
            labels, signatures = {}, {}
            refined = [0] * cards
            for base in range(0, cards, size * stride):
                for lane in range(base, base + stride):
                    group = range(lane, lane + size * stride, stride)
                    signature = frozenset(colors[r] for r in group)
                    peer_key = signatures.setdefault(signature, lane)
                    for r in group:
                        refined[r] = labels.setdefault((colors[r], peer_key), r)
            if colors != refined:
                changed = True
                colors = refined
        if not changed:
            return colors


def _real_id(key, rank):
    return key.rsplit('@', 1)[0] + f'@{rank}' if key else None


class TrainingPlan:
    """A shared program and independent timing state for each distinguishable rank."""

    def __init__(self, study, layers, cards, traffic, tiles, chunks):
        spec = study.mgraph
        self.spec, self.cards = spec, cards
        self.notify = dict(communication=spec.compute_to_comm_cycles / study.compute.clock_hz,
                           compute=spec.comm_to_compute_cycles / study.compute.clock_hz)
        self.groups = {k: (t['group'], t['stride']) for k, t in traffic.items() if t['group'] > 1}
        for ranks in [spec.trace_ranks, *(a.ranks or [] for a in spec.adjustments)]:
            if len(set(ranks)) != len(ranks) or any(r >= cards for r in ranks):
                raise ValueError(f'MGraph requires distinct ranks in [0, {cards})')
        calls = _template(layers, tiles, chunks, study.schedule.prefetch_layers, self.groups, spec.max_events)
        self.calls = {c.key: c for c in calls}
        self.counts = Counter(c.family for c in calls)
        if any(self.counts[k] != traffic[k]['calls'] for k in self.groups):
            raise ValueError('MGraph collective count disagrees with training traffic')
        if not spec.reuse_rank_states and cards * len(calls) > spec.max_events:
            raise ValueError('MGraph per-rank expansion exceeds max_events')
        self.colors = _partition(cards, dict.fromkeys(self.groups.values()), spec)
        self.weights = Counter(self.colors) if self.colors is not None else {0: cards}
        if max(len(self.weights), len(spec.trace_ranks)) * len(calls) > spec.max_events:
            raise ValueError('MGraph states or requested traces exceed max_events')
        self.edits = {}
        for edit in spec.adjustments:
            ranks = self.weights if not edit.ranks else {self.color(r) for r in edit.ranks}
            targets = [c for c in calls if c.matches(edit)]
            if not targets:
                raise ValueError(f'No matching MGraph call for {edit.op}, check phase, layer and chunk')
            for rank in ranks:
                for c in targets:
                    if (rank, c.key) in self.edits:
                        raise ValueError(f'Overlapping MGraph adjustments at {c.key}@{rank}')
                    self.edits[rank, c.key] = edit
        # Equal sets of peer classes define one rendezvous in the quotient DAG.
        self.leaders = {}
        for geometry in dict.fromkeys(self.groups.values()):
            for rank in self.weights:
                if self.colors is None:
                    leader = 0
                elif not spec.reuse_rank_states:
                    leader = _members(rank, *geometry).start
                else:
                    leader = min(self.color(r) for r in _members(rank, *geometry))
                self.leaders[rank, geometry] = leader
        self.witnesses = {}
        self._predictions = {}

    def color(self, rank):
        return self.colors[rank] if self.colors is not None else 0

    def peer(self, rank, family, color):
        # Restore a real member of this physical group on a cross-class hop.
        if self.color(rank) == color:
            return rank
        geometry = self.groups[family]
        group = _members(rank, *geometry)
        key = (group.start, geometry, color)
        if key not in self.witnesses:
            self.witnesses[key] = next(r for r in group if self.color(r) == color)
        return self.witnesses[key]

    def _operations(self, services, *, baseline=False):
        for rank in ([0] if baseline else self.weights):
            for key, c in self.calls.items():
                edit = None if baseline else self.edits.get((rank, key))
                kind = 'communication' if c.family in self.groups else 'compute'
                collective = None
                if kind == 'communication':
                    leader = 0 if baseline else self.leaders[rank, self.groups[c.family]]
                    collective = f'{key}#{leader}'
                yield Operation(f'{key}@{rank}', rank, kind, c.family, kind,
                                services[key] * (edit.service_scale if edit else 1.),
                                tuple(f'{k}@{rank}' for k in c.deps), collective,
                                edit.gap_us * 1e-6 if edit else 0.,
                                edit.release_us * 1e-6 if edit and edit.release_us is not None else None,
                                notify=self.notify[kind])

    def _schedule(self, services, *, baseline=False):
        # All levels share the program, rank edits and stream dependencies. The
        # unedited comparison uses a separate single-rank graph, even with edits.
        if baseline not in self._predictions:
            prediction = _compile_prediction(self._operations(services, baseline=baseline))
            self._predictions[baseline] = prediction
            return prediction.run()
        prediction = self._predictions[baseline]
        durations = {node: services[node.rsplit('@', 1)[0]] for node in prediction.graph.nodes}
        if not baseline:
            for (rank, key), edit in self.edits.items():
                durations[f'{key}@{rank}'] = services[key] * edit.service_scale
        return prediction.run(durations)

    def _path(self, result, finish):
        rank = finish
        rows = []
        for p in reversed(result.critical_path):
            c = self.calls[p['id'].rsplit('@', 1)[0]]
            other = self.peer(rank, c.family, p['arrival_rank'])
            rows.append(dict(id=_real_id(p['id'], rank), rank=rank, op=c.family, call=c.name,
                             phase=c.phase, layer=c.layer, chunk=c.chunk, kind=p['kind'],
                             arrival_rank=other, arrival_id=_real_id(p['arrival_id'], other),
                             blocker_id=_real_id(p['blocker_id'], other),
                             delay_s=p['delay'], service_s=p['service'], end_s=p['end']))
            rank = other
        return rows[::-1]

    def _trace(self, result, rank):
        rows = []
        for c in self.calls.values():
            e = result.events[f'{c.key}@{self.color(rank)}']
            other = self.peer(rank, c.family, result.events[e['last_arrival_id']]['rank'])
            rows.append(dict(id=f'{c.key}@{rank}', rank=rank, op=c.family, call=c.name, phase=c.phase,
                             layer=c.layer, chunk=c.chunk, kind=e['kind'], stream=e['stream'],
                             deps=[_real_id(d, rank) for d in e['deps']],
                             blocker_id=_real_id(e['blocker_id'], rank), arrival_rank=other,
                             **{k+'_s': e[k] for k in ('ready', 'start', 'gap', 'wait', 'service_start',
                                                       'service', 'end')}))
        return sorted(rows, key=lambda e: e['start_s'])

    def run(self, op, comm, details):
        from .fidelity_trace import finish_activity

        # Without phase-specific kernels use one forward, one recompute and
        # two backward equivalents. Normalize to the exact family HBM floor.
        phase_work = defaultdict(Counter)
        for row in details:
            phase = row.get('phase')
            if phase in ('dgrad', 'wgrad'):
                phase = 'backward'
            if phase in ('forward', 'recompute', 'backward') and not row['auxiliary']:
                phase_work[row['family']][phase] += row['service_s'] * row['calls']
        weights = {}
        for name in op:
            w = phase_work[name]
            if len(w) != 3:
                w = dict(forward=1, recompute=1, backward=2)
            weights[name] = {phase: 3 * v / sum(w.values()) for phase, v in w.items()}
        services = {c.key: (comm[c.family] if c.family in comm else
                            op[c.family] * weights[c.family].get(c.phase, 1.)) / self.counts[c.family]
                    for c in self.calls.values()}
        result = self._schedule(services)
        finish = result.critical_path[-1]['rank']
        events = self._trace(result, finish)
        path = self._path(result, finish)
        activity = finish_activity(events, result.step)
        overlap = dict(cp=0., ep=0., fsdp=0., dp=0.)
        for interval in activity['intervals']:
            if interval['state'] == 'overlap':
                overlap[interval['communication_operator'].split('_')[0]] += interval['end_s'] - interval['start_s']
        by_op = defaultdict(list)
        for e in events:
            by_op[e['op']].append(e['service_s'])
        states = []
        for rank, count in self.weights.items():
            rows = [result.events[f'{key}@{rank}'] for key in self.calls]
            wait = fsum(e['wait'] for e in rows)
            body = fsum(e['service'] for e in rows if e['kind'] == 'communication')
            states.append(dict(rank=rank, multiplicity=count, step_s=rows[-1]['end'],
                               gap_s=fsum(e['gap'] for e in rows), rendezvous_wait_s=wait,
                               body_s=body, raw_comm_s=wait+body,
                               compute_s=fsum(e['service'] for e in rows if e['kind'] == 'compute')))
        info = _summary(result, 'global', finish_rank=finish, finish_events=events,
                        finish_windows=activity['windows'].copy(), notify_s=self.notify,
                        logical_nodes=len(self.calls)*self.cards, template_nodes=len(self.calls),
                        modeled_operator_s=op, modeled_collective_s=comm,
                        rank_states=states, critical_path=path,
                        edited_nodes=sum(self.weights[r] for r, _ in self.edits),
                        traces=[self._trace(result, r) for r in self.spec.trace_ranks if r != finish])
        if self.edits:
            base = self._schedule(services, baseline=True)
            info['comparison'] = dict(baseline_step_s=base.step, delta_s=result.step-base.step,
                                      reduction_pct=100*(base.step-result.step)/base.step,
                                      edited_service_delta_s=fsum((edit.service_scale-1) * services[k]
                                                                 * self.weights[r]
                                                                 for (r, k), edit in self.edits.items()),
                                      baseline_critical_comm_s=fsum(p['service'] for p in base.critical_path
                                                                   if p['kind'] == 'communication'))
        return _timing(result, {k: fsum(by_op[k]) for k in op}, {k: fsum(by_op[k]) for k in comm},
                       overlap, info, idle_s=activity['totals_s']['idle'], _finish_activity=activity)


def training_scheduler(study, name, cards, probes, plans):
    """Bind after chip calibration and packet probes, before MFU, energy or throughput."""
    layers = study.models[name].layers

    def run(op, comm, traffic, tiles, chunks):
        if study.mgraph is None:
            return bounded_timing(op, comm, overlap_budget(study.schedule, layers, tiles, chunks, op, comm))
        key = name, cards
        if key not in plans:
            plans[key] = TrainingPlan(study, layers, cards, traffic, tiles, chunks)
        return plans[key].run(op, comm, probes.details if probes else ())

    return run
