"""Schedule an untimed, heterogeneous training graph on one representative rank.

A recipe is a serial chain of local kernels or an ordered list of transfers.
Branches (including internal MoE traffic) are separate graph nodes. No trace
timestamps, fitted rules or service-time overrides enter the prediction.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import fsum, isclose
from typing import Literal

from pydantic import Field, StrictInt, model_validator

from .config import Source, Spec
from .fidelity_ascend import resolve_rates
from .fidelity_collectives import collective_probe
from .fidelity_contention import replay
from .fidelity_control import control_jobs
from .fidelity_dag_schedule import DagSchedule, attach, audit_schedule, expand_ranks, rank_domains
from .fidelity_fsdp import occupancy
from .fidelity_kernels import Count, Kernel, KernelEstimator, Label, Nonnegative, Rate
from .fidelity_network import network_probe
from .fidelity_ports import PortMap, PortModel
from .fidelity_port_audit import PortAudit


class Work(Spec):
    """An elementary operation without a more specific kernel implementation."""

    kind: Literal['work'] = 'work'
    unit: Literal['vector', 'bf16', 'fp8'] = 'vector'
    operations: Nonnegative
    read_bytes: Nonnegative
    write_bytes: Nonnegative


class Part(Spec):
    name: Label
    kernel: Kernel | Work
    repeat: Count = 1
    # For distributing one grouped GEMM over EP chunks without duplicating weight reads.
    fraction: float = Field(default=1.0, gt=0, le=1, strict=True)

    @model_validator(mode='after')
    def no_overrides(self):
        if getattr(self.kernel, 'launch_us', 0):
            raise ValueError('Local service times are not allowed in a training DAG')
        if isinstance(self.kernel, Work) and not (
            self.kernel.operations or self.kernel.read_bytes or self.kernel.write_bytes
        ):
            raise ValueError('Empty local operation')
        return self


class Compute(Spec):
    parts: list[Part] = Field(min_length=1)
    refined: list[Part] | None = Field(default=None, min_length=1)


class Transfer(Spec):
    kind: Literal['allgather', 'reducescatter', 'allreduce', 'broadcast', 'alltoallv', 'p2p']
    group: Label
    # Per-call endpoint sends including both AR phases. Fractional bytes
    # are allowed for per-rank averages (e.g. a broadcast tree).
    buckets: list[Rate] = Field(min_length=1)
    # Optional per-bucket, per-destination sends in group order (self = 0).
    peer_bytes: list[list[Nonnegative]] | None = None
    algorithm: Literal['auto', 'ring', 'recursive', 'tree', 'direct'] = 'auto'
    fused: bool = False

    @model_validator(mode='after')
    def valid_algorithm(self):
        if self.peer_bytes is not None and (
            self.kind != 'alltoallv'
            or len(self.buckets) != len(self.peer_bytes)
            or any(sum(row) != total for row, total in zip(self.peer_bytes, self.buckets))
        ):
            raise ValueError('peer_bytes must sum to each AllToAllV bucket')
        if self.algorithm != 'auto':
            allowed = {'broadcast': ('tree',), 'p2p': ('direct',), 'alltoallv': ('direct',)}
            if self.algorithm not in allowed.get(self.kind, ('ring', 'recursive')):
                raise ValueError(f'Algorithm {self.algorithm} does not match {self.kind}')
        return self


class Node(Spec):
    id: Nonnegative
    op: Label
    recipe: Label
    phase: Label
    layer: StrictInt = -1
    stream: Label
    deps: list[Nonnegative] = Field(default_factory=list)
    ordered_after: list[Nonnegative] = Field(default_factory=list)


class Graph(Spec):
    source: Source
    cards: Count
    rank: Nonnegative
    positions: Count
    endpoint_Bps: Rate | None = None
    groups: dict[Label, list[Nonnegative]]
    recipes: dict[Label, Compute | Transfer]
    nodes: list[Node] = Field(min_length=1)

    @model_validator(mode='after')
    def links(self):
        ids = {n.id for n in self.nodes}
        if len(ids) != len(self.nodes) or self.rank >= self.cards:
            raise ValueError('Invalid rank or duplicate node ID')
        for members in self.groups.values():
            if not (
                self.rank in members and max(members) < self.cards and len(set(members)) == len(members) > 1
            ):
                raise ValueError('Expected a valid group including the selected rank')
        for r in self.recipes.values():
            if isinstance(r, Transfer) and r.group not in self.groups:
                raise ValueError(f'Missing group {r.group}')
            if isinstance(r, Transfer) and r.peer_bytes is not None:
                group = self.groups[r.group]
                if any(len(row) != len(group) or row[group.index(self.rank)] for row in r.peer_bytes):
                    raise ValueError('peer_bytes must use group order and a zero self entry')
        for n in self.nodes:
            deps = set(n.deps + n.ordered_after)
            if n.recipe not in self.recipes or n.id in deps or deps - ids:
                raise ValueError(f'Unknown recipe or invalid predecessor for node {n.id}')
        return self


@dataclass(frozen=True)
class Mechanisms:
    dataflow: bool = False
    staged: bool = False
    primitives: bool = False
    buckets: bool = False
    ordering: bool = False
    protocols: bool = False
    rendezvous: bool = False
    part_stages: bool = False

    @classmethod
    def detailed(cls):
        return cls(
            dataflow=True,
            staged=True,
            primitives=True,
            buckets=True,
            ordering=True,
            protocols=True,
            rendezvous=True,
            part_stages=True,
        )


def _local(est, part):
    k = part.kernel
    if isinstance(k, Work):
        rate = est.vector if k.unit == 'vector' else est.peak[k.unit] * est.efficiency
        size = k.read_bytes + k.write_bytes
        return dict(
            kind='work',
            flops=k.operations,
            hbm_bytes=size,
            arithmetic_s=k.operations / rate,
            memory_s=size / est.bandwidth,
            service_s=max(k.operations / rate, size / est.bandwidth),
        )
    if (
        k.kind == 'gemm'
        and k.implementation == 'moe.router'
        and est.options.role_dtype.get('moe.router') == 'fp32'
    ):
        k = k.model_copy(update=dict(dtype='fp32', output='fp32'))
    return est.evaluate(k)


class Compiler:
    """Compile reusable recipes once. Map all consumers to the final bucket."""

    def __init__(self, study, graph, level, policy, *, ports: PortModel | None = None,
                 schedule: DagSchedule | None = None):
        self.schedule = schedule
        self.critical_path = []
        self.rank_events = []
        self.ports = ports
        self.port_audit = None
        if ports is not None:
            if not policy.protocols or not policy.buckets:
                raise ValueError('Directed ports require protocols and buckets')
            unknown = ports.routes.keys() - {
                n.op for n in graph.nodes if isinstance(graph.recipes[n.recipe], Transfer)
            }
            if unknown:
                raise ValueError(f'Routes do not match communication operations: {sorted(unknown)}')
        if policy.rendezvous and not policy.protocols:
            raise ValueError('Rendezvous needs protocol modeling')
        if graph.cards not in study.cards:
            raise ValueError('Graph card count is not in the study')
        opt = study.operator_model
        if (
            not opt
            or opt.rules
            or opt.calibration_scope is not None
            or opt.moe.launch_us
            or opt.adam_effective_Bps is not None
            or (study.ascend and study.ascend.kernels)
            or any(x.launch_us for x in opt.auxiliary_per_layer)
            or study.hardware.calibrated_efficiencies
        ):
            raise ValueError('Supply a structural operator_model without calibration or timing inputs')
        config = opt.model_dump()
        config.update(
            gemm_policy='dataflow' if policy.dataflow else 'fixed',
            fused_policy='staged' if policy.staged else 'aggregate',
        )
        if not policy.dataflow and config['role_dtype'].get('moe.router') == 'fp32':
            config['role_dtype'].pop('moe.router')
        if not policy.staged:
            config['moe']['backward'] = None
            config['moe']['projection_policy'] = 'pooled'
        if not policy.dataflow:
            config['gemm_schedule'] = 'estimate'
        target = study.model_copy(update={'operator_model': type(opt).model_validate(config)})
        self.est = KernelEstimator(target, level)
        self.study = target
        self.graph = graph
        self.level = level
        self.policy = policy
        hw, ass, _ = resolve_rates(target)
        self.bandwidth = {'SU': hw.su_Bps * ass.su_efficiency, 'SO': hw.so_Bps * ass.so_efficiency}
        self.latency = {'SU': hw.su_rtt_us[study.su_size] * 0.5e-6, 'SO': ass.so_rtt_us * 0.5e-6}
        self.capacities = {
            'Compute': 1.0,
            'HBM': self.est.bandwidth,
            'SU': 1.0,
            'SO': 1.0,
            'inject': graph.endpoint_Bps or sum(self.bandwidth.values()),
        }
        self.detail = {}
        self.bounds = Counter()
        self.ledger = Counter()

    def _compute(self, key, r):
        parts = (r.refined if self.policy.primitives else None) or r.parts
        units = []
        for part in parts:
            q = _local(self.est, part)
            units.append(
                dict(
                    name=part.name,
                    repeat=part.repeat,
                    fraction=part.fraction,
                    kernel=part.kernel.model_dump(),
                    result=q,
                )
            )
        self.detail[key] = units

        def total(field, items=units):
            return fsum(x['repeat'] * x['fraction'] * x['result'][field] for x in items)

        def leg(items, **metadata):
            return dict(
                lane='Compute',
                work={'HBM': total('hbm_bytes', items), 'Compute': total('arithmetic_s', items)},
                duration_s=total('service_s', items),
                size=0,
                **metadata,
            )

        job = dict(
            kind='compute', startup_s=0.0, flops=total('flops'), arithmetic_s=total('arithmetic_s')
        )
        if self.level and self.policy.part_stages and (
            len(units) > 1 or units[0]['result'].get('serial_stages')
        ):
            # Preserve a repeated multi-phase kernel's actual phase order.
            # A fractional chunk receives its share of the whole local ledger.
            legs = []
            for x in units:
                result = x['result']
                if not result.get('serial_stages'):
                    legs.append(leg((x,), stage=len(legs), step=x['name']))
                    continue
                if x['repeat'] * len(result['stages']) + len(legs) > 1_000_000:
                    raise ValueError('Too many expanded local stages')
                scale = x['fraction']
                for _ in range(x['repeat']):
                    for stage in result['stages']:
                        legs.append(dict(
                            lane='Compute', stage=len(legs), step=stage['name'], size=0,
                            work={'HBM': scale * stage['hbm_bytes'],
                                  'Compute': scale * max(stage['cube_s'], stage['vector_s'])},
                            duration_s=scale * stage['solo_s'],
                        ))
            job['legs'] = legs
            job['phase_delays_s'] = (0.0,) * (len(legs) - 1)
        else:
            job['legs'] = [leg(units)]
        return [job]

    def _baseline(self, r, members, loads, counts, calls):
        direct = r.kind == 'p2p'
        rounds = (
            calls * (2 if r.kind == 'allreduce' else 1) * (1 if direct else (len(members) - 1).bit_length())
        )
        legs = {}
        delay = rounds * max(self.latency[d] for d in loads) if self.level else 0.0
        for d, size in loads.items():
            duration = size / self.bandwidth[d]
            if self.level >= 2:
                q = network_probe(
                    self.study.network,
                    level=self.level,
                    domain=d,
                    payload_bytes=size / rounds,
                    bandwidth_Bps=self.bandwidth[d],
                    latency_s=self.latency[d],
                    peers=1 if direct else counts[d],
                )
                duration = (q['service_s'] - self.latency[d]) * rounds
            legs[d] = dict(payload_bytes=size, duration_s=duration)
        return dict(startup_s=delay, legs=legs, rounds=rounds, algorithm='uniform_rounds')

    def _transfer(self, key, r):
        g = self.graph
        members = g.groups[r.group]
        su = self.study.su_size
        counts = Counter('SU' if i // su == g.rank // su else 'SO' for i in members if i != g.rank)
        parts = [(v, 1) for v in r.buckets] if self.policy.buckets else [(fsum(r.buckets), len(r.buckets))]
        data = []
        details = []
        for idx, (amount, calls) in enumerate(parts):
            loads = {d: amount * n / (len(members) - 1) for d, n in counts.items()}
            direct_peers = None
            if r.peer_bytes is not None:
                volumes = r.peer_bytes[idx] if self.policy.buckets else map(sum, zip(*r.peer_bytes))
                by_plane = defaultdict(list)
                for peer, size in zip(members, volumes, strict=True):
                    if size:
                        by_plane['SU' if peer // su == g.rank // su else 'SO'].append(size)
                loads = {d: fsum(sizes) for d, sizes in by_plane.items()}
                if calls == 1:
                    direct_peers = by_plane
            if self.policy.protocols:
                q = collective_probe(
                    self.study.network,
                    level=self.level,
                    kind=r.kind,
                    ranks=members,
                    rank=g.rank,
                    su_size=su,
                    payload_bytes=loads,
                    bandwidth_Bps=self.bandwidth,
                    latency_s=self.latency,
                    calls=calls,
                    algorithm=r.algorithm,
                    rendezvous=self.policy.rendezvous and not r.fused and r.kind != 'p2p',
                    emit_stages=self.ports is not None and self.ports.staged,
                    direct_peers=direct_peers,
                )
            else:
                q = self._baseline(r, members, loads, counts, calls)
            legs = []
            for d, leg in q['legs'].items():
                size = leg['payload_bytes']
                dur = leg['duration_s']
                if dur <= 0 or dur * self.bandwidth[d] < size * (1 - 1e-8):
                    raise ValueError('Invalid link duration')
                legs.append(
                    dict(lane=d, size=size, duration_s=dur, work={d: dur, 'inject': size, 'HBM': 2 * size})
                )
            data.append(
                dict(
                    kind='ep' if r.fused else 'hccl',
                    calls=calls,
                    group=r.group,
                    collective=r.kind,
                    ranks=members,
                    startup_s=q['startup_s'],
                    legs=legs,
                    algorithm=q['algorithm'],
                    rounds=q['rounds'],
                )
            )
            details.append({k: v for k, v in q.items() if k != 'samples'})
        self.detail[key] = details
        return data

    def compile(self):
        self.ledger.clear()
        self.bounds.clear()
        self.critical_path.clear()
        self.rank_events = []
        self.port_audit = None
        if self.ports is not None:
            cap = self.graph.endpoint_Bps or sum(self.bandwidth.values())
            self.capacities = {'Compute': 1.0, 'HBM': self.est.bandwidth, 'inject': cap}
            fabric = PortMap(self.ports, self.bandwidth, cap, self.study.network, self.level)
        cache = {}
        jobs = []
        last = {}
        first = {}
        # Dependency IDs need not be topologically sorted. Preserve the same
        # within-stream tie break as the source graph on simultaneous release.
        for n in sorted(self.graph.nodes, key=lambda x: x.id):
            if n.recipe not in cache:
                r = self.graph.recipes[n.recipe]
                cache[n.recipe] = (
                    self._compute(n.recipe, r) if isinstance(r, Compute) else self._transfer(n.recipe, r)
                )
            first[n.id] = len(jobs)
            for index, rec in enumerate(cache[n.recipe]):
                eid = len(jobs)
                job = dict(
                    rec,
                    # A cached recipe owns no mutable per-invocation state.
                    # In particular, binding a window must affect one call only.
                    legs=[dict(leg, work=leg['work'].copy()) for leg in rec['legs']],
                    id=eid,
                    node=n.id,
                    phase=n.phase,
                    layer=n.layer,
                    stream=n.stream,
                    op=n.op,
                    recipe=n.recipe,
                    bucket=index,
                    deps=[eid - 1] if index else [],
                )
                jobs.append(job)
                self.bounds['Compute'] += job.get('arithmetic_s', 0)
                self.ledger['flops'] += job.get('flops', 0)
                if job['kind'] == 'compute':
                    # Round fractional HBM work once per recipe in both modes.
                    self.ledger['HBM'] += fsum(leg['work']['HBM'] for leg in job['legs'])
                    continue
                for leg in job['legs']:
                    self.ledger['HBM'] += leg['work']['HBM']
                    self.ledger[leg['lane']] += leg['size']
                if self.ports is not None:
                    fabric.attach(job, self.detail[n.recipe][index])
            last[n.id] = len(jobs) - 1
        for n in self.graph.nodes:
            deps = n.deps + (n.ordered_after if self.policy.ordering else [])
            jobs[first[n.id]]['deps'] = sorted({last[x] for x in deps})
        if self.schedule:
            if not self.policy.buckets and (self.schedule.prefetch or self.schedule.reductions):
                raise ValueError('FSDP hook queues require expanded buckets')
            attach(self.schedule, self.graph, jobs, first, last, self.study.compute.clock_hz)
            if self.schedule.control:
                if not (self.policy.protocols and self.policy.buckets):
                    raise ValueError('Command expansion requires protocols and buckets')
                control_jobs(self.schedule.control, jobs, self.level)
            if self.schedule.ranks:
                if not self.policy.buckets or self.study.su_size & (self.study.su_size - 1):
                    raise ValueError('Rank mesh requires buckets and a power-of-two SU size')
                rank_domains(self.schedule.ranks, self.graph, jobs)
        for k, bw in {**self.bandwidth, 'HBM': self.est.bandwidth}.items():
            self.bounds[k] = self.ledger[k] / bw
        if self.graph.endpoint_Bps is not None:
            self.bounds['inject'] = (self.ledger['SU'] + self.ledger['SO']) / self.capacities['inject']
        if self.ports is not None:
            fabric.finalize(jobs, self.capacities, self.bounds)
        # Check even the L0 graph for cycles without inventing a time order.
        children = defaultdict(list)
        degree = [0] * len(jobs)
        for j in jobs:
            predecessors = set(j['deps'])
            predecessors.update(i for i, _, _ in j.get('signals', ()))
            degree[j['id']] = len(predecessors)
            for i in predecessors:
                children[i].append(j['id'])
        ready = [i for i, k in enumerate(degree) if not k]
        while ready:
            for j in children[ready.pop()]:
                degree[j] -= 1
                if not degree[j]:
                    ready.append(j)
        if any(degree):
            raise ValueError('Cyclic training graph')
        return jobs

    def run(self, bind=None, *, audit=True):
        if self.ports is not None and bind:
            raise ValueError('A whole-call replay floor cannot be attached to a port round')
        jobs = self.compile()
        if bind and self.level != 4:
            raise ValueError('Window feedback requires L4')
        if self.level and self.ports is not None and audit:
            self.port_audit = PortAudit(jobs, self.capacities, keep_intervals=self.ports.keep_intervals)
        callback = self.port_audit.interval if self.port_audit is not None else None
        mesh = self.schedule and self.schedule.ranks
        if mesh and bind:
            raise ValueError('Rank synchronization cannot be combined with a whole-call replay floor')
        if mesh and self.level:
            expanded, caps, ranks = expand_ranks(self, jobs, self.capacities)

            def primary(t0, t1, rates):
                callback(t0, t1, {k: v for k, v in rates.items() if k[0] < len(jobs)})

            self.rank_events = replay(expanded, caps, on_interval=primary if callback else None)
            initial = self.rank_events[:len(jobs)]
            del expanded
        else:
            initial = replay(jobs, self.capacities, on_interval=callback) if self.level else []
        if bind:
            jobs = bind(jobs, initial)
        events = replay(jobs, self.capacities) if bind else initial
        summary = activity(events, self.bounds)
        if self.schedule and events:
            self.critical_path, residual = audit_schedule(self.rank_events or events, self.graph.rank)
            summary.update(mgraph_max_error_s=residual, fifo_edges=sum('fifo_after' in j for j in jobs),
                           signal_edges=sum(len(j.get('signals', ())) for j in jobs))
            if self.schedule.prefetch:
                summary['fsdp_buffers'] = occupancy(events, self.schedule)
            if self.schedule.control:
                summary.update(control_calls=sum('control_s' in e for e in events),
                               commands=sum(e.get('commands', 0) for e in events),
                               control_sum_s=fsum(e.get('control_s', 0) for e in events),
                               control_queue_sum_s=fsum(e.get('control_queue_s', 0) for e in events))
        if self.rank_events:
            last = max(self.rank_events, key=lambda e: e['end_s'])
            summary.update(rank_classes=ranks, global_step_s=last['end_s'], finishing_rank=last['rank'],
                           global_positions_per_s=self.graph.positions / last['end_s'],
                           rendezvous_calls=sum('cohort' in e for e in events))
        if self.ports is not None:
            summary['ports'] = self.ports.model_dump(mode='json')
            summary['unclassified_ops'] = sorted(
                {job['op'] for job in jobs if job.get('family') == 'other'}
            )
            if self.port_audit is not None:
                summary['port_summary'] = self.port_audit.finish(
                    events, through_s=summary.get('global_step_s')
                )['summary']
        if bind:
            summary['unbound_step_s'] = max(x['end_s'] for x in initial)
        summary.update(
            positions=self.graph.positions,
            positions_per_s=self.graph.positions / summary['step_s'],
            level=f'L{self.level}',
            resource_bounds_s=dict(self.bounds),
            work=dict(self.ledger),
            events=len(events),
            capacities=self.capacities,
            bandwidth_Bps=self.bandwidth,
        )
        return summary, events


def activity(events, bounds):
    """Partition elapsed time once. Fused EP is visible as compute."""
    if not events:
        local = max(bounds['Compute'], bounds['HBM'])
        net = max((v for k, v in bounds.items() if k not in ('Compute', 'HBM')), default=0.0)
        return dict(
            basis='lower_bound',
            step_s=max(local, net),
            compute_s=local,
            exposed_s=max(0.0, net - local),
            comm_s=net,
            overlap_s=min(local, net),
        )
    edges = defaultdict(Counter)
    for e in events:
        key = 'external' if e['kind'] == 'hccl' else 'local'
        edges[e['start_s']][key] += 1
        edges[e['end_s']][key] -= 1
        if 'cohort' in e and e['kind'] == 'hccl':
            edges[e['start_s']]['waiting'] += 1
            edges[e['body_start_s']]['waiting'] -= 1
    t0 = 0.0
    counts = Counter()
    totals = Counter()
    for t, delta in sorted(edges.items()):
        compute = counts['local'] > 0
        comm = counts['external'] > 0
        totals['compute'] += (t - t0) * compute
        totals['comm'] += (t - t0) * comm
        totals['overlap'] += (t - t0) * (compute and comm)
        totals['exposed'] += (t - t0) * (comm and not compute)
        totals['idle'] += (t - t0) * (not compute and not comm)
        if counts['waiting']:
            totals['waiting'] += t - t0
            if not compute:
                totals['exposed_wait'] += t - t0
                if counts['external'] == counts['waiting']:
                    totals['wait_only'] += t - t0
        counts.update(delta)
        t0 = t
    totals['device'] = totals['compute'] + totals['exposed']
    if any('cohort' in e for e in events):
        totals['rank_wait_sum'] = fsum(e.get('rendezvous_wait_s', 0) for e in events)
        for key in ('waiting', 'exposed_wait', 'wait_only'):
            totals.setdefault(key, 0.0)
    if not isclose(t0, totals['device'] + totals['idle'], abs_tol=1e-10):
        raise ValueError('DAG activity does not conserve elapsed time')
    return dict(basis='representative_device', step_s=t0, **{k + '_s': v for k, v in totals.items()})
