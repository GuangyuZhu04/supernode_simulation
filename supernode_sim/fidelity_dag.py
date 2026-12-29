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

from pydantic import Field, StrictBool, StrictInt, model_validator

from .config import Source, Spec
from .fidelity_ascend import resolve_rates
from .fidelity_collectives import collective_probe
from .fidelity_contention import replay
from .fidelity_control import control_jobs
from .fidelity_board import apply_board, board_study, finish_board, streaming_service
from .fidelity_dag_schedule import DagSchedule, attach, audit_schedule, expand_ranks
from .fidelity_host import attach_host, host_summary
from .fidelity_moe_schedule import attach_dispatch, dispatch_summary
from .fidelity_offload import apply_io, finish_io
from .fidelity_workload import materialize
from .fidelity_dag_window import apply_windows
from .fidelity_iterations import unroll, iteration_stats
from .fidelity_ranks import coverage, rank_domains, rank_bounds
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
    empty_expert_group: StrictBool = False

    @model_validator(mode='after')
    def empty_group(self):
        if self.empty_expert_group:
            for items in (self.parts, self.refined or self.parts):
                if len(items) != 1 or items[0].kernel.kind != 'megamoe' or any(items[0].kernel.rows):
                    raise ValueError('Only an all-zero grouped expert kernel may be skipped')
        return self


class Transfer(Spec):
    kind: Literal['allgather', 'reducescatter', 'allreduce', 'broadcast', 'alltoallv', 'p2p']
    group: Label
    # Per-call endpoint sends including both AR phases. Fractional bytes
    # are allowed for per-rank averages (e.g. a broadcast tree).
    buckets: list[Rate] = Field(min_length=1)
    # Optional per-bucket, per-destination sends in group order (self = 0).
    peer_bytes: list[list[Nonnegative]] | None = None
    # One exact send matrix per bucket. The normal bucket holds the mean
    # endpoint send, including zero-send participants.
    matrix_bytes: list[list[list[Nonnegative]]] | None = None
    algorithm: Literal['auto', 'ring', 'recursive', 'tree', 'direct'] = 'auto'
    fused: bool = False

    @model_validator(mode='after')
    def valid_algorithm(self):
        if self.matrix_bytes is not None:
            if (
                self.kind != 'alltoallv'
                or self.peer_bytes is not None
                or len(self.matrix_bytes) != len(self.buckets)
            ):
                raise ValueError('A complete send matrix requires a separate AllToAllV bucket per matrix')
            for matrix, amount in zip(self.matrix_bytes, self.buckets):
                if len(matrix) < 2 or any(
                    len(row) != len(matrix) or row[i] for i, row in enumerate(matrix)
                ):
                    raise ValueError('Expected square send matrix with zero diagonal')
                if not isclose(fsum(map(sum, matrix)), amount * len(matrix), rel_tol=1e-12, abs_tol=1e-6):
                    raise ValueError('AllToAllV send matrix does not reconcile with mean payload')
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
    iteration: Label | None = None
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
            if isinstance(r, Transfer) and r.matrix_bytes is not None:
                if any(len(m) != len(self.groups[r.group]) for m in r.matrix_bytes):
                    raise ValueError('Send matrix dimensions must match the physical group')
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

    def __init__(
        self,
        study,
        graph,
        level,
        policy,
        *,
        ports: PortModel | None = None,
        schedule: DagSchedule | None = None,
    ):
        self.workload_report = None
        self.input_workload = schedule.workload if schedule else None
        self.input_series = schedule.iterations if schedule else None
        if self.input_series:
            try:
                graph, schedule, self.workload_report = unroll(graph, schedule, self.input_series)
            except KeyError as exc:
                raise ValueError(f'Unknown reference in iteration template: {exc}') from exc
        elif self.input_workload:
            graph, schedule, self.workload_report = materialize(graph, schedule, self.input_workload)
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
            config['moe']['panel_policy'] = 'tile'
        if not policy.dataflow:
            config['gemm_schedule'] = 'estimate'
        target = study.model_copy(update={'operator_model': type(opt).model_validate(config)})
        local_study = board_study(target, schedule.board) if schedule and schedule.board else target
        self.est = KernelEstimator(local_study, level)
        self.est_study = local_study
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
        self.base_capacities = self.capacities.copy()
        self.bounds = Counter()
        self.ledger = Counter()

    def _compute(self, key, r):
        parts = (r.refined if self.policy.primitives else None) or r.parts
        if r.empty_expert_group:
            (p,) = parts
            self.detail[key] = [
                dict(
                    name=p.name,
                    repeat=p.repeat,
                    fraction=p.fraction,
                    kernel=p.kernel.model_dump(),
                    result=dict(
                        kind='megamoe',
                        rows=0,
                        active_experts=0,
                        phase=p.kernel.phase,
                        dtype=p.kernel.dtype,
                        flops=0,
                        hbm_bytes=0,
                        arithmetic_s=0.0,
                        service_s=0.0,
                        idle=True,
                    ),
                )
            ]
            return [
                dict(
                    kind='compute',
                    startup_s=0.0,
                    flops=0,
                    arithmetic_s=0.0,
                    legs=[],
                    empty_expert_group=True,
                )
            ]
        units = []
        for part in parts:
            q = _local(self.est, part)
            if self.schedule and self.schedule.board and part.name in self.schedule.board.streaming_parts:
                q = streaming_service(self, part, q)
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

        job = dict(kind='compute', startup_s=0.0, flops=total('flops'), arithmetic_s=total('arithmetic_s'))
        if (
            self.level
            and self.policy.part_stages
            and (len(units) > 1 or units[0]['result'].get('serial_stages'))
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
                        legs.append(
                            dict(
                                lane='Compute',
                                stage=len(legs),
                                step=stage['name'],
                                size=0,
                                work={
                                    'HBM': scale * stage['hbm_bytes'],
                                    'Compute': scale * max(stage['cube_s'], stage['vector_s']),
                                },
                                duration_s=scale * stage['solo_s'],
                            )
                        )
            job['legs'] = legs
            job['phase_delays_s'] = (0.0,) * (len(legs) - 1)
        else:
            job['legs'] = [leg(units)]
        if self.schedule and self.policy.part_stages:
            marker = defaultdict(list)
            last = -1
            for x in units:
                name = x['name']
                result = x['result']
                last += x['repeat'] * len(result['stages']) if result.get('serial_stages') else 1
                marker[name].append(last)
            job['part_ends'] = dict(marker)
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

    def _transfer(self, key, r, *, rank=None, members=None, details_out=None):
        g = self.graph
        if r.matrix_bytes is not None and not (self.schedule and self.schedule.physical):
            raise ValueError('Full traffic matrices require physical scheduling')
        rank = g.rank if rank is None else rank
        members = g.groups[r.group] if members is None else members
        su = self.study.su_size
        counts = Counter('SU' if i // su == rank // su else 'SO' for i in members if i != rank)
        parts = [(v, 1) for v in r.buckets] if self.policy.buckets else [(fsum(r.buckets), len(r.buckets))]
        data = []
        details = []
        for idx, (amount, calls) in enumerate(parts):
            loads = {d: amount * n / (len(members) - 1) for d, n in counts.items()}
            if self.schedule and self.schedule.physical:
                # Only the logical bucket is needed for the prefetch ledger.
                # Physical protocol steps are built once, after expanding all
                # senders. Do not price a second, potentially incompatible ring.
                data.append(
                    dict(
                        kind='ep' if r.fused else 'hccl',
                        calls=calls,
                        group=r.group,
                        collective=r.kind,
                        ranks=members,
                        algorithm='physical_template',
                        rounds=0,
                        startup_s=0.0,
                        legs=[dict(lane=d, size=v, work={'HBM': 2 * v}) for d, v in loads.items()],
                    )
                )
                details.append(
                    dict(
                        kind=r.kind,
                        bucket=idx,
                        average_payload_bytes=amount,
                        model='physical_template',
                        group=r.group,
                    )
                )
                continue
            direct_peers = None
            if r.peer_bytes is not None:
                volumes = r.peer_bytes[idx] if self.policy.buckets else map(sum, zip(*r.peer_bytes))
                # A single ordered send vector implies a cyclic shift per source.
                # Real nonuniform send/receive matrices use physical mode.
                if rank != g.rank:
                    shift = members.index(rank) - g.groups[r.group].index(g.rank)
                    volumes = list(volumes)
                    volumes = volumes[-shift:] + volumes[:-shift]
                by_plane = defaultdict(list)
                for peer, size in zip(members, volumes, strict=True):
                    if size:
                        by_plane['SU' if peer // su == rank // su else 'SO'].append(size)
                loads = {d: fsum(sizes) for d, sizes in by_plane.items()}
                if calls == 1:
                    direct_peers = by_plane
            if self.policy.protocols:
                q = collective_probe(
                    self.study.network,
                    level=self.level,
                    kind=r.kind,
                    ranks=members,
                    rank=rank,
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
        (self.detail if details_out is None else details_out)[key] = details
        return data

    def reprice(self, job, rank, cache, names, capacities, prefix):
        """Rebuild the local SU/SO split and the protocol for this rank."""
        key = job['recipe']
        if key not in cache:
            details = {}
            pieces = self._transfer(
                key, self.graph.recipes[key], rank=rank, members=job['ranks'], details_out=details
            )
            cache[key] = (pieces, details[key])
        pieces, details = cache[key]
        i = job['bucket']
        rec = pieces[i]
        job.pop('phase_delays_s', None)
        job.update(rec)
        job['legs'] = [dict(x, work=x['work'].copy()) for x in rec['legs']]
        if self.ports:
            self.fabric.attach(job, details[i])
            for k, v in self.fabric.capacities.items():
                if k not in names:
                    names[k] = prefix + k
                    capacities[names[k]] = v

    def compile(self):
        self.capacities = self.base_capacities.copy()
        self.ledger.clear()
        self.detail.clear()
        self.rank_layout = None
        self.group_coverage = []
        self.window_details = []
        self.physical_detail = None
        self.board_detail = None
        self.bounds.clear()
        self.critical_path.clear()
        self.rank_events = []
        self.port_audit = None
        if self.ports is not None:
            cap = self.graph.endpoint_Bps or sum(self.bandwidth.values())
            self.capacities = {'Compute': 1.0, 'HBM': self.est.bandwidth, 'inject': cap}
            self.fabric = fabric = PortMap(self.ports, self.bandwidth, cap, self.study.network, self.level)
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
                if n.iteration:
                    job['iteration'] = n.iteration
                self.bounds['Compute'] += job.get('arithmetic_s', 0)
                self.ledger['flops'] += job.get('flops', 0)
                if job['kind'] == 'compute':
                    # Round fractional HBM work once per recipe in both modes.
                    self.ledger['HBM'] += fsum(leg['work']['HBM'] for leg in job['legs'])
                    continue
                for leg in job['legs']:
                    self.ledger['HBM'] += leg['work']['HBM']
                    self.ledger[leg['lane']] += leg['size']
                if self.ports is not None and self.schedule and self.schedule.physical:
                    fabric.classify(job)
                elif self.ports is not None:
                    fabric.attach(job, self.detail[n.recipe][index])
            last[n.id] = len(jobs) - 1
        for n in self.graph.nodes:
            deps = n.deps + (n.ordered_after if self.policy.ordering else [])
            jobs[first[n.id]]['deps'] = sorted({last[x] for x in deps})
        if self.schedule:
            if not self.policy.buckets and (self.schedule.prefetch or self.schedule.reductions):
                raise ValueError('FSDP hook queues require expanded buckets')
            attach(self.schedule, self.graph, jobs, first, last, self.study.compute.clock_hz)
            if self.schedule.moe_dispatch:
                attach_dispatch(self, jobs)
            if self.schedule.ranks:
                if not self.policy.buckets:
                    raise ValueError('Rank mesh requires expanded buckets')
                self.rank_layout = rank_domains(
                    self.schedule.ranks,
                    self.graph,
                    jobs,
                    self.study.su_size,
                    varying_latency=self.policy.rendezvous and self.latency['SU'] != self.latency['SO'],
                    physical=self.schedule.physical is not None,
                )
            if self.schedule.windows:
                self.window_details = apply_windows(self, self.schedule.windows, jobs, first, last)
            if self.schedule.control:
                if not (self.policy.protocols and self.policy.buckets):
                    raise ValueError('Command expansion requires protocols and buckets')
                if not self.schedule.physical:
                    control_jobs(self.schedule.control, jobs, self.level)
            self.first, self.last = first, last
        for k, bw in {**self.bandwidth, 'HBM': self.est.bandwidth}.items():
            self.bounds[k] = self.ledger[k] / bw
        if self.graph.endpoint_Bps is not None:
            self.bounds['inject'] = (self.ledger['SU'] + self.ledger['SO']) / self.capacities['inject']
        if self.ports is not None and not (self.schedule and self.schedule.physical):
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
        if self.schedule and not self.schedule.ranks:
            for job in jobs:
                job['rank'] = self.graph.rank
        if bind and self.level != 4:
            raise ValueError('Window feedback requires L4')
        mesh = self.schedule and self.schedule.ranks
        board = self.schedule and self.schedule.board
        host = self.schedule and self.schedule.host
        physical = self.schedule and self.schedule.physical
        io = self.schedule and self.schedule.io
        if bind and (mesh or board or host or io):
            raise ValueError('Resource and rank schedules cannot use a whole-call replay floor')
        expanded, caps, ranks = jobs, self.capacities, [self.graph.rank]
        if mesh and (self.level or mesh.mode != 'mask' or board or host or io):
            expanded, caps, ranks = expand_ranks(self, jobs, self.capacities)
        width = len(jobs)
        if physical:
            if self.ports is None:
                raise ValueError('Physical paths require a port plan')
            from .fidelity_physical import apply_fabric

            self.physical_detail = apply_fabric(self, physical, expanded, caps)
            rx = Counter()
            for job in expanded:
                if job['kind'] != 'compute':
                    for leg in job['legs']:
                        rx[leg['dst'], job['node'], job['bucket']] += leg['size']
            for job in expanded:
                if job['kind'] != 'compute':
                    job['received_bytes'] = rx[job['rank'], job['node'], job['bucket']]
        elif mesh and mesh.mode != 'mask' and not board:
            rank_bounds(expanded, caps, self.bounds)
        if board:
            self.board_detail = apply_board(self, board, expanded, caps)
        if io:
            io_info = apply_io(self, io, expanded, caps)
        if host or physical or (mesh and self.rank_layout.different):
            order = [n.id for n in self.graph.nodes]
            for offset in range(0, len(expanded), width):
                local = expanded[offset : offset + width]
                if self.schedule.control and (physical or offset):
                    control_jobs(self.schedule.control, local, self.level)
                if host:
                    attach_host(host, local, self.first, self.last, self.level, node_order=order)
        if self.level and self.ports is not None and audit:
            audited = expanded if physical else expanded[:width]
            self.port_audit = PortAudit(
                audited, caps if physical else self.capacities, keep_intervals=self.ports.keep_intervals
            )
        callback = self.port_audit.interval if self.port_audit is not None else None
        if mesh and self.level:

            def primary(t0, t1, rates):
                callback(t0, t1, {k: v for k, v in rates.items() if k[0] < width})

            report = callback if physical else primary if callback else None
            # Compilation gives each invocation its own job and leg dictionaries.
            # Rank expansion replaces every peer leg. No bind callback needs
            # the original objects, so replay can consume them in place.
            self.rank_events = replay(expanded, caps, on_interval=report, _take_ownership=True)
            initial = self.rank_events[:width]
        else:
            initial = (
                replay(jobs, self.capacities, on_interval=callback, _take_ownership=not bind)
                if self.level
                else []
            )
        self.group_coverage = coverage(
            initial or expanded[:width], self.rank_layout, self.graph, physical=bool(physical)
        )
        del expanded
        if bind:
            jobs = bind(jobs, initial)
        events = replay(jobs, self.capacities) if bind else initial
        summary = activity(events, self.bounds)
        if summary['step_s'] <= 0:
            raise ValueError('A training graph must include some positive work')
        if self.schedule and events:
            self.critical_path, residual = audit_schedule(self.rank_events or events, self.graph.rank)
            summary.update(
                mgraph_max_error_s=residual,
                fifo_edges=sum('fifo_after' in j for j in jobs),
                signal_edges=sum(len(j.get('signals', ())) for j in jobs),
            )
            if self.schedule.prefetch:
                summary['fsdp_buffers'] = occupancy(events, self.schedule)
            if self.schedule.moe_dispatch:
                summary['moe_dispatch'] = dispatch_summary(events)
            if self.schedule.control:
                summary.update(
                    control_calls=sum('commands' in e for e in events),
                    commands=sum(e.get('commands', 0) for e in events),
                    control_sum_s=fsum(e.get('control_s', 0) for e in events),
                    control_queue_sum_s=fsum(e.get('control_queue_s', 0) for e in events),
                )
        primary_host = host_summary(events) if host and events else None
        if self.rank_events:
            last = max(self.rank_events, key=lambda e: e['end_s'])
            activities = []
            for i, rank in enumerate(ranks):
                local = self.rank_events[i * width : (i + 1) * width]
                partition = activity(local, self.bounds) if i else summary
                row = dict(
                    rank=rank,
                    population=self.rank_layout.multiplicity[rank],
                    **{
                        k + '_s': partition.get(k + '_s', 0.0)
                        for k in (
                            'step',
                            'device',
                            'compute',
                            'compute_only',
                            'comm',
                            'overlap',
                            'exposed',
                            'single_exposed',
                            'multi_exposed',
                            'idle',
                            'waiting',
                            'wait_only',
                            'exposed_wait',
                        )
                    },
                )
                if host:
                    host_info = host_summary(local) if i else primary_host
                    row.update(
                        host_ready_finish_s=host_info['runtime_finish_s'],
                        host_only_idle_s=host_info['host_only_idle_s'],
                    )
                activities.append(row)
            summary.update(
                rank_classes=ranks,
                rank_activity=activities,
                global_step_s=last['end_s'],
                finishing_rank=last['rank'],
                global_positions_per_s=self.graph.positions / last['end_s'],
                rendezvous_calls=sum('cohort' in e for e in events),
            )
        if primary_host is not None:
            summary['host'] = primary_host
        if events and 'iteration' in events[0]:
            summary['iterations'] = iteration_stats(self.rank_events or events)
        if self.window_details:
            summary['collective_windows'] = self.window_details
        if io:
            if self.level:
                finish_io(
                    io, io_info, self.rank_events or events, summary.get('global_step_s', summary['step_s'])
                )
            summary['io'] = io_info
        if self.rank_layout:
            summary['rank_partition'] = dict(
                mode=mesh.mode,
                representatives=self.rank_layout.representatives,
                populations={str(k): v for k, v in self.rank_layout.multiplicity.items()},
                refinements=self.rank_layout.iterations,
            )
            if self.rank_layout.labels is not None:
                summary['rank_partition']['labels'] = self.rank_layout.labels
        if self.group_coverage:
            groups = Counter()
            for row in self.group_coverage:
                groups[row['mode']] += row['calls']
            summary['coverage_calls'] = dict(groups)
        if mesh or board:
            summary['bound_scope'] = 'all_classes' if mesh and (mesh.mode != 'mask' or board) else 'primary'
        if board:
            if self.level:
                finish_board(self.board_detail, summary.get('global_step_s', summary['step_s']))
            summary['board'] = self.board_detail
        if physical:
            summary['physical'] = self.physical_detail
            summary['port_scope'] = 'all_physical_ranks'
            if events:
                summary['phase_wait_sum_s'] = fsum(j.get('phase_wait_s', 0) for j in events)
        if self.ports is not None:
            summary['ports'] = self.ports.model_dump(mode='json')
            summary['unclassified_ops'] = sorted(
                {job['op'] for job in jobs if job.get('family') == 'other'}
            )
            if self.port_audit is not None:
                summary['port_summary'] = self.port_audit.finish(
                    self.rank_events if physical else events, through_s=summary.get('global_step_s')
                )['summary']
                summary.setdefault('port_scope', 'primary_rank')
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
        totals['single_exposed'] += (t - t0) * (counts['external'] == 1 and not compute)
        totals['multi_exposed'] += (t - t0) * (counts['external'] > 1 and not compute)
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
    totals['compute_only'] = totals['compute'] - totals['overlap']
    if not isclose(totals['single_exposed'] + totals['multi_exposed'], totals['exposed'], abs_tol=1e-10):
        raise ArithmeticError('Single and multiple exposure do not partition total exposure')
    if any('cohort' in e for e in events):
        totals['rank_wait_sum'] = fsum(e.get('rendezvous_wait_s', 0) for e in events)
        for key in ('waiting', 'exposed_wait', 'wait_only'):
            totals.setdefault(key, 0.0)
    if not isclose(t0, totals['device'] + totals['idle'], abs_tol=1e-10):
        raise ValueError('DAG activity does not conserve elapsed time')
    return dict(basis='representative_device', step_s=t0, **{k + '_s': v for k, v in totals.items()})
