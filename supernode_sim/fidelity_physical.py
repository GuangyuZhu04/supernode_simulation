"""Expand a full-rank training DAG onto shared, directed physical links.

A transmission belongs to its sender and consumes the destination's RX and
HBM resources concurrently. Each crossing has one payload and one wire size;
link-byte totals count the serializer path. No service from the approximate
SU/SO leg survives this translation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from math import fsum, isclose, isfinite
from typing import Literal

from pydantic import Field, StrictBool, StrictInt, model_validator

from .config import Source, Spec
from .fidelity_kernels import Count, Delay, Label, Nonnegative, Rate
from .fidelity_network import network_probe
from .fidelity_physical_collectives import physical_rounds


class Placement(Spec):
    rank: Nonnegative
    host: Label
    rack: Label
    plane: Label
    # A separate scale-up identifier is useful when racks and SU differ.
    su: Label | None = None


class Link(Spec):
    rate_Bps: Rate
    latency_us: Delay = 0.0


class PathRule(Spec):
    src: Nonnegative
    dst: Nonnegative
    path: list[Label] = Field(min_length=1, max_length=30)
    op: Label | None = None
    channel: Nonnegative | None = None
    domain: Literal['SU', 'SO'] | None = None


class PhysicalCollective(Spec):
    """An ordered group and each ring are physical IDs, not local indices."""

    algorithm: Literal['auto', 'ring', 'tree', 'recursive', 'hierarchical', 'direct'] = 'auto'
    order: list[Nonnegative] | None = Field(default=None, min_length=2)
    rings: list[list[Nonnegative]] = Field(default_factory=list, max_length=64)
    root: Nonnegative | None = None
    # From innermost to outermost. Final exchange across domains is implicit.
    levels: list[Literal['host', 'rack', 'plane']] = Field(
        default_factory=lambda: ['host', 'rack', 'plane']
    )
    # Signed displacement on the declared order for a directed halo exchange.
    shift: StrictInt | None = None
    weight: Rate = 1.0
    matrices: list[list[list[Nonnegative]]] | None = Field(default=None, min_length=1)

    @model_validator(mode='after')
    def validate_algorithm(self):
        for order in ([self.order] if self.order else []) + self.rings:
            if len(order) != len(set(order)) or len(order) < 2:
                raise ValueError('Order and rings require distinct physical ranks')
        if self.rings and (self.algorithm not in ('auto', 'ring') or self.order is not None):
            raise ValueError('Use rings only with the ring algorithm and no other order')
        if self.matrices and (self.algorithm not in ('auto', 'direct') or self.order or self.rings):
            raise ValueError('AllToAllV matrices must use the communicator order and direct sends')
        if not self.levels or [s for s in ('host', 'rack', 'plane') if s in self.levels] != self.levels:
            raise ValueError('Hierarchy levels must be distinct and ordered host, rack, plane')
        if self.shift == 0:
            raise ValueError('P2P shifts must be nonzero')
        for rows in self.matrices or []:
            if len(rows) < 2 or any(len(row) != len(rows) or row[i] for i, row in enumerate(rows)):
                raise ValueError('Expected a square send matrix with a zero diagonal')
        return self


class PhysicalPlan(Spec):
    source: Source
    placement: list[Placement] = Field(min_length=2)
    endpoint_Bps: Rate | None = None
    host_Bps: Rate | None = None
    rack_Bps: Rate | None = None
    plane_Bps: Rate | None = None
    # Asymmetric or degraded automatic ports, e.g. {"host.h2.tx": 80e9}.
    capacity_overrides: dict[Label, Rate] = Field(default_factory=dict)
    # One-way end-to-end propagation for automatic paths, not measured calls.
    intra_host_us: Delay | None = None
    intra_rack_us: Delay | None = None
    intra_plane_us: Delay | None = None
    inter_plane_us: Delay | None = None
    links: dict[Label, Link] = Field(default_factory=dict)
    routes: list[PathRule] = Field(default_factory=list)
    strict_routes: StrictBool = False
    collectives: dict[Label, PhysicalCollective] = Field(default_factory=dict)
    recursive_threshold_bytes: Count = 1 << 20
    max_legs: Count = 4_000_000
    max_stage_slots: Count = 8_000_000

    @model_validator(mode='after')
    def check_layout(self):
        ranks = {p.rank for p in self.placement}
        if len(ranks) != len(self.placement):
            raise ValueError('Duplicate physical rank')
        if any(p.su is not None for p in self.placement) and any(p.su is None for p in self.placement):
            raise ValueError('Specify su for every physical rank or omit it for all')
        hosts, racks = {}, {}
        for p in self.placement:
            if hosts.setdefault(p.host, p.rack) != p.rack or racks.setdefault(p.rack, p.plane) != p.plane:
                raise ValueError('Use unique host and rack names in the plane hierarchy')
        keys = {
            f'{kind}.{value}.{direction}'
            for direction in ('tx', 'rx')
            for p in self.placement
            for kind, value in (
                ('endpoint', p.rank),
                ('host', p.host),
                ('rack', p.rack),
                ('plane', p.plane),
            )
        }
        if self.capacity_overrides.keys() - keys:
            raise ValueError('Unknown automatic port in capacity_overrides')
        seen = set()
        for route in self.routes:
            key = route.op, route.channel, route.src, route.dst
            if key in seen or route.src == route.dst or {route.src, route.dst} - ranks:
                raise ValueError('Duplicate or invalid directed physical route')
            if route.channel is not None and route.op is None:
                raise ValueError('Channel overrides require an operation')
            if route.channel is not None:
                policy = self.collectives.get(route.op)
                if route.channel >= (len(policy.rings) if policy and policy.rings else 1):
                    raise ValueError('Physical route channel is outside the declared ring set')
            if len(set(route.path)) != len(route.path) or set(route.path) - self.links.keys():
                raise ValueError('Unknown or repeated link in physical route')
            seen.add(key)
        if self.strict_routes and not self.routes:
            raise ValueError('strict_routes requires directed paths')
        for program in self.collectives.values():
            if program.root is not None and program.root not in ranks:
                raise ValueError('Invalid collective root')
            if any(set(order) - ranks for order in [program.order or [], *program.rings]):
                raise ValueError('Collective order refers to an unplaced rank')
        return self


def matrix_row(plan, op, bucket, members, rank):
    """Return the two directed rows (TX and RX) for a specific bucket."""
    program = plan.collectives.get(op)
    if not program or program.matrices is None:
        return None
    if not 0 <= bucket < len(program.matrices):
        raise ValueError('Missing physical traffic matrix for bucket')
    matrix = program.matrices[bucket]
    if len(matrix) != len(members) or rank not in members:
        raise ValueError('Matrix dimensions must match the physical communicator')
    i = members.index(rank)
    return list(matrix[i]), [row[i] for row in matrix]


_PREFIX = 'port:physical.'


class _Fabric:
    def __init__(self, compiler, plan, prefixes):
        self.plan, self.compiler, self.prefixes = plan, compiler, prefixes
        self.place = {p.rank: p for p in plan.placement}
        if set(self.place) != set(range(compiler.graph.cards)) or set(self.place) != set(prefixes):
            raise ValueError('Physical placement must cover every expanded rank')
        self.endpoint = (
            plan.endpoint_Bps or compiler.graph.endpoint_Bps or fsum(compiler.bandwidth.values())
        )
        self.routes = {(r.op, r.channel, r.src, r.dst): r for r in plan.routes}
        self.caps = {}
        self.paths, self.probes = {}, {}
        self.bytes = Counter()
        self.ranks = {r: Counter() for r in self.place}
        self.ops = defaultdict(Counter)
        self.domains = Counter()
        self.used_routes = set()

    def _port(self, key, limit):
        limit = self.plan.capacity_overrides.get(key, limit)
        if limit is None:
            raise ValueError(f'Provide a shared uplink bandwidth for {key} or an explicit route')
        key = _PREFIX + key
        self.caps[key] = limit
        return key

    def _path(self, src, dst, op, channel):
        token = src, dst, op, channel
        if token in self.paths:
            return self.paths[token]
        a, b = self.place[src], self.place[dst]
        lane = 'SU' if (a.su or a.rack) == (b.su or b.rack) else 'SO'
        tx = self._port(f'endpoint.{src}.tx', self.endpoint)
        rx = self._port(f'endpoint.{dst}.rx', self.endpoint)
        override = next(
            (
                k
                for k in ((op, channel, src, dst), (op, None, src, dst), (None, None, src, dst))
                if k in self.routes
            ),
            None,
        )
        if override is not None:
            self.used_routes.add(override)
            rule = self.routes[override]
            path = [self._port(f'link.{k}', self.plan.links[k].rate_Bps) for k in rule.path]
            latency = fsum(self.plan.links[k].latency_us for k in rule.path) * 1e-6
            lane = rule.domain or lane
        else:
            if self.plan.strict_routes:
                raise ValueError(f'Missing physical route for {op} channel {channel}: {src} -> {dst}')
            up, down = [], []
            delay = self.plan.intra_host_us
            for field, timing in [
                ('host', 'intra_rack_us'),
                ('rack', 'intra_plane_us'),
                ('plane', 'inter_plane_us'),
            ]:
                left, right = getattr(a, field), getattr(b, field)
                if left == right:
                    break
                rate = getattr(self.plan, field + '_Bps')
                up.append(self._port(f'{field}.{left}.tx', rate))
                down.append(self._port(f'{field}.{right}.rx', rate))
                delay = getattr(self.plan, timing)
            path = up + down[::-1]
            latency = self.compiler.latency[lane] if delay is None else delay * 1e-6
        path = (tx, *path, rx)
        self.paths[token] = result = (lane, path, latency, min(self.caps[k] for k in path))
        return result

    def _wire(self, size, lane, hops, latency, bandwidth):
        if self.compiler.level < 2:
            return size, size / bandwidth, latency if self.compiler.level else 0.0
        key = size, lane, hops, latency, bandwidth
        if key not in self.probes:
            cfg = self.compiler.study.network.model_copy(update={lane.lower() + '_hops': hops})
            # Shared incast is already represented by active directed sends.
            # Probe only an isolated transport with this physical hop count.
            q = network_probe(
                cfg,
                level=self.compiler.level,
                domain=lane,
                payload_bytes=size,
                bandwidth_Bps=bandwidth,
                latency_s=latency,
                peers=1,
            )
            unit = (
                cfg.flit_bytes
                if self.compiler.level == 4 and lane in cfg.l4_credit_domains
                else min(size, cfg.payload_bytes) + cfg.header_bytes
            )
            fill = latency + (hops - 1) * unit / bandwidth
            wire = q['wire_bytes'] / hops
            self.probes[key] = wire, max(wire / bandwidth, q['service_s'] - fill), fill
        return self.probes[key]

    def send(self, src, dst, size, op, stage, step, channel, weight):
        lane, path, latency, bw = self._path(src, dst, op, channel)
        wire, duration, fill = self._wire(size, lane, len(path), latency, bw)
        if not (isfinite(size) and size > 0 and isfinite(wire) and wire >= size and isfinite(duration)):
            raise ValueError('Invalid physical transmission')
        totals = self.ops[op]
        totals['legs'] += 1
        totals['payload_bytes'] += size
        totals['wire_bytes'] += wire
        totals['link_bytes'] += wire * len(path)
        totals[lane] += size
        for level in ('host', 'rack', 'plane'):
            if getattr(self.place[src], level) != getattr(self.place[dst], level):
                self.domains[f'cross_{level}_bytes'] += size
                totals[f'cross_{level}_bytes'] += size
        tx, rx = self.ranks[src], self.ranks[dst]
        tx['tx_bytes'] += size
        tx['tx_wire_bytes'] += wire
        tx[lane] += size
        rx['rx_bytes'] += size
        rx['rx_wire_bytes'] += wire
        work = {self.prefixes[src] + 'HBM': size, self.prefixes[dst] + 'HBM': size}
        for name in path:
            work[name] = wire
            self.bytes[name] += wire
        return (
            dict(
                src=src,
                dst=dst,
                channel=channel,
                lane=lane,
                stage=stage,
                step=step,
                duration_s=duration,
                size=size,
                wire_bytes=wire,
                weight=weight,
                work=work,
            ),
            fill,
            latency,
        )


def _programs(compiler, jobs, plan):
    """Check full expansion and group by call identity, never by timestamp."""
    groups = defaultdict(dict)
    prefixes = {}
    compute = Counter()
    operations = set()
    seen = set()
    for j in jobs:
        rank = j.get('rank')
        if type(rank) is not int or j['id'] in seen:
            raise ValueError('Physical fabric needs unique event IDs and explicit physical ranks')
        seen.add(j['id'])
        prefix = j.get('resource_prefix', '')
        if prefixes.setdefault(rank, prefix) != prefix:
            raise ValueError('Inconsistent physical rank resource prefixes')
        if j['kind'] == 'compute':
            compute[rank] += fsum(leg['work'][prefix + 'HBM'] for leg in j['legs'])
            continue
        if j['calls'] != 1:
            raise ValueError('Physical routing requires one event per collective bucket')
        members = tuple(j['ranks'])
        key = j['node'], j['bucket'], members
        if (
            rank not in members
            or rank in groups[key]
            or len(members) < 2
            or len(members) != len(set(members))
        ):
            raise ValueError('Invalid or duplicate physical collective member')
        groups[key][rank] = j
        operations.add(j['op'])
    if not groups:
        raise ValueError('Physical fabric requires at least one transfer')
    if len(set(prefixes.values())) != len(prefixes) or prefixes.get(compiler.graph.rank) != '':
        raise ValueError('Each expanded physical rank needs a unique resource prefix')
    if plan.collectives.keys() - operations or any(r.op and r.op not in operations for r in plan.routes):
        raise ValueError('Unknown operation in physical routing plan')
    for (_, _, members), team in groups.items():
        if (
            len(team) != len(members)
            or len({(j['op'], j['recipe'], j['collective']) for j in team.values()}) != 1
        ):
            raise ValueError('Incomplete or mismatched physical collective')
    return groups, prefixes, compute


def _assert_close(a, b, label):
    if not isfinite(a) or not isfinite(b) or not isclose(a, b, rel_tol=1e-9, abs_tol=1e-6):
        raise ArithmeticError(f'Physical fabric {label} do not reconcile: {a} vs {b}')


def apply_fabric(compiler, plan: PhysicalPlan, jobs, capacities) -> dict:
    """Replace local port templates in-place with full-rank protocol work.

    Must run after rank expansion and before command expansion, board demand
    assignment and PortAudit. Each directed send is represented exactly once.
    """
    if compiler.ports is None or not (compiler.policy.buckets and compiler.policy.protocols):
        raise ValueError('Physical routing requires ports, protocols and buckets')
    mesh = getattr(compiler.schedule, 'ranks', None)
    if not mesh or mesh.mode != 'full':
        raise ValueError('Physical routing requires ranks.mode=full')
    if compiler.ports.isolate != 'none' or any(r.tx or r.rx for r in compiler.ports.routes.values()):
        raise ValueError('Do not mix physical fabric with isolated or masked virtual ports')
    groups, prefixes, compute = _programs(compiler, jobs, plan)
    fabric = _Fabric(compiler, plan, prefixes)
    if any(p + 'HBM' not in capacities for p in prefixes.values()):
        raise ValueError('Missing rank-local HBM capacities before physical expansion')
    default = PhysicalCollective()
    limit = min(plan.max_legs, mesh.max_legs - sum(len(j['legs']) for j in jobs if j['kind'] == 'compute'))
    total_legs = slots = max_stages = 0
    algorithms = Counter()
    by_rank = Counter()
    for (node, bucket, members), team in groups.items():
        example = team[members[0]]
        op = example['op']
        policy = plan.collectives.get(op, default)
        recipe = compiler.graph.recipes[example['recipe']]
        if recipe.matrix_bytes is not None:
            if policy.matrices is not None:
                raise ValueError('Specify each peer matrix either in a recipe or in the physical plan')
            policy = PhysicalCollective.model_validate(
                {**policy.model_dump(), 'matrices': recipe.matrix_bytes}
            )
        amount = recipe.buckets[bucket]
        if compiler.graph.rank in team and recipe.peer_bytes is not None and policy.matrices:
            tx, _ = matrix_row(plan, op, bucket, members, compiler.graph.rank)
            if tx != recipe.peer_bytes[bucket]:
                raise ValueError('Primary peer_bytes disagrees with physical AllToAllV row')
        algorithm, rounds = physical_rounds(plan, policy, fabric.place, members, recipe, bucket)
        algorithms[algorithm] += 1
        fabric.ops[op]['collectives'] += 1
        phase_group = f'physical/{node}/{bucket}/{members[0]}'
        sends = {rank: [] for rank in team}
        gaps = []
        propagation = 0.0
        for i, (step, transfers) in enumerate(rounds):
            slots += len(members)
            if slots > plan.max_stage_slots:
                raise ValueError('Physical routing exceeds max_stage_slots')
            gap = 0.0
            for src, dst, size, channel in transfers:
                total_legs += 1
                by_rank[src] += 1
                if total_legs > limit or by_rank[src] > compiler.ports.max_legs:
                    raise ValueError('Physical routing exceeds max_legs')
                leg, fill, latency = fabric.send(src, dst, size, op, i, step, channel, policy.weight)
                sends[src].append(leg)
                gap = max(gap, fill)
                propagation = max(propagation, latency)
            gaps.append(gap)
        if not gaps:
            raise ValueError('Unexpected empty physical collective')
        _assert_close(
            fsum(x['size'] for legs in sends.values() for x in legs),
            amount * len(members),
            'endpoint sends',
        )
        max_stages = max(max_stages, len(gaps))
        fabric.ops[op]['rounds'] += len(gaps)
        notice = 0.0
        if (
            compiler.level
            and compiler.policy.rendezvous
            and example['kind'] == 'hccl'
            and recipe.kind != 'p2p'
        ):
            notice = propagation * (len(members) - 1).bit_length()
        for rank, j in team.items():
            j.update(
                legs=sends[rank],
                algorithm=algorithm,
                rounds=len(gaps),
                phase_group=phase_group,
                startup_s=notice + gaps[0],
                phase_delays_s=tuple(gaps[1:]),
                control_payload_bytes=amount,
                protocol_notice_s=notice,
            )

    # Remove all old endpoint/plane constraints, including peer-local copies.
    for caps in (
        (capacities, compiler.capacities) if capacities is not compiler.capacities else (capacities,)
    ):
        for name in list(caps):
            if name.split('/')[-1].startswith('port:'):
                del caps[name]
        caps.update(fabric.caps)
    for name in list(compiler.bounds):
        if name.startswith('port:') or name in ('SU', 'SO', 'inject'):
            del compiler.bounds[name]
    bounds = {k: amount / fabric.caps[k] for k, amount in fabric.bytes.items()}
    compiler.bounds.update(bounds)
    ranks = {}
    for rank, totals in fabric.ranks.items():
        row = {k: totals[k] for k in ('tx_bytes', 'rx_bytes', 'tx_wire_bytes', 'rx_wire_bytes', 'SU', 'SO')}
        row['hbm_bytes'] = row['tx_bytes'] + row['rx_bytes']
        row['total_hbm_bytes'] = compute[rank] + row['hbm_bytes']
        ranks[str(rank)] = row
    primary = ranks[str(compiler.graph.rank)]
    for lane in ('SU', 'SO'):
        compiler.ledger[lane] = primary[lane]
    compiler.ledger['HBM'] = primary['total_hbm_bytes']
    compiler.bounds['HBM'] = max(
        ranks[str(r)]['total_hbm_bytes'] / capacities[p + 'HBM'] for r, p in prefixes.items()
    )
    arith = Counter()
    for j in jobs:
        if j['kind'] == 'compute':
            arith[j['rank']] += j['arithmetic_s']
    compiler.bounds['Compute'] = max(arith.values(), default=0.0)
    sent = fsum(r['tx_bytes'] for r in ranks.values())
    wire = fsum(r['tx_wire_bytes'] for r in ranks.values())
    links = fsum(fabric.bytes.values())
    _assert_close(sent, fsum(r['rx_bytes'] for r in ranks.values()), 'TX/RX payloads')
    _assert_close(wire, fsum(r['rx_wire_bytes'] for r in ranks.values()), 'TX/RX wire bytes')
    _assert_close(links, fsum(t['link_bytes'] for t in fabric.ops.values()), 'port bytes')
    hbm = fsum(r['hbm_bytes'] for r in ranks.values())
    _assert_close(hbm, 2 * sent, 'endpoint HBM bytes')
    for totals in fabric.ops.values():
        for key in ('SU', 'SO', 'cross_host_bytes', 'cross_rack_bytes', 'cross_plane_bytes'):
            totals.setdefault(key, 0.0)
        _assert_close(totals['payload_bytes'], totals['SU'] + totals['SO'], 'domain sends')
    return dict(
        payload_bytes=sent,
        wire_bytes=wire,
        link_bytes=links,
        hbm_bytes=hbm,
        ranks=len(ranks),
        collectives=len(groups),
        legs=total_legs,
        max_stages=max_stages,
        algorithms=dict(algorithms),
        rank_work=ranks,
        resource_bounds_s=bounds,
        max_port_bound_s=max(bounds.values()),
        transport={op: dict(c) for op, c in fabric.ops.items()},
        unused_routes=len(plan.routes) - len(fabric.used_routes),
        unused_links=sorted(k for k in plan.links if _PREFIX + 'link.' + k not in fabric.caps),
        unused_overrides=sorted(k for k in plan.capacity_overrides if _PREFIX + k not in fabric.caps),
        **{k: fabric.domains[k] for k in ('cross_host_bytes', 'cross_rack_bytes', 'cross_plane_bytes')},
    )
