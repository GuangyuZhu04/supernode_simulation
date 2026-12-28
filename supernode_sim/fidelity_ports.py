"""Directional port service for a representative rank.

The TX and RX fabrics are independent. One balanced collective leg consumes
one stream of wire bytes in each direction on the local access port and on
the selected forwarding plane. Forwarding hops are not additional payloads.
A lane mask denotes equal striping across the selected physical serializers.
"""

from __future__ import annotations

from collections import Counter
from math import fsum, isclose
from typing import Literal, Annotated

from pydantic import Field, StrictBool, StrictInt, model_validator

from .config import Spec
from .fidelity_kernels import Label, Nonnegative

Family = Literal['ag', 'rs', 'ar', 'dispatch', 'combine', 'alltoallv', 'other']
Link = Literal['access', 'SU', 'SO']
LaneCount = Annotated[StrictInt, Field(gt=0, le=128)]
_ALLOWED = {
    'ag': 'allgather',
    'rs': 'reducescatter',
    'ar': 'allreduce',
    'dispatch': 'alltoallv',
    'combine': 'alltoallv',
    'alltoallv': 'alltoallv',
}


class Route(Spec):
    family: Family
    port_class: Label | None = None
    # Separate overrides for nonuniform physical mappings. Unspecified
    # directions use every lane. Lanes are numbered from zero.
    tx: dict[Link, list[Nonnegative]] = Field(default_factory=dict)
    rx: dict[Link, list[Nonnegative]] = Field(default_factory=dict)


class PortModel(Spec):
    lanes: dict[Link, LaneCount] = Field(default_factory=dict)
    routes: dict[Label, Route] = Field(default_factory=dict)
    # An isolation changes sharing, never the rate of an isolated operation.
    # It is a capacity counterfactual, not a free routing optimization.
    isolate: Literal['none', 'access', 'fabric', 'both'] = 'none'
    staged: StrictBool = True
    keep_intervals: StrictBool = True
    max_legs: Annotated[StrictInt, Field(gt=0)] = 1_000_000

    @model_validator(mode='after')
    def routes_fit(self):
        for route in self.routes.values():
            for masks in (route.tx, route.rx):
                for link, mask in masks.items():
                    if not mask or max(mask) >= self.lanes.get(link, 1) or len(mask) != len(set(mask)):
                        raise ValueError(f'Invalid lane mask on {link}')
        return self


def _names(model, link, family):
    separated = model.isolate in ('both', 'access' if link == 'access' else 'fabric')
    if not separated:
        return ('',)
    if family in ('ag', 'rs', 'ar'):
        return ('.weight',)
    if family in ('alltoallv', 'dispatch', 'combine'):
        return ('.activation',)
    # Unclassified traffic reduces the available budget on *both* copies.
    # These are parallel constraint rows; do not add the two byte counts.
    return ('.weight', '.activation')


class PortMap:
    """Wire bytes constrain ports. A private service floor retains local
    credit stalls; a silent credit wait must not reserve a whole shared rail.
    """

    def __init__(self, model, bandwidth, endpoint_Bps, spec, level):
        self.model = model
        self.level = level
        self.hops = {'SU': spec.su_hops, 'SO': spec.so_hops}
        self.rates = {'access': endpoint_Bps, **bandwidth}
        self.capacities = {}
        self._maps = {}
        self._legs = 0

    def _stripes(self, name, lane, route):
        key = (name, lane)
        if key not in self._maps:
            shares = {}
            for link in ('access', lane):
                count = self.model.lanes.get(link, 1)
                for direction in ('tx', 'rx'):
                    mask = getattr(route, direction).get(link, range(count))
                    for idx in mask:
                        for suffix in _names(self.model, link, route.family):
                            port = f'port:{link}.{direction}.{idx}{suffix}'
                            self.capacities[port] = self.rates[link] / count
                            shares[port] = 1 / len(mask)
            self._maps[key] = shares
        return self._maps[key]

    def _leg(self, job, route, lane, size, wire, duration, stage, step):
        # A balanced receive mirrors the send at this rank. Read + write
        # payload once, not per port. Never keep the old shared-time rail.
        work = {'HBM': 2 * size}
        work.update({k: wire * share for k, share in self._stripes(job['op'], lane, route).items()})
        return dict(
            lane=lane, size=size, duration_s=duration, stage=stage, step=step, wire_bytes=wire, work=work
        )

    def classify(self, job):
        kind = job['collective']
        name = job['op']
        route = self.model.routes.get(name)
        if route is None:
            # An AllReduce can be a routing statistic rather than a gradient.
            route = Route(
                family='alltoallv' if kind == 'alltoallv' and not job['kind'] == 'ep' else 'other'
            )
        if _ALLOWED.get(route.family, kind) != kind:
            raise ValueError(f'Incorrect family {route.family} for {name} ({kind})')
        job.update(family=route.family, port_class=route.port_class or name)
        return route

    def attach(self, job, probe):
        route = self.classify(job)
        kind = job['collective']
        algo = job['algorithm']
        added = len(job['legs'])
        if self.level and self.model.staged:
            if algo == 'recursive':
                added = probe['rounds']
            elif algo == 'ring':
                added *= probe['rounds']
        self._legs += added
        if self._legs > self.model.max_legs:
            raise ValueError('Port expansion exceeds max_legs; reduce the graph or disable staged rounds')
        if self.level == 0 or not self.model.staged or algo not in ('recursive', 'ring'):
            for leg in job['legs']:
                d = leg['lane']
                wire = probe['legs'][d]['wire_bytes'] / self.hops[d] if self.level >= 2 else leg['size']
                leg.update(self._leg(job, route, d, leg['size'], wire, leg['duration_s'], 0, kind))
            return

        if job['calls'] != 1:
            raise ValueError('Staged protocols require one event per bucket')
        # Explicit rounds retain a single stream throughout the gaps. Place
        # propagation before each transfer as an equivalent protocol delay.
        # No link, credit or memory is recharged for the waiting interval.
        rounds = probe['rounds']
        legs = []
        gaps = []

        def phase(i):
            if kind != 'allreduce':
                return kind
            return 'reducescatter' if i < rounds // 2 else 'allgather'

        if algo == 'recursive':
            for i, info in enumerate(probe['recursive_steps']):
                d = info['domain']
                size = info['payload_bytes']
                wire = info['wire_bytes'] / self.hops[d] if self.level >= 2 else size
                legs.append(self._leg(job, route, d, size, wire, info['duration_s'], i, phase(i)))
                gaps.append(info['fill_s'])
        else:
            # Independent stripes transmit in parallel within a round.
            # First-chunk propagation hidden by serialization has already
            # been removed from startup_s by the pipelined ring probe.
            delay = max(0.0, probe['startup_s'] - probe['rendezvous_s']) / rounds
            # Round geometry is identical even across the two AllReduce phases.
            # Each scheduled leg still owns its mutable work and timing fields.
            gaps = [delay] * rounds
            for old in job['legs']:
                d = old['lane']
                size = old['size'] / rounds
                wire = probe['legs'][d]['wire_bytes'] / self.hops[d] / rounds if self.level >= 2 else size
                legs.append(self._leg(job, route, d, size, wire, old['duration_s'] / rounds, 0, phase(0)))
            first_round = tuple(legs)
            for i in range(1, rounds):
                step = phase(i)
                for template in first_round:
                    leg = template.copy()
                    leg['stage'] = i
                    leg['step'] = step
                    leg['work'] = template['work'].copy()
                    legs.append(leg)
        if len(gaps) != rounds or not isclose(
            fsum(x['size'] for x in legs), fsum(x['size'] for x in job['legs'])
        ):
            raise ValueError('Collective rounds do not conserve the original endpoint sends')
        job.update(legs=legs, startup_s=probe['rendezvous_s'] + gaps[0], phase_delays_s=gaps[1:])

    def finalize(self, jobs, capacities, bounds):
        # Retire the old constraints. Their equivalent names in work would
        # silently serialize disjoint lane masks even with free capacity.
        used = Counter()
        for j in jobs:
            if j['kind'] == 'compute':
                continue
            for leg in j['legs']:
                for k, v in leg['work'].items():
                    if k in self.capacities:
                        used[k] += v
        capacities.update(self.capacities)
        for k in ('SU', 'SO', 'inject'):
            capacities.pop(k, None)
        for k, v in used.items():
            bounds[k] = v / self.capacities[k]
        for d in ('SU', 'SO', 'access'):
            values = [v for k, v in bounds.items() if k.startswith('port:' + d + '.')]
            if d != 'access' or 'inject' in bounds:
                bounds['inject' if d == 'access' else d] = max(values, default=0.0)
