"""Directed ports, routing and advance sizing for an explicit L4 replay window."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, StrictInt, StrictStr, model_validator

from .config import Spec
from .fidelity_ascend import resolve_rates
from .fidelity_replay_graph import GraphSpec, Task

_Name = Annotated[StrictStr, Field(pattern=r'\S')]
_Positive = Annotated[StrictInt, Field(gt=0)]
_Index = Annotated[StrictInt, Field(ge=0)]


class PortSpec(Spec):
    domain: Literal['SU', 'SO', 'access']
    rate_Bps: float = Field(gt=0, strict=True)
    latency_us: float = Field(ge=0, strict=True)
    buffer_bytes: _Positive | None = None
    credit_flits: _Index | None = None
    credit_return_us: float | None = Field(default=None, ge=0, strict=True)


class Route(Spec):
    src: _Index
    dst: _Index
    op: _Name | None = None
    channel: _Index | None = None
    path: list[_Name] = Field(min_length=1, max_length=32)


class StepFeedback(Spec):
    target: Literal['fsdp_ag_dense', 'fsdp_ag_expert', 'fsdp_rs_dense', 'fsdp_rs_expert',
                    'dp_gradient_ar', 'ep_dispatch_combine', 'cp_kv_and_dkv']
    operations: list[_Name] = Field(min_length=1)
    rank: _Index
    repeats: _Positive = 1
    mode: Literal['collective_body', 'rank_window'] = 'collective_body'


class ReplaySpec(GraphSpec):
    leaf_size: _Positive = 1
    access_Bps: float | None = Field(default=None, gt=0, strict=True)
    ports: dict[_Name, PortSpec] = Field(default_factory=dict)
    routes: list[Route] = Field(default_factory=list)
    arbitration: Literal['fifo', 'strict_priority'] = 'fifo'
    packets_per_event: StrictInt = Field(default=1, ge=1, le=65536)
    bundle_policy: Literal['fixed', 'credit_aware', 'guarded', 'exact'] = 'fixed'
    max_bundle_loss: float = Field(default=.05, strict=True, ge=0, lt=1)
    step_feedback: StepFeedback | None = None
    max_hop_events: StrictInt = Field(default=200_000, ge=1, le=8_000_000)
    trace_limit: StrictInt = Field(default=10_000, ge=0, le=200_000)

    @model_validator(mode='after')
    def validate_routes(self):
        if bool(self.ports) != bool(self.routes):
            raise ValueError('Supply both ports and routes for an explicit fabric')
        if self.routes and self.leaf_size != 1:
            raise ValueError('leaf_size is only used for automatic routing')
        seen = set()
        names = {op.name: max(1, len(op.rings)) for op in self.operations if op.kind not in ('compute','barrier')}
        for route in self.routes:
            key = route.op, route.channel, route.src, route.dst
            if key in seen or route.src == route.dst or (route.op and route.op not in names):
                raise ValueError(f'Invalid or duplicate route {key}')
            if route.channel is not None and (not route.op or route.channel >= names[route.op]):
                raise ValueError('Channel routes require a matching operation and ring index')
            if set(route.path) - self.ports.keys() or len(set(route.path)) != len(route.path):
                raise ValueError(f'Unknown or repeated port in route {key}')
            seen.add(key)
        if self.step_feedback is not None:
            ops = self.step_feedback.operations
            if set(ops) - names.keys() or len(ops) != len(set(ops)):
                raise ValueError('Feedback requires distinct communication operation names')
        return self


@dataclass(frozen=True, slots=True)
class Link:
    name: str
    domain: str
    rate: float
    latency: float
    window: int
    credit: bool
    return_s: float


def ceildiv(n, d):
    return (n + d - 1) // d


class Fabric:
    """Resolve routes only for communicating pairs. Port names denote shared queues."""

    def __init__(self, study, spec: ReplaySpec, tasks: list[Task], cards: int):
        hw, eff, _ = resolve_rates(study)
        self.hbm = hw.hbm_Bps * eff.hbm_efficiency
        self.rates = {'SU': hw.su_Bps * eff.su_efficiency, 'SO': hw.so_Bps * eff.so_efficiency}
        self.access = spec.access_Bps or sum(self.rates.values())
        self.su = study.su_size
        self.latency = {'SU': hw.su_rtt_us[self.su] * 0.5e-6, 'SO': eff.so_rtt_us * 0.5e-6}
        self.net = study.network
        self.access_delay = min((self.latency[d] / n for d, n in
                                 [('SU', self.net.su_hops), ('SO', self.net.so_hops)] if n >= 4),
                                default=0.)
        self.spec = spec
        self.links: dict[str, Link] = {}
        self.paths: dict[int, tuple[Link, ...]] = {}
        self.widths = {}
        self._grouping = {}
        self.exact_ports = set()
        self.counts = Counter()
        if self.su % spec.leaf_size:
            raise ValueError('leaf_size must divide su_size')
        if any(max(route.src, route.dst) >= cards for route in spec.routes):
            raise ValueError('Explicit route endpoint outside the selected fleet')
        for name, port in spec.ports.items():
            self._link(name, port.domain, port.rate_Bps, port.latency_us * 1e-6, port)
        routes = {(r.op, r.channel, r.src, r.dst): tuple(self.links[p] for p in r.path) for r in spec.routes}
        streams = {}
        op_stream = {op.name: op.stream for op in spec.operations}
        for i, task in enumerate(tasks):
            if task.kind != 'send':
                continue
            src, dst = task.rank, task.dst
            if routes:
                path = (routes.get((task.op, task.channel, src, dst)) or
                        routes.get((task.op, None, src, dst)) or routes.get((None, None, src, dst)))
                if not path:
                    raise ValueError(f'Missing route for {task.op}: {src} -> {dst}')
            else:
                path = self._automatic(src, dst)
            self.paths[i] = path
            if spec.bundle_policy == 'guarded':
                # A bound on isolated bandwidth cannot protect the arbitration
                # order of competing messages. One shared serializer is enough
                # to move the whole window onto the packet clock. This avoids
                # shifting a contender's ingress on an earlier, private hop.
                flow = task.rank, task.dst, task.channel, op_stream[task.op]
                for link in path:
                    if streams.setdefault(link.name, flow) != flow:
                        self.exact_ports.add(link.name)
        for i, path in self.paths.items():
            self.widths[i] = self._size(tasks[i], path)

    def _link(self, name, domain, rate, latency, port=None):
        if name not in self.links:
            n = self.net
            flits = port.credit_flits if port else None
            if flits is None:
                use_credit = domain in n.l4_credit_domains or (domain == 'access' and n.l4_credit_domains)
                flits = n.credit_flits if use_credit else 0
            capacity = (port and port.buffer_bytes) or n.buffer_bytes
            window = min(capacity, flits * n.flit_bytes) if flits else capacity
            extra = (port.credit_return_us * 1e-6 if port and port.credit_return_us is not None
                     else n.credit_return_s)
            self.links[name] = Link(name, domain, rate, latency, window, bool(flits), extra if flits else 0.)
        return self.links[name]

    def _automatic(self, src, dst):
        domain = 'SU' if src // self.su == dst // self.su else 'SO'
        count = self.net.su_hops if domain == 'SU' else self.net.so_hops
        leaf = self.spec.leaf_size
        a, b = src // leaf, dst // leaf
        rate = self.rates[domain] * leaf
        latency = self.latency[domain] / count
        if count == 1:
            return (self._link(f'{domain}:{src}>{dst}', domain, self.rates[domain], latency),)
        # Give shared access ports a common delay and split the rest over the fabric.
        if count >= 4:
            latency = (self.latency[domain] - 2 * self.access_delay) / (count - 2)

        def access(rank, side):
            return self._link(f'access:{rank}:{side}', 'access', self.access, self.access_delay)

        path = [self._link(f'{domain}:leaf{a}:up', domain, rate, latency)]
        for j in range(count - (4 if count >= 4 else 2)):
            path.append(self._link(f'{domain}:middle{j}:{a}>{b}', domain, rate, latency))
        path.append(self._link(f'{domain}:leaf{b}:down', domain, rate, latency))
        if count >= 4:
            path = [access(src, 'tx'), *path, access(dst, 'rx')]
        return tuple(path)

    def wire(self, link, payload, count):
        """Each packet has its own header and flit padding, including the real tail."""
        n = self.net
        if not link.credit:
            return payload + count * n.header_bytes
        full = ceildiv(n.payload_bytes + n.header_bytes, n.flit_bytes)
        tail = payload - (count - 1) * n.payload_bytes
        return ((count - 1) * full + ceildiv(tail + n.header_bytes, n.flit_bytes)) * n.flit_bytes

    def _width(self, path):
        """Bound bundle quantization and the longer per-hop credit cycle.

        Estimate ideal steady payload slots/s for an isolated full-packet
        stream. This is a local heuristic, not a queueing error guarantee.
        """
        if self.spec.bundle_policy == 'exact' or self.exact_ports:
            return 1
        if self.spec.bundle_policy == 'fixed':
            return self.spec.packets_per_event
        if path in self._grouping:
            return self._grouping[path]
        wire = [self.wire(link, self.net.payload_bytes, 1) for link in path]
        slots = [link.window // size for link, size in zip(path, wire)]
        times = [size / link.rate for size, link in zip(wire, path)] + [0.]
        cap = min(self.spec.packets_per_event, *slots)

        def rate(i, width):
            link = path[i]
            cycle = link.latency + link.return_s + width * (times[i] + times[i+1])
            return min(1/times[i], (slots[i] // width) * width / cycle)

        # A conservative power-of-two cap bounds search cost even on huge
        # declared buffers. Narrow the batch until every hop passes.
        width = 1 << (max(1, cap).bit_length() - 1)
        while width > 1 and any(rate(i,width) < (1-self.spec.max_bundle_loss)*rate(i,1)
                                for i in range(len(path))):
            width //= 2
        self._grouping[path] = width
        return width

    def _size(self, task, path):
        size = task.payload_bytes
        packets = ceildiv(size, self.net.payload_bytes)
        width = self._width(path)
        self.counts.update(messages=1, payload_bytes=size, packets=packets,
                           packet_hops=packets * len(path), events=ceildiv(packets, width) * len(path))
        if self.counts['events'] > self.spec.max_hop_events:
            raise ValueError(f"L4 replay exceeds max_hop_events={self.spec.max_hop_events}; "
                             "reduce the window or explicitly adjust the replay budget")
        for link in path:
            largest = self.wire(link, min(size, width * self.net.payload_bytes), min(packets, width))
            if largest > link.window:
                raise ValueError(f'{link.name} needs {largest} bytes per packet bundle but the window is '
                                 f'{link.window}; reduce packets_per_event or adjust the buffer/credit window')
            self.counts['wire_byte_hops'] += self.wire(link, size, packets)
        return width
