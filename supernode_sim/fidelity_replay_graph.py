"""Compile a bounded L4 communication window with rank-local dependencies.

A task's ID is its index in the returned list. A gate records local admission,
a send completes at delivery, and a done node releases that rank's stream.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Annotated, Literal

from pydantic import Field, StrictInt, StrictStr, field_validator, model_validator

from .config import Source, Spec
from .fidelity_kernels import Kernel


_Label = Annotated[StrictStr, Field(pattern=r'\S')]
_Count = Annotated[StrictInt, Field(gt=0)]
_Nonnegative = Annotated[StrictInt, Field(ge=0)]
_Time = Annotated[float, Field(strict=True, ge=0)]
_Family = Literal['dense_and_shared', 'causal_attention', 'routed_experts', 'adam']


class Op(Spec):
    name: _Label
    kind: Literal['compute', 'barrier', 'allgather', 'reducescatter', 'allreduce', 'alltoallv']
    ranks: list[_Nonnegative] = Field(min_length=1)
    stream: _Label
    after: list[_Label] = Field(default_factory=list)
    ready_us: dict[_Nonnegative, _Time] = Field(default_factory=dict)
    sl: _Nonnegative = 0
    duration_us: float | None = Field(default=None, strict=True, gt=0)
    hbm_bytes: _Nonnegative | None = None
    family: _Family | None = None
    fraction: float | None = Field(default=None, strict=True, gt=0, le=1)
    kernel: Kernel | None = None
    rings: list[list[_Nonnegative]] = Field(default_factory=list, max_length=64)
    shard_bytes: _Count | None = None
    matrix_bytes: list[list[_Nonnegative]] | None = None

    @field_validator('ready_us', mode='before')
    @classmethod
    def rank_keys(cls, value):
        # JSON object keys are strings. Do not silently conflate 1, "1", or True.
        if not isinstance(value, dict):
            return value
        result = {}
        for key, time in value.items():
            if isinstance(key, str) and key.isascii() and key.isdecimal() and str(int(key)) == key:
                key = int(key)
            if type(key) is not int or key in result:
                raise ValueError('ready_us requires distinct integer rank keys')
            result[key] = time
        return result

    @model_validator(mode='after')
    def check_inputs(self):
        n = len(self.ranks)
        if n != len(set(self.ranks)) or self.ready_us.keys() - set(self.ranks):
            raise ValueError('Use distinct ranks and restrict ready_us to operation members')
        if len(self.after) != len(set(self.after)):
            raise ValueError('Duplicate after dependency')
        explicit = self.duration_us is not None or self.hbm_bytes is not None
        derived = self.family is not None or self.fraction is not None
        if self.rings:
            if self.kind not in ('reducescatter', 'allgather', 'allreduce'):
                raise ValueError('Only ring collectives take rings')
            if self.shard_bytes is None or self.shard_bytes < len(self.rings):
                raise ValueError('Each ring needs at least one shard byte')
            if any(len(r) != n or set(r) != set(self.ranks) for r in self.rings):
                raise ValueError('Each channel must be a permutation of ranks')
        if self.kind == 'compute':
            if self.shard_bytes is not None or self.matrix_bytes is not None or self.sl:
                raise ValueError('compute does not take communication settings')
            if sum((explicit, derived, self.kernel is not None)) != 1 or (explicit and self.duration_us is None) or (
                    derived and (self.family is None or self.fraction is None)):
                raise ValueError('compute requires one of duration_us, family and fraction, or kernel')
        elif explicit or derived or self.kernel is not None or n < 2:
            raise ValueError('A collective requires at least two ranks and no compute parameters')
        elif self.kind == 'barrier':
            if self.matrix_bytes is not None or self.shard_bytes is not None or self.sl:
                raise ValueError('Barrier has no payload or SL')
        elif self.kind == 'alltoallv':
            matrix = self.matrix_bytes
            if (self.shard_bytes is not None or matrix is None or len(matrix) != n
                    or any(len(row) != n for row in matrix)):
                raise ValueError('alltoallv requires only an N x N matrix_bytes in ranks order')
        elif self.shard_bytes is None or self.matrix_bytes is not None:
            raise ValueError('Ring operations require only shard_bytes (per rank)')
        return self

    def channels(self):
        rings = self.rings or [self.ranks]
        each, tail = divmod(self.shard_bytes, len(rings))
        for channel, ranks in enumerate(rings):
            yield channel, ranks, each + (channel < tail)

    def node_count(self, width):
        n = len(self.ranks)
        if self.kind == 'compute':
            return 3 * n
        if self.kind == 'barrier':
            return 2 * n + 1
        if self.kind == 'alltoallv':
            sends = sum((amount + width - 1) // width for i, row in enumerate(self.matrix_bytes)
                        for j, amount in enumerate(row) if i != j)
        else:
            rounds = (n - 1) * (2 if self.kind == 'allreduce' else 1)
            sends = n * rounds * sum((amount + width - 1) // width for _, _, amount in self.channels())
        return 2 * n + sends


class GraphSpec(Spec):
    model: _Label | None = None
    cards: _Count | None = None
    source: Source
    chunk_bytes: _Count = 1 << 20
    max_nodes: StrictInt = Field(default=100_000, gt=0, le=1_000_000)
    operations: list[Op] = Field(min_length=1)

    @model_validator(mode='after')
    def dependencies_and_budget(self):
        seen = {}
        nodes = fan_in = 0
        for op in self.operations:
            if op.name in seen:
                raise ValueError(f'Duplicate operation name {op.name}')
            nodes += op.node_count(self.chunk_bytes)
            if nodes > self.max_nodes:
                raise ValueError(f'Graph exceeds max_nodes={self.max_nodes} at {op.name}')
            # User-defined edges can otherwise grow quadratically in the node limit.
            fan_in += len(op.ranks) * len(op.after)
            if fan_in > 8 * self.max_nodes:
                raise ValueError('Expanded after dependencies exceed 8 * max_nodes')
            members = set(op.ranks)
            for predecessor in op.after:
                if predecessor not in seen or not members <= seen[predecessor]:
                    raise ValueError(f'{op.name}.after requires earlier operation {predecessor} on every local rank')
            seen[op.name] = members
        return self


@dataclass(frozen=True, slots=True)
class Task:
    kind: Literal['gate', 'compute', 'send', 'sync', 'done']
    op: str
    rank: int
    deps: tuple[int, ...]
    ready_s: float = 0.
    stream_dep: int | None = None
    duration_s: float = 0.
    hbm_bytes: float = 0.
    dst: int | None = None
    payload_bytes: int = 0
    sl: int = 0
    chunk: int = 0
    round: int = 0
    channel: int = 0


def _compute(op, case):
    if op.family is not None:
        # Window ranks have their own schedule. Do not copy a disturbance
        # on the global finishing rank into every participant's kernel.
        services = case.get('mgraph', {}).get('modeled_operator_s', case['operator_service_s'])
        duration = services[op.family] * op.fraction
        hbm = case['operator_work_per_rank'][op.family]['hbm_bytes'] * op.fraction
    else:
        duration, hbm = op.duration_us * 1e-6, op.hbm_bytes or 0
    if duration <= 0 or not isfinite(duration) or hbm < 0 or not isfinite(hbm):
        raise ValueError(f'Invalid compute duration or HBM work for {op.name}')
    return duration, hbm


def _messages(op, width, gates, tasks, local):
    """Append one send per nonempty chunk. Forward only the matching chunk."""
    ranks = op.ranks
    n = len(ranks)

    def emit(src, dst, amount, step, chunk, prior=(), channel=0):
        eid = len(tasks)
        tasks.append(Task('send', op.name, src, (gates[src], gates[dst], *prior),
                          dst=dst, payload_bytes=amount, sl=op.sl, chunk=chunk, round=step, channel=channel))
        local[src].append(eid)
        local[dst].append(eid)
        return eid

    if op.kind == 'alltoallv':
        for i, row in enumerate(op.matrix_bytes):
            for j, size in enumerate(row):
                if i != j:  # Local diagonal requires no fabric traffic.
                    for chunk, offset in enumerate(range(0, size, width)):
                        emit(ranks[i], ranks[j], min(width, size - offset), 0, chunk)
        return

    # AllReduce runs ReduceScatter followed by AllGather without a global barrier.
    # The same local send and receive dependencies cross the phase boundary.
    rounds = (n - 1) * (2 if op.kind == 'allreduce' else 1)
    for channel, ranks, amount in op.channels():
        for chunk, offset in enumerate(range(0, amount, width)):
            size = min(width, amount - offset)
            previous = []
            for step in range(rounds):
                current = []
                for i, src in enumerate(ranks):
                    prior = (previous[i - 1], previous[i]) if previous else ()
                    current.append(emit(src, ranks[(i + 1) % n], size, step, chunk, prior, channel))
                previous = current


def compile_graph(spec: GraphSpec, case: dict, *, estimator=None, kernel_rows=None) -> list[Task]:
    """Compile only listed participants. The parent fleet is never enumerated."""
    # Sweep callers may have used model_copy(update=...), bypassing Pydantic's
    # validators. Recheck the budget before expanding even the first shard.
    spec = GraphSpec.model_validate(spec.model_dump(include=set(GraphSpec.model_fields)))
    tasks = []
    done = {}
    streams = {}
    for op in spec.operations:
        if max(op.ranks) >= case['cards']:
            raise ValueError(f'Rank outside the {case["cards"]}-card fleet in {op.name}')
        gates = {}
        local = {r: [] for r in op.ranks}
        for rank in op.ranks:
            stream_dep = streams.get((rank, op.stream))
            deps = [done[name, rank] for name in op.after]
            if stream_dep is not None and stream_dep not in deps:
                deps.append(stream_dep)
            gates[rank] = len(tasks)
            tasks.append(Task('gate', op.name, rank, tuple(deps),
                              ready_s=op.ready_us.get(rank, 0.) * 1e-6, stream_dep=stream_dep))
        if op.kind == 'barrier':
            join = len(tasks)
            tasks.append(Task('sync', op.name, op.ranks[0], tuple(gates.values())))
            for rank in op.ranks:
                local[rank].append(join)
        elif op.kind == 'compute':
            if op.kernel is not None:
                if estimator is None:
                    raise ValueError('Kernel operations require a KernelEstimator')
                row = estimator.evaluate(op.kernel)
                if kernel_rows is not None:
                    kernel_rows[op.name] = row
                duration, hbm = row['service_s'], row['hbm_bytes']
            else:
                duration, hbm = _compute(op, case)
            for rank in op.ranks:
                local[rank].append(len(tasks))
                tasks.append(Task('compute', op.name, rank, (gates[rank],), duration_s=duration, hbm_bytes=hbm))
        else:
            _messages(op, spec.chunk_bytes, gates, tasks, local)
        for rank in op.ranks:
            done[op.name, rank] = streams[rank, op.stream] = len(tasks)
            tasks.append(Task('done', op.name, rank, tuple(local[rank]) or (gates[rank],)))
    return tasks
