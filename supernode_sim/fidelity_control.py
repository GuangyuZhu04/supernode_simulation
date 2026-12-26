"""Uncalibrated descriptor expansion for collective calls.

The scheduler holds the issuing stream, but the rank-local command processor
does not reserve data ports or HBM. Control descriptors are not payload bytes.
"""

from __future__ import annotations

from math import ceil, fsum, isfinite
from typing import Literal

from pydantic import Field, model_validator

from .config import Spec
from .fidelity_kernels import Count, Label, Nonnegative, Rate


class CommandRule(Spec):
    # An empty selector means all external calls. Payload is the *endpoint*
    # bucket in bytes, including both phases of an AR.
    ops: list[Label] = Field(default_factory=list)
    kinds: list[Literal['allreduce', 'allgather', 'reducescatter', 'broadcast', 'alltoallv', 'p2p']] = (
        Field(default_factory=list)
    )
    min_bytes: Nonnegative = 0
    max_bytes: Count | None = None
    per_call: Nonnegative = 0
    per_round: Nonnegative = 0
    per_peer_batch: Nonnegative = 0
    peers_per_batch: Count = 1

    @model_validator(mode='after')
    def validate_rule(self):
        if self.max_bytes is not None and self.max_bytes < self.min_bytes:
            raise ValueError('Empty endpoint payload range')
        if not (self.per_call or self.per_round or self.per_peer_batch):
            raise ValueError('Empty control rule')
        if len(set(self.ops)) != len(self.ops) or len(set(self.kinds)) != len(self.kinds):
            raise ValueError('Duplicate control selector')
        return self

    def matches(self, job, size):
        return (
            (not self.ops or job['op'] in self.ops)
            and (not self.kinds or job['collective'] in self.kinds)
            and size >= self.min_bytes
            and (self.max_bytes is None or size <= self.max_bytes)
        )


class ControlPlan(Spec):
    clock_hz: Rate
    cycles_per_command: Count
    engines: Count = Field(default=1, le=128)
    rules: list[CommandRule] = Field(min_length=1)


def control_jobs(plan, jobs, level):
    """One batch per bucket after participant arrival. No aggregate cost at L0."""
    found = set()
    for j in jobs:
        if j['kind'] != 'hccl':
            continue
        size = fsum(leg['size'] for leg in j['legs'])
        matched = [i for i, rule in enumerate(plan.rules) if rule.matches(j, size)]
        if len(matched) > 1:
            raise ValueError(f'Overlapping command rules on {j["op"]} bucket {j["bucket"]}')
        if not matched:
            continue
        (index,) = matched
        found.add(index)
        if not level:
            continue
        rule = plan.rules[index]
        batches = ceil((len(j['ranks']) - 1) / rule.peers_per_batch)
        commands = rule.per_call + rule.per_round * j['rounds'] + rule.per_peer_batch * batches
        duration = commands * plan.cycles_per_command / plan.clock_hz
        if not isfinite(duration) or duration <= 0:
            raise ValueError('Invalid command work')
        j.update(command_rule=index, commands=commands, control_s=duration, engines=plan.engines)
    if len(found) < len(plan.rules):
        raise ValueError(f'Unused command rules: {sorted(set(range(len(plan.rules))) - found)}')
