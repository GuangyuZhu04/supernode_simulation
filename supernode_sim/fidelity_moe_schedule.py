"""Structural dispatch for fused, chunked expert kernels.

One shared-expert admission represents the fused invocation. Its other
nodes are device work. Keep the graph's data dependencies and allow the
first activation exchange to overlap the shared expert.
"""
from __future__ import annotations

from collections import defaultdict
from math import fsum, isfinite

from pydantic import Field, model_validator

from .config import Spec
from .fidelity_kernels import Label


class MoeDispatch(Spec):
    """One invocation per iteration, phase and layer of the selected graph."""

    entry_op: Label
    routed_ops: list[Label] = Field(min_length=1)

    @model_validator(mode='after')
    def validate_names(self):
        if self.entry_op in self.routed_ops or len(set(self.routed_ops)) != len(self.routed_ops):
            raise ValueError('Expected distinct entry and routed expert operations')
        return self


def attach_dispatch(compiler, jobs):
    """Give each EP bucket and each routed block one ready-time descriptor.

    The existing rank-local controller owns these commands. Its engines,
    clock and cycles per descriptor are shared with the post-arrival
    communication controller. The command does not consume link bandwidth.
    """
    schedule = compiler.schedule
    cfg, control = schedule.moe_dispatch, schedule.control
    if compiler.study.ascend is None:
        raise ValueError('Fused MoE dispatch needs an Ascend vector profile')
    if not schedule.board or not control:
        raise ValueError('Fused MoE dispatch requires board and control plans')
    if schedule.host and cfg.entry_op in schedule.host.skip_ops:
        raise ValueError('Cannot skip the fused MoE entry submission')
    descriptor = control.cycles_per_command / control.clock_hz
    if not isfinite(descriptor) or descriptor <= 0:
        raise ValueError('Invalid MoE command service')
    routed = set(cfg.routed_ops)
    seen = set()
    groups = defaultdict(list)
    for j in jobs:
        if j['op'] == cfg.entry_op or j['op'] in routed:
            if j['kind'] != 'compute':
                raise ValueError('MoE expert operations must be computation nodes')
            seen.add(j['op'])
        elif j['kind'] != 'ep':
            continue
        else:
            board = schedule.board
            if board.operations.get(j['op'], board.ep).path != 'mte':
                raise ValueError('AIV exchange requires the MTE path for fused EP operations')
        groups[j.get('iteration'), j['phase'], j['layer']].append(j)
    if seen != routed | {cfg.entry_op}:
        raise ValueError('Unknown MoE dispatch operation')
    for key, local in groups.items():
        entries = [j for j in local if j['op'] == cfg.entry_op]
        if (len(entries) != 1 or not any(j['kind'] == 'ep' for j in local)
                or not any(j['op'] in routed for j in local)):
            raise ValueError(f'Expected a single MoE entry, routed work and EP exchange at {key}')
        entry = entries[0]
        for j in local:
            if j is entry:
                continue
            # A start signal keeps host and queue backpressure on the parent,
            # without serializing the first dispatch after shared computation.
            edges = j.get('signals', ())
            if entry['id'] not in j['deps'] and not any(src == entry['id'] for src, _, _ in edges):
                j.setdefault('signals', []).append((entry['id'], 'start', 0.0))
            j['moe_subtask'] = True
            if compiler.level:
                j.update(commands=1, engines=control.engines, control_s=descriptor)


def aiv_exchange_work(study, read, write):
    """Full-chip seconds of AIV UB access, concurrent with the MTE transfer.

    Read the packed payload once on send and write it once on receipt.
    Directional UB ports can work at the same time. Vertex arithmetic and
    scatter indexing remain on the original compute nodes.
    """
    vector = study.ascend.vector
    if vector.path == 'simt':
        rd, wr = vector.simt_read_bytes_per_cycle, vector.simt_write_bytes_per_cycle
    else:
        rd, wr = vector.simd_read_bytes_per_cycle, vector.simd_write_bytes_per_cycle
    cores = study.compute.active_cores * vector.aiv_per_core
    return max(read / rd, write / wr) / (cores * study.compute.clock_hz)


def dispatch_summary(events):
    """Primary rank descriptor service and queue time, not additive step costs."""
    tasks = [e for e in events if e.get('moe_subtask')]
    exchanges = sum(e['kind'] == 'ep' for e in tasks)
    return dict(
        ep_blocks=exchanges,
        routed_blocks=len(tasks) - exchanges,
        commands=sum(e['commands'] for e in tasks),
        control_sum_s=fsum(e['control_s'] for e in tasks),
        control_queue_sum_s=fsum(e['control_queue_s'] for e in tasks),
    )
