"""Optional fixed-frequency L4 accounting. No per-rank, step or thermal timestep loop."""
from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import Field, StrictStr

from .config import Source, Spec


_Cost = Annotated[float, Field(ge=0, strict=True)]
_Temperature = Annotated[float, Field(ge=-273.15, strict=True)]


class EnergySource(Source):
    status: Literal['assumed', 'public', 'user', 'measured'] = Field(...)
    description: StrictStr = Field(pattern=r'\S')


class ThermalSpec(Spec):
    """One thermal node per representative board at its mean step power."""
    ambient_c: _Temperature
    initial_c: _Temperature
    resistance_k_per_w: float = Field(gt=0, strict=True)
    capacitance_j_per_k: float = Field(gt=0, strict=True)
    threshold_c: _Temperature | None = None


class EnergySpec(Spec):
    """Incremental costs above board baseline. External fabric is billed per byte-hop."""
    source: EnergySource
    fp8_pj_per_flop: _Cost
    bf16_pj_per_flop: _Cost | None = None
    fp32_pj_per_flop: _Cost | None = None
    vector_pj_per_op: _Cost | None = None
    adam_pj_per_flop: _Cost
    hbm_pj_per_byte: _Cost
    fabric_pj_per_byte_hop: _Cost
    static_board_w: _Cost
    thermal: ThermalSpec | None = None


def _temperature(spec: ThermalSpec, seconds, watts):
    tau = spec.resistance_k_per_w * spec.capacitance_j_per_k
    steady = spec.ambient_c + watts * spec.resistance_k_per_w
    if tau <= 0 or not math.isfinite(tau) or not math.isfinite(steady):
        raise ValueError('Invalid thermal time constant or steady-state temperature')
    end = spec.initial_c + (steady - spec.initial_c) * -math.expm1(-seconds / tau)
    limit = spec.threshold_c
    return dict(time_constant_s=tau, steady_state_c=steady, end_of_step_c=end, threshold_c=limit,
                threshold_reached=None if limit is None else max(spec.initial_c, end) >= limit,
                steady_state_above_threshold=None if limit is None else steady > limit)


def project_energy(spec: EnergySpec, case: dict) -> dict:
    """Project total step energy from one balanced card's physical work ledger."""
    if case['status'] != 'feasible' or case['level'] != 'L4':
        raise ValueError('Energy projection requires a feasible L4 case')
    seconds, cards = case['step_time_s'], case['cards']
    tokens = case['workload']['effective_tokens']
    if not all(math.isfinite(v) and v > 0 for v in (seconds, cards, tokens)):
        raise ValueError('Energy projection requires positive step time, cards and effective tokens')
    work, probes = case['operator_work_per_rank'], case['compute_probes']
    if 'kernel_details' not in case and set(probes) != set(work) - {'adam'}:
        raise ValueError('Expected a compute probe for each FP8 operator')
    # equivalent_calls scales each family, including forward replay. Count
    # padded executed operations once, not the MFU numerator in addition.
    fp8 = sum(p['executed_flops'] * p['equivalent_calls'] for p in probes.values())
    bf16 = fp32 = vector = 0.
    if 'kernel_details' in case:
        fp8 = 0.
        for row in case['kernel_details']:
            calls = row['calls']
            ops = row.get('executed_flops',row['flops']) * calls
            promoted = row.get('promoted_bf16_flops', 0) * calls
            bf16 += promoted
            ops -= promoted
            if row['auxiliary'] or row['kind']=='norm':
                vector += ops
            elif row['dtype']=='bf16':
                bf16 += ops
            elif row['dtype']=='fp32':
                fp32 += ops
            else:
                fp8 += ops
            vector += row.get('vector_ops',0) * calls
    parts = dict(fp8=fp8 * spec.fp8_pj_per_flop * 1e-12,
                 adam=work['adam']['flops'] * spec.adam_pj_per_flop * 1e-12,
                 hbm=case['hbm_access_bytes'] * spec.hbm_pj_per_byte * 1e-12,
                 static_board=seconds * spec.static_board_w)
    if bf16:
        if spec.bf16_pj_per_flop is None:
            raise ValueError('Detailed BF16 energy requires bf16_pj_per_flop')
        parts['bf16'] = bf16 * spec.bf16_pj_per_flop * 1e-12
    if fp32:
        if spec.fp32_pj_per_flop is None:
            raise ValueError('Detailed FP32 energy requires fp32_pj_per_flop')
        parts['fp32'] = fp32 * spec.fp32_pj_per_flop * 1e-12
    if vector and spec.vector_pj_per_op is not None:
        parts['vector'] = vector * spec.vector_pj_per_op * 1e-12
    board = sum(parts.values())
    fabric = case['projected_wire_bytes'] * spec.fabric_pj_per_byte_hop * 1e-12
    total = cards * (board + fabric)
    if not all(math.isfinite(v) and v >= 0 for v in (*parts.values(), fabric, total, total / seconds)):
        raise ValueError('Invalid energy or power projection')
    watts = board / seconds
    return dict(components_j_per_card=parts, board_power_w=watts, board_energy_j_per_card=board,
                fabric_energy_j_per_card=fabric, cluster_energy_j_per_step=total,
                cluster_power_w=total / seconds, joules_per_token=total / tokens,
                thermal=_temperature(spec.thermal, seconds, watts) if spec.thermal else None,
                source=spec.source.model_dump(exclude_none=True),
                scope=('Vector arithmetic energy not supplied. ' if vector and spec.vector_pj_per_op is None else '') +
                      'Fixed clock. Board baseline plus modeled arithmetic, Adam and operator HBM. External fabric '
                      'byte-hops contribute to cluster energy only. No cooling or DVFS feedback.')
