"""Opt-in Ascend v100 references and scoped CA evidence for balanced MoE training."""
from __future__ import annotations

from math import isclose
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StrictInt, StrictStr, model_validator

from .config import Spec, read_data, validate_calibration_context, validate_json_metadata
from .fidelity_vector import AscendVector
from .npu_sim import NpuSimManifest, REFERENCE_REVISION, _validate_implementation, verify_capture


_Label = Annotated[StrictStr, Field(pattern=r'\S')]
_Rate = Annotated[float, Field(gt=0, strict=True)]

# BiProf v100 assumptions, not a product SKU. The MTE1 rate assumes
# serialized L0A/B transfers. See the skill's npusim-v100.md for units.
COMPUTE_DEFAULTS = dict(clock_hz=1.65e9, active_cores=32, mte2_bytes_per_cycle=128,
                        mte1_bytes_per_cycle=256, fixpipe_bytes_per_cycle=128,
                        l1_bytes=524288, l0a_bytes=65536, l0b_bytes=65536, l0c_bytes=262144,
                        line_bytes=128, l2_Bps=5.3 * 1024 * 1e9)


class CaptureFiles(Spec):
    summary: _Label
    manifest: _Label
    kernel_db: _Label | None = None


class FidelityKernel(Spec):
    """One implemented GEMM within one of the four equal-work training passes."""
    model: _Label
    family: Literal['dense_and_shared', 'causal_attention', 'routed_experts']
    phase: Literal['forward', 'recompute', 'dgrad', 'wgrad']
    calls_per_rank: StrictInt = Field(gt=0)
    implementation: dict
    policy: Literal['calibrate', 'validate'] = 'calibrate'
    capture: CaptureFiles | None = None


class AscendSpec(Spec):
    profile: Literal['npusim_v100']
    hardware_name: _Label = 'NPUSim-v100-reference-assumptions'
    fp8_peak_flops: _Rate = 864e12
    fp32_peak_flops: _Rate = 26e12
    out_Bps: _Rate = 1.6 * 1024 * 1e9
    cube_ops_per_cycle: _Rate = 16384
    mte3_bytes_per_cycle: _Rate = 128
    vector: AscendVector = Field(default_factory=AscendVector)
    matrix_issue_interval_cycles: StrictInt = Field(default=1, ge=1)
    sync_cycles_per_wave: StrictInt = Field(default=0, ge=0)
    tail_fraction: float = Field(default=0., ge=0, strict=True)
    calibration_context: dict[str, StrictStr] = Field(default_factory=dict)
    kernels: list[FidelityKernel] = Field(default_factory=list)

    @model_validator(mode='after')
    def check_scope(self):
        if self.kernels or self.calibration_context:
            validate_calibration_context(self.calibration_context, require_complete=True)
            if self.calibration_context['timer_boundary'] != 'device_only':
                raise ValueError('Ascend CA requires device_only timing')
        if len({(k.model, k.family, k.phase) for k in self.kernels}) != len(self.kernels):
            raise ValueError('Duplicate Ascend target for the same model, family and phase')
        return self


def resolve_rates(study):
    """Limit effective service by participating AICs, keep the installed peak for MFU."""
    hw = study.hardware
    rates = study.assumptions.model_copy(update=hw.calibrated_efficiencies)
    chip = study.ascend
    if chip is None:
        return hw, rates, None
    compute = study.compute
    rated = min(hw.fp8_flops, chip.fp8_peak_flops)
    active = min(rated, compute.active_cores * compute.clock_hz * chip.cube_ops_per_cycle)
    hw = hw.model_copy(update=dict(fp8_flops=rated, hbm_Bps=min(hw.hbm_Bps, chip.out_Bps)))
    rates = rates.model_copy(update=dict(
        compute_efficiency=rates.compute_efficiency * (active / rated),
        fp32_to_fp8_peak=min(rates.fp32_to_fp8_peak, chip.fp32_peak_flops / rated)))
    metadata = dict(profile=chip.profile, hardware_name=chip.hardware_name, evidence_kind='assumed',
                    reference_revision=REFERENCE_REVISION, clock_hz=compute.clock_hz,
                    active_aic=compute.active_cores, mfu_peak_flops=rated, active_peak_flops=active,
                    effective_fp8_flops=rated * rates.compute_efficiency,
                    effective_fp32_flops=rated * rates.compute_efficiency * rates.fp32_to_fp8_peak,
                    effective_hbm_Bps=hw.hbm_Bps * rates.hbm_efficiency)
    return hw, rates, metadata


def representative_shapes(study, model):
    local = study.local_sequence_length
    panels = min(local, study.schedule.attention_tiles)
    batches = (model.experts // study.ep) * min(local, study.schedule.moe_chunks)
    return {
        'dense_and_shared': (local, model.hidden, model.hidden),
        'causal_attention': ((local + panels - 1) // panels, study.sequence_length, model.head_dim),
        'routed_experts': ((local * model.top_k + batches - 1) // batches, model.intermediate, model.hidden),
    }


def fidelity_target(study, kernel):
    """Resolve the expected implementation independently of the report manifest."""
    if kernel.model not in study.models:
        raise ValueError(f'Unknown Ascend model {kernel.model}')
    model = study.models[kernel.model]
    m, n, k = representative_shapes(study, model)[kernel.family]
    if kernel.phase == 'dgrad':
        n, k = k, n
    elif kernel.phase == 'wgrad':
        m, k = k, m
    impl = kernel.implementation
    validate_json_metadata(impl)
    _validate_implementation(impl)
    op = impl['op_type'].lower().replace('_', '')
    if not ('gemm' in op or 'matmul' in op) or impl.get('split_k', 1) != 1:
        raise ValueError('Ascend fidelity supports a local MatMul/GEMM without split-K')
    for direction, shapes in [('inputs', [[m, k], [k, n]]), ('outputs', [[m, n]])]:
        if len(impl[direction]) != len(shapes) or any(
                tensor['shape'] != shape or tensor['dtype'] != 'fp8'
                for tensor, shape in zip(impl[direction], shapes)):
            raise ValueError(f'Ascend {kernel.family} {kernel.phase} expects packed FP8 {direction} {shapes}')
    spec = study.compute
    vector = study.ascend.vector
    return dict(scope='training_fidelity_gemm_v1', model=kernel.model, family=kernel.family,
                phase=kernel.phase, model_shape=model.model_dump(exclude={'reported_total', 'reported_active'}),
                sequence_length=study.sequence_length, local_sequence_length=study.local_sequence_length,
                ep=study.ep, attention_tiles=study.schedule.attention_tiles, moe_chunks=study.schedule.moe_chunks,
                matmul=dict(m=m, n=n, k=k), dtype='fp8', flops=2*m*n*k,
                tile=dict(m=spec.tile_m, n=spec.tile_n, k=spec.tile_k), buffers=spec.input_buffers,
                vector=dict(path=vector.path, access=vector.access, aiv_per_core=vector.aiv_per_core,
                            indexed_stride_bytes=vector.indexed_stride_bytes, ub_stride_bytes=spec.ub_stride_bytes),
                active_aic=spec.active_cores, clock_hz=spec.clock_hz, implementation=impl)


def load_captures(study, base: Path) -> list[dict]:
    """Verify once per study. A report cannot silently calibrate a different phase."""
    chip = study.ascend
    records = []
    for kernel in chip.kernels:
        target = fidelity_target(study, kernel)
        files = kernel.capture
        if files is None:
            raise ValueError('Ascend kernel needs capture files to run. Use --list-npusim-targets to prepare them')
        manifest = NpuSimManifest.model_validate(read_data(base / files.manifest))
        if manifest.startup_s:
            raise ValueError('Training fidelity accepts only device windows without host startup')
        report = verify_capture(manifest, base / files.summary,
                                kernel_db=base / files.kernel_db if files.kernel_db else None,
                                hardware_name=chip.hardware_name, context=chip.calibration_context,
                                target=target, implementation=kernel.implementation)
        if not isclose(report['frequency_ghz'] * 1e9, target['clock_hz'], rel_tol=1e-9):
            raise ValueError('CA frequency differs from the modeled clock_hz')
        _, _, rates = resolve_rates(study)
        shape, tile = target['matmul'], target['tile']
        # One output tile has one AIC owner. Neither blockDim nor ai_core_active
        # is a count of distinct matrix engines in a mixed AIC/AIV kernel.
        tiles = ((shape['m'] + tile['m'] - 1) // tile['m']) * ((shape['n'] + tile['n'] - 1) // tile['n'])
        aics = min(target['active_aic'], tiles)
        if 'kernel_db' in report:
            aics = min(aics, sum('AIC' in core['subcores'] for core in report['kernel_db']['cores']))
        peak = min(rates['active_peak_flops'], aics * target['clock_hz'] * chip.cube_ops_per_cycle)
        if report['duration_s'] * peak < target['flops'] * (1 - 1e-9):
            raise ValueError('CA window violates the physical FP8 compute bound')
        report['physical_bound'] = dict(max_aics=aics, peak_flops=peak, min_duration_s=target['flops']/peak)
        records.append(report)
    return records


def apply_captures(study, name, work, services, baseline, probes, bandwidth, probe_for_shape):
    """Replace only declared per-rank work, before computing collective overlap."""
    rows, covered = [], {}
    for kernel, report in zip(study.ascend.kernels, study._captures, strict=True):
        if kernel.model != name:
            continue
        key = kernel.family
        # Each GEMM contributes 2 MNK per pass. The step ledger has four
        # forward-equivalent passes including replay and two gradients.
        share = report['target']['flops'] * kernel.calls_per_rank / work[key]['flops']
        if share > .25 + 1e-12:
            raise ValueError(f'{key} calls_per_rank exceeds the {kernel.phase} FLOP budget')
        proxy = services[key] * share / kernel.calls_per_rank
        probe = probes.get(key)
        shape = report['target']['matmul']
        extra = probe is not None and probe['shape'] != shape
        if extra:
            # Gradient shapes permute the GEMM axes. A phase-specific replay
            # is diagnostic only and does not allocate the family's work twice.
            probe = probe_for_shape(**shape)
        predicted = probe['service_s'] if probe else proxy
        measured = report['duration_s']
        row = dict(family=key, phase=kernel.phase, policy=kernel.policy, calls_per_rank=kernel.calls_per_rank,
                   work_fraction=share, family_proxy_s_per_call=proxy, matmul=shape.copy(),
                   projected_s_per_call=predicted, ca_s_per_call=measured,
                   relative_to_ca=predicted/measured - 1, evidence_kind=report['evidence_kind'],
                   summary_sha256=report['provenance']['summary_sha256'])
        if extra:
            row['diagnostic_expansion'] = {k: probe[k] for k in
                                           ('sampled_tiles', 'sampled_accesses', 'sampled_instructions')}
        queues = report['chip_diagnostics']['pipeline_activity']
        if probe and any(q.get('sample_count_differs_from_db') for q in queues.values()):
            row['pipeline_comparison_skipped'] = 'Report sample count differs from DB core count'
        elif probe:
            modeled = probe['stage_diagnostics']['pipe_utilization']['pipeline_util_summary']
            sampled = report['diagnostics'].get('pipe_utilization', {}).get('pipeline_util_summary', {})
            row['pipeline_mean_delta'] = {p: modeled[p]['mean'] - float(sampled[p]['mean'])
                                          for p in modeled if p in sampled and 'mean' in sampled[p]}
            overlap = report['diagnostics'].get('pipeline_overlap')
            if isinstance(overlap, dict):
                row['pipeline_overlap_delta'] = {
                    p: fraction - overlap[p]
                    for p, fraction in probe['stage_diagnostics']['pipeline_overlap'].items()
                    if type(overlap.get(p)) in (int, float) and 0 <= overlap[p] <= 1}
        rows.append(row)
        if kernel.policy == 'calibrate':
            group = covered.setdefault(key, dict(fraction=0., ca_s=0., uncalibrated_s=services[key]))
            group['fraction'] += share
            group['ca_s'] += measured * kernel.calls_per_rank
    for key, group in covered.items():
        blended = group['uncalibrated_s'] * (1 - group['fraction']) + group['ca_s']
        # Preserve the L0 effective compute constraint and external HBM demand.
        services[key] = max(baseline[key], work[key]['hbm_bytes']/bandwidth, blended)
        group.update(blended_s=blended, applied_s=services[key])
    return dict(comparisons=rows, calibrated_families=covered,
                ca_calibrations=sum(r['policy'] == 'calibrate' for r in rows),
                ca_validations=sum(r['policy'] == 'validate' for r in rows),
                ca_service_delta_s=sum(g['applied_s'] - g['uncalibrated_s'] for g in covered.values()))
