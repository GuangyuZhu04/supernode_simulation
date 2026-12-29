"""Two-stage native training search: bounded layout screen, then full-step replay."""
from __future__ import annotations

import copy
import itertools
from collections import Counter
from typing import Annotated, Literal

from pydantic import Field, StrictBool, model_validator

from .analysis import run
from .config import Config, Spec
from .feedback import PositiveInt, _configured_pairs, _independent_meshes
from .parallel import ordered_map
from .shortlist import estimate_candidate, include_audit, screen_audit, shortlist
from .training_schedule import prefetch_depth


Degrees = Annotated[list[PositiveInt], Field(min_length=1)]
Flags = Annotated[list[StrictBool], Field(min_length=1)]


class TrainingFeedbackSpec(Spec):
    top_k: PositiveInt
    screening: Literal['roofline', 'graph'] = 'roofline'
    max_candidates: PositiveInt | None = None
    objective: Literal['step_time_s', 'mfu', 'effective_mfu'] = 'step_time_s'
    layout_search: Literal['configured', 'independent'] = 'configured'
    tp_sizes: Degrees | None = None
    ep_sizes: Degrees | None = None
    cp_sizes: Degrees | None = None
    expert_tp_sizes: Degrees | None = None
    dp_sizes: Degrees | None = None
    pp_sizes: Degrees | None = None
    fsdp_sizes: Degrees | None = None
    dense_fsdp_sizes: Degrees | None = None
    expert_fsdp_sizes: Degrees | None = None
    prefetch_layers: list[Annotated[int, Field(strict=True, ge=0)]] | None = Field(default=None, min_length=1)
    overlap_gradient_sync: Flags | None = None
    reshard_after_forward: Flags | None = None
    activation_checkpointing: Flags | None = None
    include_baseline: StrictBool = True
    diverse: StrictBool = True
    audit: StrictBool = False

    @model_validator(mode='after')
    def axes(self):
        if self.layout_search != 'independent' and (self.cp_sizes or self.expert_tp_sizes):
            raise ValueError("cp_sizes and expert_tp_sizes require layout_search='independent'")
        if self.fsdp_sizes and (self.dense_fsdp_sizes or self.expert_fsdp_sizes):
            raise ValueError('Choose scalar fsdp_sizes or separate dense/expert FSDP degrees')
        for key in type(self).model_fields:
            values = getattr(self, key)
            if isinstance(values, list):
                setattr(self, key, sorted(set(values)))
        return self


def _base_parameters(config):
    e = config.execution
    return dict(tp=e.tp, ep=e.ep, cp=e.cp, expert_tp=e.expert_tp,
                attention_dp=e.attention_dp, expert_dp=e.expert_dp,
                dp=e.dp, pp=e.pp, fsdp=e.fsdp, prefetch_layers=prefetch_depth(e.model_dump()),
                overlap_gradient_sync=e.overlap_gradient_sync, reshard_after_forward=e.reshard_after_forward,
                activation_checkpointing=e.features.activation_checkpointing,
                dense_degree=e.fsdp_domain.dense_degree if e.fsdp_domain else None,
                expert_degree=e.fsdp_domain.expert_degree if e.fsdp_domain else None)


def _parameters(config, search, base):
    settings = {'fsdp': search.fsdp_sizes, 'dense_degree': search.dense_fsdp_sizes,
                'expert_degree': search.expert_fsdp_sizes, 'prefetch_layers': search.prefetch_layers,
                'overlap_gradient_sync': search.overlap_gradient_sync,
                'reshard_after_forward': search.reshard_after_forward,
                'activation_checkpointing': search.activation_checkpointing}
    axes = [values or [base[key]] for key, values in settings.items()]
    for dp, pp in itertools.product(search.dp_sizes or [base['dp']], search.pp_sizes or [base['pp']]):
        width = max(1, config.hardware.npu_count // (dp * pp))
        if search.layout_search == 'independent':
            meshes = _independent_meshes(config, search, width)
        else:
            meshes = (dict(tp=tp, ep=ep) for tp, ep in _configured_pairs(config, search, width))
        for mesh in meshes:
            for options in itertools.product(*axes):
                yield {**base, **mesh, 'pp': pp, 'dp': dp, **dict(zip(settings, options))}


def _config(base, params, global_batch):
    data = copy.deepcopy(base)
    x = data['execution']
    per_micro = params['dp'] * data['workload']['batch_size']
    if global_batch % per_micro:
        raise ValueError('Global batch must be divisible by microbatch × DP')
    data['workload']['gradient_accumulation'] = global_batch // per_micro
    for key, value in params.items():
        if key == 'activation_checkpointing':
            x['features'][key] = value
        elif key in ('dense_degree', 'expert_degree'):
            if value is not None:
                x.setdefault('fsdp_domain', {})[key] = value
        elif key == 'prefetch_layers' and value == prefetch_depth(x):
            continue
        else:
            x[key] = value
    config = Config.model_validate(data)
    task = config.workload.training
    campaign = task and task.pretrain and task.pretrain.reliability
    if campaign and any(getattr(a, 'expert_replay', False) for a in campaign.policy.actions.values()):
        from .expert_snapshots import validate_expert_replay
        from .rank_layout import configured_groups
        meta = configured_groups(config.execution.model_dump(), config.hardware.npu_count)
        validate_expert_replay(config, meta.get('parallel_groups', {}), meta.get('fsdp_domains', {}), 1)
    return config


def _verify(arguments):
    base, params, global_batch, identifier, objective = arguments
    row = dict(id=identifier, diagnostics=[], metrics={})
    try:
        config = _config(base, params, global_batch)
        result = run(config, 'simulate', full_detail=False)
        sim = result['simulation']
        row.update(status=result['status'], diagnostics=sim['diagnostics'], slo=result['slo'],
                   memory_peaks_bytes=sim['memory_peaks_bytes'])
        if sim['status'] != 'feasible':
            return row
        m = result['metrics']
        accounting = m['training_accounting']
        mfu = accounting['model_mfu']
        cases = result.get('training_reliability', {}).get('cases')
        recovery = cases[0]['summary'] if cases else None
        fraction = recovery['effective_training_fraction_p50'] if recovery else None
        groups = result['training_summary']['groups']
        rank_time = {r['name']: r['value'] for r in groups['rank_time']['segments']}
        row['metrics'] = dict(
            step_time_s=m['step_time_s'], first_step_time_s=m['first_step_time_s'],
            steady_step_time_s=m['steady_step_time_s'], training_tokens=m['training_tokens'],
            throughput_tokens_s=m['throughput_tokens_s'], mfu=mfu, recovery=recovery,
            effective_mfu=mfu * fraction if fraction is not None and mfu is not None else None,
            peak_hbm_bytes=m['training_hbm']['peak_bytes_per_npu_max'],
            training_communication=m['training_communication'], rank_time_s=rank_time,
            npu_flops_by_phase=accounting['npu_flops_by_phase'],
            model_forward_backward_flops=accounting['model_forward_backward_flops'],
            physical_bytes_by_domain=result['estimate']['communication']['physical_bytes_by_domain'])
        if row['metrics'][objective] is None:
            row.update(status='error', diagnostics=[f'{objective} unavailable in the simulation'])
        elif objective == 'effective_mfu' and recovery['unrecoverable'] == recovery['trials']:
            row.update(status='infeasible', diagnostics=['All fault trials are unrecoverable'])
    except (ValueError, KeyError) as exc:
        row.update(status='error', diagnostics=[str(exc)])
    return row


def training_feedback(config: Config, search: TrainingFeedbackSpec | dict, *, workers=1):
    """Search training layouts at constant physical hardware and global batch."""
    spec = search if isinstance(search, TrainingFeedbackSpec) else TrainingFeedbackSpec.model_validate(search)
    e, w = config.execution, config.workload
    if w.scenario != 'training':
        raise ValueError('Training feedback requires a training configuration')
    if spec.objective == 'effective_mfu' and not (w.training and w.training.pretrain and w.training.pretrain.reliability):
        raise ValueError('effective_mfu requires a pretrain.reliability campaign')
    if spec.layout_search == 'independent' and (
            config.model.architecture is None or 'MoE' not in config.model.architecture.ffn_by_layer):
        raise ValueError("layout_search='independent' requires structured MoE training")
    if e.fsdp_domain and spec.fsdp_sizes:
        raise ValueError('Use dense_fsdp_sizes and expert_fsdp_sizes for an explicit fsdp_domain')
    base = config.model_dump()
    base['calibration'] = None
    original = _base_parameters(config)
    batch = config.targets.training_global_batch_size or w.batch_size * w.gradient_accumulation * e.dp
    limit = spec.max_candidates or config.targets.max_candidates
    parameters = list(itertools.islice(_parameters(config, spec, original), limit + 1))
    if len(parameters) > limit:
        raise ValueError(f'Training search exceeds max_candidates={limit}')
    reference = None
    outside = False
    if spec.include_baseline:
        if original not in parameters:
            if len(parameters) == limit:
                raise ValueError(f'Grid plus the separate baseline exceeds max_candidates={limit}. '
                                 'Raise the limit or set include_baseline=false.')
            outside = True
            parameters.append(original)
        reference = parameters.index(original)
    rows = []
    for i, p in enumerate(parameters):
        row = dict(id=i, parameters=p, status='screened_out', metrics={}, diagnostics=[],
                   reference_only=outside and i == reference, selection=[])
        try:
            candidate = _config(base, p, batch)
        except ValueError as exc:
            row.update(status='invalid_config', diagnostics=[str(exc)])
            rows.append(row)
            continue
        try:
            row.update(estimate=estimate_candidate(candidate, spec.screening),
                       gradient_accumulation=candidate.workload.gradient_accumulation)
        except (ValueError, KeyError) as exc:
            row.update(status='error', diagnostics=[str(exc)])
        rows.append(row)
    chosen = shortlist([r for r in rows if not r['reference_only']], spec.top_k, training=True,
                       diverse=spec.diverse, baseline_id=reference)
    if outside and rows[reference].get('estimate'):
        rows[reference]['selection'] = ['baseline']
        chosen.add(reference)
    if spec.audit:
        include_audit(rows, chosen)
    jobs = ((base, rows[i]['parameters'], batch, i, spec.objective) for i in sorted(chosen))
    for verified in ordered_map(_verify, jobs, workers=workers, count=len(chosen)):
        rows[verified['id']].update(verified)

    def rank(row):
        metrics = row['metrics']
        score = metrics[spec.objective]
        return (score if spec.objective == 'step_time_s' else -score,
                metrics['step_time_s'], metrics['peak_hbm_bytes'], row['id'])

    feasible = sorted((r for r in rows if r['status'] == 'feasible' and not r['reference_only']), key=rank)
    for index, row in enumerate(feasible, 1):
        row['verified_rank'] = index
    best = None
    if feasible:
        best = dict(feasible[0], config=_config(base, feasible[0]['parameters'], batch).model_dump())
    counts = dict.fromkeys(('feasible', 'invalid_config', 'screened_out', 'slo_failed', 'infeasible', 'error'), 0)
    counts.update(Counter(r['status'] for r in rows))
    counts['total'] = len(rows)
    status = ('error' if counts['error'] else 'feasible' if best else
              'no_verified_candidate' if counts['screened_out'] else 'no_feasible_candidate')
    complete = not (counts['error'] or counts['screened_out'])
    return dict(mode='training-feedback', schema_version='1.0', status=status, objective=spec.objective,
                search_complete=complete, counts=counts,
                **({'audit': screen_audit(rows, spec.objective, complete)} if spec.audit else {}),
                baseline_id=reference, global_batch_size=batch, config=base, search_spec=spec.model_dump(exclude_none=True),
                best=best, candidates=rows)
