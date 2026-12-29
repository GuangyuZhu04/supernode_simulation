"""Bounded feedback search with optional shortlisting and event verification."""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
from collections import Counter
from collections.abc import Iterator
from typing import Annotated, Literal

from pydantic import Field, StrictBool, model_validator

from .analysis import evaluate_targets, run
from .config import Config, Spec
from .parallel import ordered_map
from .rank_layout import independent_groups
from .shortlist import estimate_candidate, include_audit, screen_audit, shortlist
from .streaming import run_streaming


PositiveInt = Annotated[int, Field(strict=True, gt=0)]


class FeedbackSpec(Spec):
    """Finite search axes; omitted workload axes use the baseline as a bound."""

    ttft_s: float | None = Field(default=None, gt=0)
    tpot_s: float | None = Field(default=None, gt=0)
    prefill_lengths: list[PositiveInt] | None = Field(default=None, min_length=1)
    decode_batch_sizes: list[PositiveInt] | None = Field(default=None, min_length=1)
    layout_search: Literal['configured', 'independent'] = 'configured'
    tp_sizes: list[PositiveInt] | None = Field(default=None, min_length=1)
    ep_sizes: list[PositiveInt] | None = Field(default=None, min_length=1)
    cp_sizes: list[PositiveInt] | None = Field(default=None, min_length=1)
    expert_tp_sizes: list[PositiveInt] | None = Field(default=None, min_length=1)
    sp_enabled: list[StrictBool] | None = Field(default=None, min_length=1)
    output_length: Annotated[int, Field(strict=True, ge=2)] | None = None
    max_candidates: PositiveInt | None = None
    top_k: PositiveInt | None = None
    screening: Literal['roofline', 'graph'] = 'roofline'
    diverse: StrictBool = True
    include_baseline: StrictBool = True
    audit: StrictBool = False
    engine: Literal['auto', 'simulate', 'streaming'] = 'auto'

    @model_validator(mode='before')
    @classmethod
    def tpop_alias(cls, value):
        if isinstance(value, dict) and 'tpop_s' in value:
            value = dict(value)
            alias = value.pop('tpop_s')
            if 'tpot_s' in value and value['tpot_s'] != alias:
                raise ValueError('tpop_s and tpot_s must agree when both are supplied')
            value['tpot_s'] = alias
        return value

    @model_validator(mode='after')
    def canonical_axes(self):
        if self.top_k is None and (self.screening != 'roofline' or self.audit or not self.include_baseline or not self.diverse):
            raise ValueError('Screening, baseline, diversity and audit options require top_k')
        if self.layout_search != 'independent' and (self.cp_sizes or self.expert_tp_sizes):
            raise ValueError("cp_sizes and expert_tp_sizes require layout_search='independent'")
        for name in ('prefill_lengths', 'decode_batch_sizes', 'tp_sizes', 'ep_sizes',
                     'cp_sizes', 'expert_tp_sizes', 'sp_enabled'):
            values = getattr(self, name)
            if values is not None:
                setattr(self, name, sorted(set(values)))
        return self


def _bounded_grid(limit: int) -> list[int]:
    """Powers of two plus the exact endpoint; never imply all integer lengths."""
    return sorted({limit, *(1 << exponent for exponent in range(limit.bit_length()))})


def _divisors(value: int) -> list[int]:
    small = [n for n in range(1, math.isqrt(value) + 1) if value % n == 0]
    return sorted({*small, *(value // n for n in small)})


def _configured_pairs(config: Config, search: FeedbackSpec, slots: int):
    if independent_groups(config.execution.model_dump()):
        attention = slots // config.execution.cp
        expert = slots // (config.execution.expert_tp or 1)
        return itertools.product(search.tp_sizes or _divisors(attention),
                                 search.ep_sizes or _divisors(math.gcd(expert, config.model.num_experts)))
    elif search.tp_sizes is None and search.ep_sizes is None:
        pairs = [(slots // ep, ep) for ep in _divisors(math.gcd(slots, config.model.num_experts))]
    elif search.ep_sizes is None:
        pairs = [(tp, slots // tp if slots % tp == 0 else 1) for tp in search.tp_sizes]
    elif search.tp_sizes is None:
        pairs = [(slots // ep if slots % ep == 0 else 1, ep) for ep in search.ep_sizes]
    else:
        return itertools.product(search.tp_sizes, search.ep_sizes)
    return sorted(pairs)


def _independent_meshes(config: Config, search: FeedbackSpec, slots: int) -> Iterator[dict]:
    """Share physical slots, deriving both replica counts afresh for each mesh."""
    def factors(degree, dimension):
        # Preserve an invalid explicit degree even when its partner is omitted.
        return _divisors(math.gcd(slots // degree, dimension)) if slots % degree == 0 else [1]

    def replicas(shards):
        return slots // shards if slots % shards == 0 else None

    cp_sizes = search.cp_sizes or [config.execution.cp]
    expert_tp_sizes = search.expert_tp_sizes or [config.execution.expert_tp or 1]
    for cp, expert_tp in itertools.product(cp_sizes, expert_tp_sizes):
        tp_sizes = search.tp_sizes or factors(cp, config.model.num_heads)
        ep_sizes = search.ep_sizes or factors(expert_tp, config.model.num_experts)
        for tp, ep in itertools.product(tp_sizes, ep_sizes):
            yield {'tp': tp, 'ep': ep, 'cp': cp, 'expert_tp': expert_tp,
                   'attention_dp': replicas(tp * cp), 'expert_dp': replicas(expert_tp * ep)}


def _layouts(config: Config, search: FeedbackSpec) -> Iterator[dict]:
    copies = 2 if config.execution.features.prefill_decode_disaggregation.enabled else 1
    slots = config.hardware.npu_count // (copies * config.execution.dp * config.execution.pp)
    if search.layout_search == 'independent':
        meshes = _independent_meshes(config, search, slots)
    else:
        meshes = ({'tp': tp, 'ep': ep} for tp, ep in _configured_pairs(config, search, slots))
    for mesh in meshes:
        tp = mesh['tp']
        sp_values = search.sp_enabled
        if sp_values is None:
            sp_values = [False, True] if (tp > 1 and config.model.architecture is not None
                                          and config.execution.pp == 1) else [False]
        for enabled in sp_values:
            yield {**mesh, 'sequence_parallel': enabled, 'sp': tp if enabled else 1}


def _candidate_config(base: dict, parameters: dict, output_length: int, targets: dict) -> Config:
    data = copy.deepcopy(base)
    axes = ('tp', 'ep', 'sequence_parallel', 'cp', 'expert_tp', 'attention_dp', 'expert_dp')
    data['execution'].update({key: parameters[key] for key in axes if key in parameters})
    data['workload'].update(input_length=parameters['prefill_length'],
                            batch_size=parameters['decode_batch_size'], output_length=output_length,
                            input_lengths=[], output_lengths=[])
    data['targets'].update(targets)
    return Config.model_validate(data)


def _decode_metrics(metrics: dict) -> dict:
    requests = metrics.get('requests', [])
    completions = [row['token_completion_s'] for row in requests]
    if not completions or any(len(times) < 2 for times in completions):
        raise ValueError('Decode throughput requires at least two completion times for every request')
    window = max(times[-1] for times in completions) - min(times[0] for times in completions)
    if not math.isfinite(window) or window <= 0:
        raise ValueError('Decode completion window must be finite and positive')
    tokens = sum(len(times) - 1 for times in completions)
    return {key: value for key, value in metrics.items() if key != 'requests'} | {
        'decode_tokens': tokens, 'decode_window_s': window,
        'decode_throughput_tokens_s': tokens / window,
    }


def _rank(row: dict) -> tuple:
    p, m = row['parameters'], row['metrics']
    # Stable, documented tie-breaking, independent of input axis ordering.
    return (-m['decode_throughput_tokens_s'], -p['prefill_length'], -p['decode_batch_size'],
            m['ttft_s'], m['tpot_s'], p['tp'], p['ep'], p['sequence_parallel'],
            p.get('cp', 1), p.get('expert_tp', 1))


def _frontier(rows: list[dict]) -> list[int]:
    """Find non-dominated (length, batch, throughput) triples in O(n log n)."""
    def point(row):
        return (row['parameters']['prefill_length'], row['parameters']['decode_batch_size'],
                row['metrics']['decode_throughput_tokens_s'])

    points = {point(row) for row in rows}
    batches = sorted({batch for _, batch, _ in points}, reverse=True)
    rank = {batch: i for i, batch in enumerate(batches, start=1)}
    tree = [-math.inf] * (len(batches) + 1)
    frontier = set()
    # A potential dominator always sorts first. Query the Fenwick prefix for
    # the best throughput among earlier points with at least this batch size.
    for values in sorted(points, reverse=True):
        _, batch, throughput = values
        i = rank[batch]
        best = -math.inf
        while i:
            best = max(best, tree[i])
            i -= i & -i
        if best >= throughput:
            continue
        frontier.add(values)
        i = rank[batch]
        while i < len(tree):
            tree[i] = max(tree[i], throughput)
            i += i & -i
    # Equal triples across layouts do not dominate each other. Keep all IDs
    # in the original recommendation order.
    return [row['id'] for row in rows if point(row) in frontier]


def _feedback_candidate(arguments, *, screening=False) -> dict:
    base, parameters, output_length, targets, engine, identifier = arguments
    row = {'id': identifier, 'parameters': parameters, 'engine': engine, 'metrics': {},
           'slo': {'specified': True, 'satisfied': False, 'checks': []},
           'memory_peaks_bytes': {}, 'diagnostics': []}
    try:
        candidate = _candidate_config(base, parameters, output_length, targets)
    except ValueError as exc:
        row.update(status='invalid_config', diagnostics=[str(exc)])
        return row
    try:
        if screening:
            row.update(status='screened_out', estimate=estimate_candidate(candidate, screening))
            return row
        simulated = (run_streaming(candidate, phase='all') if engine == 'streaming'
                     else run(candidate, 'simulate', full_detail=False))
        simulation = simulated.get('simulation', {})
        physical_status = simulation.get('status', simulated['status'])
        row['memory_peaks_bytes'] = simulation.get('memory_peaks_bytes', {})
        row['diagnostics'] = simulation.get('diagnostics', [])
        if physical_status in ('feasible', 'slo_failed'):
            row['metrics'] = _decode_metrics(simulated['metrics'])
            row['slo'] = evaluate_targets(candidate, row['metrics'], True)
            row['status'] = 'feasible' if row['slo']['satisfied'] else 'slo_failed'
        else:
            row['status'] = 'infeasible' if physical_status == 'infeasible' else 'error'
    except (ValueError, KeyError) as exc:
        row.update(status='error', diagnostics=[str(exc)])
    return row


def _screen(config, search, arguments, workers, limit):
    e, w = config.execution, config.workload
    grouped = independent_groups(e.model_dump())
    original_length = max(w.input_lengths)

    def matches_base(p):
        if (p['tp'], p['ep'], p['sequence_parallel']) != (e.tp, e.ep, e.sequence_parallel):
            return False
        if 'cp' not in p:
            return True
        return grouped and (p['cp'], p['expert_tp']) == (e.cp, e.expert_tp or 1)

    def distance(arg):
        p = arg[1]
        return (abs(p['prefill_length'] - original_length),
                abs(p['decode_batch_size'] - w.batch_size), arg[-1])

    reference = min((arg for arg in arguments if matches_base(arg[1])), key=distance, default=None)
    baseline = reference[-1] if reference and search.include_baseline else None
    outside = search.include_baseline and reference is None
    if outside:
        if len(arguments) == limit:
            raise ValueError(f'Grid plus the separate baseline exceeds max_candidates={limit}. '
                             'Raise the limit or set include_baseline=false.')
        # Apply the same homogeneous workload as the nearest grid point.
        # Omitting inner axes here preserves the legacy vs grouped execution path.
        base, point, length, targets, engine, _ = min(arguments, key=distance)
        params = dict(tp=e.tp, ep=e.ep, sequence_parallel=e.sequence_parallel, sp=e.tp if e.sequence_parallel else 1,
                      prefill_length=point['prefill_length'], decode_batch_size=point['decode_batch_size'])
        baseline = len(arguments)
        arguments.append((base, params, length, targets, engine, baseline))
    rows = [_feedback_candidate(arg, screening=search.screening) for arg in arguments]
    chosen = shortlist(rows[:-1] if outside else rows, search.top_k, diverse=search.diverse, baseline_id=baseline)
    if outside:
        rows[baseline]['reference_only'] = True
        if 'estimate' in rows[baseline]:
            rows[baseline]['selection'] = ['baseline']
            chosen.add(baseline)
    if search.audit:
        include_audit(rows, chosen)
    jobs = (arguments[i] for i in sorted(chosen))
    for measured in ordered_map(_feedback_candidate, jobs, workers=workers, count=len(chosen)):
        rows[measured['id']].update(measured)
    return rows


def feedback(config: Config, search: FeedbackSpec | dict | None = None, *, workers: int = 1) -> dict:
    """Run exhaustive inference by default, or screen then replay with top_k.

    Prefill and decode share a fixed batch and parallel layout. Training
    requires a separate training search specification with explicit top_k.
    """
    if config.workload.scenario != 'inference':
        from .training_search import TrainingFeedbackSpec, training_feedback
        if isinstance(search, TrainingFeedbackSpec) or (isinstance(search, dict) and 'top_k' in search):
            return training_feedback(config, search, workers=workers)
        raise ValueError('feedback requires an inference configuration or a training search with top_k')
    search = search if isinstance(search, FeedbackSpec) else FeedbackSpec.model_validate({} if search is None else search)
    if search.layout_search == 'independent' and (
            config.model.architecture is None or 'MoE' not in config.model.architecture.ffn_by_layer):
        raise ValueError("layout_search='independent' requires structured MoE inference")
    targets = {name: getattr(search, name) if getattr(search, name) is not None
               else getattr(config.targets, name) for name in ('ttft_s', 'tpot_s')}
    if any(value is None for value in targets.values()):
        raise ValueError('feedback requires both ttft_s and tpot_s (TPOP), in search options or config.targets')
    output_length = search.output_length
    if output_length is None:
        lengths = set(config.workload.output_lengths)
        if len(lengths) != 1:
            raise ValueError('Ragged output_lengths require explicit feedback output_length')
        output_length = next(iter(lengths))
    if output_length < 2:
        raise ValueError('feedback output_length must be at least 2 to measure TPOT')
    features = config.execution.features
    requires_graph = (config.hardware.packet_simulation is not None
                      or features.speculative_decode.enabled or features.megakernel.enabled
                      or features.prefill_decode_disaggregation.enabled)
    supports_streaming = (config.model.architecture is not None
                          and config.execution.dp == config.execution.pp == 1 and not requires_graph)
    if search.engine == 'streaming' and not supports_streaming:
        raise ValueError('streaming feedback requires structured inference and DP=PP=1; '
                         'packet_simulation, speculative decode, megakernel and PD require ordinary simulate')
    engine = ('streaming' if supports_streaming else 'simulate') if search.engine == 'auto' else search.engine
    prefill_lengths = search.prefill_lengths or _bounded_grid(max(config.workload.input_lengths))
    batch_sizes = search.decode_batch_sizes or _bounded_grid(config.workload.batch_size)
    limit = search.max_candidates or config.targets.max_candidates
    per_layout = len(prefill_lengths) * len(batch_sizes)
    layouts = []
    for layout in _layouts(config, search):
        count = (len(layouts) + 1) * per_layout
        if count > limit:
            raise ValueError(f'At least {count} feedback combinations exceed max_candidates={limit}; '
                             'narrow the axes or raise the explicit limit')
        layouts.append(layout)
    count = len(layouts) * per_layout
    base = config.model_dump()
    base['calibration'] = None  # load_config has already resolved hardware overrides.
    defaults = []
    if search.prefill_lengths is None:
        defaults.append('prefill_lengths: powers of two plus max(original input_lengths), bounded by that maximum')
    if search.decode_batch_sizes is None:
        defaults.append('decode_batch_sizes: powers of two plus original batch_size, bounded by that batch size')
    if search.layout_search == 'independent':
        if search.cp_sizes is None:
            defaults.append(f'cp_sizes: fixed at configured CP={config.execution.cp}')
        if search.expert_tp_sizes is None:
            defaults.append(f'expert_tp_sizes: fixed at execution.expert_tp or 1 ({config.execution.expert_tp or 1})')
    arguments = ((base, {**layout, 'prefill_length': length, 'decode_batch_size': batch},
                  output_length, targets, engine, identifier)
                 for identifier, (layout, length, batch) in enumerate(
                     itertools.product(layouts, prefill_lengths, batch_sizes)))
    if search.top_k is not None:
        rows = _screen(config, search, list(arguments), workers, limit)
    else:
        rows = list(ordered_map(_feedback_candidate, arguments, workers=workers, count=count))
    feasible = sorted((row for row in rows if row['status'] == 'feasible' and not row.get('reference_only')), key=_rank)
    if search.top_k:
        for index, row in enumerate(feasible, 1):
            row['verified_rank'] = index
    best = None
    if feasible:
        best = copy.deepcopy(feasible[0])
        best['config'] = _candidate_config(base, best['parameters'], output_length, targets).model_dump()
    boundaries = []
    # ordered_map keeps all workloads for a layout contiguous in candidate ID order.
    for index, layout in enumerate(layouts):
        start = index * per_layout
        matches = [row for row in rows[start:start + per_layout] if row['status'] == 'feasible']
        if matches:
            boundaries.append({**layout,
                'max_prefill_length': max(row['parameters']['prefill_length'] for row in matches),
                'max_decode_batch_size': max(row['parameters']['decode_batch_size'] for row in matches),
                'candidate_ids': [row['id'] for row in matches]})
    counts = dict.fromkeys(('feasible', 'invalid_config', 'slo_failed', 'infeasible', 'error'), 0)
    counts.update(Counter(row['status'] for row in rows))
    counts['total'] = len(rows)
    skipped = counts.get('screened_out', 0)
    complete = not (counts['error'] or skipped)
    if search.top_k:
        counts.setdefault('screened_out', 0)
    status = ('error' if counts['error'] else 'feasible' if best else
              'no_verified_candidate' if skipped else 'no_feasible_candidate')
    return {
        'schema_version': '1.0', 'engine_version': '0.1.0', 'mode': 'feedback',
        'status': status, 'search_complete': complete,
        **({'audit': screen_audit(rows, 'decode_throughput_tokens_s', complete)} if search.audit else {}),
        'search_spec': search.model_dump(exclude_none=True),
        'objective': 'decode_throughput_tokens_s', 'targets': targets, 'config': base,
        'config_sha256': hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest(),
        'search_space': {'layout_search': search.layout_search, 'top_k': search.top_k,
                         'layouts': layouts, 'prefill_lengths': prefill_lengths,
                         'decode_batch_sizes': batch_sizes, 'output_length': output_length,
                         'max_candidates': limit, 'defaults': defaults},
        'counts': counts, 'best': best, 'candidates': rows,
        'pareto_frontier': _frontier(feasible), 'feasible_boundaries': boundaries,
        'assumptions': [
            ('Optimality is limited to the complete declared finite candidate grid and fixed simulator scheduler.'
             if complete else 'Only verified candidates are ranked. Unchecked or failed cases can change the winner.'),
            *([f'Screening method: {search.screening}. Estimates only prioritize event runs. '
               'Dynamic memory admission, SLO and ranking are determined by complete Prefill and Decode runs.']
              if search.top_k else []),
            'Model, hardware/topology, PP, DP, FSDP, rank_order, precision and features are held fixed.',
            *(['Attention TP × CP × attention_dp and expert_tp × EP × expert_dp each span one stage within each physical pool and outer DP replica. Both inner replica counts are derived anew, overriding any configured values.']
              if search.layout_search == 'independent' else []),
            'Prefill length is uniform per request; prefill and decode share the same fixed batch per DP replica and the same parallel layout. No chunked prefill or online batching is modeled.',
            ('PD uses two equal TP/EP pools, counts both pools in the physical NPU budget, and retains/revalidates the explicit pool mappings. Decode throughput includes the handoff window.'
             if features.prefill_decode_disaggregation.enabled else 'Prefill and decode use the same physical pool.'),
            'SP shares TP ranks: degree is TP when enabled and 1 otherwise; SP does not multiply the device count.',
            'TPOP is accepted as an input alias of TPOT. TTFT is the maximum request TTFT; TPOT is the maximum per-request mean token interval.',
            'Decode throughput = total output tokens after each request first token / (latest last-token completion - earliest first-token completion), aggregated over fixed DP replicas.',
            'For PP>1 or DP>1, this decode window may overlap other requests remaining prefill; it is not an isolated decode benchmark.',
            'Both latency targets and any existing throughput target must pass; full prefill/decode memory admission must also succeed.',
            'Throughput ties prefer longer prefill, then larger batch, then lower TTFT/TPOT, then TP/EP/SP and, when searched, CP/expert_tp in ascending order.',
            'Per-layout maximum length and maximum batch can belong to different candidates; only an actual feasible candidate is a jointly validated recommendation.',
            'The frontier maximizes prefill length, decode batch and measured decode throughput simultaneously.',
            'Two output tokens measure one decode interval, not steady-state throughput; output length is fixed throughout a search.',
            'Execution latency excludes request queueing and cold weight loading; results are model predictions, not production P99 guarantees.',
        ],
    }
