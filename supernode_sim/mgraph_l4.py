"""Cross-check compute edits by rescheduling the original L4 packet window."""

from __future__ import annotations

from math import isclose
from pathlib import Path

from .config import read_data
from .fidelity_replay import run_l4_replay
from .fidelity_replay_fabric import ReplaySpec
from .mgraph import Experiment, Replay
from .training_fidelity import load_fidelity_study, run_case


def _scales(replay, edits):
    changes = {}
    for edit in edits:
        factor = edit.duration_scale
        if (edit.gap_scale is not None or edit.deps is not None or
                factor is None or factor == 'mean' or factor <= 0):
            raise ValueError('L4 check accepts only positive numeric compute duration_scale edits')
        for eid in replay.targets(edit):
            node = replay.nodes[eid]
            if node.kind != 'compute':
                raise ValueError(f'L4 check requires a compute operation, got {eid}')
            key = node.op, node.rank
            if key in changes:
                raise ValueError(f'Duplicate L4 edit at {eid}')
            changes[key] = factor
    return changes


def _check_alignment(replay, operations):
    if len(replay.nodes) != len(operations):
        raise ValueError('L4 baseline operation count differs from the imported window')
    max_error = 0.
    for row in operations:
        eid = f"{row['op']}@{row['rank']}"
        node = replay.nodes.get(eid)
        kind = 'compute' if row['kind'] == 'compute' else 'communication'
        if (node is None or node.op != row['op'] or node.rank != row['rank'] or
                node.stream != row['stream'] or node.kind != kind):
            raise ValueError(f'L4 baseline operation mismatch at {eid}')
        for actual, expected in ((row['start_s'] * 1e6, node.start_us), (row['end_s'] * 1e6, node.end_us)):
            if not isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-9):
                raise ValueError(f'L4 baseline timestamp mismatch at {eid}, check study and window')
            max_error = max(max_error, abs(actual - expected))
    return max_error


def _summary(result):
    summary = result['summary']
    arrivals = {op['op']: op['last_ready_s'] for op in result['operations']}
    early = sum(m['first_tx_s'] < arrivals[m['op']] for m in result['messages'])
    return dict(step_us=summary['window_s'] * 1e6, payload_bytes=summary['payload_bytes'],
                wire_byte_hops=summary['wire_byte_hops'], max_queue_us=summary['max_queue_s'] * 1e6,
                pre_rendezvous_messages=early, messages=len(result['messages']))


def check_l4(study_path: Path, spec_path: Path, replay: Replay, experiment: Experiment) -> dict:
    """Re-run the baseline and each candidate with fixed HBM bytes and network resources.

    L4 applies each factor to the core service demand before arbitration, whereas
    operation replay scales the entire observed compute span including contention.
    """
    study = load_fidelity_study(study_path)
    spec = ReplaySpec.model_validate(read_data(spec_path))
    matches = [(name, count) for name in study.models for count in study.cards
               if spec.model in (None, name) and spec.cards in (None, count)]
    if len(matches) != 1:
        raise ValueError('L4 check requires exactly one matching study case, specify model and cards')
    cases = [run_case(study, *matches[0], 'L4')]
    original = run_l4_replay(study, cases, spec)
    baseline = _summary(original)
    baseline['max_timestamp_error_us'] = _check_alignment(replay, original['operations'])
    del original
    candidates = {}
    for name, edits in experiment.candidates.items():
        scales = _scales(replay, edits)
        result = run_l4_replay(study, cases, spec, compute_scales=scales)
        row = _summary(result)
        saved = baseline['step_us'] - row['step_us']
        if isclose(baseline['step_us'], row['step_us'], rel_tol=1e-14):
            saved = 0.0
        changes = [dict(op=c['op'], rank=c['rank'], factor=c['factor'],
                        original_us=c['original_s'] * 1e6, scaled_us=c['scaled_s'] * 1e6,
                        hbm_floor_us=c['hbm_floor_s'] * 1e6) for c in result['compute_changes']]
        del result
        row.update(saved_us=saved, reduction_pct=100 * saved / baseline['step_us'],
                   compute_changes=changes)
        candidates[name] = row
    return dict(baseline=baseline, candidates=candidates)
