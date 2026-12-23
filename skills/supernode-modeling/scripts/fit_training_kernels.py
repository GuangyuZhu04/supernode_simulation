"""Fit explicit local matrix shapes on one run. Score another run after freezing rules."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median, mean
import sys

from pydantic import Field, StrictStr

ROOT = Path(__file__).resolve().parents[3]
if (ROOT / 'supernode_sim').is_dir():
    sys.path.insert(0, str(ROOT))

from supernode_sim.config import Source, Spec, read_data  # noqa: E402
from supernode_sim.fidelity_kernels import (  # noqa: E402
    Count,
    Gemm,
    KernelEstimator,
    MatrixObservation,
    OperatorModel,
    calibration_scope,
)
from supernode_sim.training_fidelity import load_fidelity_study  # noqa: E402


class Measurements(Spec):
    source: Source
    fit_run: StrictStr = Field(pattern=r'\S')
    check_run: StrictStr = Field(pattern=r'\S')
    candidates: list[tuple[Count, Count, Count]] = Field(min_length=1, max_length=64)
    samples: list[MatrixObservation] = Field(min_length=1)


def fit(study, data):
    if data.fit_run == data.check_run:
        raise ValueError('Use a separate validation run')
    est = KernelEstimator(study)
    if study.ascend and study.ascend.kernels:
        raise ValueError('Do not mix NPUSim calibration with local shape fitting')
    rows = est.fitted_rules(data.samples, fit_run=data.fit_run, candidates=data.candidates)
    rules = {r.identity(): r for r in est.options.rules}
    for row in rows:
        r = row['rule']
        spec = Gemm(**{k: v for k, v in r.items() if k in Gemm.model_fields})
        rules[spec.identity()] = r
    source = data.source.model_dump()
    source['description'] += f' Local matrix fit from run {data.fit_run}.'
    profile = OperatorModel.model_validate(
        {
            **est.options.model_dump(),
            'source': source,
            'calibration_scope': calibration_scope(study),
            'rules': list(rules.values()),
        }
    )
    checked = KernelEstimator(study.model_copy(update={'operator_model': profile}))
    groups = defaultdict(list)
    for sample in data.samples:
        if sample.run == data.check_run:
            groups[sample.identity()].append(sample)
    if not groups:
        raise ValueError('Missing validation observations')
    train = {s.identity() for s in data.samples if s.run == data.fit_run}
    scores = []
    for key, validation in sorted(groups.items()):
        gemm = Gemm(**validation[0].model_dump(exclude={'duration_us', 'run'}))
        observed = median(item.duration_us for item in validation)
        old = est.gemm(gemm)['service_s'] * 1e6
        new = checked.gemm(gemm)['service_s'] * 1e6
        scores.append(
            dict(
                **gemm.model_dump(),
                samples=len(validation),
                seen_in_fit=key in train,
                observed_us=observed,
                before_us=old,
                after_us=new,
                before_error_us=old - observed,
                after_error_us=new - observed,
            )
        )
    return profile, dict(
        fit_run=data.fit_run,
        check_run=data.check_run,
        fitted=rows,
        validation=scores,
        coverage=sum(s['seen_in_fit'] for s in scores) / len(scores),
        before_mae_us=mean(abs(s['before_error_us']) for s in scores),
        after_mae_us=mean(abs(s['after_error_us']) for s in scores),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('measurements', type=Path)
    parser.add_argument('--ascend-profile', type=Path)
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        inputs = [p for p in (args.study, args.measurements, args.ascend_profile) if p]
        if {p.resolve() for p in inputs} & {
            (args.output / q).resolve() for q in ('operators.json', 'scores.json')
        }:
            raise ValueError('Keep output paths distinct from inputs')
        study = load_fidelity_study(args.study, ascend_profile=args.ascend_profile)
        doc = Measurements.model_validate(read_data(args.measurements))
        profile, scores = fit(study, doc)
        scores['inputs'] = [
            dict(name=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in inputs
        ]
        args.output.mkdir(parents=True, exist_ok=True)
        for name, payload in [('operators', profile.model_dump(mode='json')), ('scores', scores)]:
            (args.output / f'{name}.json').write_text(
                json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8'
            )
        print(json.dumps({k: v for k, v in scores.items() if k not in ('fitted', 'validation', 'inputs')}))
    except (OSError, ValueError, ArithmeticError, KeyError, TypeError) as exc:
        parser.exit(2, f'Kernel profile: {exc}\n')


if __name__ == '__main__':
    main()
