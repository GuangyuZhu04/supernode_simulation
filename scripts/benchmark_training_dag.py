"""Time one audited L4 training DAG, checking that the full prediction is unchanged.

Use the bundled eight-card example or point --inputs at a frozen case folder.
Run each implementation in a separate invocation of this script.
"""

from __future__ import annotations

import argparse
import gc
import gzip
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]


def encoded(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')
    ).encode()


def digest(value):
    return sha256(encoded(value)).hexdigest()


def event_digest(events):
    # Stream one event at a time so verification never materializes a second trace.
    state = sha256()
    for event in events:
        state.update(encoded(event))
        state.update(b'\n')
    return state.hexdigest()


def load_inputs(folder):
    from supernode_sim.config import read_data
    from supernode_sim.fidelity_dag import Graph
    from supernode_sim.fidelity_dag_schedule import DagSchedule
    from supernode_sim.fidelity_ports import PortModel
    from supernode_sim.training_fidelity import load_fidelity_study

    if folder is None:
        ex = ROOT / 'examples'

        def example(name):
            return read_data(ex / f'training_dag_{name}.yaml')

        study = ex / 'training_dag_precision.yaml'
        graph = Graph.model_validate(example('synthetic'))
        schedule = example('joint')
        schedule.update(workload=example('workload'), iterations=example('iterations'))
        ports = example('ports')
    else:
        study = folder / 'study.json'
        with gzip.open(folder / 'graph.json.gz', 'rt', encoding='utf-8-sig') as handle:
            graph = Graph.model_validate(json.load(handle))
        schedule = read_data(folder / 'schedule.json')
        ports = read_data(folder / 'ports.json')
    return (
        load_fidelity_study(study, targets_only=True),
        graph,
        DagSchedule.model_validate(schedule),
        PortModel.model_validate(ports),
    )


def one(inputs):
    from supernode_sim.fidelity_dag import Compiler, Mechanisms

    study, graph, schedule, ports = inputs
    gc.collect()
    start = perf_counter_ns()
    compiler = Compiler(study, graph, 4, Mechanisms.detailed(), schedule=schedule, ports=ports)
    summary, primary = compiler.run(audit=True)
    elapsed_s = (perf_counter_ns() - start) / 1e9
    checks = dict(
        summary=digest(summary),
        primary_events=event_digest(primary),
        rank_events=event_digest(compiler.rank_events),
        path=digest(compiler.critical_path),
        details=digest(compiler.detail),
        coverage=digest(compiler.group_coverage),
        ports=digest(compiler.port_audit.result),
    )
    return elapsed_s, dict(
        step_s=summary.get('global_step_s', summary['step_s']),
        primary_events=len(primary),
        rank_events=len(compiler.rank_events),
        sha256=checks,
    )


def compare(current, reference):
    if current['inputs'] != reference['inputs']:
        raise ValueError('Input configurations differ')
    if current['prediction'] != reference['prediction']:
        raise ValueError('Predictions differ. Inspect event, path and port digests before comparing times')
    if current['python'] != reference['python'] or current['platform'] != reference['platform']:
        raise ValueError('Use the same Python and platform for both runs')
    if (current['warmups'], len(current['samples_s'])) != (reference['warmups'], len(reference['samples_s'])):
        raise ValueError('Use the same warmup and repeat counts')
    return reference['median_s'] / current['median_s']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--inputs', type=Path, help='Folder with study.json, graph.json.gz, schedule.json and ports.json'
    )
    p.add_argument('--implementation-root', type=Path, default=ROOT, help='Root of a trusted local checkout')
    p.add_argument('--warmups', type=int, default=1)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--compare', type=Path, help='Previous benchmark JSON')
    p.add_argument('-o', '--output', type=Path, required=True)
    args = p.parse_args()
    if args.repeats < 1 or args.warmups < 0:
        p.error('Use positive repeats and nonnegative warmups')
    if args.compare and args.output.resolve() == args.compare.resolve():
        p.error('Use a separate output path for the candidate')
    source = args.implementation_root.resolve()
    if not (source / 'supernode_sim/fidelity_dag.py').is_file():
        p.error('Missing training DAG implementation')
    sys.path.insert(0, str(source))
    try:
        inputs = load_inputs(args.inputs)
        result = dict(
            python=platform.python_version(),
            platform=platform.system() + '-' + platform.machine(),
            inputs=[digest(model.model_dump(mode='json')) for model in inputs],
            scope='L4 Compiler initialization and run(audit=True), excluding input loading, checks and export',
            warmups=args.warmups,
            samples_s=[],
        )
        for idx in range(args.repeats + args.warmups):
            elapsed, prediction = one(inputs)
            if result.setdefault('prediction', prediction) != prediction:
                raise ValueError('Prediction changed across repetitions')
            if idx >= args.warmups:
                result['samples_s'].append(elapsed)
        result['median_s'] = median(result['samples_s'])
        if args.compare:
            result['speedup'] = compare(result, json.loads(args.compare.read_bytes()))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')
        print(
            json.dumps(
                dict(
                    host_median_s=result['median_s'],
                    simulated_step_s=prediction['step_s'],
                    speedup=result.get('speedup'),
                    output=str(args.output),
                )
            )
        )
    except (ValueError, OSError, KeyError, ArithmeticError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
