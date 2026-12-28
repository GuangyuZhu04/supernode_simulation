"""Untimed workload reuse must preserve per-update and per-level state."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import Mock

import pytest

from supernode_sim import fidelity_dag as dag
from supernode_sim import fidelity_iterations as iterations
from supernode_sim.config import read_data
from supernode_sim.fidelity_dag_schedule import DagSchedule
from supernode_sim.fidelity_ports import PortModel
from supernode_sim.training_fidelity import load_fidelity_study


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'skills/supernode-modeling/scripts/run_training_dag.py'


def example(key):
    return ROOT / 'examples' / f'training_dag_{key}.yaml'


def inputs(series=True):
    config = read_data(example('joint'))
    config['workload'] = read_data(example('workload'))
    if series:
        config['iterations'] = read_data(example('iterations'))
    return dag.Graph.model_validate(read_data(example('synthetic'))), DagSchedule.model_validate(config)


def test_equal_overrides_and_common_workload_reuse_only_within_one_unroll(monkeypatch):
    graph, plan = inputs()
    custom = plan.workload.model_copy(deep=True)
    custom.packing[0].lengths = [1024]
    plan.iterations.updates = [
        iterations.Update(name=f'u{i}', workload=deepcopy(load), input_bytes=1024 * (i + 1))
        for i, load in enumerate((None, custom, None, custom, plan.workload))
    ]
    original = graph.model_dump(), plan.model_dump()
    materialize = Mock(wraps=iterations.materialize)
    monkeypatch.setattr(iterations, 'materialize', materialize)
    resolved, schedule, audit = iterations.unroll(graph, plan, plan.iterations)
    assert materialize.call_count == 2
    assert all(call.args[1].iterations is None for call in materialize.call_args_list)
    assert (graph.model_dump(), plan.model_dump()) == original

    updates = audit['updates']
    assert [u['workload']['packing'][0]['documents'] for u in updates] == [3, 1, 3, 1, 3]
    assert [u['input_bytes'] for u in updates] == [1024, 2048, 3072, 4096, 5120]
    # Mutating one report cannot affect a subsequent update or its caller.
    updates[0]['workload']['packing'][0]['nodes'].clear()
    updates[1]['workload']['expert_flows'][0]['matrix_rows'][0].clear()
    assert updates[2]['workload']['packing'][0]['nodes'] == [5, 25]
    assert updates[3]['workload']['expert_flows'][0]['matrix_rows'][0]
    assert (graph.model_dump(), plan.model_dump()) == original

    # Distinct source metadata forces a fresh resolution on every step and
    # gives an independent check on local ID and recipe remapping.
    distinct = plan.model_copy(deep=True)
    for step in distinct.iterations.updates:
        step.workload = deepcopy(step.workload or distinct.workload)
        step.workload.source.description = step.name
    g2, s2, report2 = iterations.unroll(graph, distinct, distinct.iterations)
    assert materialize.call_count == 7
    assert g2 == resolved and s2 == schedule
    assert [u['workload']['source']['description'] for u in report2['updates']] == [f'u{i}' for i in range(5)]

    plan.workload.packing[0].lengths = [512, 512]
    g3, _, report3 = iterations.unroll(graph, plan, plan.iterations)
    assert g3 != resolved
    assert [u['workload']['packing'][0]['documents'] for u in report3['updates']] == [2, 1, 2, 1, 3]


@pytest.mark.parametrize('series', [True, False])
def test_level_batch_resolves_once_and_matches_fresh_compilers(tmp_path, monkeypatch, series):
    graph, plan = inputs(series)
    study = load_fidelity_study(example('precision'))
    ports = PortModel.model_validate(read_data(example('ports')))
    policy = dag.Mechanisms.detailed()
    levels = [4, 0, 2]
    expected = []
    for level in levels:
        compiler = dag.Compiler(study, graph, level, policy, ports=ports, schedule=plan)
        summary, _ = compiler.run()
        expected.append(json.loads(json.dumps(summary)))

    attribute = 'unroll' if series else 'materialize'
    resolve = Mock(wraps=getattr(dag, attribute))
    monkeypatch.setattr(dag, attribute, resolve)
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    main = runpy.run_path(str(CLI))['main']
    args = [
        str(example('precision')),
        '--graph',
        str(example('synthetic')),
        '--schedule',
        str(example('joint')),
        '--ports',
        str(example('ports')),
        '--workload',
        str(example('workload')),
        '--levels',
        *(f'L{k}' for k in levels),
        '-o',
        str(tmp_path),
    ]
    if series:
        args += ['--iterations', str(example('iterations'))]
    main(args)
    assert resolve.call_count == 1
    assert json.loads((tmp_path / 'workload.input.json').read_bytes()) == plan.workload.model_dump(
        mode='json'
    )
    if series:
        assert json.loads((tmp_path / 'iterations.input.json').read_bytes()) == plan.iterations.model_dump(
            mode='json'
        )
    assert json.loads((tmp_path / 'workload_audit.json').read_bytes()) == compiler.workload_report
    assert (
        dag.Graph.model_validate_json(gzip.decompress((tmp_path / 'graph.resolved.json.gz').read_bytes()))
        == compiler.graph
    )
    assert (
        DagSchedule.model_validate_json((tmp_path / 'schedule.resolved.json').read_bytes())
        == compiler.schedule
    )
    cases = json.loads((tmp_path / 'summary.json').read_bytes())['cases']
    for case, fresh in zip(cases, expected, strict=True):
        assert {k: case[k] for k in fresh} == fresh
