"""Run both policies from an unrelated directory and audit exported DAGs."""

from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_export import write_dag_report
from supernode_sim.training_fidelity import load_fidelity_study


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'skills/supernode-modeling/scripts/run_training_dag.py'
STUDY = ROOT / 'examples/training_dag_study.yaml'
GRAPH = ROOT / 'examples/training_dag_synthetic.yaml'


def run(tmp, output, *args, graph=GRAPH, study=STUDY, check=True):
    return subprocess.run(
        [sys.executable, '-B', '-X', 'utf8', CLI, study, '--graph', graph, '-o', output, *args],
        cwd=tmp,
        capture_output=True,
        check=check,
        encoding='utf-8',
    )


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def test_individual_mechanisms_and_invalid_combinations(tmp_path):
    out = tmp_path / 'selected'
    result = run(tmp_path, out, '--levels', 'L4', '--mechanisms', 'dataflow', 'buckets')
    assert json.loads(result.stdout)['mode'] == 'custom'
    policy = read(out / 'summary.json')['cases'][0]['policy']
    assert {key for key, value in policy.items() if value} == {'dataflow', 'buckets'}
    for args in [('--mechanisms', 'rendezvous'), ('--baseline', '--mechanisms', 'staged')]:
        assert run(tmp_path, out, *args, check=False).returncode != 0


def test_schedule_cli_all_levels_and_reuse_from_exported_graph(tmp_path):
    example = ROOT / 'examples'
    out = tmp_path / 'full'
    study = example / 'training_dag_precision.yaml'
    ports = example / 'training_dag_ports.yaml'
    run(tmp_path, out, '--schedule', example / 'training_dag_schedule.yaml', '--ports', ports, study=study)
    report = read(out / 'summary.json')
    assert report['schedule_file'] == 'schedule.resolved.json'
    assert len(report['cases']) == 5
    for case in report['cases'][1:]:
        directory = out / case['level']
        assert case['rank_classes'] == [0, 2]
        assert case['waiting_s'] > 0 and case['mgraph_max_error_s'] < 1e-12
        assert case['fsdp_buffers']['block']['peak_gathered_bytes'] == 1380352
        assert case['control_calls'] == 11
        assert len(rows(directory / 'rank_events.csv')) == 2 * case['events']
        path = rows(directory / 'mgraph_path.csv')
        assert sum(float(x['service_s']) for x in path) == pytest.approx(case['global_step_s'])
        shapes = rows(directory / 'matrix_shapes.csv')
        assert {x['service_scope'] for x in shapes} == {
            'one_matrix',
            'expert_stage',
            'masked_stage_unmasked_axes',
        }
        assert any(x['section'] == 'gate_up_wgrad' and x['output'] == 'fp32' for x in shapes)
        assert any(x['section'] == 'down_dgrad' and x['n'] == '128' for x in shapes)
    other = tmp_path / 'rerun'
    run(
        tmp_path,
        other,
        '--schedule',
        out / report['schedule_file'],
        '--ports',
        ports,
        '--levels',
        'L4',
        study=study,
        graph=out / 'graph.resolved.json.gz',
    )
    assert read(other / 'summary.json')['cases'][0] == report['cases'][-1]


def test_training_dag_cli_all_levels_and_gzip_replay(tmp_path):
    out = tmp_path / 'detailed'
    info = json.loads(run(tmp_path, out).stdout)
    assert info['mode'] == 'detailed'
    summary = read(Path(info['summary']))
    resolved = out / 'graph.resolved.json.gz'
    raw = gzip.decompress(resolved.read_bytes())
    assert hashlib.sha256(raw).hexdigest() == summary['graph_sha256']
    assert Graph.model_validate_json(raw) == Graph.model_validate(read_data(GRAPH))
    assert len(summary['cases']) == len(rows(out / 'cases.csv')) == 5
    combined = read(Path(info['timeline']))['traceEvents']
    for pid, case in enumerate(summary['cases'], 1):
        level = case['level']
        assert level == f'L{pid - 1}'
        traces = read(out / case['trace_file'])['traceEvents']
        assert traces == [x for x in combined if x['pid'] == pid]
        assert sum(x['dur'] for x in traces if x.get('cat') == 'training.activity') == pytest.approx(
            case['step_s'] * 1e6
        )
        events = rows(out / case['events_file'])
        assert len(events) == case['events']
        legs = rows(out / level / 'legs.csv')
        assert read(out / level / 'study.json')['operator_model']['fused_policy'] == 'staged'
        assert read(out / level / 'recipes.json')['attention'][0]['result']['stages']
        if level == 'L0':
            assert not events and not legs
            assert all(x.get('cat') in (None, 'training.resource', 'training.activity') for x in traces)
            for x in traces:
                if x.get('cat') == 'training.resource':
                    assert x['ts'] == 0
                    assert x['dur'] == pytest.approx(case['resource_bounds_s'][x['name']] * 1e6)
            continue
        assert sum(x['dur'] for x in traces if x.get('cat') == 'training.overlap') == pytest.approx(
            case['overlap_s'] * 1e6
        )
        assert {x['kind'] for x in events} == {'compute', 'ep', 'hccl'}
        lookup = {int(x['id']): x for x in events}
        end_by_id = defaultdict(float)
        for x in legs:
            key = int(x['id'])
            end_by_id[key] = max(end_by_id[key], float(x['end_s']))
        for i, row in lookup.items():
            assert end_by_id[i] == float(row['end_s'])
            assert all(
                float(lookup[dep]['end_s']) <= float(row['start_s']) for dep in json.loads(row['deps'])
            )
        for k in ['su', 'so', 'hbm']:
            assert sum(float(x[k + '_bytes']) for x in events) == pytest.approx(case['work'][k.upper()])
    study = read_data(STUDY)
    profile, path = tmp_path / 'chip.json', tmp_path / 'resources.json'
    profile.write_text(json.dumps(study.pop('ascend')), encoding='utf8')
    path.write_text(json.dumps(study), encoding='utf8')
    base = tmp_path / 'base'
    run(
        tmp_path,
        base,
        '--baseline',
        '--levels',
        'L4',
        '--ascend-profile',
        profile,
        graph=resolved,
        study=path,
    )
    (result,) = read(base / 'summary.json')['cases']
    assert not any(result['policy'].values())
    assert result['events'] < summary['cases'][-1]['events']
    for k in ['SU', 'SO']:
        assert result['work'][k] == pytest.approx(summary['cases'][-1]['work'][k])


def test_no_timing_injection_or_duplicate_levels(tmp_path):
    out = tmp_path / 'invalid'
    attempts = [
        run(tmp_path, out, '--levels', 'L4', 'L4', check=False),
        run(tmp_path, out, study=ROOT / 'examples/training_fidelity_operators.yaml', check=False),
    ]
    raw = read_data(GRAPH)
    raw['nodes'][0]['duration_us'] = 1
    bad = tmp_path / 'graph.json'
    bad.write_text(json.dumps(raw), encoding='utf8')
    attempts.append(run(tmp_path, out, graph=bad, check=False))
    assert all(p.returncode == 2 and 'error:' in p.stderr for p in attempts)
    assert 'duration_us' in attempts[-1].stderr
    assert not out.exists()


def test_programmatic_dag_export_preserves_input_and_replay_floor(tmp_path):
    compiler = Compiler(
        load_fidelity_study(STUDY), Graph.model_validate(read_data(GRAPH)), 4, Mechanisms.detailed()
    )

    def bind(jobs, initial):
        # Simulate a compatible, already-validated local window's no-bandwidth floor.
        jobs[0]['legs'] = jobs[0]['legs'] + [dict(lane='window', size=0, duration_s=1e-3, work={})]
        jobs[0]['window_floor_s'] = 1e-3
        jobs[0]['window_ops'] = ['sample']
        return jobs

    summary, events = compiler.run(bind)
    report = write_dag_report(tmp_path, [(compiler, summary, events)])
    assert report['cases'][0]['unbound_step_s'] < report['cases'][0]['step_s']
    assert 'policy' not in summary and 'duration_s' not in events[0]
    first = rows(tmp_path / 'L4/events.csv')[0]
    assert json.loads(first['window_ops']) == ['sample']
    (floor,) = [x for x in rows(tmp_path / 'L4/legs.csv') if x['lane'] == 'window']
    assert float(floor['hbm_bytes']) == float(floor['injection_bytes']) == 0
    with pytest.raises(ValueError, match='distinct'):
        write_dag_report(tmp_path, [(compiler, summary, events)] * 2)


def test_training_graph_generator_releases_previous_compiler_before_next_level(tmp_path):
    import gc
    import weakref

    g = Graph.model_validate(read_data(GRAPH))
    study = load_fidelity_study(STUDY)

    def sequential():
        for level in (1, 2, 4):
            c = Compiler(study, g, level, Mechanisms.detailed())
            old = weakref.ref(c)
            s, events = c.run()
            yield c, s, events
            del c, s, events
            gc.collect()
            assert old() is None

    result = write_dag_report(tmp_path, sequential())
    assert [x['level'] for x in result['cases']] == ['L1', 'L2', 'L4']
