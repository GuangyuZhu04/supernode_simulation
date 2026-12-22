"""Behavioral checks for the skill's representative-rank replay and trace audit."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


SKILL = Path(__file__).resolve().parents[1] / 'skills/supernode-modeling'
SCRIPT = SKILL / 'scripts/evaluate_training_contention.py'
SYNTHETIC = SKILL / 'assets/training-contention.synthetic.json'
SPEC = importlib.util.spec_from_file_location('evaluate_training_contention', SCRIPT)
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


def span(tid, name, lo, hi, kind='hccl', pid=1):
    """Accept milliseconds and encode a Chrome complete event in microseconds."""
    return dict(ph='X', pid=pid, tid=tid, cat='training.' + kind,
                name=name, ts=1000 * lo, dur=1000 * (hi - lo))


def write(path, doc):
    path.write_text(json.dumps(doc), encoding='utf-8')
    return path


def test_synthetic_cli_replay_and_reimport(tmp_path):
    output = tmp_path / 'reports' / 'metrics.json'
    timeline = tmp_path / 'traces' / 'timeline.json'
    result = subprocess.run(
        [sys.executable, '-B', str(SCRIPT), str(SYNTHETIC), '-o', str(output),
         '--trace-output', str(timeline)], cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    model = json.loads(output.read_text(encoding='utf-8'))['cases']['model']
    assert model['sha256'] == hashlib.sha256(SYNTHETIC.read_bytes()).hexdigest()
    # The RS has two legs, but only one HCCL operation. The AG starts
    # transferring after 1 ms, and the CP startup consumes no link capacity.
    assert model['peak'] == 3
    assert model['activity_ms']['multi'] == pytest.approx(5)
    assert model['network']['shared_ms'] == pytest.approx(4)
    assert model['network']['shared_saturated_ms'] == pytest.approx(4)
    assert model['resources']['remote']['saturated_ms'] == pytest.approx(16/3)
    assert model['resources']['local']['shared_ms'] == 0
    assert model['max_progress_error'] < 1e-6
    trace = json.loads(timeline.read_text(encoding='utf-8'))['traceEvents']
    assert len([e for e in trace if e.get('cat') == 'training.hccl']) == 3
    counters = [e for e in trace if e['ph'] == 'C']
    for key, total in {'local': 150e6, 'remote': 300e6, 'HBM': 1700e6}.items():
        assert counters[-1]['args'][key] == 0
        fraction_seconds = sum((b['ts'] - a['ts']) / 1e6 * a['args'][key]
                               for a, b in zip(counters, counters[1:]))
        stats = model['resources'][key]
        assert stats['work'] == total
        assert fraction_seconds * stats['capacity_per_s'] == pytest.approx(total)
    reread, exported = tool.read_case(timeline)
    assert exported is None
    assert reread['activity_ms'] == model['activity_ms']
    assert reread['pairs'] == model['pairs']
    assert 'network' not in reread  # Operation spans alone do not identify contention.


def test_ep_and_receive_visibility_and_distinct_family_unions():
    rows = [
        span(61, 'GEMM', 0, 2, 'compute'), span(70, 'dispatch', 1, 3, 'ep'),
        span(36, 'P2P', 0, 4), span(37, 'P2P', 1, 5), span(45, 'RS', 2, 6),
        span(80, 'host wait', 6, 7, 'wait'), span(90, 'aggregate', 0, 10, 'activity'),
    ]
    rows[2]['args'] = {'mirror': True}
    result = tool.trace_metrics(rows)
    # Both directions are visible in the degree. RS intersects their union
    # for 3 ms, counting the triple-overlap interval exactly once.
    assert result['degree_ms'] == {0: 1, 1: 2, 2: 2, 3: 2}
    assert result['unclassified_ms'] == 1
    assert result['pairs'] == [dict(a='P2P', b='RS', overlap_ms=3)]
    assert result['activity_ms'] == dict(device=6, compute=3, communication=6,
                                         overlap=3, exposed=3, multi=4, multi_exposed=2)


def test_adjacent_rows_and_async_operations_use_half_open_intervals():
    rows = [span(1, 'a', 0, .1 + .2), span(1, 'b', .3, 1), span(2, 'c', 1, 2),
            span(3, 'local', 2, 3, 'compute')]
    result = tool.trace_metrics(list(reversed(rows)))
    assert result['peak'] == 1 and result['pairs'] == []
    assert result['activity_ms']['overlap'] == result['activity_ms']['multi'] == 0
    assert result['activity_ms']['device'] == 3


def test_legs_of_one_operation_cannot_identify_two_users():
    doc = dict(capacities={'link': 1000}, network_resources=['link'], events=[
        dict(id=1, stream='rs', kind='hccl', name='RS', deps=[], startup_s=.002,
             legs=[dict(duration_s=.001, work={'link': 1}) for _ in range(2)]),
        dict(id=2, stream='core', kind='compute', name='local', deps=[], startup_s=0,
             legs=[dict(duration_s=.005, work={})]),
    ])
    result, trace = tool.simulate(doc)
    assert result['peak'] == 1 and result['network']['shared_ms'] == 0
    assert result['resources']['link']['peak_fraction'] == pytest.approx(1)
    counters = [e for e in trace['traceEvents'] if e['ph'] == 'C']
    assert counters[0]['args']['link'] == 0
    assert counters[1]['ts'] == pytest.approx(2000)
    ready = next(e for e in trace['traceEvents'] if e.get('cat') == 'training.hccl')
    assert ready['args']['startup_us'] == pytest.approx(2000)
    assert ready['dur'] == pytest.approx(4000)


def test_short_compute_floor_preserves_hbm_work_and_extends_service():
    doc = dict(capacities={'link': 1000, 'HBM': 1000}, network_resources=['link'], events=[
        dict(id=1, stream='core', kind='compute', name='optimizer', deps=[], startup_s=0,
             legs=[dict(duration_s=.001, work={'HBM': 4})]),
        dict(id=2, stream='net', kind='hccl', name='AG', deps=[1], startup_s=0,
             legs=[dict(duration_s=.001, work={'link': 1})]),
    ])
    result, _ = tool.simulate(doc)
    assert result['resources']['HBM']['work'] == 4
    assert result['resource_bound_legs'] == 1
    assert result['activity_ms']['compute'] == pytest.approx(4)
    assert result['activity_ms']['device'] == pytest.approx(5)


def summary(*pairs):
    return dict(activity_ms=dict(device=4, compute=2, communication=4,
                                 overlap=2, exposed=2, multi=3, multi_exposed=1),
                pairs=[dict(a=a, b=b, overlap_ms=ms) for a, b, ms in pairs])


def test_fixed_pair_set_includes_observed_nonoverlap_and_baseline(tmp_path):
    model = write(tmp_path / 'model.json', dict(traceEvents=[
        span(1, 'a', 0, 2), span(2, 'b', 1, 3), span(3, 'c', 3, 4), span(4, 'core', 0, 2, 'compute')]))
    reference = write(tmp_path / 'ref.json', summary(('b', 'a', 2), ('b', 'c', 2)))
    baseline = write(tmp_path / 'baseline.json', summary(('a', 'b', 2), ('c', 'b', .5)))
    result, _ = tool.evaluate(model, reference, baseline, [('b', 'c'), ('a', 'b'), ('b', 'a')])
    cases = result['cases']
    assert cases['model']['selected_ms'] == [1, 0]
    assert cases['model']['pair_mae_ms'] == pytest.approx(1.5)
    assert cases['baseline']['pair_mae_ms'] == pytest.approx(.75)
    assert cases['model']['error_ms']['multi'] == -2
    assert cases['baseline']['error_ms']['device'] == 0
    assert tool.evaluate(model)[0]['cases']['model']['activity_ms'] == cases['model']['activity_ms']


@pytest.mark.parametrize('bad', [
    summary(('a', 'c', 0)),  # An unreported pair in a partial summary is unknown.
    summary(('a', 'b', 1), ('b', 'a', 1)),
    summary(('a', 'b', 3.1)),
    dict(traceEvents=[span(1, 'a', 0, 1), span(2, 'local', 0, 1, 'compute')]),
])
def test_unknown_or_inconsistent_pair_is_not_reported_as_zero(tmp_path, bad):
    path = write(tmp_path / 'case.json', bad)
    with pytest.raises(ValueError):
        tool.evaluate(path, pairs=[('a', 'b')])


@pytest.mark.parametrize('extra', [
    span(1, 'overlapping', 1, 3),
    span(2, 'other rank', 0, 1, pid=2),
    span(3, 'zero', 1, 1),
    dict(span(3, 'nonfinite', 1, 2), ts=float('inf')),
])
def test_rejects_ambiguous_or_invalid_stream_windows(extra):
    with pytest.raises(ValueError):
        tool.trace_metrics([span(1, 'RS', 0, 2), span(61, 'core', 0, 2, 'compute'), extra])


def test_cli_rejects_unsafe_or_inconsistent_outputs(tmp_path):
    original = summary(('a', 'b', 1))
    model = write(tmp_path / 'measured.json', original)
    output = tmp_path / 'out.json'
    for args in (['-o', model], ['-o', output, '--trace-output', tmp_path / 'trace.json'],
                 ['-o', output, '--baseline', model], ['-o', output, '--trace-output', output]):
        with pytest.raises(SystemExit) as exc:
            tool.main([str(model), *map(str, args)])
        assert exc.value.code == 2
        assert not output.exists()
    assert json.loads(model.read_text(encoding='utf-8')) == original
