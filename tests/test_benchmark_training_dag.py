"""Performance comparisons must reject model or output changes."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.benchmark_training_dag import compare, event_digest

ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_an_independent_run_and_compare(tmp_path):
    cmd = [
        sys.executable,
        '-B',
        '-X',
        'utf8',
        ROOT / 'scripts/benchmark_training_dag.py',
        '--implementation-root',
        ROOT,
        '--warmups',
        '0',
        '--repeats',
        '1',
    ]
    old, new = tmp_path / 'original.json', tmp_path / 'candidate.json'
    subprocess.run([*cmd, '-o', old], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run([*cmd, '--compare', old, '-o', new], cwd=tmp_path, check=True, capture_output=True)
    previous, actual = (json.loads(p.read_bytes()) for p in (old, new))
    assert previous['prediction'] == actual['prediction']
    assert actual['speedup'] == previous['median_s'] / actual['median_s']
    assert actual['prediction']['rank_events'] == 8 * actual['prediction']['primary_events']
    assert set(actual['prediction']['sha256']) == {
        'summary',
        'primary_events',
        'rank_events',
        'path',
        'details',
        'coverage',
        'ports',
    }
    assert not (tmp_path / 'outputs').exists()


@pytest.mark.parametrize(
    'key,value',
    [
        ('inputs', ['other']),
        ('warmups', 0),
        ('samples_s', [1, 2]),
        ('python', '3.12'),
        ('platform', 'linux'),
        ('prediction', {'rank_events': 16}),
    ],
)
def test_compare_rejects_mismatched_conditions(key, value):
    result = dict(
        inputs=['configuration'],
        warmups=1,
        samples_s=[0.01],
        median_s=0.01,
        python='3.11',
        platform='windows',
        prediction={'rank_events': 32},
    )
    reference = deepcopy(result)
    reference[key] = value
    with pytest.raises(ValueError):
        compare(result, reference)


def test_digest_includes_all_event_clocks_and_preserves_event_order():
    events = [dict(id=i, start_s=float(i), legs=[dict(end_s=i + 0.1)]) for i in range(3)]
    modified = deepcopy(events)
    modified[1]['legs'][0]['end_s'] += 1e-12
    assert event_digest(events) != event_digest(modified)
    assert event_digest(events) != event_digest(reversed(events))
