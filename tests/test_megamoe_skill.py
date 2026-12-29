"""Exercise the skill CLI with public data, including a replay from outside the checkout."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_dag_schedule import DagSchedule

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'skills/supernode-modeling/scripts/run_training_dag.py'
EX = ROOT / 'examples'
STUDY = EX / 'training_dag_precision.yaml'
CALL = EX / 'training_megamoe.yaml'
GRAPH = EX / 'training_dag_synthetic.yaml'


def run(tmp, *args, study=STUDY, fail=False):
    result = subprocess.run([sys.executable, '-B', '-X', 'utf8', CLI, study, *args, '-o', tmp],
                            encoding='utf-8', capture_output=True, cwd=tmp.parent,
                            env=dict(os.environ, SUPERNODE_SIM_ROOT=str(ROOT)))
    if fail:
        assert result.returncode == 2 and 'Traceback' not in result.stderr, result.stderr
        return result.stderr
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def rows(file):
    with file.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def read(file):
    return json.loads(file.read_bytes())


def test_megamoe_cli_replay_and_reference(tmp_path):
    out = tmp_path / 'operator result'
    info = run(out, '--megamoe', CALL, '--levels', 'L0', 'L4')
    detail = read(out / 'preset.json')
    assert detail['moe_dispatch'] and detail['ep_path'] == 'mte'
    assert read(out / 'megamoe.input.json') == read_data(CALL)
    assert len(info['megamoe']) == 1
    row, = rows(Path(info['megamoe'][0]))
    assert row['direction'] == 'forward' and int(row['aicpu_commands']) == 12
    assert float(row['fused_ms']) == pytest.approx(
        float(row['compute_ms']) + float(row['ep_ms']) - float(row['overlap_ms']))
    timing = detail['calls']['L4']
    assert timing['with_scatter_ms'] == pytest.approx(timing['scatter_ms'] + float(row['fused_ms']))
    assert 'megamoe_file' not in read(out / 'summary.json')['cases'][0]
    other = tmp_path / 'rerun'
    run(other, '--graph', out / 'graph.resolved.json.gz', '--ports', out / 'ports.resolved.json',
        '--schedule', out / 'schedule.resolved.json', '--levels', 'L4', study=out / 'L4/study.json')
    assert read(out / 'summary.json')['cases'][1] == read(other / 'summary.json')['cases'][0]
    assert rows(other / 'L4/megamoe.csv') == [row]
    original = tmp_path / 'ref'
    run(original, '--megamoe', CALL, '--megamoe-reference')
    ref, = rows(original / 'L4/megamoe.csv')
    assert int(ref['aicpu_commands']) == 0
    assert ref['ep_payload_bytes'] == row['ep_payload_bytes']
    assert read(original / 'summary.json')['cases'][0]['work'] == read(out / 'summary.json')['cases'][1]['work']


def test_large_paired_forward_and_backward(tmp_path):
    raw = read_data(CALL)
    raw.update(tokens=4096, hidden=1024, intermediate=512, expert_rows=[2048]*4,
               dispatch_bytes=4194304, combine_bytes=8388608)
    for phase in ('forward', 'backward'):
        path = tmp_path / (phase+'.json')
        path.write_text(json.dumps(dict(raw, phase=phase)), encoding='utf8')
        output = tmp_path / phase
        run(output, '--megamoe', path)
        row, = rows(output / 'L4/megamoe.csv')
        assert row['direction'] == phase
        assert row['paired'] == str(phase == 'forward')
        assert float(row['ep_payload_bytes']) == 4194304+8388608


def test_preset_never_guesses_cp4_or_aicpu_roles(tmp_path):
    out = tmp_path / 'generic'
    args = ['--graph', GRAPH, '--schedule', EX/'training_dag_schedule.yaml', '--ports', EX/'training_dag_ports.yaml']
    info = run(out, *args, '--preset', 'ascend-moe')
    assert info['levels'] == ['L4']
    p = read(out/'preset.json')
    assert p['streaming_parts'] == ['pack_cp'] and p['panel_policy']=='paired'
    assert p['moe_dispatch'] is False and p['scatter']=='unchanged'
    assert len(rows(out/'L4/megamoe.csv')) == 2
    for profile in ('pangu-cp4', 'pangu-cp4-vision', 'pangu-cp4-physical'):
        assert 'CP4' in run(out, *args, '--preset', profile, fail=True)


@pytest.mark.parametrize('args', [
    ['--graph', GRAPH, '--megamoe', CALL],
    ['--megamoe', CALL, '--preset', 'ascend-moe'],
    ['--megamoe', CALL, '--baseline'],
    ['--graph', GRAPH, '--megamoe-reference'],
    ['--graph', GRAPH, '--preset', 'ascend-moe', '--baseline'],
])
def test_incompatible_modes_are_rejected(tmp_path, args):
    run(tmp_path/'invalid', *args, fail=True)


def test_empty_control_rules_are_not_a_fallback_for_external_communication():
    with pytest.raises(ValueError, match='Empty control rules'):
        DagSchedule(source={}, control=dict(clock_hz=1e9, cycles_per_command=128, rules=[]))
