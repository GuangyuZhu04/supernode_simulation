"""Import native simulator ledgers with rank-local order and complete peer sets."""

import csv
import json
from pathlib import Path

import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_export import write_dag_report
from supernode_sim.fidelity_replay import run_l4_replay
from supernode_sim.fidelity_replay_export import write_replay_report
from supernode_sim.mgraph_import import from_dag, from_l4
from supernode_sim.training_fidelity import load_fidelity_study, run_case


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


def test_dag_native_buckets_and_fused_ep(tmp_path):
    graph = Graph.model_validate(read_data(EXAMPLES / 'training_dag_synthetic.yaml'))
    compiler = Compiler(load_fidelity_study(EXAMPLES / 'training_dag_study.yaml'),
                        graph, 4, Mechanisms.detailed())
    summary, events = compiler.run()
    write_dag_report(tmp_path, [(compiler, summary, events)])
    data = from_dag(tmp_path / 'L4/events.csv', graph.rank)
    assert data['source']['status'] == 'assumed'
    assert data['collectives'] == {}
    by_id = {node['id']: node for node in data['nodes']}
    assert len(by_id) == len(events) > len(graph.nodes)
    assert max(n['end_us'] for n in by_id.values()) == pytest.approx(summary['step_s'] * 1e6)
    for event in events:
        node = by_id[str(event['id'])]
        assert node['kind'] == ('communication' if event['kind'] == 'hccl' else 'compute')
        assert node['deps'] == list(map(str, event['deps']))
        assert 'collective' not in node


def _write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_dag_order_uses_admission_and_keeps_cross_stream_dependencies(tmp_path):
    path = tmp_path / 'events.csv'
    row = dict(id=0, op='add', stream='x', kind='compute', deps='[2]', start_s=2e-6, end_s=3e-6)
    _write(path, [row, dict(row, id=1, deps='[]', start_s=0, end_s=1e-6),
                  dict(row, id=2, stream='y', deps='[]', start_s=0, end_s=2e-6)])
    nodes = from_dag(path, 12)['nodes']
    assert [n['id'] for n in nodes if n['stream'] == 'x'] == ['1', '0']
    assert nodes[-1]['deps'] == ['2']
    assert nodes[-1]['start_us'] == 2 and nodes[-1]['rank'] == 12
    with pytest.raises(ValueError, match='rank'):
        from_dag(path, True)


@pytest.mark.parametrize('invalid', [
    dict(id=1), dict(id=-2), dict(kind='nonsense'), dict(stream=' '),
    dict(deps='[true]'), dict(deps='[1,1]'), dict(deps='[42]'), dict(deps='[0]'),
    dict(start_s=-1), dict(end_s='nan'), dict(start_s=0.5), dict(end_s=1e308),
])
def test_reject_invalid_dag(tmp_path, invalid):
    path = tmp_path / 'events.csv'
    base = dict(id=1, op='a', stream='x', kind='compute', deps='[]', start_s=0, end_s=1)
    _write(path, [base, {**base, 'id': 0, 'start_s': 1, 'end_s': 2, **invalid}])
    with pytest.raises(ValueError):
        from_dag(path, 0)


def test_l4_native_uses_manifest_order_and_absolute_release(tmp_path):
    spec = EXAMPLES / 'l4_replay_operators.yaml'
    study = load_fidelity_study(EXAMPLES / 'training_fidelity_operators.yaml')
    result = run_l4_replay(study, [run_case(study, 'example', 8, 'L4')], spec)
    write_replay_report(result, tmp_path)
    path = tmp_path / 'operations.csv'
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    _write(path, rows[::-1])
    data = from_l4(path, spec)
    assert data['source']['status'] == 'assumed'
    assert data['collectives'] == {'expert_ag': [0, 2, 4, 6], 'group_sync': [0, 2, 4, 6]}
    nodes = {n['id']: n for n in data['nodes']}
    assert list(nodes) == [f"{r['op']}@{r['rank']}" for r in result['operations']]
    assert max(n['end_us'] for n in nodes.values()) == pytest.approx(result['summary']['window_s'] * 1e6)
    assert nodes['expert_ag@4']['release'] == {'offset_us': 28}
    assert 'release' not in nodes['expert_ag@0']
    assert nodes['experts@4']['deps'] == ['expert_ag@4']
    barriers = [n for n in nodes.values() if n.get('collective') == 'group_sync']
    assert len(barriers) == 4 and all(n['kind'] == 'communication' for n in barriers)
    assert any(n['end_us'] == n['start_us'] for n in barriers)


def test_l4_rejects_partial_duplicate_mismatched_and_asynchronous_groups(tmp_path):
    path = tmp_path / 'operations.csv'
    spec = tmp_path / 'window.json'
    op = dict(name='=gather', kind='allgather', stream='@net', ranks=[1, 3], shard_bytes=8)
    spec.write_text(json.dumps(dict(source={}, cards=4, operations=[op])), encoding='utf-8')
    a = dict(op="'=gather", kind='allgather', stream="'@net", rank=1, start_s=0, end_s=3e-6)
    b = dict(a, rank=3, start_s=2e-6)
    _write(path, [a, b])
    assert from_l4(path, spec)['nodes'][0]['id'] == '=gather@1'
    for rows in ([a], [a, a, b], [a, b, dict(b, rank=0)], [a, dict(b, stream='other')],
                 [a, dict(b, kind='compute')], [a, dict(b, rank=4)], [dict(a, end_s=1e-6), b]):
        _write(path, rows)
        with pytest.raises(ValueError):
            from_l4(path, spec)
