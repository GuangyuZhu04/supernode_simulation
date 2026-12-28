"""Traffic and expert shapes come from a common source, before any timing is known."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys

import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_export import write_dag_report
from supernode_sim.fidelity_dag_schedule import DagSchedule
from supernode_sim.fidelity_ports import PortModel
from supernode_sim.fidelity_workload import WorkloadPlan, materialize
from supernode_sim.training_fidelity import load_fidelity_study

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / 'examples'


def raw(tag):
    return read_data(EX / f'training_dag_{tag}.yaml')


def build(level=4, *, load=None, extra=None, raw_graph=None):
    graph = Graph.model_validate(raw_graph or raw('synthetic'))
    plan = DagSchedule.model_validate(
        dict(raw('physical'), **(extra or {}), workload=load or raw('workload'))
    )
    original = plan.model_dump_json(), graph.model_dump_json()
    c = Compiler(
        load_fidelity_study(EX / 'training_dag_precision.yaml'),
        graph,
        level,
        Mechanisms.detailed(),
        ports=PortModel.model_validate(raw('ports')),
        schedule=plan,
    )
    assert original == (plan.model_dump_json(), graph.model_dump_json())
    return c


@pytest.mark.parametrize('level', range(5))
def test_conserved_expert_tokens_and_dma(level, tmp_path):
    c = build(level, extra=dict(board=raw('board')['board'], host=raw('host')['host']))
    result, events = c.run()
    info = c.workload_report['expert_flows'][0]
    assert info['assigned_rows'] == 2048 and info['local_rows'] == 1024
    assert info['expert_rows'] == [[320, 320, 256, 256], [192, 256, 224, 224]]
    assert all(
        v['remote_rows_per_group'] == 1024 and v['sent_bytes_per_group'] == 524288
        for v in info['transfers']
    )
    assert result['io']['d2h_bytes'] == result['io']['h2d_bytes'] == 8 * 262144
    assert result['physical']['payload_bytes'] == 41308672
    assert result['io']['scope'] == 'shared_host'
    write_dag_report(tmp_path, [(c, result, events)])
    if level:
        assert len(result['io']['buffers']) == 8 and result['io']['peak_staging_bytes']['h0'] == 524288
        assert (tmp_path / f'L{level}' / 'offload.csv').exists()
        assert result['mgraph_max_error_s'] < 1e-12
        for rank in range(8):
            by = {e['node']: e for e in c.rank_events if e['rank'] == rank}
            assert by[29]['start_s'] >= by[5]['end_s']
            assert by[30]['start_s'] >= max(by[18]['end_s'], by[29]['end_s'])
            assert by[25]['start_s'] >= by[30]['end_s']
            assert by[29]['io_direction'] == 'd2h' and by[30]['io_direction'] == 'h2d'
            assert by[29]['end_s'] - by[29]['start_s'] >= 262144 / 4e10 - 1e-12
            rows = 1152 if rank % 2 == 0 else 896
            for idx in [12, 14, 20]:
                r = c.detail[by[idx]['recipe']][0]['result']
                assert r['rows'] == rows
            send = sum(x['size'] for i in [11, 13] for x in by[i]['legs'])
            reverse = sum(x['size'] for i in [15, 16] for x in by[i]['legs'])
            assert send == (448 if rank % 2 == 0 else 576) * 512
            assert reverse == (576 if rank % 2 == 0 else 448) * 512
            if rank in [4, 5]:
                assert c.detail[by[5]['recipe']][0]['result']['pairs'] == 246272


def test_uneven_chunks_with_reused_operation_label():
    load = raw('workload')
    g = raw('synthetic')
    # Two calls with one label and distinct directed byte matrices.
    g['nodes'][13]['op'] = 'DispatchA'
    g['nodes'].append(dict(id=99, stream='last', op='DispatchB', phase='F', recipe='ep_half', deps=[28]))
    load['expert_flows'][0]['assignments'][0] = [127, 192, 128, 128, 65, 128, 128, 128]
    c = build(raw_graph=g, load=load)
    _, ev = c.run()
    q = [sum(leg['size'] for leg in x['legs']) for x in ev if x['op'] == 'DispatchA']
    assert q == [224 * 512, 225 * 512]


@pytest.mark.parametrize('idle', [0, 1])
def test_all_empty_participant_keeps_collective_dependencies_but_reads_no_weights(idle):
    data = raw('workload')
    row = [0] * 4 + [256] * 4 if idle == 0 else [256] * 4 + [0] * 4
    data['expert_flows'][0]['assignments'] = [row, row]
    c = build(load=data, extra=dict(board=raw('board')['board']))
    summary, events = c.run()
    assert summary['mgraph_max_error_s'] < 1e-12
    for event in c.rank_events:
        if event['node'] in (12, 14, 20):
            if event['rank'] % 2 == idle:
                assert event['empty_expert_group'] and not event['legs']
                assert event['start_s'] == event['end_s'] and not event['flops']
            else:
                assert event['end_s'] > event['start_s'] and event['flops'] > 0
    assert summary['work']['flops'] > 0


@pytest.mark.parametrize(
    'case',
    [
        'diagonal',
        'bad_owner',
        'wrong_sum',
        'unknown_node',
        'bad_tokens',
        'cp_split',
        'skip_grad',
        'mixed_load',
        'double_traffic',
        'too_small',
        'duplicate',
        'reverse',
    ],
)
def test_failed_load_assumptions_are_explicit(case):
    data = raw('workload')
    flow = data['expert_flows'][0]
    extra = {}
    if case == 'diagonal':
        p = raw('physical')['physical']
        p['collectives']['CPIn']['matrices'][0][0][0] = 1
        extra.update(physical=p)
    elif case == 'bad_owner':
        flow['owners'] = [0] * 8
    elif case == 'wrong_sum':
        flow['assignments'][0][0] += 1
    elif case == 'unknown_node':
        flow['exchanges'][0]['nodes'][0] = 1000
    elif case == 'bad_tokens':
        data['packing'][0]['lengths'] = [513]
    elif case == 'cp_split':
        data['packing'][0]['ranks'] = [4]
    elif case == 'skip_grad':
        flow['compute'] = [12, 20]
    elif case == 'mixed_load':
        data['packing'][0]['ranks'] = [2, 3]
    elif case == 'double_traffic':
        flow['exchanges'][0]['nodes'][0] = 18
    elif case == 'too_small':
        data['host_links']['staging_bytes'] = 1
    elif case == 'duplicate':
        data['activations'] *= 2
    elif case == 'reverse':
        data['activations'][0]['restore_after'] = 28
    with pytest.raises(ValueError):
        build(load=data, extra=extra).run()


def test_adaptive_primary_packing_does_not_affect_unselected_ranks():
    g = Graph.model_validate(raw('synthetic'))
    plan = DagSchedule.model_validate({'source': {}, 'ranks': {'mode': 'adaptive'}})
    work = WorkloadPlan(source={}, packing=[dict(nodes=[5], ranks=[0, 1], lengths=[1024], cp_group='cp')])
    changed, schedule, _ = materialize(g, plan, work)
    assert g.nodes[5].recipe == 'attention'
    assert changed.nodes[5].recipe != 'attention'
    assert {v.rank: v.by_node[5] for v in schedule.ranks.variants} == dict.fromkeys(
        range(2, 8), 'attention'
    )


def test_resolved_workload_cli_round_trip_without_double_charging(tmp_path):
    cli = ROOT / 'skills/supernode-modeling/scripts/run_training_dag.py'
    study = EX / 'training_dag_precision.yaml'

    def run(dest, graph, config, extra):
        subprocess.run(
            [
                sys.executable,
                '-X',
                'utf8',
                cli,
                study,
                '--graph',
                graph,
                '--ports',
                EX / 'training_dag_ports.yaml',
                '--schedule',
                config,
                '--levels',
                'L4',
                '-o',
                dest,
                *extra,
            ],
            check=True,
            cwd=tmp_path,
            capture_output=True,
        )

    a, b = tmp_path / 'a', tmp_path / 'b'
    run(
        a,
        EX / 'training_dag_synthetic.yaml',
        EX / 'training_dag_physical.yaml',
        ['--workload', EX / 'training_dag_workload.yaml'],
    )
    run(b, a / 'graph.resolved.json.gz', a / 'schedule.resolved.json', [])
    assert (a / 'workload_audit.json').is_file() and not (b / 'workload_audit.json').is_file()
    assert (a / 'L4/rank_events.csv').read_bytes() == (b / 'L4/rank_events.csv').read_bytes()
    with (a / 'L4/offload.csv').open(encoding='utf-8-sig') as f:
        assert len(list(csv.DictReader(f))) > 0
    graph = json.loads(gzip.decompress((a / 'graph.resolved.json.gz').read_bytes()))
    assert len(graph['nodes']) == 31
