"""Compare operation-level edits with independent packet replay on synthetic windows."""

import json
from pathlib import Path

import pytest

from supernode_sim.fidelity_replay import run_l4_replay
from supernode_sim.fidelity_replay_export import write_replay_report
from supernode_sim.mgraph import Edit, Execution, Replay
from supernode_sim.mgraph_import import from_l4
from supernode_sim.training_fidelity import load_fidelity_study, run_case


def _window(count, halve=None):
    ranks = list(range(count))
    ops = [
        dict(name=f'expert{i}', kind='compute', ranks=[i], stream='core',
             duration_us=(20, 12, 10)[i] * (0.5 if i == halve else 1))
        for i in ranks
    ]
    ops.extend([
        dict(name='handoff', kind='compute', ranks=ranks, stream='core', duration_us=1),
        dict(name='combine', kind='alltoallv', ranks=ranks, stream='ep', after=['handoff'],
             matrix_bytes=[[4032 if i != j else 0 for j in ranks] for i in ranks]),
        dict(name='residual', kind='compute', ranks=ranks, stream='core', after=['combine'], duration_us=4),
    ])
    # Each 4032 B payload plus header takes 4 us to serialize. Only rank 1
    # uses the same port for both destinations in the three-rank window.
    ports, routes = {}, []
    for i in ranks:
        for j in ranks:
            if i != j:
                name = 'tx1' if i == 1 else f'p{i}{j}'
                ports[name] = dict(domain='SU', rate_Bps=1_024_000_000, latency_us=1, credit_flits=0)
                routes.append(dict(src=i, dst=j, path=[name]))
    return dict(source={'status': 'assumed'}, model='example', cards=8, bundle_policy='exact',
                ports=ports, routes=routes, operations=ops)


@pytest.mark.parametrize('count', [2, 3])
def test_expert_speedups_against_packet_replay(tmp_path, count):
    study = load_fidelity_study(Path(__file__).resolve().parents[1] / 'examples/training_fidelity_operators.yaml')
    cases = [run_case(study, 'example', 8, 'L4')]
    spec = tmp_path / 'window.json'
    spec.write_text(json.dumps(_window(count)), encoding='utf-8')
    base = run_l4_replay(study, cases, spec)
    write_replay_report(base, tmp_path)
    raw = from_l4(tmp_path / 'operations.csv', spec)
    replay = Replay(Execution.model_validate(raw))
    assert replay.baseline.summary['step_us'] == pytest.approx(30)

    # Only the unedited window supplies timing to the operation-level model.
    early = replay.candidate([Edit(ids=['expert1@1'], duration_scale=0.5)])
    late = replay.candidate([Edit(ids=['expert0@0'], duration_scale=0.5)])
    early_l4 = run_l4_replay(study, cases, _window(count, halve=1))
    late_l4 = run_l4_replay(study, cases, _window(count, halve=0))
    assert early.summary['step_us'] == pytest.approx(early_l4['summary']['window_s'] * 1e6)
    assert early.summary['saved_us'] == pytest.approx(0)
    assert early.events['combine@1']['wait_us'] == pytest.approx(14)
    assert late.events['combine@0']['last_arrival_id'] == 'combine@1'
    actual_us = late_l4['summary']['window_s'] * 1e6
    if count == 2:
        assert actual_us == pytest.approx(22)
        assert late.summary['step_us'] == pytest.approx(actual_us)
    else:
        # The 1->2 packet originally clears tx1 before rank 0 arrives.
        # After the edit, two packets contend for tx1 at the same instant.
        first = next(h for h in base['hops'] if h['src'] == 1 and h['dst'] == 2)
        assert first['delivery_s'] < replay.baseline.events['combine@0']['start_us'] * 1e-6
        tx = [h for h in late_l4['hops'] if h['port'] == 'tx1']
        assert [h['arrival_s'] * 1e6 for h in tx] == pytest.approx([13, 13])
        queued_us = max(h['queue_s'] for h in tx) * 1e6
        assert queued_us == pytest.approx(4)
        assert actual_us == pytest.approx(26)
        # A fixed-body estimate may miss this queue. This bound is specific
        # to the single shared serializer in this fixture.
        assert abs(late.summary['step_us'] - actual_us) <= queued_us + 1e-9
        assert late.summary['saved_us'] > 0
