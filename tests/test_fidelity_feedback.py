"""Multi-channel collectives, credit sizing and opt-in closed-loop scheduling."""

from copy import deepcopy
import json
from pathlib import Path
import pytest

from supernode_sim.cli import main
from supernode_sim.config import read_data
from supernode_sim.fidelity_contention import replay
from supernode_sim.fidelity_feedback import aggregate_binding, bind_dag
from supernode_sim.fidelity_replay import run_l4_replay
from supernode_sim.training_fidelity import load_fidelity_study, run_case, run_training_fidelity

ROOT = Path(__file__).resolve().parents[1] / 'examples'
STUDY = ROOT / 'training_fidelity_operators.yaml'
WINDOW = ROOT / 'l4_replay_operators.yaml'


@pytest.fixture(scope='module')
def setup():
    study = load_fidelity_study(STUDY)
    return study, [run_case(study, 'example', 8, 'L4')]


def run(setup, *ops, **extra):
    return run_l4_replay(*setup, dict(operations=list(ops), source={}, **extra))


def ring(**changes):
    return dict(
        dict(name='ag', kind='allgather', shard_bytes=65537, stream='ag', ranks=[0, 2, 4, 6]), **changes
    )


def test_uneven_split_conserves_all_directions_and_channels(setup):
    ranks = [0, 2, 4, 6]
    op = ring(rings=[ranks, ranks[::-1]])
    z = run(setup, op, chunk_bytes=20000)
    assert z['summary']['payload_bytes'] == 4 * 3 * 65537
    assert all(x['sent_bytes'] == x['received_bytes'] == 3 * 65537 for x in z['operations'])
    for ch, peer, size in [(0, 2, 32769), (1, 6, 32768)]:
        msgs = [r for r in z['messages'] if r['src'] == 0 and r['channel'] == ch]
        assert {r['dst'] for r in msgs} == {peer}
        assert sum(r['payload_bytes'] for r in msgs) == size * 3
    for bad in ([[0, 2, 4, 4]], [[0, 1, 2, 3]]):
        with pytest.raises(ValueError, match='permutation'):
            run(setup, ring(rings=bad))


def test_parallel_paths_can_use_channel_routes_and_fallback(setup):
    port = dict(domain='SU', rate_Bps=1e10, latency_us=1)
    routes = [
        dict(src=0, dst=1, path=['fwd']),
        dict(src=1, dst=0, path=['rev']),
        dict(src=0, dst=1, op='ag', channel=1, path=['stripe']),
    ]
    z = run(
        setup,
        ring(ranks=[0, 1], rings=[[0, 1], [1, 0]], shard_bytes=100),
        routes=routes,
        ports=dict(fwd=port, rev=port, stripe=port),
    )
    assert {r['port'] for r in z['hops'] if r['src'] == 0} == {'fwd', 'stripe'}
    assert next(x for x in z['ports'] if x['port'] == 'rev')['events'] == 2
    routes[-1]['channel'] = 2
    with pytest.raises(ValueError, match='ring index'):
        run(setup, ring(ranks=[0, 1]), routes=routes, ports=dict(fwd=port, rev=port, stripe=port))


def test_local_barrier_and_late_peer_do_not_get_counted_as_payload(setup):
    late = dict(name='sync', kind='barrier', ranks=[0, 2], stream='core', ready_us={2: 15})
    gemm = dict(
        name='get',
        kind='compute',
        ranks=[0],
        stream='core',
        kernel=dict(kind='gemm', m=512, n=512, k=256, dtype='bf16', implementation='q_up'),
    )
    z = run(setup, late, gemm)
    assert z['summary']['payload_bytes'] == 0
    assert z['operations'][0]['end_s'] == pytest.approx(15e-6)
    assert z['operations'][-1]['start_s'] == pytest.approx(15e-6)
    assert z['kernel_details']['get']['matched']
    assert z['operations'][-1]['kernel_hbm_bytes'] == z['kernel_details']['get']['hbm_bytes']
    ag = run(setup, ring(ready_us={2: 15}))
    assert ag['summary']['max_group_skew_s'] == pytest.approx(15e-6)
    assert max(r['peer_gap_s'] for r in ag['messages']) == pytest.approx(15e-6)
    with pytest.raises(ValueError):
        run(setup, dict(gemm, duration_us=1))


def test_credit_aware_and_exact_preserve_wire_and_limit_batch_loss(setup):
    op = ring(shard_bytes=4096 * 64)

    def go(mode, **kwargs):
        return run(setup, op, bundle_policy=mode, packets_per_event=16, **kwargs)['summary']

    fixed = go('fixed')
    exact = go('exact')
    auto = go('credit_aware')
    for key in ('packets', 'packet_hops', 'wire_byte_hops', 'payload_bytes'):
        assert fixed[key] == exact[key] == auto[key]
    assert exact['events'] == exact['packet_hops']
    assert auto['max_bundle_packets'] == 2
    assert auto['events'] * 2 == exact['events']
    assert abs(auto['window_s'] - exact['window_s']) < abs(fixed['window_s'] - exact['window_s'])
    assert go('credit_aware', max_bundle_loss=0.0)['max_bundle_packets'] == 1
    with pytest.raises(ValueError, match='max_hop_events'):
        go('exact', max_hop_events=auto['events'])


def test_guarded_bundles_protect_arbitration_at_shared_ports(setup):
    a = ring(shard_bytes=16 * 4096)
    b = ring(name='rs', kind='reducescatter', stream='rs', shard_bytes=4096 * 13 + 20)
    cfg = dict(bundle_policy='guarded', packets_per_event=16)
    solo = run(setup, a, **cfg)
    assert solo['summary']['max_bundle_packets'] == 2
    assert not solo['summary']['guarded_ports']
    shared = run(setup, a, b, **cfg)
    exact = run(setup, a, b, bundle_policy='exact')
    assert shared['summary']['guarded_ports']
    assert shared['summary']['max_bundle_packets'] == 1
    for key in ('operations', 'ports', 'messages', 'hops', 'port_sl'):
        assert shared[key] == exact[key]
    with pytest.raises(ValueError, match='max_hop_events'):
        run(setup, a, b, max_hop_events=shared['summary']['packet_hops'] - 1, **cfg)


def test_full_step_replaces_work_once_and_reruns_overlap(setup, tmp_path, capsys):
    base = setup[1][0]
    spec = read_data(WINDOW)
    ref = deepcopy(spec)
    ref.pop('step_feedback')
    assert run_training_fidelity(STUDY, ['L4'], l4_replay=ref)['cases'][0] == base
    out = tmp_path / 'demo'
    assert main(['training-fidelity', str(STUDY), '--l4-replay', str(WINDOW), '-o', str(out)]) == 0
    cli = json.loads(capsys.readouterr().out)
    study = json.loads((out / 'result.json').read_text(encoding='utf8'))
    assert study['l4_reference'] == base
    c = study['cases'][-1]
    f = c['replay_feedback']
    assert f == cli['step_feedback'] == study['l4_replay']['step_feedback']
    assert f['coverage'] == 0.25
    assert c['comm_service_by_collective_s'][f['target']] == pytest.approx(
        0.75 * f['reference_service_s'] + f['replacement_s']
    )
    assert c['step_time_s'] > base['step_time_s']
    assert c['step_time_s'] != pytest.approx(base['step_time_s'] + study['l4_replay']['summary']['window_s'])
    assert c['phase_graph']['adam']['end_s'] == pytest.approx(c['step_time_s'])
    assert c['tokens_per_s'] == pytest.approx(c['workload']['effective_tokens'] / c['step_time_s'])
    assert sum(c['operator_trace']['activity']['totals_s'].values()) == pytest.approx(c['step_time_s'])
    assert (out / 'l4_replay' / 'kernels.csv').is_file()
    assert f['covered_su_bytes'] == f['covered_so_bytes'] == 152064
    assert c['su_sent_bytes'] + c['so_sent_bytes'] == pytest.approx(
        base['su_sent_bytes'] + base['so_sent_bytes']
    )
    assert c['su_sent_bytes'] > base['su_sent_bytes']
    for k in ('hbm_access_bytes', 'training_flops_per_step'):
        assert c[k] == base[k]
    assert all('replay_feedback' not in m for m in study['cases'][:-1])


def test_feedback_separates_late_arrival_and_early_transfers_across_ranks():
    spec = read_data(WINDOW)
    spec['trace_limit'] = 0  # Decomposition must not depend on exported hops.
    cases = []
    for rank in (0, 4, 6):
        spec['step_feedback']['rank'] = rank
        result = run_training_fidelity(STUDY, ['L4'], l4_replay=spec)
        cases.append(result['cases'][0])
    assert len({c['step_time_s'] for c in cases}) == 1
    feedback = cases[0]['replay_feedback']
    assert feedback['mode'] == 'collective_body'
    for c in cases[1:]:
        assert c['replay_feedback'] == {**feedback, 'rank': c['replay_feedback']['rank']}
    call, = feedback['calls']
    rows = {p['rank']: p for p in call['participants']}
    assert call['last_arrival_ranks'] == [4]
    assert call['rendezvous_s'] == pytest.approx(28e-6)
    assert call['pre_rendezvous_messages'] == 6
    assert feedback['replacement_s'] == call['body_s'] == pytest.approx(6.9096e-6)
    assert rows[6]['body_s'] < call['body_s']
    assert rows[4]['wait_s'] == rows[4]['early_inflight_s'] == 0
    assert rows[0]['early_inflight_s'] == pytest.approx(4.665081875e-6)
    assert 0 < rows[0]['wait_s'] < rows[0]['pre_rendezvous_s']
    for row in rows.values():
        assert row['rank_window_s'] == pytest.approx(row['wait_s'] + row['early_inflight_s'] + row['body_s'])
    spec['step_feedback'].update(mode='rank_window', rank=0)
    legacy = run_training_fidelity(STUDY, ['L4'], l4_replay=spec)
    old = legacy['cases'][0]['replay_feedback']
    assert old['replacement_s'] == rows[0]['rank_window_s']
    assert old['adjusted_step_s'] > feedback['adjusted_step_s']
    assert legacy['l4_replay']['operations'] == result['l4_replay']['operations']
    assert legacy['l4_replay']['messages'] == result['l4_replay']['messages']


def test_feedback_uses_per_call_tails_and_group_mean_traffic(setup):
    case = setup[1][0]
    # Rank 0 sends only locally on this ring, rank 2 only across SU boundaries.
    first = ring(ready_us={4: 28})
    second = ring(name='ag2', ready_us={6: 100})
    binding = dict(target='fsdp_ag_expert', operations=['ag2', 'ag'], rank=0, repeats=2)
    window = run(setup, first, second, step_feedback=binding)
    result = aggregate_binding(case, window)
    window['config']['step_feedback']['rank'] = 2
    assert aggregate_binding(case, window) == {**result, 'rank': 2}
    assert result['covered_su_bytes'] == result['covered_so_bytes'] == 2 * 3 * 65537
    assert result['sampled_packets'] == window['summary']['packets'] * 2 / 4
    assert result['sampled_wire_byte_hops'] == window['summary']['wire_byte_hops'] * 2 / 4
    assert result['replacement_s'] == pytest.approx(2 * sum(c['body_s'] for c in result['calls']))
    assert result['replacement_s'] < 100e-6
    second.update(stream='independent', ready_us={4: 28})
    with pytest.raises(ValueError, match='overlapping'):
        aggregate_binding(case, run(setup, first, second, step_feedback=binding))


def test_sparse_feedback_does_not_block_on_idle_group_members_or_early_completions():
    study = read_data(STUDY)
    study['sequence_length'] = 2048  # CP = 4
    matrix = [[0] * 4 for _ in range(4)]
    matrix[0][1], matrix[1][2] = 4096, 2048
    op = dict(name='kv', stream='cp', kind='alltoallv', ranks=[0, 1, 2, 3],
              matrix_bytes=matrix, ready_us={2: 20, 3: 90})
    window = dict(source={}, operations=[op], step_feedback=dict(
        rank=2, target='cp_kv_and_dkv', operations=['kv']))
    result = run_training_fidelity(study, ['L4'], l4_replay=window)
    feedback = result['l4_replay']['step_feedback']
    call, = feedback['calls']
    assert feedback['covered_bytes'] == 6144 / 4
    assert call['last_arrival_ranks'] == [2]
    assert call['rendezvous_s'] == pytest.approx(20e-6)
    assert call['participants'][0]['end_s'] < call['rendezvous_s']
    assert call['participants'][0]['body_s'] == 0
    assert call['participants'][3]['rank_window_s'] == 0
    assert feedback['replacement_s'] == pytest.approx(
        result['l4_replay']['messages'][1]['end_s'] - 20e-6
    )


@pytest.mark.parametrize(
    'change',
    [
        dict(rank=1),
        dict(repeats=5),
        dict(operations=['attention']),
        dict(target='fsdp_rs_expert'),
        dict(target='fsdp_ag_dense'),
    ],
)
def test_incompatible_aggregate_bindings_fail(change):
    doc = read_data(WINDOW)
    doc['step_feedback'].update(change)
    with pytest.raises(ValueError):
        run_training_fidelity(STUDY, ['L4'], l4_replay=doc)


def test_dag_binding_preserves_resource_demands_and_propagates_late_rank(setup):
    window = run(setup, ring(ready_us={2: 100}))
    events = [
        dict(
            id=1,
            deps=[],
            stream='prefetch',
            startup_s=1e-6,
            collective='allgather',
            ranks=[0, 2, 4, 6],
            legs=[dict(size=3 * 65537, duration_s=2e-6, work={'mem': 100})],
        ),
        dict(id=2, deps=[1], stream='core', startup_s=1e-6, legs=[]),
    ]
    bound = bind_dag(events, window, 0, {1: ['ag']})
    assert len(events[0]['legs']) == 1
    assert bound[0]['legs'][0] == events[0]['legs'][0]
    x, y = replay(bound, {'mem': 1e8})
    assert x['end_s'] == pytest.approx(window['operations'][0]['end_s'])
    assert y['start_s'] == x['end_s']
    with pytest.raises(ValueError):
        bind_dag(bound, window, 0, {1: ['ag']})
    events[0]['legs'][0]['size'] -= 1
    with pytest.raises(ValueError, match='volume'):
        bind_dag(events, window, 0, {1: ['ag']})
