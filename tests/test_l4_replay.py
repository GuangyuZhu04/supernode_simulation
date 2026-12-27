"""Analytic timing, conservation, opt-in boundaries and CLI integration."""
import json
from pathlib import Path

import pytest

from supernode_sim import fidelity_replay
from supernode_sim.cli import main
from supernode_sim.config import read_data
from supernode_sim.fidelity_replay import run_l4_replay
from supernode_sim.fidelity_replay_fabric import ReplaySpec
from supernode_sim.training_fidelity import load_fidelity_study, run_case, run_training_fidelity


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'examples/training_fidelity_multirank.yaml'
WINDOW = ROOT / 'examples/l4_replay.yaml'
PORT = dict(domain='SU', rate_Bps=1e9, latency_us=0, credit_flits=0)


@pytest.fixture(scope='module')
def base():
    study = load_fidelity_study(EXAMPLE)
    case = run_case(study, 'tiny-moe', 8, 'L4')
    return study, case


def send(name='a', src=0, dst=1, size=1000, sl=0, **extra):
    return dict(name=name, kind='alltoallv', ranks=[src, dst], stream=name,
                matrix_bytes=[[0, size], [0, 0]], sl=sl, **extra)


def window(*ops, **options):
    return dict(operations=ops, source={'status': 'assumed'}, **options)


def run(base, *ops, **options):
    study, case = base
    # 1000 payload B / 1 GB/s = 1 us for PORT, with no other bottleneck.
    net = study.network.model_copy(update=dict(payload_bytes=1000, header_bytes=0, flit_bytes=100))
    study = study.model_copy(update=dict(network=net))
    if 'ports' not in options:
        options.update(ports={'out': PORT}, routes=[dict(src=0, dst=1, path=['out'])])
    return run_l4_replay(study, [case], window(*ops, **options))


def test_same_sl_fifo_nonpreemption_and_priority(base):
    ops = [send('a', size=2000, sl=2), send('b', sl=1, ready_us={0: .5})]
    fifo = run(base, *ops)
    ordered = run(base, *ops, arbitration='strict_priority')
    assert [h['op'] for h in fifo['hops']] == ['a', 'a', 'b']
    assert [h['op'] for h in ordered['hops']] == ['a', 'b', 'a']
    assert ordered['hops'][1]['start_s'] == pytest.approx(1e-6)
    assert ordered['messages'][1]['first_tx_s'] == pytest.approx(1e-6)
    assert ordered['messages'][1]['start_s'] == pytest.approx(.5e-6)
    assert ordered['summary']['window_s'] == pytest.approx(3e-6)
    assert sum(x['wire_bytes'] for x in ordered['port_sl']) == 3000
    assert fifo['ports'][0]['peak_backlog_bytes'] == 3000


def test_repeated_service_matches_uncached_replay_across_windows(base, monkeypatch):
    # Repeat full packets, then vary the tail, endpoint and port capacity.
    ops = [send(size=4123), send('b', 2, 3, size=2301)]
    routes = [dict(src=r, dst=r+1, path=['shared']) for r in (0, 2)]

    def replay(rate):
        return run(base, *ops, ports={'shared': dict(PORT, rate_Bps=rate)}, routes=routes)

    calls = []
    solve = fidelity_replay.max_min_rates

    def record(work, capacities):
        calls.append(work)
        return solve(work, capacities)

    monkeypatch.setattr(fidelity_replay, 'max_min_rates', record)
    first, second = replay(1e9), replay(2e9)
    assert first['summary']['window_s'] > second['summary']['window_s']
    cached_calls = len(calls)
    calls.clear()
    monkeypatch.setattr(fidelity_replay, '_MAX_CACHED_FLOWS', 0)
    assert first == replay(1e9)
    assert second == replay(2e9)
    assert cached_calls < len(calls)


def test_returned_credit_outlives_first_message_not_final_window(base):
    # A is done at 1 us. B can start on its stream immediately, but the
    # shared port has no credit until 4 us. B's own last return is at 8 us.
    data = run(base, send(), send('b', after=['a']),
               ports={'out': dict(PORT, credit_flits=10, credit_return_us=3)},
               routes=[dict(src=0, dst=1, path=['out'])])
    port, = data['ports']
    assert data['messages'][1]['start_s'] == pytest.approx(1e-6)
    assert data['messages'][1]['first_tx_s'] == pytest.approx(4e-6)
    assert port['credit_stall_s'] == pytest.approx(3e-6)
    assert port['peak_reserved_bytes'] == port['window_bytes'] == 1000
    assert data['summary']['window_s'] == pytest.approx(5e-6)


def test_next_packet_starts_before_first_delivery(base):
    data = run(base, send(size=2000), ports={'p': dict(PORT, latency_us=3)},
               routes=[dict(src=0, dst=1, path=['p'])])
    first, second = data['hops']
    assert second['start_s'] == first['end_s'] < first['delivery_s']
    assert data['summary']['window_s'] == pytest.approx(5e-6)


def test_store_forward_backpressure_and_mixed_padding(base):
    # A 201 B tail consumes three flits on the first link. The leading
    # packet keeps that credit until the downstream link finishes at 4 us.
    data = run(base, send(size=1201),
               ports={'a': dict(PORT, credit_flits=10, credit_return_us=0, latency_us=1),
                      'b': dict(PORT, rate_Bps=5e8)},
               routes=[dict(src=0, dst=1, path=['a', 'b'])])
    a, b = data['ports']
    assert a['credit_stall_s'] == pytest.approx(3e-6)
    assert (a['wire_bytes'], b['wire_bytes']) == (1300, 1201)
    assert data['summary']['window_s'] == pytest.approx(5.702e-6)
    assert data['summary']['wire_byte_hops'] == 2501


def test_port_sharing_vs_op_specific_route_and_no_double_charging(base):
    ops = [send(), send('b', 2, 3)]
    ports = dict(only=PORT, spare=PORT)
    routes = [dict(src=r, dst=r+1, path=['only']) for r in (0, 2)]
    shared = run(base, *ops, ports=ports, routes=routes)
    routes.append(dict(op='b', src=2, dst=3, path=['spare']))
    separate = run(base, *ops, ports=ports, routes=routes)
    assert shared['summary']['window_s'] == pytest.approx(2e-6)
    assert separate['summary']['window_s'] == pytest.approx(1e-6)
    assert shared['summary']['max_queue_s'] == pytest.approx(1e-6)
    assert separate['summary']['max_queue_s'] == 0


def test_communication_consumes_hbm_with_compute(base):
    study, case = base
    hw = study.hardware.model_copy(update={'hbm_Bps': 1e9})
    rates = study.assumptions.model_copy(update={'hbm_efficiency': 1.})
    slow = study.model_copy(update=dict(hardware=hw, assumptions=rates))
    compute = dict(name='producer', kind='compute', stream='core', ranks=[0], duration_us=1, hbm_bytes=1000)
    result = run((slow, case), compute, send())
    assert result['summary']['window_s'] == pytest.approx(2e-6)
    assert result['hops'][0]['end_s'] == pytest.approx(2e-6)
    assert result['operations'][0]['end_s'] == pytest.approx(2e-6)


def test_late_peer_and_consumer_gate_without_global_barrier(base):
    matrix = [[0, 1000, 0], [0, 0, 0], [0, 0, 0]]
    exchange = dict(name='a', kind='alltoallv', ranks=[0, 1, 2], stream='send',
                    matrix_bytes=matrix, ready_us={1: 5, 2: 100})
    local = dict(name='independent', kind='compute', ranks=[0], stream='core', duration_us=2)
    use = dict(local, name='consume', duration_us=1, after=['a'])
    data = run(base, exchange, local, use, dict(local, name='after', duration_us=1))
    row = next(x for x in data['operations'] if x['op'] == 'consume')
    assert row['local_ready_s'] == pytest.approx(2e-6)
    assert row['dependency_wait_s'] == pytest.approx(4e-6)
    assert row['end_s'] == pytest.approx(7e-6)
    assert data['operations'][-1]['end_s'] == pytest.approx(8e-6)
    assert data['summary']['window_s'] == pytest.approx(100e-6)


def test_packet_bundling_and_trace_cap_preserve_work(base):
    params = dict(ports={'p': dict(PORT, credit_flits=40)}, routes=[dict(src=0, dst=1, path=['p'])])
    full = run(base, send(size=3301), **params)
    small = run(base, send(size=3301), trace_limit=0, **params)
    bundled = run(base, send(size=3301), packets_per_event=3, **params)
    assert not small['hops'] and small['summary']['trace_truncated']
    assert full['ports'] == small['ports'] and full['port_sl'] == small['port_sl']
    assert full['operations'] == small['operations']
    assert full['summary']['events'] == 4 and bundled['summary']['events'] == 2
    for row in (full, small, bundled):
        assert row['summary']['packets'] == 4
        assert row['summary']['wire_byte_hops'] == 3400


def test_bad_routes_over_budget_and_no_credit_progress(base):
    with pytest.raises(ValueError, match='Missing route'):
        run(base, send(src=2))
    with pytest.raises(ValueError, match='max_hop_events'):
        run(base, send(size=4000), max_hop_events=3)
    with pytest.raises(ValueError, match='window'):
        run(base, send(), ports={'p': dict(PORT, credit_flits=1)}, routes=[dict(src=0, dst=1, path=['p'])])
    with pytest.raises(ValueError, match='stalled'):
        run(base, send(), send('b', 2, 3), ports={k: dict(PORT, credit_flits=10) for k in 'ab'},
            routes=[dict(src=0, dst=1, path=['a', 'b']), dict(src=2, dst=3, path=['b', 'a'])])


def test_unique_feasible_l4_and_opt_in_only(base):
    study, case = base
    cfg = window(send())
    for cases in ([], [case, case], [{**case, 'level': 'L3'}]):
        with pytest.raises(ValueError, match='matching L4'):
            run_l4_replay(study, cases, cfg)
    with pytest.raises(ValueError, match='feasible'):
        run_l4_replay(study, [{**case, 'status': 'infeasible'}], cfg)
    spec = ReplaySpec.model_validate(cfg)
    with pytest.raises(ValueError):
        run_l4_replay(study, [case], spec.model_copy(update={'chunk_bytes': 0}))
    a = run_training_fidelity(study, ['L1', 'L4'])
    b = run_training_fidelity(study, ['L1', 'L4'], l4_replay=cfg)
    assert b.pop('l4_replay')['summary']['ranks'] == 2
    assert a == b


def test_256_ranks_four_frames_with_concurrent_collective_groups():
    # Small payloads isolate the 256-rank mapping and cross-group dependencies.
    doc = read_data(EXAMPLE)
    doc.update(cards=[256], su_size=64, ep=8, fsdp=64)
    doc['hardware']['su_rtt_us'] = {64: 4.2}
    operations = []
    for i in range(32):
        group = list(range(i, 256, 32))
        operations.append(dict(name=f'ag{i}', kind='allgather', ranks=group,
                               stream='prefetch', shard_bytes=128))
    operations.append(dict(name='consume', kind='compute', ranks=list(range(256)),
                           stream='prefetch', duration_us=1))
    data = run_training_fidelity(doc, ['L4'], l4_replay=window(*operations, trace_limit=0))['l4_replay']
    assert data['summary']['ranks'] == 256
    assert data['summary']['messages'] == 256 * 7
    assert data['summary']['payload_bytes'] == 256 * 7 * 128
    assert {x['domain'] for x in data['ports']} == {'SU', 'SO', 'access'}
    ag_end = {row['rank']: row['end_s'] for row in data['operations'] if row['kind'] == 'allgather'}
    assert len(ag_end) == 256
    assert all(row['start_s'] == ag_end[row['rank']] for row in data['operations'][-256:])


def test_real_cli_and_automatic_routes(tmp_path, capsys):
    root = tmp_path / 'demo'
    args = ['training-fidelity', str(EXAMPLE), '--levels', 'L4', '--l4-replay', str(WINDOW), '-o', str(root)]
    assert main(args) == 0
    cli = json.loads(capsys.readouterr().out)
    data = json.loads((root/'l4_replay/result.json').read_text(encoding='utf8'))
    assert data == json.loads((root/'result.json').read_text(encoding='utf8'))['l4_replay']
    assert cli['l4_replay']['window_s'] == data['summary']['window_s']
    assert {p['domain'] for p in data['ports']} == {'SU', 'SO', 'access'}
    assert data['summary']['packet_hops'] == 4 * data['summary']['packets']
    assert data['summary']['payload_bytes'] == 50_700_288
    assert data['summary']['packets'] == 12_406
    assert len(data['hops']) == data['summary']['events'] == 49_624
    assert sum(p['events'] for p in data['port_sl']) == len(data['hops'])
    assert all(m['start_s'] <= m['first_tx_s'] <= m['end_s'] for m in data['messages'])
    assert sum(p['wire_bytes'] for p in data['ports']) == data['summary']['wire_byte_hops']
    assert all(p['peak_reserved_bytes'] <= p['window_bytes'] for p in data['ports'])
    assert (root/'l4_replay/replay.html').is_file()
    assert 'l4_replay/report.md' in (root/'report.md').read_text(encoding='utf8')
    assert main([*args, '--list-npusim-targets']) == 2
    assert main([x if x != 'L4' else 'L3' for x in args]) == 2
