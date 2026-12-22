"""Audit one isolated L4 window without depending on a particular simulation policy."""
import csv
import json
from pathlib import Path

import pytest

from supernode_sim.fidelity_replay_export import write_replay_report


def window():
    op = dict(op='get', kind='allgather', stream='io', sl=2, ready_s=0.,
              local_ready_s=0., start_s=0., end_s=3e-6, dependency_wait_s=0.,
              sent_bytes=64, received_bytes=64)
    return dict(
        model='../../unsafe</script><script>bad()', cards=8,
        source=dict(status='assumed', description='Synthetic'), config={},
        summary=dict(window_s=5e-6, reference_step_s=.005, ranks=2, operations=3, messages=2,
                     payload_bytes=128, wire_byte_hops=256, packets=2, packet_hops=2,
                     events=2, max_queue_s=1e-6, credit_stall_s=.5e-6, trace_truncated=True),
        operations=[dict(op, rank=0), dict(op, rank=7),
                    dict(op, rank=7, stream='core', sl=0, op='consume', kind='compute',
                         ready_s=1e-6, local_ready_s=1e-6, start_s=3e-6, end_s=5e-6,
                         dependency_wait_s=2e-6, sent_bytes=0, received_bytes=0)],
        messages=[dict(op='get', src=r, dst=7-r, sl=2, chunk=0, round=0, payload_bytes=64,
                       start_s=0., end_s=3e-6, packets=1) for r in (0, 7)],
        ports=[dict(port='=link', domain='SO', rate_Bps=128e6, latency_s=1e-6,
                    busy_s=2e-6, wire_bytes=256, peak_backlog_bytes=256, peak_reserved_bytes=128,
                    credit_stall_s=.5e-6, max_queue_s=1e-6, events=2)],
        hops=[dict(op='get', src=0, dst=7, sl=2, chunk=0, round=0, packet=0, count=1, hop=0,
                   port='=link', domain='SO', arrival_s=0., start_s=1e-6, end_s=2e-6,
                   delivery_s=3e-6, queue_s=1e-6, payload_bytes=64, wire_bytes=128)])


def exported(directory, filename):
    return json.loads((directory/filename).read_text(encoding='utf-8'))


def records(path: Path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def test_rank_and_port_tracks_use_distinct_timing_boundaries(tmp_path):
    data = window()
    path = write_replay_report(data, tmp_path/'window')
    out = path.parent
    assert path.name == 'report.md'
    assert exported(out, 'result.json') == data
    events = exported(out, 'timeline.json')['traceEvents']
    names = {e['pid']: e['args']['name'] for e in events if e['name'] == 'process_name'}
    threads = {(e['pid'], e['tid']) for e in events if e['name'] == 'thread_name'}
    spans = [e for e in events if e['ph'] == 'X']
    assert all((e['pid'], e['tid']) in threads for e in spans)
    a, b = [e for e in spans if e['cat'] == 'training.hccl']
    assert a['pid'] != b['pid']
    compute, = [e for e in spans if e['cat'] == 'training.compute']
    wait, = [e for e in spans if e['cat'] == 'training.wait']
    packet, = [e for e in spans if e['cat'] == 'network.transmit']
    assert compute['pid'] == wait['pid'] and 'Rank 7' in names[compute['pid']]
    assert (wait['ts'], wait['dur']) == (1, 2)
    assert wait['ts'] + wait['dur'] == compute['ts']
    assert compute['ts'] + compute['dur'] == pytest.approx(data['summary']['window_s'] * 1e6)
    assert packet['pid'] not in (a['pid'], b['pid'])
    # Only serialization is busy here. Queue and propagation stay in the arguments.
    assert (packet['ts'], packet['dur']) == (1, 1)
    assert packet['args']['delivery_s'] == 3e-6
    assert packet['args']['sl'] == 2
    for key in ('operations', 'messages', 'ports', 'hops'):
        assert len(records(out/(key+'.csv'))) == len(data[key])
    assert records(out/'ports.csv')[0]['port'] == "'=link"
    assert records(out/'ports.csv')[0]['wire_bytes'] == '256'
    page = (out/'replay.html').read_text(encoding='utf-8')
    assert data['model'] not in page
    view = json.loads(page.split('id="data">', 1)[1].split('</script>', 1)[0])
    assert view['model'] == data['model']
    assert view['summary']['trace_truncated'] is True
    assert view['operations'] == data['operations']


def test_empty_detail_still_exports_full_totals_and_csv_schema(tmp_path):
    data = window()
    data['hops'] = []
    write_replay_report(data, str(tmp_path))
    assert not records(tmp_path/'hops.csv')
    assert 'packet' in (tmp_path/'hops.csv').read_text(encoding='utf-8-sig').splitlines()[0]
    assert not any(e.get('cat') == 'network.transmit'
                   for e in exported(tmp_path, 'timeline.json')['traceEvents'])
    assert sum(int(p['wire_bytes']) for p in records(tmp_path/'ports.csv')) == 256
    assert not records(tmp_path/'port_sl.csv')
    assert records(tmp_path/'messages.csv')[0]['first_tx_s'] == ''


def test_full_sl_ledger_survives_truncated_hops_and_keeps_stall_types_separate(tmp_path):
    data = window()
    data['ports'][0].update(credit_enabled=False, credit_stall_s=0., buffer_stall_s=.5e-6)
    data['summary']['credit_stall_s'] = 0.
    data['messages'][0]['first_tx_s'] = 1e-6
    data['port_sl'] = [dict(port='=link', sl=2, events=2, packets=2, wire_bytes=256,
                            busy_s=2e-6, queue_sum_s=1e-6, max_queue_s=1e-6)]
    write_replay_report(data, tmp_path)
    port, = records(tmp_path/'ports.csv')
    assert port['credit_enabled'] == 'False'
    assert float(port['credit_stall_s']) == 0
    assert float(port['buffer_stall_s']) == .5e-6
    sl, = records(tmp_path/'port_sl.csv')
    assert sl['port'] == "'=link" and sl['sl'] == '2'
    assert int(sl['events']) == 2 > len(data['hops'])
    assert sl['wire_bytes'] == port['wire_bytes'] and sl['busy_s'] == port['busy_s']
    assert float(sl['queue_sum_s']) == 1e-6
    message = records(tmp_path/'messages.csv')[0]
    assert float(message['start_s']) < float(message['first_tx_s']) < float(message['end_s'])
    page = (tmp_path/'replay.html').read_text(encoding='utf-8')
    view = json.loads(page.split('id="data">', 1)[1].split('</script>', 1)[0])
    assert view['port_sl'] == data['port_sl']
    assert 'hops' not in view  # Never approximate per-SL totals from a prefix of hops.
