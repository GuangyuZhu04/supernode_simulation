"""Regression checks for the synthetic ring probe."""
import pytest

from scripts.probe_training_contention import sweep


@pytest.fixture(scope='module')
def probe():
    rows, trace = sweep()
    indexed = {(r['order'], r['rs_direction'], r['rank2_ready_ms'], r['rs_offset_ms']): r
               for r in rows}
    assert len(indexed) == len(rows) == 90
    return indexed, rows, trace


def test_path_choice_and_start_phase(probe):
    cases, _, _ = probe
    solo = cases['paired', 'off', 0, 0]
    same = cases['paired', 'same', 0, 0]
    other = cases['paired', 'reverse', 0, 0]
    interleaved = cases['alternating', 'reverse', 0, 0]
    assert solo['rank0_finish_ms'] == pytest.approx(1.28888256)
    assert same['rank0_finish_ms'] == pytest.approx(2.53786512)
    assert other['rank0_finish_ms'] == pytest.approx(solo['rank0_finish_ms'])
    assert interleaved['rank0_finish_ms'] == pytest.approx(same['rank0_finish_ms'])
    assert (other['ag_cross_pct'], other['shared_tx_pairs']) == (50, 0)
    assert (interleaved['ag_cross_pct'], interleaved['shared_tx_pairs']) == (100, 8)
    assert cases['paired', 'same', 0, 2]['rank0_finish_ms'] == pytest.approx(solo['rank0_finish_ms'])


def test_late_participant_only_delays_first_bucket(probe):
    cases, _, _ = probe
    solo, late = cases['paired', 'off', 0, 0], cases['paired', 'off', 8, 0]
    assert late['ag1_end_ms'] - solo['ag1_end_ms'] == pytest.approx(8)
    assert late['ag2_increment_ms'] == pytest.approx(solo['ag2_increment_ms'])


def test_trace_pids_match_one_based_sweep_rows(probe):
    _, rows, trace = probe
    events = trace['traceEvents']
    pids = {e['pid'] for e in events if e['name'] == 'process_name'}
    assert len(pids) == 6
    for pid in pids:
        ag = [e for e in events if e['pid'] == pid and e.get('cat') == 'ring.AG']
        assert len(ag) == 8 * 7 * 2
        rank0 = [e for e in ag if 0 in (e['args']['sender'], e['args']['receiver'])]
        finish_ms = max(e['ts'] + e['dur'] for e in rank0) / 1000
        assert finish_ms == pytest.approx(rows[pid - 1]['rank0_finish_ms'])
