"""Synthetic NPUSim SQLite captures. No simulator or NPU is required."""
from contextlib import closing
from copy import deepcopy
import hashlib
import json
import sqlite3

import pytest

from supernode_sim.npu_sim_db import read_kernel_db


@pytest.fixture
def capture(tmp_path):
    path = tmp_path / 'kernel #1.db'
    facts = dict(name='matmul', arch='v100', launch_id='0', contract_version=7,
                 frequency_ghz='1.65', ai_core_active=3, instrs_exec_num=5, exec_time_ticks='100')
    with closing(sqlite3.connect(path)) as db:
        db.execute('CREATE TABLE KernelInfo(KernelInfoAttr TEXT, KernelInfoVal)')
        db.execute('CREATE TABLE ExecutedInstructions(ExecInstrCoreId INTEGER, CoreTypeId INTEGER, '
                   'ExecInstrTickStart INTEGER, ExecInstrTickEnd INTEGER)')
        db.executemany('INSERT INTO KernelInfo VALUES (?, ?)', facts.items())
        db.executemany('INSERT INTO ExecutedInstructions VALUES (?, ?, ?, ?)', [
            (7, 3, 165, 200), (2, 2, 115, 180), (2, 1, 100, 110),
            (2, 1, 155, 160), (2, 2, 130, 130)])
        db.commit()
    return path, {'kernel_info': dict(kernel_total_clocks=100, ai_core_active='3',
                                      kernel_instructions_executed=5)}


def update(path, sql, params=()):
    with closing(sqlite3.connect(path)) as db:
        db.execute(sql, params)
        db.commit()


def test_read_only_sparse_ids_and_overlapping_subcores(capture):
    path, summary = capture
    original = deepcopy(summary)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    result = read_kernel_db(path, summary)
    assert result['sha256'] == digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert list(path.parent.iterdir()) == [path]
    assert summary == original
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result['name'] == 'matmul' and result['launch_id'] == 0
    assert result['arch'] == 'v100' and result['contract_version'] == 7
    assert result['frequency_ghz'] == 1.65
    assert result['observed_core_ids'] == [2, 7]
    assert result['observed_core_count'] == 2 and result['observed_subcore_count'] == 3
    assert result['observed_window']['window_fraction'] == 1
    first, second = result['cores']
    assert first['core_id'] == 2 and first['span_ticks'] == 80
    assert first['subcores']['AIC'] == dict(first_tick=100, last_tick=160, instruction_rows=2,
                                            span_ticks=60, window_fraction=.6)
    assert first['subcores']['AIV0']['span_ticks'] == 65
    assert second['subcores']['AIV1']['window_fraction'] == .35
    assert result['core_span_gap'] == dict(shortest=7, longest=2, gap_fraction=45/80)
    assert first['subcore_span_gap'] == dict(shortest='AIC', longest='AIV0', gap_fraction=5/65)
    assert second['subcore_span_gap'] is None


def test_partial_logging_and_v6_arch_alias(capture):
    path, summary = capture
    summary['kernel_info']['frequency_ghz'] = 1.65
    update(path, "UPDATE KernelInfo SET KernelInfoVal = 'ascend950pr_9599' WHERE KernelInfoAttr='arch'")
    update(path, "UPDATE KernelInfo SET KernelInfoVal = '6' WHERE KernelInfoAttr='contract_version'")
    update(path, 'DELETE FROM ExecutedInstructions WHERE ExecInstrCoreId = 2')
    result = read_kernel_db(str(path), summary)
    assert result['observed_core_count'] == 1 and result['observed_core_ids'] == [7]
    assert result['ai_core_active'] == 3 and result['instrs_exec_num'] == 5
    assert result['observed_window']['instruction_rows'] == 1
    assert result['observed_window']['window_fraction'] == .35
    assert result['core_span_gap'] is None


@pytest.mark.parametrize('field, value', [
    ('kernel_total_clocks', 100.2), ('kernel_total_clocks', 101),
    ('ai_core_active', True), ('ai_core_active', 4), ('kernel_instructions_executed', 7),
    ('kernel_instructions_executed', None), ('frequency_ghz', 1.66), ('frequency_ghz', None),
])
def test_summary_must_match_kernel_facts(capture, field, value):
    path, summary = capture
    summary['kernel_info'][field] = value
    with pytest.raises(ValueError, match=field):
        read_kernel_db(path, summary)


@pytest.mark.parametrize('field, value', [
    ('arch', 'other'), ('name', ' '), ('launch_id', -1), ('contract_version', 6.1),
    ('contract_version', 5), ('frequency_ghz', 'nan'), ('frequency_ghz', 0),
    ('ai_core_active', 0), ('instrs_exec_num', -1), ('exec_time_ticks', 0),
])
def test_invalid_kernel_metadata(capture, field, value):
    path, summary = capture
    update(path, 'UPDATE KernelInfo SET KernelInfoVal=? WHERE KernelInfoAttr=?', (value, field))
    with pytest.raises(ValueError, match=field):
        read_kernel_db(path, summary)


@pytest.mark.parametrize('sql', [
    "INSERT INTO KernelInfo VALUES ('launch_id', 0)",
    "DELETE FROM KernelInfo WHERE KernelInfoAttr='launch_id'",
    'DELETE FROM ExecutedInstructions',
    'UPDATE ExecutedInstructions SET ExecInstrTickStart = 1, ExecInstrTickEnd = 1',
    'INSERT INTO ExecutedInstructions VALUES (2, 1, 120, 119)',
    'INSERT INTO ExecutedInstructions VALUES (2, 1, 100, 201)',
    'INSERT INTO ExecutedInstructions VALUES (2, 1, NULL, 128)',
    'INSERT INTO ExecutedInstructions VALUES (2, 1, 126.5, 127)',
    'INSERT INTO ExecutedInstructions VALUES (2, 4, 120, 123)',
    'INSERT INTO ExecutedInstructions VALUES (-1, 1, 120, 123)',
])
def test_reject_invalid_facts_and_instructions(capture, sql):
    path, summary = capture
    update(path, sql)
    with pytest.raises(ValueError):
        read_kernel_db(path, summary)


def test_accept_only_standalone_static_tables(capture):
    path, summary = capture
    missing = path.with_name('absent.db')
    with pytest.raises(OSError):
        read_kernel_db(missing, summary)
    assert not missing.exists()
    update(path, 'ALTER TABLE KernelInfo RENAME TO Facts')
    update(path, 'CREATE VIEW KernelInfo AS SELECT * FROM Facts')
    with pytest.raises(ValueError, match='tables'):
        read_kernel_db(path, summary)
    path.with_name(path.name + '-wal').write_bytes(b'uncheckpointed')
    with pytest.raises(ValueError, match='static'):
        read_kernel_db(path, summary)
