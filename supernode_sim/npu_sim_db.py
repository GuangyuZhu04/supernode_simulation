"""Read a static NPUSim kernel DB and compare its launch facts with summary.json."""
from __future__ import annotations

from contextlib import closing
import hashlib
import math
from pathlib import Path
import sqlite3


_SUBCORES = {1: 'AIC', 2: 'AIV0', 3: 'AIV1'}
_COUNTERS = {'exec_time_ticks': 'kernel_total_clocks', 'ai_core_active': 'ai_core_active',
             'instrs_exec_num': 'kernel_instructions_executed'}


def _integer(value, key: str, minimum: int = 1) -> int:
    # KernelInfo may contain text even when the underlying counter is integral.
    if isinstance(value, str) and value.strip().isdecimal():
        value = int(value)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if type(value) is not int or not minimum <= value <= 2**63 - 1:
        raise ValueError(f'{key} must be an integer >= {minimum}')
    return value


def _frequency(value) -> float:
    try:
        if type(value) in (int, float, str):
            frequency = float(value)
            if math.isfinite(frequency) and frequency > 0:
                return frequency
    except (ValueError, OverflowError):
        pass
    raise ValueError('frequency_ghz must be finite and positive')


def _kernel_info(db: sqlite3.Connection, summary: dict) -> dict:
    if not isinstance(summary, dict) or not isinstance(summary.get('kernel_info'), dict):
        raise ValueError('Expected a summary with kernel_info')
    info = summary['kernel_info']
    facts = {}
    for key, value in db.execute("""
        SELECT KernelInfoAttr, KernelInfoVal FROM KernelInfo
        WHERE KernelInfoAttr IN ('arch', 'contract_version', 'name', 'launch_id',
            'frequency_ghz', 'exec_time_ticks', 'ai_core_active', 'instrs_exec_num')
    """):
        if key in facts:
            raise ValueError(f'Duplicate KernelInfo attribute: {key}')
        facts[key] = value
    if facts.get('arch') not in ('v100', 'ascend950pr_9599'):
        raise ValueError('Unsupported or missing KernelInfo.arch')
    if not isinstance(facts.get('name'), str) or not facts['name'].strip():
        raise ValueError('KernelInfo.name must be a nonempty string')
    facts['contract_version'] = _integer(facts.get('contract_version'), 'contract_version')
    if facts['contract_version'] not in (6, 7):
        raise ValueError('Expected DB contract_version 6 or 7')
    facts['launch_id'] = _integer(facts.get('launch_id'), 'launch_id', 0)
    facts['frequency_ghz'] = _frequency(facts.get('frequency_ghz'))
    if 'frequency_ghz' in info and _frequency(info['frequency_ghz']) != facts['frequency_ghz']:
        raise ValueError('Summary frequency_ghz differs from KernelInfo.frequency_ghz')
    for key, field in _COUNTERS.items():
        facts[key] = _integer(facts.get(key), key)
        if facts[key] != _integer(info.get(field), field):
            raise ValueError(f'Summary {field} differs from KernelInfo.{key}')
    return facts


def _span(first: int, last: int, rows: int, ticks: int) -> dict:
    return dict(first_tick=first, last_tick=last, span_ticks=last - first,
                window_fraction=(last - first) / ticks, instruction_rows=rows)


def _span_gap(spans: dict) -> dict | None:
    """Compare lengths independently of start shifts, as in BiProf's tail hints."""
    if len(spans) < 2:
        return None
    shortest = min(spans, key=spans.get)
    longest = max(spans, key=spans.get)
    if not spans[longest]:
        return None
    return {'shortest': shortest, 'longest': longest,
            'gap_fraction': (spans[longest] - spans[shortest]) / spans[longest]}


def _instruction_spans(db: sqlite3.Connection, ticks: int) -> dict:
    # Check every row in the aggregate, including invalid inner instructions
    # that would otherwise disappear behind the first/last valid timestamps.
    groups = db.execute("""
        SELECT ExecInstrCoreId, CoreTypeId, MIN(ExecInstrTickStart), MAX(ExecInstrTickEnd),
               COUNT(*), MAX(typeof(ExecInstrCoreId) != 'integer' OR ExecInstrCoreId < 0
                 OR typeof(CoreTypeId) != 'integer' OR CoreTypeId NOT IN (1, 2, 3)
                 OR typeof(ExecInstrTickStart) != 'integer' OR ExecInstrTickStart < 0
                 OR typeof(ExecInstrTickEnd) != 'integer' OR ExecInstrTickEnd < ExecInstrTickStart)
        FROM ExecutedInstructions GROUP BY ExecInstrCoreId, CoreTypeId
        ORDER BY ExecInstrCoreId, CoreTypeId
    """)
    by_core = {}
    for core, kind, first, last, rows, invalid in groups:
        if invalid:
            raise ValueError('Invalid instruction timing or core ID/type in ExecutedInstructions')
        by_core.setdefault(core, {})[_SUBCORES[kind]] = _span(first, last, rows, ticks)
    if not by_core:
        raise ValueError('No executed instructions found in NPUSim DB')

    def envelope(spans):
        return _span(min(s['first_tick'] for s in spans), max(s['last_tick'] for s in spans),
                     sum(s['instruction_rows'] for s in spans), ticks)

    cores = [dict(core_id=core, subcores=units, **envelope(units.values()),
                  subcore_span_gap=_span_gap({name: s['span_ticks'] for name, s in units.items()}))
             for core, units in by_core.items()]
    observed = envelope(cores)
    if not 0 < observed['span_ticks'] <= ticks:
        raise ValueError('Observed instruction span must be positive and cannot exceed exec_time_ticks')
    # AI Core IDs and the launch counter ai_core_active can use distinct scopes.
    return dict(observed_core_count=len(cores), observed_core_ids=list(by_core),
                observed_subcore_count=sum(map(len, by_core.values())), cores=cores,
                observed_window=observed, core_span_gap=_span_gap({c['core_id']: c['span_ticks'] for c in cores}),
                span_basis='First start to last end including gaps, divided by launch exec_time_ticks.')


def _snapshot(path: Path) -> tuple:
    # The digest binds one self-contained file. Do not silently ignore pending
    # transactions when opening a snapshot with SQLite immutable=1.
    for suffix in ('-wal', '-journal'):
        sidecar = path.with_name(path.name + suffix)
        if sidecar.is_file() and sidecar.stat().st_size:
            raise ValueError('Expected a static SQLite DB without a WAL or rollback journal')
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def read_kernel_db(path: str | Path, summary: dict) -> dict:
    """Return launch metadata and raw instruction envelopes, including partial captures."""
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError('Expected one NPUSim SQLite file')
    before = _snapshot(path)
    try:
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
            db.execute('PRAGMA trusted_schema = OFF')
            # Only read ordinary tables, never evaluate a supplied view as launch data.
            tables = db.execute("""
                SELECT count(*) FROM sqlite_master WHERE type = 'table' AND sql LIKE 'CREATE TABLE %'
                AND name IN ('KernelInfo', 'ExecutedInstructions')
            """).fetchone()[0]
            if tables != 2:
                raise ValueError('Expected NPUSim KernelInfo and ExecutedInstructions tables')
            facts = _kernel_info(db, summary)
            facts.update(_instruction_spans(db, facts['exec_time_ticks']))
    except sqlite3.Error as exc:
        raise ValueError(f'Cannot read NPUSim SQLite DB: {exc}') from exc
    with path.open('rb') as stream:
        facts['sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    if _snapshot(path) != before:
        raise ValueError('NPUSim DB changed during analysis')
    return facts
