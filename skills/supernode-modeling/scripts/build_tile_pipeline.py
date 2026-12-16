#!/usr/bin/env python3
"""Replay a GEMM tile pipeline and optionally emit a scoped operator input."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if (ROOT / 'supernode_sim').is_dir():
    sys.path.insert(0, str(ROOT))

from supernode_sim.tile_pipeline import operator_document, simulate_tile_pipeline


def write_json(path: Path | None, value: dict):
    content = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if path is None:
        print(content, end='')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workload', type=Path)
    parser.add_argument('-o', '--output', type=Path)
    parser.add_argument('--operators-output', type=Path)
    parser.add_argument('--kernel')
    parser.add_argument('--trace-id')
    args = parser.parse_args(argv)
    try:
        options = (args.operators_output, args.kernel, args.trace_id)
        if any(value is not None for value in options) and not all(options):
            raise ValueError('Provide --operators-output, --kernel and --trace-id together')
        paths = [path.resolve() for path in (args.workload, args.output, args.operators_output) if path]
        if len(set(paths)) != len(paths):
            raise ValueError('Input, report and operator output must be different files')
        result = simulate_tile_pipeline(json.loads(args.workload.read_text(encoding='utf-8-sig')))
        if args.operators_output:
            operators = operator_document(result, kernel=args.kernel, trace_id=args.trace_id)
            write_json(args.operators_output, operators)
        write_json(args.output, result)
        return 0
    except (OSError, ValueError, OverflowError) as error:
        parser.exit(2, f'Tile pipeline: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
