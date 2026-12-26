"""Rerun the structural PanGu sweep, followed by independent scoring and audit.

Use --list to review commands or --primary to refresh only primary and
baseline results within a previously generated study.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = Path('outputs/pangu-accuracy-v2')
PREDICT = 'scripts/predict_pangu_accuracy.py'


def experiments(primary=False):
    """The same working tree is used for all independent Python invocations."""
    for data in ['matched', 'issue6']:
        prefix = [PREDICT, '--dataset', data, '--steps']
        yield prefix + (
            ['base']
            if primary
            else ['base', 'streams', 'ranks', 'moe', 'fsdp', 'control', 'operators', 'gemm']
        )
        if not primary:
            chain = ['gemm', 'grouped']
            if data == 'matched':
                chain += ['layout']
            chain += ['phases']
            if data == 'matched':
                chain += ['panels']
            yield prefix + chain + ['--tiles', 'replay']
            if data == 'matched':
                for flags in [['--late'], ['--prefetch', '2'], ['--prefetch', '2', '--late']]:
                    yield prefix + ['fsdp', *flags]
                yield prefix + ['moe', '--wgrad', 'input']
                for cycles in ('1024', '4096'):
                    yield prefix + ['control', '--cycles', cycles]
                for flags in [
                    ['--balanced'],
                    ['--packing', 'reverse'],
                    ['--packing', 'four'],
                    ['--fabric', 'single-access'],
                ]:
                    yield prefix + ['phases', '--tiles', 'replay', *flags]
            yield prefix + ['phases', '--tiles', 'replay', '--fabric', 'single-so']
            if data == 'issue6':
                for flags in [['--balanced'], ['--packing', 'monitor'], ['--fabric', 'single-so']]:
                    yield prefix + ['panels', '--tiles', 'replay', *flags]
        args = prefix + ['panels', '--tiles', 'replay']
        if data == 'matched':
            args += ['--packing', 'four']
        yield args + ['--levels', '0', '1', '2', '3']
        yield args + ['--levels', '4', '--export']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--list', action='store_true')
    p.add_argument(
        '--primary', action='store_true', help='Requires existing ablation results for the report'
    )
    args = p.parse_args()
    commands = list(experiments(args.primary))
    commands.extend(
        [
            [str(OUT / 'gemm-study/run.py'), 'extract', 'predict', 'score'],
            ['scripts/verify_pangu_accuracy.py'],
            ['scripts/score_pangu_accuracy.py'],
            ['scripts/report_pangu_accuracy.py'],
            [
                'skills/supernode-modeling/scripts/skill_watermark.py',
                'stamp',
                str(OUT / 'report.md'),
                str(OUT / 'report.html'),
                str(OUT / 'gemm-study/report.md'),
            ],
        ]
    )
    for command in commands:
        print(subprocess.list2cmdline(['python', '-X', 'utf8', *command]), flush=True)
        if not args.list:
            subprocess.run([sys.executable, '-X', 'utf8', *command], check=True, cwd=ROOT)


if __name__ == '__main__':
    main()
