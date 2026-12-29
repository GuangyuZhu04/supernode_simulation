"""Score frozen CP4 predictions against both historical runs, including layer samples."""
# ruff: noqa: E402
from __future__ import annotations

import argparse
from collections import defaultdict
from math import fsum
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import score_pangu_accuracy as score
from scripts.assess_pangu_schedule import audit, check, frozen, fusion, read, records, split_error, write

RUNS = ('8', '9')
DEFAULT = ROOT / 'outputs/pangu-compute-v4'
SOURCE = ROOT / 'outputs/pangu-schedule-v3/matched/selected/L4'
ORDER = ('baseline', 'streaming', 'moves', 'dispatch', 'panels', 'experts',
         'vision_staged', 'vision', 'external_staged', 'external')


def layers(events, observed):
    groups = defaultdict(list)
    for e in events:
        if e['phase'] in ('F2', 'B2') and e['kind'] != 'hccl':
            groups[e['phase'][0] + str(e['layer'])].append(e)
    rows = []
    expected = {f'{d}{n}' for d in 'FB' for n in (7, 15, 36, 37)}
    for obs in observed:
        key = obs['windows']
        if key in expected:
            v = score.union_ms(groups[key])
            if v is None:
                raise ValueError(f'Missing layer {key}')
            row = dict(window=key, pred=v)
            for x in RUNS:
                y = float(obs[f'real{x}_ms'])
                row.update({f'real{x}': y, f'delta{x}': v-y})
            rows.append(row)
    if len(rows) != len(expected) or set(r['window'] for r in rows) != expected:
        raise ValueError('Expected eight matching forward/backward samples')
    return rows


def compare(folder, ref, base):
    q, ev = frozen(folder)
    audit(folder, q, ev)
    summary, details = score.score(folder, ref)
    work = q['work']
    for k in ('flops', 'SU', 'SO'):
        check(work[k], base[k], k)
    expected = read(folder / 'experiment.json')['lifecycle'].get('scatter', {}).get('saved_hbm_bytes', 0)
    check(base['HBM'] - expected, work['HBM'], 'HBM bytes')
    windows = layers(ev, ref['layers'])
    calc = {r['key']: r for r in details if r['kind'] == 'compute'}
    m = fusion(ev)
    check(m['body_ms'], summary['moe_b_ms'], 'backward union')
    info = dict(stage=summary['step'], hbm_TB=work['HBM']/1e12, saved_bytes=expected,
                moe_commands=q.get('moe_dispatch', {}).get('commands', 0),
                moe_queue_ms=q.get('moe_dispatch', {}).get('control_queue_sum_s', 0) * 1e3,
                bwd_external_ms=m['hccl_ms'])
    for key in ('compute', 'moe_f', 'moe_b', 'exposed', 'comm', 'overlap', 'device', 'step'):
        info[key+'_ms'] = summary[key+'_ms']
    info['other_ms'] = info['compute_ms'] - info['moe_f_ms'] - info['moe_b_ms']
    for key in ('moe_f', 'moe_b'):
        check(calc[key]['calls'], 148, key)
    info['layers_ms'] = fsum(r['pred'] for r in windows)
    observed = {x: {r['metric']: float(r[f'exp{x}_ms']) for r in ref['step'] if r[f'exp{x}_ms']} for x in RUNS}
    result = []
    for x in RUNS:
        vals = observed[x]
        vals.update(moe_f=calc['moe_f']['real'+x], moe_b=calc['moe_b']['real'+x], step=vals['span'])
        vals.update(other=vals['compute']-vals['moe_f']-vals['moe_b'])
        row = dict(stage=info['stage'], experiment=x)
        for key in ('compute', 'moe_f', 'moe_b', 'other', 'exposed', 'comm', 'overlap', 'device', 'step'):
            diff = info[key+'_ms'] - vals[key]
            row[key+'_delta_ms'] = diff
            row[key+'_err_pct'] = 100*diff/vals[key]
        row['split_error_pct'] = split_error(summary, observed, x)
        row['layer_wape_pct'] = score.wape(windows, x, 8)
        row['comm_wape_pct'] = summary['comm_wape'+x+'_pct']
        row['gemm_wape_pct'] = summary['gemm_wape'+x+'_pct']
        if row['comm_wape_pct'] is None or row['gemm_wape_pct'] is None:
            raise ValueError('Missing matched communication or GEMM signature')
        result.append(row)
    return info, result, details, [dict(stage=info['stage'], **r) for r in windows]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, default=DEFAULT)
    p.add_argument('--baseline', type=Path, default=SOURCE)
    p.add_argument('--reference', type=Path, default=score.REFERENCE)
    p.add_argument('--stages', choices=ORDER, nargs='+', help='Ordered stages. Default: all frozen runs.')
    args = p.parse_args()
    ref = score.references(args.reference)
    ref['layers'] = records(args.reference / 'compute_layers.csv')
    base = read(args.baseline / 'summary.json')['work']
    stages = args.stages
    if stages is None:
        stages = [s for s in ORDER if (args.runs / 'matched' / s / 'L4/frozen.json').is_file()]
        if not stages:
            p.error('No frozen CP4 runs in the study directory')
    folders = [args.baseline] + [args.runs / 'matched' / name / 'L4' for name in stages]
    tables = {k: [] for k in ('predictions', 'accuracy', 'details', 'layers')}
    original = read(args.baseline / 'frozen.json')['outputs']
    for path in folders:
        if path != args.baseline:
            manifest = read(path / 'frozen.json')
            files = ('study.json', 'schedule.json', 'graph.json.gz', 'ports.json')
            if any(manifest['inputs'][k] != original[k] for k in files):
                raise ValueError(f'Prediction and comparison baseline have different inputs: {path}')
            if path.parent.name == 'baseline':
                # Hashes can change with gzip versions. Compare the decoded rows.
                if read(path / 'events.json.gz') != read(args.baseline / 'events.json.gz'):
                    raise ValueError('Baseline replay does not reproduce the original events')
        info, result, details, samples = compare(path, ref, base)
        tables['predictions'].append(info)
        tables['accuracy'].extend(result)
        tables['details'].extend(details)
        tables['layers'].extend(samples)
        print(info['stage'], {k: round(v, 3) for k, v in info.items() if k.endswith('_ms')})
        for r in result:
            print(r['experiment'], {k: round(v, 3) for k, v in r.items() if k.endswith('_pct')})
    dest = args.runs / 'scores'
    dest.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        write(dest / (name + '.csv'), rows)


if __name__ == '__main__':
    main()
