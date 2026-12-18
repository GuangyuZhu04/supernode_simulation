"""Run python -m docs.examples.compare_hccl_recovery to compare three synthetic control plans."""
import csv
import json
from copy import deepcopy
from pathlib import Path

from supernode_sim.analysis import run
from supernode_sim.config import read_data
from supernode_sim.report import write_report
from supernode_sim.training_reliability import run_study, write_reliability_report


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'outputs' / 'hccl950'


def compare():
    base = read_data(ROOT / 'examples/training_reliability_control.yaml')
    generic = base['workload']['training']['pretrain']['reliability']['policy']['control_plane']['communicator']
    rows = []
    for path in ('generic', 'rank_table_init', 'rank_table_snapshot'):
        cfg = read_data(ROOT / 'examples/training_reliability_hccl950.yaml')
        campaign = cfg['workload']['training']['pretrain']['reliability']
        control = campaign['policy']['control_plane']
        if path == 'generic':
            control['communicator'] = generic
        elif path == 'rank_table_init':
            del control['communicator']['snapshot']
        result = run(cfg)
        case, = result['training_reliability']['cases']
        trial, = case['trials']
        incidents = case['first_trial_incidents']
        if (not trial['completed'] or trial['net_tokens'] != case['target_tokens']
                or len(incidents) != len(campaign['trace'])
                or (rows and rows[0]['trace_sha256'] != trial['trace_sha256'])):
            raise ValueError(f'{path} did not complete the same fault calendar and token budget')
        for i, event in enumerate(incidents, 1):
            detail = event['control_detail']
            if detail.get('hccl', {}).get('path', 'generic') != path:
                raise ValueError(f'Unexpected recovery path for {path}, incident {i}')
            rows.append(dict(path=path, incident=i, fault_us=event['at_s'] * 1e6,
                             rebuild_us=detail['rebuild_s'] * 1e6,
                             communication_ready_us=event['communication_ready_at_s'] * 1e6,
                             state_loaded_us=event['state_loaded_at_s'] * 1e6,
                             first_commit_us=event['first_commit_at_s'] * 1e6,
                             trial_global_stall_us=trial['global_stall_s'] * 1e6,
                             trial_wall_us=trial['wall_s'] * 1e6,
                             net_tokens=trial['net_tokens'], trace_sha256=trial['trace_sha256']))
        write_report(result, OUTPUT / path)
    table = OUTPUT / 'comparison.csv'
    with table.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return table


def compare_scaling():
    """Keep the same ring families and contrast per-rank limits with a shared setup limit."""
    study = read_data(ROOT / 'examples/training_reliability_control_scaling.yaml')
    cfg = read_data(ROOT / 'examples/training_reliability_hccl950.yaml')
    comm = cfg['workload']['training']['pretrain']['reliability']['policy']['control_plane']['communicator']
    policies = {}
    for mode in ('restart_all', 'restart_one'):
        for label, limit in [('per_rank', None), ('shared', 128)]:
            policy = deepcopy(study['policies'][mode])
            policy['control_plane']['communicator'] = dict(comm, aggregate_parallel_pairs=limit)
            policies[f'{mode}_{label}'] = policy
    study['policies'] = policies
    study['sources']['control']['description'] = (
        'Synthetic graph and ring setup costs. Shared variants allow 128 concurrent pairs per recovery.')
    out = OUTPUT / 'scaling'
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'input.json'
    manifest.write_text(json.dumps(study, ensure_ascii=False, indent=2), encoding='utf-8')
    result = run_study(manifest)
    if len({case['trials'][0]['trace_sha256'] for case in result['cases']}) != 1:
        raise ValueError('Scaling cases need a common physical fault calendar')
    return write_reliability_report(result, out)


if __name__ == '__main__':
    print(compare())
    print(compare_scaling())
