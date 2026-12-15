"""在仓库根目录运行 python -m docs.examples.compare_link_recovery。

固定四卡模型、主备路、故障时刻与训练预算。除健康对照外，各方案使用同一
故障日历。将时延、实际发送和逐跳流量写到 outputs/reroute/comparison.csv。
"""
import csv
from pathlib import Path

from supernode_sim.analysis import run
from supernode_sim.config import read_data


ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / 'examples' / 'training_reliability_reroute.yaml'


def compare():
    reference = None
    for mode, chunk in [('healthy', None), ('stay', None), ('restart_message', 4096),
                        ('resume_1KiB', 1024), ('resume_256B', 256)]:
        config = read_data(EXAMPLE)
        campaign = config['workload']['training']['pretrain']['reliability']
        fault = campaign['faults']['primary_loss']
        if mode == 'healthy':
            campaign['trace'] = []
        elif mode == 'stay':
            del fault['reroute']
        else:
            fault['reroute']['chunk_bytes'] = chunk
        case, = run(config)['training_reliability']['cases']
        trial, = case['trials']
        if mode != 'healthy':
            reference = reference or trial['trace_sha256']
            if reference != trial['trace_sha256']:
                raise ValueError('故障轨迹不一致')
        if not trial['completed']:
            raise ValueError(f'{mode} 未在观测期内完成，无法比较工期')
        ledger = trial['operator_recovery']
        net = ledger.get('network_recovery', {})
        yield dict(mode=mode, chunk_bytes=chunk, wall_us=trial['wall_s'] * 1e6,
                   extra_wall_us=ledger['extra_wall_s'] * 1e6,
                   rerouted_payload_bytes=net.get('rerouted_payload_bytes', 0),
                   retransmitted_bytes=net.get('retransmitted_bytes', 0),
                   **ledger['observed_work'], trace_sha256=trial['trace_sha256'])


if __name__ == '__main__':
    rows = list(compare())
    path = ROOT / 'outputs' / 'reroute' / 'comparison.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(path)
