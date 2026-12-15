"""在仓库根目录运行 python -m docs.examples.recovery_probe。

四卡合成算例，每次只跑一个 128 token 的优化器步。假设各 Host 已有同一代
快照，前 N 张物理卡加载权重、主权重和 Adam 双矩，其他卡状态有效。所有
加载完成后才重放整步。不含检测、重启、建链、快照写入或状态一致性校验。
另取健康步前 87 μs 作为一次全组放弃的尝试，接上单卡加载与整步重放，
加 --events 可查看该次示例的逐事件明细。短时限速对照独立运行。
所有结果都是模拟值。此示例只组合轨迹，不改变故障日历或引擎行为。
"""
import argparse
import json
from copy import deepcopy
from pathlib import Path

from supernode_sim.analysis import compile_graph, run
from supernode_sim.config import load_config
from supernode_sim.engine import simulate
from supernode_sim.topology import Topology


EXAMPLE = Path(__file__).resolve().parents[2] / 'examples' / 'training_reliability_atlas950.yaml'
STATES = {'weight', 'master_weight', 'optimizer_momentum', 'optimizer_variance'}
COSTS = ('npu_flops', 'hbm_bytes', 'network_payload_bytes', 'network_physical_bytes', 'h2d_bytes')


def event_cost(graph, row):
    # SU/SO 只计发送端负载，逐跳字节另列。H2D 单列，HBM 包含加载写入。
    meta, work = row['metadata'], row['work']
    network = set(meta.get('domains', ())).intersection({'SU', 'SO'})
    return {
        'event': row['id'], 'start_us': row['start_s'] * 1e6, 'end_us': row['end_s'] * 1e6,
        'startup_us': row['startup_s'] * 1e6, 'path': meta.get('path', []),
        'npu_flops': sum(v for k, v in work.items() if k.startswith('npu') and graph.resources[k].unit == 'FLOP/s'),
        'hbm_bytes': sum(v for k, v in work.items() if k.endswith('.hbm')),
        'network_payload_bytes': meta['payload_bytes'] if network else 0,
        'network_physical_bytes': sum(meta['physical_bytes_by_domain'][d] for d in network),
        'h2d_bytes': meta['payload_bytes'] if meta.get('phase') == 'restore' else 0,
    }


def totals(events):
    return {key: sum(row[key] for row in events) for key in COSTS}


def replay(config, ranks):
    graph = compile_graph(config)
    topology = Topology(config['hardware'], config['execution']['precision'])
    loads = []
    for i in range(ranks):
        rank = f'npu{i}'
        size = sum(a.size_bytes for a in graph.initial_allocations
                   if a.pool == rank + '.hbm' and a.metadata.get('state', a.category) in STATES)
        loads.append(topology.transfer('restore.' + rank, topology.host_for(i), rank, size,
                                       metadata={'phase': 'restore', 'operation': 'H2D'}))
    for event in graph.events:
        if not event.deps:
            event.deps = tuple(load.id for load in loads)
    graph.events[:0] = loads
    result = simulate(graph)
    if result['status'] != 'feasible':
        raise RuntimeError(result['diagnostics'])
    loaded = max((e['end_s'] for e in result['trace'] if e['metadata'].get('phase') == 'restore'), default=0)
    events = [event_cost(graph, row) for row in result['trace']]
    return {
        'restored_ranks': ranks,
        'load_us': round(loaded * 1e6, 6),
        'replay_step_us': round((result['duration_s'] - loaded) * 1e6, 6),
        'total_us': round(result['duration_s'] * 1e6, 6),
        **totals(events),
    }, events


def interrupted_step(healthy, recovery, include_events):
    # 特选 GQA ReduceScatter 已结束、AllGather 仍在启动的时刻。
    # 对正在传数据或计算的事件，首尾时间不足以还原动态争用下的完成比例。
    cut_us = 87
    baseline, first = healthy
    loaded, second = recovery
    discarded = []
    for row in first:
        if row['start_us'] >= cut_us:
            continue
        if row['end_us'] > cut_us:
            if row['start_us'] + row['startup_us'] < cut_us:
                raise ValueError('此截点存在进行中的资源工作，需要引擎内的进度记录')
            row = {**row, **dict.fromkeys(COSTS, 0), 'end_us': cut_us,
                   'startup_us': cut_us - row['start_us'], 'canceled': True}
        discarded.append(dict(row, attempt='discarded'))
    used = totals(discarded)
    summary = {
        'fault_at_us': cut_us, 'discarded': used,
        'fault_to_commit_us': loaded['total_us'],
        'extra_us_vs_healthy': round(cut_us + loaded['total_us'] - baseline['total_us'], 6),
        'extra_vs_healthy': {k: used[k] + loaded[k] - baseline[k] for k in COSTS},
    }
    if include_events:
        summary['events'] = discarded + [
            dict(row, attempt='restore' if row['h2d_bytes'] else 'replay',
                 start_us=cut_us + row['start_us'], end_us=cut_us + row['end_us']) for row in second]
    return summary


def throttle(config, start_us, end_us):
    start, end = start_us * 1e-6, end_us * 1e-6
    ports = ['cpu0.nic.tx', 'cpu0.nic.rx']
    calendar = deepcopy(config)
    calendar['workload']['training']['pretrain']['reliability'] = {
        'horizon_s': 1, 'trace': [{'at_s': start, 'fault': 'slow'}],
        'faults': {'slow': {'scope': 'link', 'resources': ports, 'bandwidth_fraction': 0.5,
                            'repair_s': end - start}},
    }
    result = run(calendar)
    wall = result['training_reliability']['cases'][0]['trials'][0]['wall_s']
    scheduled = deepcopy(config)
    resources = result['requirements']['per_resource']
    scheduled['hardware']['bandwidth_schedules'] = {
        key: [(start, resources[key]['capacity'] / 2), (end, resources[key]['capacity'])] for key in ports}
    duration = run(scheduled)['simulation']['duration_s']
    return {'half_rate_window_us': [start_us, end_us], 'reliability_us': round(wall * 1e6, 6),
            'bandwidth_schedules_us': round(duration * 1e6, 6)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--events', action='store_true', help='在 JSON 中同时输出中断、加载与重放事件')
    args = parser.parse_args()
    config = load_config(EXAMPLE).model_dump()
    config['workload']['training_steps'] = 1
    config['workload']['training']['pretrain'].update(dataset_tokens=128, reliability=None)
    cases = [replay(config, n) for n in (0, 1, 4)]
    print(json.dumps({
        'restore_and_replay': [summary for summary, _ in cases],
        'one_rank_interruption': interrupted_step(cases[0], cases[1], args.events),
        'throttle': [throttle(config, 1, 3), throttle(config, 30, 32)],
    }, indent=2))


if __name__ == '__main__':
    main()
