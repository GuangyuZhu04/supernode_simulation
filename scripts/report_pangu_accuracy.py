"""Build the offline PanGu comparison from validated scores."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'outputs' / 'pangu-accuracy-v2'
NAMES = {
    'base': '原始 L4',
    'streams': '流序与跨流信号',
    'ranks': '跨卡汇合',
    'moe-native-dw': '专家分阶段，沿用输入精度',
    'moe': '专家分阶段，BF16 dW',
    'fsdp': '预取与梯度桶',
    'fsdp-depth2': '预取 2 个单元',
    'fsdp-late': '推迟专家梯度',
    'fsdp-depth2-late': '预取 2 个单元并推迟梯度',
    'control': '路由统计与控制队列',
    'control-cmd1024': '每条控制命令 1024 周期',
    'control-cmd4096': '每条控制命令 4096 周期',
    'operators': 'mHC、Engram 与输出头',
    'gemm': '扩大 GEMM 候选集',
    'gemm-replay': '同候选集逐波调度',
    'grouped-replay': '逐专家方向形状',
    'layout-replay': '切片与逐行索引',
    'phases-replay': '分支执行位置',
    'phases-balanced-replay': '分支位置，均衡卡',
    'phases-replay-four': '分支位置，四类卡',
    'phases-replay-reverse': '分支位置，反向轮转',
    'phases-replay-single-so': '分支位置，单条 SO 通道',
    'phases-replay-single-access': '分支位置，单条接入通道',
    'panels-replay': '专家面板，两类卡',
    'panels-replay-four': '专家面板，四类卡',
    'panels-replay-monitor': '初期负载压力测试',
    'panels-balanced-replay': '专家面板，均衡卡',
    'panels-replay-single-so': '专家面板，单条 SO 通道',
}
MAIN = [
    'base',
    'streams',
    'ranks',
    'moe',
    'fsdp',
    'control',
    'operators',
    'gemm-replay',
    'grouped-replay',
    'layout-replay',
    'phases-replay',
    'panels-replay',
    'panels-replay-four',
]


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def csvrows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def csvfile(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(v, suffix=''):
    return '—' if v is None else f'{v:,.2f}{suffix}'


def percent(v):
    return '—' if v is None else f'{v:+.2f}%'


def load(root):
    scores = root / 'scores'
    checks = read(root / 'checks.json')
    summary = read(scores / 'summary.json')
    details = read(scores / 'details.json')
    ids = {(r['dataset'], r['step']) for r in summary}
    if not set(checks['primary'].items()).issubset(ids):
        raise ValueError('Missing primary score, rerun scripts/score_pangu_accuracy.py')
    for row in checks['verified']:
        if row['level'] == 'L4':
            (score,) = [
                s for s in summary if s['dataset'] == row['dataset'] and s['step'] == row['variant']
            ]
            if abs(score['step_ms'] - row['primary_ms']) > 1e-6:
                raise ValueError('Stale score')
    directions = csvrows(root / 'gemm-study/directions.csv')
    phases = csvrows(root / 'gemm-study/summary.csv')
    return dict(
        names=NAMES,
        main=MAIN,
        summary=summary,
        details=details,
        directions=directions,
        phases=phases,
        **checks,
    )


def records(data):
    """Preserve unobserved results as blank. Do not form ratios for approximate joins."""
    index = {(r['dataset'], r['step'], r['kind'], r['key'], r['metric']): r for r in data['details']}
    for (dataset, step, kind, key, metric), new in index.items():
        if dataset != 'matched' or step != data['primary'][dataset]:
            continue
        old = index['matched', 'base', kind, key, metric]
        other = index.get(('issue6', data['primary']['issue6'], kind, key, metric), {})
        if kind == 'gemm' and not other:
            # The CP8 version changes T (and often dtype). Match by logical
            # operation and direction for display only, retaining both axes.
            candidates = [
                r
                for r in data['details']
                if r['dataset'] == 'issue6'
                and r['step'] == data['primary']['issue6']
                and r['kind'] == kind
                and r['name'] == new['name']
                and r.get('phase') == new.get('phase')
            ]
            if len(candidates) == 1:
                other = candidates[0]
        err = new['err9_pct']
        diff = None if err is None or old['err9_pct'] is None else abs(old['err9_pct']) - abs(err)
        yield dict(
            kind=kind,
            key=key,
            name=new['name'],
            scope=new['scope'],
            metric=metric,
            phase=new.get('phase'),
            m=new.get('m'),
            n=new.get('n'),
            k=new.get('k'),
            unit=new['unit'],
            exp8=new['real8'],
            exp9=new['real9'],
            base=old['pred'],
            enhanced=new['pred'],
            base_err8=old['err8_pct'],
            enhanced_err8=new['err8_pct'],
            base_err9=old['err9_pct'],
            enhanced_err9=err,
            abs_gain9_pp=diff,
            calls8=new['calls8'],
            calls9=new['calls9'],
            predicted_calls=new['calls'],
            issue6_device_measured=None,
            issue6_predicted=other.get('pred'),
            issue6_scope=other.get('scope'),
            issue6_m=other.get('m'),
            issue6_n=other.get('n'),
            issue6_k=other.get('k'),
            issue6_dtype=other.get('dtype'),
        )


def markdown(data, rows):
    by = {(r['dataset'], r['step']): r for r in data['summary']}
    base = by['matched', 'base']
    a, b = (by[key, data['primary'][key]] for key in ('matched', 'issue6'))
    old6 = by['issue6', 'base']

    def find(kind, key, metric='window'):
        return next(r for r in rows if r['kind'] == kind and r['key'] == key and r['metric'] == metric)

    def line(r, name=None):
        return (
            '| '
            + ' | '.join(
                [
                    name or r['name'],
                    fmt(r['exp8']),
                    fmt(r['exp9']),
                    fmt(r['base']),
                    fmt(r['enhanced']),
                    percent(r['base_err9']),
                    percent(r['enhanced_err9']),
                ]
            )
            + ' |'
        )

    comp = a['compute_ms'] - find('step', 'compute')['exp9']
    exposed = a['exposed_ms'] - find('step', 'exposed')['exp9']
    columns = '| 指标（ms） | 实验 8 | 实验 9 | 原模拟 | 新模拟 | 原偏差 9 | 新偏差 9 |'
    align = '|---|---:|---:|---:|---:|---:|---:|'
    lines = [
        '# 盘古 200B-VL 训练仿真精度验证',
        '',
        '[交互对照](report.html) · [同口径前后表](comparison.csv) · [全部场景](scores/summary.csv) · '
        '[逐算子长表](scores/details.csv) · [分级校验](levels.csv) · [矩阵方向](gemm-study/directions.csv)',
        '',
        f'**实验 9 的设备活动为 {fmt(find("step", "device")["exp9"])} ms。原模拟 {fmt(base["device_ms"])} ms，'
        f'本轮主方案 {fmt(a["device_ms"])} ms，偏差 {percent(a["device_err9_pct"])}。** '
        f'本地活动多估 {fmt(comp)} ms，暴露通信少估 {fmt(-exposed)} ms，抵消后的净差为 {fmt(comp + exposed)} ms。'
        '判断精度时应同时看分项、配对与总时长。',
        '',
        '## 一　对照条件',
        '',
        '实测来自原 HTML 内嵌的实验 8（MegaMoE SL3）和 9（SL2），各为 rank 0 的一次更新。'
        '两次均为 256 卡、DP64、CP4、EP32，四个微批分别为 4092、4096、4096、4060 本地行。'
        '主方案按同一结构评分，未分别拟合两个 QoS 组。样本无法支持 QoS 因果结论。',
        '',
        '预测只读取结构图、硬件和端口清单，实测时长由独立程序在冻结后读取。这些窗口已经用于定位问题，'
        '本次属于已知场景复核。主要参数仍需留出多卡数据确认。正偏差表示预测偏慢。',
        '',
        '主方案使用原有 32 核、FP8/BF16 峰值 864/432 TFLOP/s、HBM 有效 1.31072 TB/s、'
        '两路各 160 GB/s、接入 320 GB/s 和 4.2 µs 往返假设。保留逐波 GEMM 原候选集，'
        '按专家形状与输入面板计算服务。专家 dW 乘法按 BF16、输出按 FP32，未确认训练内核实际乘法精度。'
        '外部调用按两个假设的 1 GHz 控制处理器、每命令 2048 周期估算。启动周期没有实测校准。',
        '',
        '历史主方案把四个已知分段数 2、5、12、33 在四类代表卡间循环移位。每个微批覆盖四种打包形态，'
        '保持 token 数不变。组成员按 XOR 对称展开。此举旨在检查同步传播，各卡真实分段未知。'
        '稠密预取提前一个单元，两槽驻留，梯度队列深度 2，专家权重依据投影启动信号预取。'
        '分段复制按可见宽度和 127 行滑窗，散射索引按每路由行一个 int32 建模。',
        '',
        '## 二　设备活动与通信重叠',
        '',
        columns,
        align,
        *[
            line(find('step', k))
            for k in (
                'device',
                'compute',
                'comm',
                'overlap',
                'exposed',
                'one',
                'multi_exposed',
                'aw',
                'cpw',
            )
        ],
        '',
        f'代表卡等待并集 {fmt(a["waiting_ms"])} ms，其中 {fmt(a["exposed_wait_ms"])} ms 未被计算遮住，'
        f'完全没有其他通信主体的等待为 {fmt(a["wait_only_ms"])} ms。这些区间已包含在通信窗口内。'
        '可见全交换包括 CP、表和边界操作。融合专家内部 EP 只计入本地活动。端口发包和操作窗口的交集口径不同。',
        '',
        '## 三　逐项启用机制',
        '',
        '| 步骤 | 设备活动 ms | 本地 ms | 暴露 ms | 权重×全交换 ms | 专家反向 ms | 通信 WAPE 9 | GEMM WAPE 9 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for key in MAIN:
        r = by['matched', key]
        lines.append(
            '| '
            + ' | '.join(
                [NAMES[key]]
                + [fmt(r[v]) for v in ('device_ms', 'compute_ms', 'exposed_ms', 'aw_ms', 'moe_b_ms')]
                + [fmt(r[v], '%') for v in ('comm_wape9_pct', 'gemm_wape9_pct')]
            )
            + ' |'
        )
    lines.extend(
        [
            '',
            '前两行只调度代表卡，从跨卡汇合开始采用两类卡假设，最后一行扩展到四类卡。每一行都重新调度整步。'
            '分桶钩子会改变等待位置，不能把消融差值当作可相加的真实训练加速收益。'
            '例如，加入 FSDP 后重叠一度退步，按 mHC 分支位置调度后恢复部分交集。',
            '',
            '## 四　通信与计算',
            '',
            f'同族 22 类通信的累计时延 WAPE，实验 8 为 {fmt(base["comm_wape8_pct"])}% → {fmt(a["comm_wape8_pct"])}%，'
            f'实验 9 为 {fmt(base["comm_wape9_pct"])}% → {fmt(a["comm_wape9_pct"])}%。'
            '通信按调用累计，配对按交集，均不能直接相加成步时。视图中真实缺失项留空。',
            '',
            columns,
            align,
            *[
                line(find('comm', k))
                for k in (
                    'expert_ag',
                    'expert_rs',
                    'dense_ag',
                    'dense_rs',
                    'cp',
                    'router_ar',
                    'counts_ar',
                    'vis_ar',
                    'visual_bc',
                    'dense_ar',
                    'count_ag',
                )
            ],
            *[line(find('pair', k, 'overlap')) for k in ('cp|expert_ag', 'cp|expert_rs')],
            '',
            '下表中 MegaMoE 是整步融合活动并集，输出头是第二微批含局部反向，其他为对应层窗合计。'
            'Engram、mHC 和 Router 的归类受融合边界影响。不能跨行累计这些范围。',
            '',
            columns,
            align,
            *[
                line(find('compute', k))
                for k in (
                    'moe_f',
                    'moe_b',
                    'router_f',
                    'router_b',
                    'mhc_f',
                    'mhc_b',
                    'engram_f',
                    'engram_b',
                    'head',
                    'fa_f',
                    'fa_b',
                    'swa_f',
                    'swa_b',
                )
            ],
            '',
            '## 五　形状与方向',
            '',
            '同一投影 Y = X W，输入行数 T、输入宽度 I、输出宽度 O。前向 M/N/K 为 T/O/I，'
            '输入梯度为 T/I/O，权重梯度为 I/O/T。有效乘加量一致，K 轴、尾波、驻留和写回字节会改变。'
            '分组专家的路由行数从前向的 M 轴移到 dW 的 K 轴。Flash 矩阵按文档列轴，实际只对掩码内的分块计费。',
            '',
            '| 样本 | 方向 | 签名 | 原估算 | 同候选逐波 | 扩大候选 |',
            '|---|---|---:|---:|---:|---:|',
        ]
    )
    for mb, phase, label in [
        ('MB2', 'all', '合计'),
        ('MB2', 'forward', '前向'),
        ('MB2', 'recompute', '重算'),
        ('MB2', 'dgrad', '输入梯度'),
        ('MB2', 'wgrad', '权重梯度'),
        ('MB4', 'all', '尾窗合计'),
    ]:
        group = {
            r['mode']: r
            for r in data['phases']
            if r['mb'] == mb and r['phase'] == phase and r['experiment'] == '9'
        }
        lines.append(
            '| '
            + ' | '.join(
                [mb, label, group['estimate']['shapes']]
                + [fmt(float(group[k]['wape_pct']), '%') for k in ('estimate', 'replay', 'search')]
            )
            + ' |'
        )
    lines.extend(
        [
            '',
            'WAPE 按各签名的实测时延中位数加权。第二微批共 106 次，第四微批尾窗共 64 次，组成不同。'
            '权重梯度与尾窗有退步。CLA 门控 dX 为 4096×3584×64，按 BF16 输出和当前 HBM 上限，'
            '仅写回就要 22.40 µs，实验 9 为 14.38 µs，应核对实际输出精度、缓存落点和有效带宽。'
            '逐方向数值、分块和下界见[矩阵分析](gemm-study/report.md)。',
            '',
            '## 六　跨卡假设的敏感性',
            '',
            '| 同结构候选 | 设备活动 ms | 暴露 ms | 权重×全交换 ms | 专家 AG×CP ms | 专家 RS×CP ms | 通信 WAPE 9 |',
            '|---|---:|---:|---:|---:|---:|---:|',
        ]
    )
    for key in (
        'phases-balanced-replay',
        'phases-replay',
        'phases-replay-reverse',
        'phases-replay-four',
        'phases-replay-single-so',
        'phases-replay-single-access',
    ):
        r = by['matched', key]
        pairs = {
            x['key']: x['pred']
            for x in data['details']
            if x['dataset'] == 'matched' and x['kind'] == 'pair' and x['step'] == key
        }
        lines.append(
            '| '
            + ' | '.join(
                [
                    NAMES[key],
                    fmt(r['device_ms']),
                    fmt(r['exposed_ms']),
                    fmt(r['aw_ms']),
                    fmt(pairs['cp|expert_ag']),
                    fmt(pairs['cp|expert_rs']),
                    fmt(r['comm_wape9_pct'], '%'),
                ]
            )
            + ' |'
        )
    lines.extend(
        [
            '',
            '此表固定分支位置和分组专家实现，分别改变打包或路由。单通道方案限制权重使用两条等速通道中的一条，'
            '总安装带宽不变。重叠接近不能证明真实的接线或慢卡原因。控制处理器与权重梯度精度也各有独立对照，'
            '详见交互页。仅启用反向分阶段、保持输入乘法精度时，专家反向为 '
            + fmt(by['matched', 'moe-native-dw']['moe_b_ms'])
            + ' ms，改成 BF16 后为 '
            + fmt(by['matched', 'moe']['moe_b_ms'])
            + ' ms。',
            '',
            '## 七　最新训练日志',
            '',
            f'[Issue 6](https://github.com/GuangyuZhu04/supernode_simulation/issues/6) 的 DP32、CP8、EP32、'
            f'两个微批、每卡每微批 8192 名义行与旧图不同。第 2–50 步主机 P50 为 {fmt(b["host_p50_ms"])} ms，'
            f'原 L4 为 {fmt(old6["global_step_ms"])} ms，本轮为 {fmt(b["global_step_ms"])} ms，'
            f'与日志相差 {percent(b["host_err_pct"])}。这里使用原 CP8 图的两类卡压力假设，'
            '51 段和 47 段保持相同总位置数。未取得同窗设备事件，主机差异无法归因于具体算子。'
            '初期监控只覆盖 S0–S11，额外的路由负载场景只作压力测试，不能代表稳态。',
            '',
            '保持其余机制不变，均衡卡预测为 '
            + fmt(by['issue6', 'panels-balanced-replay']['global_step_ms'])
            + ' ms。'
            '根据 S0–S11 的注意力面积与专家行数构造四类卡，得到 '
            + fmt(by['issue6', 'panels-replay-monitor']['global_step_ms'])
            + ' ms。'
            '固定原始两类卡、将权重限制到单条 SO 通道，得到 '
            + fmt(by['issue6', 'panels-replay-single-so']['global_step_ms'])
            + ' ms。'
            '只凭主机 P50 无法确认哪种条件与真机一致。comparison.csv 以算子和方向关联两图的矩阵，按各自的 M/N/K 列出，未对不同形状计算相对误差。',
            '',
            '| 级别 | 历史结构 ms | 最新结构 ms |',
            '|---|---:|---:|',
        ]
    )
    for i in range(5):
        levels = {x['dataset']: x['global_ms'] for x in data['verified'] if x['level'] == f'L{i}'}
        lines.append(f'| L{i} | {fmt(levels["matched"])} | {fmt(levels["issue6"])} |')
    lines.extend(
        [
            '',
            'L0 只给代表卡资源下界。L2 按冷面板访问，L3、L4 计入复用和控制器。层级反映机制选择，'
            '不能保证误差逐级下降。两套图的 L1–L4 已核对通信调用数、SU/SO 端点字节、有效工作、'
            '本卡活动并集、逐次汇合、流顺序和全局关键路径。L4 另做端口速率积分和时间线覆盖检查。',
            '',
            '## 八　复核入口',
            '',
            '[历史主方案的逐事件记录](matched/panels-replay-four/L4/dag/L4/events.csv) · '
            '[跨卡记录](matched/panels-replay-four/L4/dag/L4/rank_events.csv) · '
            '[矩阵形状](matched/panels-replay-four/L4/dag/L4/matrix_shapes.csv) · '
            '[Perfetto 历史结构](matched/panels-replay-four/L4/dag/traces/L4.trace.json) · '
            '[Perfetto 最新结构](issue6/panels-replay/L4/dag/traces/L4.trace.json) · [守恒校验](checks.json)',
            '',
            '从仓库根目录使用项目 Python。保留三份原数据目录和 gemm-study。下列命令可复跑主方案。'
            '全部敏感性对照见同目录 reproduce.ps1。每一级均可独立运行。',
            '',
            '```powershell',
            'python scripts/predict_pangu_accuracy.py --steps panels --tiles replay --packing four --levels 0 1 2 3',
            'python scripts/predict_pangu_accuracy.py --steps panels --tiles replay --packing four --levels 4 --export',
            'python scripts/predict_pangu_accuracy.py --steps panels --tiles replay --dataset issue6 --levels 0 1 2 3',
            'python scripts/predict_pangu_accuracy.py --steps panels --tiles replay --dataset issue6 --levels 4 --export',
            'python scripts/score_pangu_accuracy.py',
            'python scripts/verify_pangu_accuracy.py',
            'python scripts/report_pangu_accuracy.py',
            '```',
        ]
    )
    return '\n'.join(lines) + '\n'


def build(root):
    data = load(root)
    comparison = list(records(data))
    csvfile(root / 'comparison.csv', comparison)
    (root / 'report.md').write_text(markdown(data, comparison), encoding='utf8')
    template = Path(__file__).with_name('pangu_accuracy.html').read_text(encoding='utf8')
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    (root / 'report.html').write_text(
        template.replace('__DATA__', payload.replace('<', r'\u003c')), encoding='utf8'
    )
    print('Wrote', len(comparison), 'rows and', len(data['summary']), 'scenario summaries')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, default=ROOT)
    build(p.parse_args().runs)
