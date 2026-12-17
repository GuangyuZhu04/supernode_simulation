"""Export bounded training-step traces for Chrome, Perfetto and offline inspection."""
from __future__ import annotations

import csv
import json
from math import frexp, ldexp
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from .fidelity_trace import COMPUTE, GATHER, LABELS, SCATTER, trace_lanes


COLORS = {
    'dense_and_shared': '#4556b5', 'causal_attention': '#16899a',
    'routed_experts': '#087966', 'adam': '#6f7f94',
    'cp_kv_and_dkv': '#724bb2', 'ep_dispatch_combine': '#a9538b',
    'fsdp_ag_dense': '#ce7726', 'fsdp_ag_expert': '#f0ac48',
    'fsdp_rs_dense': '#be493f', 'fsdp_rs_expert': '#eb735e',
    'dp_gradient_ar': '#437dba',
}


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _percent(value):
    return '<0.01%' if 0 < value < .01 else f'{value:.2f}%'


def trace_path(index, case):
    # The numeric prefix also disambiguates equal or non-Latin slugs.
    model = re.sub(r'[^A-Za-z0-9_-]+', '-', case['model']).strip('-')[:48] or 'model'
    return f"traces/{index:02d}-{model}-{case['cards']}-{case['level']}.trace.json"


def _operator_args(case, key):
    if key in COMPUTE:
        args = dict(case['operator_work_per_rank'][key])
        probe = case.get('compute_probes', {}).get(key)
        if probe:
            args.update(representative_mnk=' × '.join(str(probe['shape'][d]) for d in 'mnk'),
                        equivalent_calls=probe['equivalent_calls'], wave_cycles=probe['wave_cycles'])
            if probe['cache']:
                args.update(sample_l2_hit_pct=100*probe['cache']['hit_fraction'],
                            sample_bank_conflict_cycles=probe['vector']['bank_conflict_cycles'])
            if probe['controller']:
                args.update(sample_row_opens=probe['controller']['row_opens'],
                            sample_outstanding_wait_cycles=probe['vector']['outstanding_wait_cycles'])
        return args
    args = {k: v for k, v in case.get('comm_by_collective', {}).get(key, {}).items()
            if k in ('group', 'calls', 'phases', 'rounds', 'su_bytes', 'so_bytes')}
    for domain in ('SU', 'SO'):
        path = case.get('network_probes', {}).get(key+'.'+domain)
        if path:
            args[domain+'_control'] = path['control']
            args[domain+'_sample_packets'] = path['sampled_packets']
    return args


def chrome_events(case, index):
    """Use numeric process/thread IDs and shared endpoints in microseconds."""
    trace = case['operator_trace']
    if not trace['available']:
        return []
    step = trace['step_time_s']
    # Aim for ~0.95 ns. For very long steps reserve enough significant
    # bits that tick * 1000 still fits in an exact JavaScript Number.
    ticks = ldexp(1., min(20, 52 - frexp(step*1e6)[1]))
    bound = trace['limiting_resource']
    rows = {row['operator']: row for row in trace['operators']}
    parts = {p['operator']: p for row in rows.values() for p in row['parts']}
    pid = index
    title = f"{case['level']} · {case['model']} · {case['cards']:,} 卡"
    common = dict(level=case['level'], model=case['model'], cards=case['cards'], basis=trace['basis'])
    events = []

    def metadata(event_type, tid, **args):
        events.append(dict(ph='M', pid=pid, tid=tid, name=event_type, args=args))

    def track(number, name):
        tid = 10000 + pid*256 + number
        metadata('thread_name', tid, name=f'{number:02d} · {name}')
        metadata('thread_sort_index', tid, sort_index=number)
        return tid

    def span(tid, name, category, start, end, args):
        # Catapult adds timestamp and duration again in milliseconds.
        left, right = round(start*1000*ticks), round(end*1000*ticks)
        events.append(dict(name=name, cat=category, ph='X', pid=pid, tid=tid,
                           ts=left*1000/ticks, dur=(right-left)*1000/ticks, args=args))

    metadata('process_name', 0, name=title)
    metadata('process_sort_index', 0, sort_index=index)
    info = dict(**common, step_ms=step*1000, tokens=case['workload']['effective_tokens'],
                mfu_pct=case['mfu']*100)
    if bound:
        info.update(limiting_resource=bound, scope='各资源从零独立堆叠，位置不代表实际发生顺序')
    else:
        info.update(compute_ms=1000*case['compute_service_s'], exposed_ms=1000*case['comm_exposed_s'],
                    overlap_ms=1000*sum(case['overlap_s'].values()),
                    scope='代表卡全步等价阶段，跨轨道时间不可累加')
    span(track(0, '训练步下界' if bound else '代表训练步'), title, 'training.step', 0, step, info)
    number = 0
    for lane, name, segments in trace_lanes(trace):
        if not segments:
            continue
        lanes = []
        for s in segments:
            key = s['operator']
            parent = s.get('parent', key)
            row = parts[key] if 'parent' in s else rows[key]
            label = row['label']
            start, end = s['start_s'], s['end_s']
            # Catapult tests nesting at microsecond precision. A very short
            # sibling immediately after another slice can be displayed as
            # its child. Preserve its duration on a separate physical thread.
            slot = next((i for i, (_, last) in enumerate(lanes)
                         if end - last > 1e-6), len(lanes))
            if slot == len(lanes):
                number += 1
                tid = track(number, name + (f' · 短项 {slot}' if slot else ''))
                lanes.append((tid, end))
            else:
                tid = lanes[slot][0]
                lanes[slot] = tid, end
            args = dict(operator=key, stage=s['stage'], basis=trace['basis'], track=lane,
                        slice_pct_of_step=100*(end-start)/step, operator_share_pct=row['share_pct'],
                        operator_attributed_ms=row['attributed_s']*1000, operator_service_ms=row['service_s']*1000)
            if 'parent' in s:
                args.update(parent=parent, split_by=row['method'], fraction_of_parent_pct=100*row['fraction'])
                category = 'training.estimate'
            else:
                args.update(_operator_args(case, key))
                category = 'training.' + lane
            if not bound and parent in GATHER + SCATTER:
                args['split_by'] = 'collective_service'
            if bound:
                resource = s['lane']
                args.update(resource=resource, limiting_resource=bound,
                            share_of_resource_pct=100*(end-start)/case['resource_bounds_s'][resource])
                label = f"{_percent(args['share_of_resource_pct'])} · {label}"
            else:
                args.update(overlapped=bool(s['overlap']), operator_overlap_ms=row['overlap_s']*1000)
                if lane == 'attribution':
                    label = f"{_percent(row['share_pct'])} · {label}"
                elif s['overlap']:
                    label += ' · 重叠'
            span(tid, label, category, start, end, args)
    return events


def _csv_rows(index, case, path):
    trace = case['operator_trace']
    common = dict(case_id=index, model=case['model'], cards=case['cards'], level=case['level'],
                  status=case['status'], trace_file=path, reason=trace.get('reason'))
    if not trace['available']:
        yield common
        return
    common.update(step_time_s=trace['step_time_s'], basis=trace['basis'],
                  limiting_resource=trace['limiting_resource'])
    for group in trace['operators']:
        for row in [group, *group['parts']]:
            item = {field: row[field] for field in
                    ('operator', 'label', 'service_s', 'overlap_s', 'attributed_s', 'share_pct')}
            item.update(kind=group['kind'], parent=group['operator'] if row is not group else None,
                        granularity='group' if row is group else 'estimated_part', split_by=row.get('method'))
            for resource, seconds in group['resource_s'].items():
                item[resource+'_s'] = seconds*row.get('fraction', 1)
            yield {**common, **item}


def _overview(views):
    """Markdown-friendly overview with one 100% bar per modeled step."""
    height = 255 + len(views)*36
    svg = ET.Element('svg', xmlns='http://www.w3.org/2000/svg', width='1160',
                     height=str(height), viewBox=f'0 0 1160 {height}', role='img')
    ET.SubElement(svg, 'title').text = '不同级别的训练步算子占比'
    group = ET.SubElement(svg, 'g', {'font-family': 'Segoe UI, Microsoft YaHei, sans-serif'})

    def text(x, y, value, size=14, color='#213447', align='start', weight=400):
        ET.SubElement(group, 'text', x=str(x), y=str(y), fill=color, attrib={
            'font-size': str(size), 'text-anchor': align, 'font-weight': str(weight)}).text = value

    def rect(x, y, width, height, fill):
        return ET.SubElement(group, 'rect', x=str(x), y=str(y), width=str(width),
                             height=str(height), fill=fill)

    rect(0, 0, 1160, height, '#ffffff')
    text(32, 42, '一步训练中的算子占比', 25, weight=700)
    text(32, 69, 'L0 按限制资源分摊下界。L1–L4 计算优先，通信仅计入未掩盖时间。每行合计 100%。', color='#55667a')
    for i, (op, label) in enumerate(LABELS.items()):
        x, y = 32+(i%4)*278, 100+(i//4)*24
        rect(x, y-11, 12, 12, COLORS[op])
        text(x+20, y, label, 13)
    for x, title in [(32, '模型'), (144, '卡数'), (225, '级别'), (296, '算子对整步的贡献'), (1038, '步时 (ms)')]:
        text(x, 188, title, 13, '#55667a', weight=600)
    for i, view in enumerate(views):
        y = 204 + 36*i
        trace = view['trace']
        if i % 2 == 0:
            rect(16, y-4, 1128, 35, '#f5f8fa')
        model = view['model']
        text(32, y+18, model if len(model) <= 9 else model[:7]+'…', weight=600)
        text(144, y+18, f"{view['cards']:,}" if view['cards'] < 10**8 else f"{view['cards']:.1e}")
        text(225, y+18, view['level']+(' · '+trace['limiting_resource'].upper()
                                      if trace.get('limiting_resource') else ''), 13)
        if not trace['available']:
            text(296, y+18, '容量不可行 · '+trace['reason'], color='#92603d')
            continue
        left = 296.
        for row in trace['operators']:
            pct = row['share_pct']
            if pct <= 0:
                continue
            width = 7.12*pct
            mark = rect(left, y+1, width, 24, COLORS[row['operator']])
            ET.SubElement(mark, 'title').text = f"{model} · {row['label']} · {pct:.3f}%"
            if width >= 55:
                color = '#311c19' if row['operator'] in ('fsdp_ag_expert', 'fsdp_rs_expert') else '#ffffff'
                text(left+width/2, y+18, f'{pct:.1f}%', 13, color, 'middle', 600)
            left += width
        text(1126, y+18, f"{trace['step_time_s']*1000:,.2f}", 13, align='end')
    text(32, height-17, '详细时间线、单算子明细和 Chrome Trace 文件见 operator_trace.html。', 13, '#55667a')
    return ET.tostring(svg, encoding='unicode')


def export_traces(result, directory: Path):
    """Write independent and combined imports. No paths from user input are followed."""
    (directory/'traces').mkdir(exist_ok=True)
    fields = ['case_id', 'model', 'cards', 'level', 'status', 'reason', 'trace_file',
              'basis', 'limiting_resource', 'step_time_s', 'granularity', 'kind', 'parent',
              'operator', 'label', 'split_by', 'attributed_s', 'share_pct', 'service_s', 'overlap_s',
              'compute_s', 'hbm_s', 'su_s', 'so_s']
    views = []
    with (directory/'operator_breakdown.csv').open('w', encoding='utf-8-sig', newline='') as output, \
            (directory/'timeline.json').open('w', encoding='utf-8') as combined:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        combined.write('{"traceEvents":[')
        first = True
        for i, case in enumerate(result['cases'], 1):
            trace = case['operator_trace']
            events = chrome_events(case, i)
            filename = trace_path(i, case) if events else None
            if events:
                text = _json(events)
                (directory/filename).write_text('{"traceEvents":'+text+',"displayTimeUnit":"ms"}',
                                                 encoding='utf-8')
                combined.write(('' if first else ',') + text[1:-1])
                first = False
            writer.writerows(_csv_rows(i, case, filename))
            views.append(dict(model=case['model'], cards=case['cards'], level=case['level'],
                              status=case['status'], filename=filename, events=events,
                              resource_bounds_s=case.get('resource_bounds_s'),
                              trace={key: value for key, value in trace.items() if key != 'segments'}))
        combined.write('],"displayTimeUnit":"ms"}')
    template = (Path(__file__).parent/'templates'/'operator_trace.html').read_text(encoding='utf-8')
    # Keep the document self-contained and protect the script end tag even
    # for externally supplied model labels such as "</script>".
    data = _json(dict(cases=views, colors=COLORS)).replace('<', '\\u003c').replace('&', '\\u0026')
    (directory/'operator_trace.html').write_text(template.replace('@@CASES@@', data), encoding='utf-8')
    (directory/'operator_breakdown.svg').write_text(_overview(views), encoding='utf-8')
    return [v['filename'] for v in views]
