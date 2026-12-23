"""Offline and Chrome/Perfetto reports for one explicit multi-rank L4 window."""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path


_TABLES = {
    'kernels': 'op kind flops hbm_bytes service_s',
    'operations': 'op kind rank stream sl ready_s local_ready_s start_s end_s dependency_wait_s sent_bytes received_bytes',
    'messages': 'op src dst sl chunk round payload_bytes start_s first_tx_s end_s packets',
    'ports': 'port domain rate_Bps latency_s busy_s wire_bytes peak_backlog_bytes peak_reserved_bytes '
             'credit_stall_s buffer_stall_s max_queue_s events credit_enabled window_bytes credit_return_s',
    'port_sl': 'port sl events packets wire_bytes busy_s queue_sum_s max_queue_s',
    'hops': 'op src dst sl chunk round packet count hop port domain arrival_s start_s end_s delivery_s queue_s payload_bytes wire_bytes',
}


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _cell(value):
    if isinstance(value, (dict, list)):
        return _json(value)
    if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')):
        return "'" + value
    return value


def _write_csv(directory, name, rows):
    fields = dict.fromkeys(_TABLES[name].split())
    for row in rows:
        fields.update(dict.fromkeys(row))
    with (directory / (name + '.csv')).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows({k: _cell(v) for k, v in row.items()} for row in rows)


def _trace(data):
    """Use per-rank processes, a process for directed ports and globally distinct tids."""
    events = []
    tracks = {}
    ranks = sorted({row['rank'] for row in data['operations']})
    pid = {rank: i for i, rank in enumerate(ranks, 1)}
    fabric = len(ranks) + 1

    def process(number, title):
        events.append(dict(ph='M', pid=number, tid=0, name='process_name', args=dict(name=title)))
        events.append(dict(ph='M', pid=number, tid=0, name='process_sort_index', args=dict(sort_index=number)))

    def span(number, lane, title, category, start, end, row):
        if end <= start:
            return
        if (number, lane) not in tracks:
            tid = len(tracks) + 1
            tracks[number, lane] = tid
            events.append(dict(ph='M', pid=number, tid=tid, name='thread_name', args=dict(name=lane)))
        event = dict(pid=number, tid=tracks[number, lane], cat=category, name=title, args=row)
        left, right = round(start*1e9), round(end*1e9)
        if left == right:
            # A sub-ns serialization may collapse under Perfetto's ns resolution.
            event.update(ph='i', s='t', ts=left/1000)
        else:
            event.update(ph='X', ts=left/1000, dur=(right-left)/1000)
        events.append(event)

    for rank in ranks:
        process(pid[rank], f"L4 · {data['model']} · Rank {rank}")
    for op in sorted(data['operations'], key=lambda x: x['start_s']):
        number = pid[op['rank']]
        lane, title = str(op['stream']), op['op']
        span(number, '依赖等待 · ' + lane, title, 'training.wait',
             op['local_ready_s'], op['start_s'], op)
        kind = {'compute':'compute', 'barrier':'wait'}.get(op['kind'], 'hccl')
        span(number, '执行 · ' + lane, title, 'training.' + kind, op['start_s'], op['end_s'], op)
    if data['hops']:
        process(fabric, '有向端口 · 已记录包束' + ('（截断）' if data['summary']['trace_truncated'] else ''))
        for hop in sorted(data['hops'], key=lambda x: x['start_s']):
            name = f"{hop['op']} · {hop['src']}→{hop['dst']} · SL {hop['sl']}"
            span(fabric, hop['port'], name, 'network.transmit', hop['start_s'], hop['end_s'], hop)
    return dict(traceEvents=events, displayTimeUnit='ms')


def _label(value):
    return html.escape(str(value)).replace('|', '&#124;').replace('\n', ' ').replace('\r', ' ')


def _markdown(data):
    s = data['summary']
    source = data['source']
    incomplete = s['trace_truncated']
    buffer_stall = sum(p.get('buffer_stall_s', 0.) for p in data['ports'])
    lines = [
        '# L4 多卡通信窗口', '',
        '[离线时间线](replay.html) · [Chrome / Perfetto](timeline.json) · [结果 JSON](result.json)', '',
        f"模型 {_label(data['model'])}，集群 {data['cards']:,} 卡，窗口覆盖 {s['ranks']:,} 卡。"
        f"仿真窗口用时 **{s['window_s']*1e6:,.3f} μs**。代表卡整步参考值为 "
        f"{s['reference_step_s']*1000:,.3f} ms。" +
        (f"已按选定操作重排整步，更新后为 {data['step_feedback']['adjusted_step_s']*1000:,.3f} ms。"
         if data.get('step_feedback') else '窗口独立调度，不替换整步或叠加到整步。'), '',
        f"输入来源（{_label(source['status'])}）　{_label(source['description'])}", '',
        '## 传输与等待', '',
        f"- [逐卡操作](operations.csv) {s['operations']:,} 项，[分块消息](messages.csv) {s['messages']:,} 条。"
        f"端点发送 {s['payload_bytes']:,} B，逐跳传输 {s['wire_byte_hops']:,} B·跳。",
        '- 消息 `start_s` 是分块满足依赖、获准入队的时刻，`first_tx_s` 为首个包束开始占用首跳端口的时刻，'
        '两者之差是首发前的等待。`end_s` 为最后一个包束到达对端的时刻。字段留空表示未记录。',
        f"- {s['packets']:,} 个包，共 {s['packet_hops']:,} 包跳。[包束明细](hops.csv)保留 "
        f"{len(data['hops']):,} / {s['events']:,} 个包束跳。"
        + ('**明细已截断，端口汇总使用完整统计。**' if incomplete else '明细完整。'),
        f"- 单包束最长排队 {s['max_queue_s']*1e6:,.3f} μs，"
        f"各端口信用阻塞累计 {s['credit_stall_s']*1e6:,.3f} μs，缓存阻塞累计 {buffer_stall*1e6:,.3f} μs。"
        '阻塞指端口空闲且队首包束无法预留足够空间的区间。启用信用的端口按信用窗口与缓存容量的较小值计，'
        '其余端口只受缓存容量限制。端口可同时阻塞，累计值不能当作窗口损失。', '',
    ]
    if 'bundle_policy' in s:
        lines += [f"包束策略 {s['bundle_policy']}，各路径调度上限为 {s['min_bundle_packets']}–"
                  f"{s['max_bundle_packets']} 包。最大组内就绪差为 {s['max_group_skew_s']*1e6:.3f} μs。"
                  '就绪差和队列时间可能交叠，不能直接相加。', '']
        if s.get('guarded_ports'):
            lines += [f"检测到 {len(s['guarded_ports'])} 个潜在多流端口，已切换整个窗口为逐包仲裁。", '']
    if data.get('kernel_details'):
        lines += ['[窗口计算核](kernels.csv) 按独占服务和带宽需求调度，操作表另含共享后的时长。', '']
    waiting = sorted((x for x in data['operations'] if x['dependency_wait_s'] > 0),
                     key=lambda x: -x['dependency_wait_s'])
    if waiting:
        lines += ['### 最长的十项依赖等待', '',
                  '| Rank | 操作 | 流 | 本地就绪 μs | 开始 μs | 依赖等待 μs |',
                  '|---:|---|---|---:|---:|---:|']
        for row in waiting[:10]:
            lines.append(f"| {row['rank']} | {_label(row['op'])} | {_label(row['stream'])} | "
                         f"{row['local_ready_s']*1e6:.3f} | {row['start_s']*1e6:.3f} | "
                         f"{row['dependency_wait_s']*1e6:.3f} |")
        lines += ['', '本地就绪计入释放时间和同流前序。等待可能来自多个前驱，仅凭该时长无法判定拥塞原因。', '']
    if data['ports']:
        lines += ['### 按最长排队时间排列的前十个有向端口', '',
                  '| 端口 | 域 | 逐跳字节 B | 峰值积压 B | 峰值预留 B | 最长排队 μs | 信用阻塞 μs | 缓存阻塞 μs |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        for port in sorted(data['ports'], key=lambda x: -x['max_queue_s'])[:10]:
            lines.append(f"| {_label(port['port'])} | {_label(port['domain'])} | {port['wire_bytes']:,} | "
                         f"{port['peak_backlog_bytes']:,} | {port['peak_reserved_bytes']:,} | "
                         f"{port['max_queue_s']*1e6:.3f} | {port['credit_stall_s']*1e6:.3f} | "
                         f"{port.get('buffer_stall_s', 0.)*1e6:.3f} |")
        lines.append('')
    lines += ['[逐端口与 SL 汇总](port_sl.csv)来自完整调度账本，独立于包束明细保留上限。'
              '每个包束从进入本跳队列到开始发送的间隔计为一次排队。'
              '`queue_sum_s` 累加这些间隔，按包束求均值时除以 `events`。'
              '多个包束可以同时等待，排队和也可能包含端口阻塞，二者不能相加。'
              '端口阻塞时间不按 SL 重复分摊。' if 'port_sl' in data else '该输入未记录分 SL 汇总。', '',
              '[全部端口](ports.csv)的积压含上游等待及在发字节，与下游预留的空间分开记录。'
              '时间线按卡和流分轨，端口切片只画包束串行发送区间，排队和到达记录在参数中。'
              'CSV 时间为秒，Trace 使用微秒，纳秒精度下无法分辨的正时长切片标为瞬时事件。', '']
    return '\n'.join(lines)


def write_replay_report(data: dict, directory: Path | str) -> Path:
    """Export one replay under fixed filenames, independent of the parent step timeline."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'result.json').write_text(_json(data) + '\n', encoding='utf-8')
    for name in _TABLES:
        if name == 'kernels':
            continue
        _write_csv(directory, name, data.get(name, []) if name == 'port_sl' else data[name])
    if data.get('kernel_details'):
        _write_csv(directory, 'kernels', [dict(op=op, **v) for op,v in data['kernel_details'].items()])
    (directory/'timeline.json').write_text(_json(_trace(data)) + '\n', encoding='utf-8')
    # Embed only the data needed for the interactive views. Keep arbitrary
    # scenario labels out of the HTML parser, including literal script end tags.
    view = {k: data[k] for k in ('model', 'cards', 'summary', 'operations', 'ports')}
    if 'step_feedback' in data:
        view['step_feedback'] = data['step_feedback']
    view['port_sl'] = data.get('port_sl')
    encoded = _json(view).replace('<', '\\u003c').replace('&', '\\u0026')
    (directory/'replay.html').write_text(_PAGE.replace('@@DATA@@', encoded), encoding='utf-8')
    path = directory/'report.md'
    path.write_text(_markdown(data), encoding='utf-8')
    return path


_PAGE = r"""<!doctype html><html lang="zh-CN">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>L4 多卡通信窗口</title>
<style>
*{box-sizing:border-box}
:root{--ink:#152e43;--muted:#526882;--line:#dbe4ec;--hint:#edf3f7}
body{margin:0;background:#f4f7fa;color:var(--ink);font:14px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1200px;margin:auto;padding:24px 3% 40px}section{margin-top:16px;padding:16px 20px;background:white;border:1px solid var(--line);border-radius:12px}
header,.row,nav{display:flex;align-items:center;flex-wrap:wrap;gap:8px 16px}
header,.row{justify-content:space-between}h1,h2,p{margin:0}h1{font-size:25px}h2{font-size:17px}
a{color:#125c8d;text-underline-offset:3px}small,.hint{font-size:13px;color:var(--muted);overflow-wrap:anywhere}
button,select{font:inherit;padding:4px 9px;border-radius:6px;background:#fff;color:var(--ink);border:1px solid #c8d4df;max-width:100%;cursor:pointer}
button:hover,select:hover{border-color:#087970}button:disabled{cursor:default;opacity:.45}
button:focus-visible,select:focus-visible{outline:2px solid #b05c1d;outline-offset:1px}
#metrics{display:grid;grid-template-columns:repeat(5,1fr);gap:12px}
#metrics div+div{border-left:1px solid var(--line);padding-left:16px}
#metrics b{display:block;font-size:22px}
.filter{margin:12px 0;gap:8px}.filter label{color:var(--muted)}
.dot{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px}
.compute{background:#3568ad}.comm{background:#087862}.wait{background:repeating-linear-gradient(120deg,#f6ca87 0 4px,#f1ad5e 4px 7px)}
.selected{box-shadow:inset 0 0 0 2px #0f2134}.lane{display:grid;grid-template-columns:minmax(92px,17%) 1fr;align-items:center;font-size:13px;gap:10px;margin:5px 0}
.lane>span{overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.rail{background:repeating-linear-gradient(to right,var(--line) 0 1px,var(--hint) 1px 25%);height:25px;border-radius:4px;position:relative;overflow:hidden}
.rail button{position:absolute;top:0;height:100%;font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;border:0;border-radius:2px;color:white;padding:0;min-width:1px}
.rail button:hover{filter:brightness(.85)}.rail .wait{color:#502900}
#scale{display:flex;justify-content:space-between;font-size:12px;color:var(--muted)}#pan{width:100%;accent-color:#126e72}
#detail{background:#edf6f4;padding:10px;border-left:3px solid #087862;min-height:42px;margin:12px 0;overflow-wrap:anywhere}
.scroll{overflow:auto;margin:10px 0}table{min-width:100%;white-space:nowrap;border-collapse:collapse;font-size:13px}td,th{text-align:right;padding:7px 10px;border-bottom:1px solid var(--line)}
th{background:var(--hint)}td:first-child,th:first-child{text-align:left}td button{text-align:left;font-size:13px;padding:3px 7px}
tr.chosen td{background:#e4f2ee}#scope{color:#8c4416;margin-top:8px}
@media(max-width:900px){#metrics{grid-template-columns:1fr 1fr}#metrics div:nth-child(odd){padding-left:0;border:0}section{padding:12px}h1{font-size:22px}#metrics b{font-size:19px}nav{gap:6px 9px}}
</style>
<main>
<header><div><h1>L4 多卡通信窗口</h1><p class="hint" id="model"></p></div>
<nav><a href="timeline.json" download>下载 Trace</a><a href="result.json">结果 JSON</a><a href="report.md">报告</a></nav></header>
<section id="metrics"></section>
<section>
<div class="row"><h2>逐卡时间线</h2><nav class="hint"><span><i class="dot compute"></i>计算</span><span><i class="dot comm"></i>集合通信</span><span><i class="dot wait"></i>依赖等待</span></nav></div>
<nav class="filter">
<label>Rank <select id="rank"></select></label><label>通信 SL <select id="sl"></select></label>
<button id="reset">全窗口</button><button id="zoom">放大所选</button><button id="worst">定位最长等待</button>
<span class="hint" id="range"></span>
</nav>
<div class="lane"><span>Rank / 流</span><div id="scale"></div></div><div id="lanes"></div>
<div class="lane"><span class="hint">平移 · μs</span><input id="pan" aria-label="平移时间窗" type="range" min="0" max="1000" value="0"></div>
<div class="row"><span id="trackInfo" class="hint"></span><nav><button id="prev">上一页</button><button id="next">下一页</button></nav></div>
<div id="detail" aria-live="polite">点击任一切片查看本地就绪、开始与完成时刻。</div>
<p class="hint">各轨道共用时间轴。等待从同流前序完成与输入释放两者的较晚时刻算起，不能单凭等待推断网络拥塞。过滤 SL 时保留计算轨道。</p>
<nav><a href="operations.csv">逐卡操作</a><a href="messages.csv">分块消息</a></nav>
<p class="hint">分块消息的 start_s 是获准入队时刻，first_tx_s 是首个包束在首跳开始发送的时刻，end_s 是最后一个包束送达对端的时刻。</p>
</section>
<section>
<div class="row"><h2>有向端口与流控</h2><nav><a href="ports.csv">全部端口</a><a href="port_sl.csv">端口与 SL</a><a href="hops.csv">逐跳明细</a></nav></div>
<p class="hint">按最长排队降序。选择端口查看各 SL 汇总。端口统计覆盖完整窗口，不随上方过滤变化。</p>
<div class="scroll"><table><thead><tr><th>端口</th><th>域</th><th>流控</th><th>发送忙占比</th><th>峰值积压 B</th><th>峰值预留 B</th><th>最长排队 μs</th><th>信用阻塞 μs</th><th>缓存阻塞 μs</th></tr></thead><tbody id="ports"></tbody></table></div>
<div class="row"><span id="portInfo" class="hint"></span><nav><button id="back">上一页</button><button id="more">下一页</button></nav></div>
<p id="scope"></p>
<div class="scroll"><table><thead><tr><th>SL</th><th>包束数</th><th>包数</th><th>逐跳字节 B</th><th>排队和 μs</th><th>每束平均排队 μs</th><th>最长排队 μs</th><th>发送用时 μs</th></tr></thead><tbody id="levels"></tbody></table></div>
<p class="hint">积压含上游等待和在发字节。端口空闲时，队首包束因预留空间不足而等待，按端口流控方式记为信用阻塞或缓存阻塞。信用端口的预留上限取信用窗口和缓存容量的较小值。</p>
<p class="hint">排队和累计每束从进入队列到开始发送的间隔。多个包束可同时排队，且等待可能含端口阻塞。不要将排队与阻塞相加或直接归为窗口损失。</p>
</section>
</main>
<script type="application/json" id="data">@@DATA@@</script>
<script>
'use strict';
const $=id=>document.getElementById(id), d=JSON.parse($('data').textContent), s=d.summary;
const us=x=>(x*1e6).toLocaleString('en-US',{minimumFractionDigits:3,maximumFractionDigits:3});
const num=x=>x.toLocaleString('en-US');
function add(root,tag,text,cls=''){
  const el=document.createElement(tag);el.className=cls;el.textContent=text;root.append(el);return el;
}
$('model').textContent=d.model+' · '+s.ranks+' / '+num(d.cards)+' 卡 · '+(d.step_feedback ?
  '部分替换 '+d.step_feedback.target+'，新步时 '+us(d.step_feedback.adjusted_step_s)+' μs' : '独立窗口，不替换整步预测');
const ops=d.operations.sort((a,b)=>a.rank-b.rank||a.start_s-b.start_s);
const worst=ops.reduce((a,b)=>a.dependency_wait_s>=b.dependency_wait_s?a:b);
const bufferStall=d.ports.reduce((sum,x)=>sum+(x.buffer_stall_s??0),0);
for(const [key,value] of [['窗口时长',s.window_s],['最长依赖等待',worst.dependency_wait_s],['最长包束排队',s.max_queue_s],['信用阻塞累计',s.credit_stall_s],['缓存阻塞累计',bufferStall]]){
  const card=add($('metrics'),'div','');add(card,'small',key);add(card,'b',us(value)+' μs');
}
function options(id,label,values){
  $(id).add(new Option(label,''));
  for(const x of [...new Set(values)].sort((a,b)=>a-b))$(id).add(new Option(String(x),String(x)));
}
const isTransfer=e=>e.kind!=='compute' && e.kind!=='barrier';
options('rank','全部',ops.map(e=>e.rank));options('sl','全部',ops.filter(isTransfer).map(e=>e.sl));
const total=s.window_s||1e-9, limit=12;
let start=0,width=total,page=0,selected=null,tracks=[];
function select(e){
  selected=e;
  $('detail').textContent='Rank '+e.rank+' · '+e.stream+' · '+e.op+' · '+e.kind+(isTransfer(e)?' · SL '+e.sl:'')+
    '　释放 '+us(e.ready_s)+' → 本地就绪 '+us(e.local_ready_s)+' → 开始 '+us(e.start_s)+' → 完成 '+us(e.end_s)+
    ' μs　依赖等待 '+us(e.dependency_wait_s)+' μs　发送 '+num(e.sent_bytes)+' B　接收 '+num(e.received_bytes)+' B'+
    (e.group_ready_skew_s==null?'':'　组内就绪差 '+us(e.group_ready_skew_s)+' μs')+
    (e.kernel_kind?'　'+e.kernel_kind+' 独占 '+us(e.kernel_s)+' μs，HBM '+num(e.kernel_hbm_bytes)+' B':'');
  draw();
}
function filter(){
  const groups=new Map();
  for(const e of ops){
    if($('rank').value!==''&&String(e.rank)!==$('rank').value)continue;
    if($('sl').value!==''&&isTransfer(e)&&String(e.sl)!==$('sl').value)continue;
    const key=e.rank+' / '+e.stream;
    if(!groups.has(key))groups.set(key,[]);groups.get(key).push(e);
  }
  tracks=[...groups];page=0;selected=null;
  $('detail').textContent='点击任一切片查看本地就绪、开始与完成时刻。';draw();
}
function band(root,e,a,b,style){
  const l=Math.max(a,start),r=Math.min(b,start+width);if(r<=l)return;
  const pct=100*(r-l)/width;
  const bar=add(root,'button',pct>=5?e.op:'',style+(selected===e?' selected':''));
  bar.style.left=100*(l-start)/width+'%';bar.style.width=pct+'%';
  bar.title=e.op+(style==='wait'?' · 依赖等待':'')+' · '+us(a)+' – '+us(b)+' μs';
  bar.setAttribute('aria-label',bar.title);bar.onclick=()=>select(e);
}
function draw(){
  $('scale').replaceChildren();$('lanes').replaceChildren();
  for(let i=0;i<=4;i++)add($('scale'),'span',us(start+i*width/4));
  const slice=tracks.slice(page,page+limit);
  for(const [label,rows] of slice){
    const lane=add($('lanes'),'div','','lane');add(lane,'span',label).title=label;
    const rail=add(lane,'div','','rail');
    for(const e of rows){
      band(rail,e,e.local_ready_s,e.start_s,'wait');
      band(rail,e,e.start_s,e.end_s,e.kind==='compute'?'compute':e.kind==='barrier'?'wait':'comm');
    }
  }
  $('trackInfo').textContent=tracks.length?'轨道 '+(page+1)+'–'+(page+slice.length)+' / '+tracks.length:'没有匹配的轨道';
  $('range').textContent='跨度 '+us(width)+' μs';
  $('prev').disabled=page===0;$('next').disabled=page+limit>=tracks.length;
  $('zoom').disabled=!selected;$('pan').disabled=width===total;
  $('pan').value=width===total?0:1000*start/(total-width);
}
function zoom(){
  width=Math.min(total,Math.max((selected.end_s-selected.local_ready_s)*1.25,1e-9));
  start=Math.max(0,Math.min(total-width,(selected.end_s+selected.local_ready_s-width)/2));draw();
}
$('rank').onchange=$('sl').onchange=filter;
$('prev').onclick=()=>{page-=limit;draw()};$('next').onclick=()=>{page+=limit;draw()};
$('reset').onclick=()=>{start=0;width=total;draw()};$('zoom').onclick=zoom;
$('pan').oninput=()=>{start=(total-width)*Number($('pan').value)/1000;draw()};
$('worst').disabled=worst.dependency_wait_s<=0;
$('worst').onclick=()=>{
  $('rank').value=String(worst.rank);$('sl').value='';filter();
  page=Math.floor(tracks.findIndex(x=>x[1].includes(worst))/limit)*limit;select(worst);zoom();
};
const ports=d.ports.sort((a,b)=>b.max_queue_s-a.max_queue_s||b.credit_stall_s-a.credit_stall_s);
let portPage=0;
function showPort(port){
  $('levels').replaceChildren();
  const sls=(d.port_sl??[]).filter(x=>x.port===port);
  for(const z of sls){
    const row=add($('levels'),'tr','');
    for(const x of [z.sl,num(z.events),num(z.packets),num(z.wire_bytes),us(z.queue_sum_s),us(z.queue_sum_s/z.events),us(z.max_queue_s),us(z.busy_s)])add(row,'td',x);
  }
  const msg=s.trace_truncated?'逐跳明细已截断，下表仍按完整窗口统计。':'按完整窗口统计。';
  $('scope').textContent=port==null?'本窗口没有端口传输。':port+' · '+(sls.length?msg:'没有分 SL 的传输记录。');
  for(const row of $('ports').children)row.classList.toggle('chosen',row.firstChild.textContent===String(port));
}
function drawPorts(){
  $('ports').replaceChildren();
  const slice=ports.slice(portPage,portPage+limit);
  for(const p of slice){
    const row=add($('ports'),'tr','');
    add(add(row,'td',''),'button',p.port).onclick=()=>showPort(p.port);
    const control=p.credit_enabled==null?'—':p.credit_enabled?'信用':'缓存';
    for(const x of [p.domain,control,(100*p.busy_s/total).toFixed(2)+'%',num(p.peak_backlog_bytes),num(p.peak_reserved_bytes),us(p.max_queue_s),us(p.credit_stall_s),us(p.buffer_stall_s??0)])add(row,'td',x);
  }
  $('portInfo').textContent=ports.length?'端口 '+(portPage+1)+'–'+(portPage+slice.length)+' / '+ports.length:'';
  $('back').disabled=!portPage;$('more').disabled=portPage+limit>=ports.length;
  showPort(slice[0]?.port);
}
$('back').onclick=()=>{portPage-=limit;drawPorts()};$('more').onclick=()=>{portPage+=limit;drawPorts()};
filter();drawPorts();
</script></html>"""
