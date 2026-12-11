"""Offline Chinese HTML report for the PC16 layerwise update study."""
from collections import Counter
import csv
import json
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "outputs/ascend-ubl-study-100pct-20261208"
AXES = {"cp": "CP 上下文并行", "ep": "EP 专家路由", "fsdp": "FSDP 参数与梯度分片", "dp": "DP 副本梯度同步"}
SCHEDULES = {"serial": "串行", "tiled_prefetch1": "分块、预取 1 层", "tiled_prefetch2": "分块、预取 2 层"}


def num(value, digits=2):
    return "—" if value is None else f"{value:,.{digits}f}"


def pct(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def table(headers, rows):
    def cells(tag, values):
        return "".join(f"<{tag}>{escape(str(value))}</{tag}>" for value in values)
    return ('<div class="table-wrap"><table><thead><tr>' + cells("th", headers)
            + "</tr></thead><tbody>" + "".join("<tr>" + cells("td", row) + "</tr>" for row in rows)
            + "</tbody></table></div>")


def key(row):
    return tuple(row[k] for k in ("installed", "model", "hardware", "variant", "su", "bucket", "local_sequence_length"))


def cut(row):
    return f'{row["bucket"]}-{row["local_sequence_length"]}-{row["su"]}'


def status(row):
    if row["status"] == "feasible":
        return "通过"
    if row.get("blocked_collective") == "cp_kv_and_dkv":
        return f'CP{row["cp"]} 跨 UBL 异号卡不可达'
    reason = row.get("reason") or row["status"]
    return {"HBM capacity": "HBM 峰值超过准入线",
            "DDR capacity": "DDR 容量不足"}.get(reason, reason)


def case_label(row):
    return (f'{row["model"]} · {row["installed"]:,} 卡 · {row["bucket"]} / 本地 '
            f'{row["local_sequence_length"] // 1024} Ki · SU{row["su"]}')


def section(ident, heading, body):
    return f'<section id="{ident}"><h2>{heading}</h2>{body}</section>'


def comparison(new, old):
    return '<p>两臂分别按有效 MFU 择优，HSDP 或预取调度可能不同。同策略的配对差值见上方 10T 专项。</p>' + table(
        ["健康单步", "HSDP", "调度", "步时 s", "通信服务 s", "已掩盖通信 s", "暴露通信 s",
         "暴露通信 / 步时", "健康 MFU", "TTR", "有效 MFU"],
        ([label, r.get("hsdp", "—"), SCHEDULES.get(r.get("schedule"), "—"), num(r.get("step_time_s")),
          num(r.get("comm_service_s")), num(r.get("comm_hidden_s")), num(r.get("comm_exposed_s")),
          pct(r.get("comm_exposed_fraction")), pct(r.get("mfu")), pct(r.get("ttr")), pct(r.get("effective_mfu"))]
         for label, r in (("集中更新", old), ("逐层更新", new))))


def timeline(row):
    """The exported trace is in absolute step time. Draw actual compute intervals, not a gross backward span."""
    trace = row["layer_update_trace"]
    windows = trace[:3]
    bars = []
    for layer in windows:
        bars.extend([
            (f'层 {layer["layer"]} · 反向', "#17645f", layer["backward_compute_intervals_s"]),
            ("梯度同步", "#bc8346", [(layer["sync_start_s"], layer["sync_end_s"])]),
            ("Adam 更新", "#695fa0", [(layer["adam_start_s"], layer["update_done_s"])]),
        ])
    intervals = [pair for _, _, slots in bars for pair in slots]
    left, right = min(a for a, _ in intervals), max(b for _, b in intervals)
    span = right - left
    if span <= 0:
        raise ValueError("The layer trace must have positive elapsed time")
    width, chart_l, chart_r = 1050, 150, 1026
    top, spacing = 28, 23
    chart_b = top + spacing * len(bars)
    def x(t):
        return chart_l + (t - left) / span * (chart_r - chart_l)
    svg = [f'<figure class="plot"><figcaption>10T · 102,400 卡 · 64 Ki / 本地 4 Ki · 反向最先处理的三层</figcaption>'
           f'<svg class="timeline" viewBox="0 0 {width} {chart_b + 34}" role="img" '
           'aria-label="三层反向、梯度同步与 Adam 更新时间线，横轴为健康步内秒数">'
           '<title>健康步内的执行区间</title>']
    for i in range(5):
        tick = left + span * i / 4
        svg.append(f'<path d="M{x(tick):.2f},{top-8} V{chart_b}" stroke="#d0dcd8"/>'
                   f'<text x="{x(tick):.2f}" y="{chart_b+20}" text-anchor="middle">{tick:.2f} s</text>')
    for i, (label, color, slots) in enumerate(bars):
        y = top + i * spacing
        svg.append(f'<text x="{chart_l-12}" y="{y+11}" text-anchor="end">{label}</text>')
        for a, b in slots:
            if b <= a:
                continue
            svg.append(f'<rect x="{x(a):.2f}" y="{y}" width="{max(1., x(b)-x(a)):.2f}" height="12" '
                       f'rx="2" fill="{color}"><title>{label}，{a:.6f} 至 {b:.6f} s</title></rect>')
    svg.append('</svg><p class="notes">横轴为步内绝对时刻。短于一个像素的操作用一条细线标出，'
               '展开下表可查看对应时间。</p></figure>')
    examples = [*windows, trace[-1]] if len(trace) > len(windows) else windows
    times = table(["模型层（0 起算）", "梯度就绪 s", "同步开始 s", "同步完成 s", "更新开始 s", "权重就绪 s"],
                  ([l["layer"], *[num(l[k], 5) for k in (
                      "gradient_ready_s", "sync_start_s", "sync_end_s", "adam_start_s", "update_done_s")]]
                   for l in examples))
    return "".join(svg) + "<details><summary>查看前三层与最后一层的绝对时刻</summary>" + times + "</details>"


def cut_matrix(rows):
    ordered = sorted(rows, key=lambda r: (r["installed"], r["model"]))
    return table(["模型", "实际卡数", "CP", "HSDP", "健康步时 s", "暴露通信 s", "暴露 / 步时",
                  "健康 MFU", "有效 MFU", "结果"],
                 ([r["model"], num(r["installed"], 0), r["cp"],
                   r.get("hsdp", "—") if r["status"] == "feasible" else "—",
                   num(r.get("step_time_s")), num(r.get("comm_exposed_s")), pct(r.get("comm_exposed_fraction")),
                   pct(r.get("mfu")), pct(r.get("effective_mfu")), status(r)] for r in ordered))


def selector(ident, label, choices, default):
    options = "".join(f'<option value="{escape(str(val), quote=True)}"'
                      + (" selected" if val == default else "") + f'>{escape(str(text))}</option>'
                      for val, text in choices)
    return f'<label>{label}<select id="{ident}">{options}</select></label>'


def matrix_panel(rows, default):
    workloads = sorted({(r["bucket"], r["local_sequence_length"]) for r in rows},
                       key=lambda w: (w[0] == "1Mi", w[1]))
    packages = sorted({r["su"] for r in rows})
    controls = (selector("workload", "完整序列 / 本地",
                         [(f"{b}-{l}", f"{b} / {l//1024} Ki") for b,l in workloads],
                         f'{default["bucket"]}-{default["local_sequence_length"]}')
                + selector("package", "名义 SU", [(n, f"SU{n}") for n in packages], default["su"]))
    html = ['<div class="controls">' + controls + '</div>']
    for b,l in workloads:
        for su in packages:
            selected = [r for r in rows if (r["bucket"],r["local_sequence_length"],r["su"]) == (b,l,su)]
            if not selected:
                continue
            code = cut(selected[0])
            html.append(f'<div data-slice="{code}"' + ("" if code == cut(default) else " hidden")
                        + ">" + cut_matrix(selected) + "</div>")
    return section("matrix", "集群规模、模型与准入结果", "".join(html))


def domain_table(row):
    options = row.get("by_domain", [])
    if not options:
        return ""
    return "<details><summary>各 HSDP 岛内择优结果</summary>" + table(
        ["HSDP", "调度", "状态", "健康步时 s", "暴露通信 s", "有效 MFU", "HBM 峰值 GB/卡"],
        ([r.get("hsdp", "—"), SCHEDULES.get(r.get("schedule"), "—"), status(r),
          num(r.get("step_time_s")), num(r.get("comm_exposed_s")), pct(r.get("effective_mfu")),
          num(r["hbm_peak_bytes"]/1e9) if "hbm_peak_bytes" in r else "—"] for r in options)) + "</details>"


def detail(row, baseline):
    html = [f'<h3>{escape(case_label(row))}</h3>']
    if row["status"] != "feasible":
        html.append(f'<p>准入结果为<strong>{escape(status(row))}</strong>。')
        if "hbm_peak_bytes" in row:
            html.append(f'峰值 HBM 为 {num(row["hbm_peak_bytes"]/1e9)} GB/卡，'
                        f'准入线为 {num(row["hbm_limit_bytes"]/1e9)} GB/卡。')
        html.append('</p>' + domain_table(row))
        return "".join(html)
    html.extend([
        f'<p>物理 SU{row["physical_su"]}，CP{row["cp"]}、EP{row["ep"]}，HSDP{row["hsdp"]}，'
        f'外层 DP {row["outer_dp"]}。每步全局批量 {row["global_batch_size"]:,}，'
        f'有效 token {row["effective_tokens"]:,}。</p>',
        comparison(row, baseline),
        table(["算子总服务 s", "其中 Adam 服务 s", "已掩盖 Adam s", "算子净墙钟 s", "暴露通信 s",
               "DDR 搬运 s", "健康步时 s"],
              [[num(row["compute_service_s"],4), num(row["operator_service_s"]["adam"],4),
                num(row["optimizer_hidden_s"],4), num(row["compute_service_s"] - row["optimizer_hidden_s"],4),
                num(row["comm_exposed_s"],4), num(row["ddr_transfer_s"],4), num(row["step_time_s"],4)]]),
        table(["通信轴", "SU GB/卡/步", "SO GB/卡/步", "总服务 s", "已掩盖 s", "暴露 s", "暴露 / 步时"],
              ([label, num(r["su_bytes"]/1e9), num(r["so_bytes"]/1e9), num(r["service_s"],4),
                num(r["service_s"]-r["exposed_s"],4), num(r["exposed_s"],4),
                pct(r["exposed_s"]/row["step_time_s"])] for k,label in AXES.items()
               for r in [row["traffic_by_axis"][k]])),
        domain_table(row),
    ])
    recovery = row["recovery"]
    html.append("<details><summary>故障重放与 HBM 构成</summary>" + table(
        ["试验窗数", "每窗小时", "平均有效训练小时", "故障停顿占比", "保存占比", "已提交步回滚占比",
         "SO 降速步时 s", "TTR"],
        [[recovery["trials"], num(recovery["mean_wall_s"]/3600), num(recovery["mean_effective_s"]/3600),
          pct(recovery["stall_fraction"]), pct(recovery["checkpoint_fraction"]), pct(recovery["rollback_fraction"]),
          num(row["degraded_step_time_s"]), pct(row["ttr"])]])
        + table(["HBM 同时驻留项", "GB / 卡"],
                ([k, num(v / 1e9)] for k, v in sorted(row["hbm_components_bytes"].items(),
                                                        key=lambda pair: -pair[1]))) + "</details>")
    return "".join(html)


def ledger(rows, old, default):
    ordered = sorted(rows, key=key)
    options = []
    articles = []
    for i,r in enumerate(ordered):
        active = key(r) == key(default)
        options.append(f'<option value="{i}" data-cut="{cut(r)}" data-peer="{r["model"]}-{r["installed"]}"' + (" selected" if active else "")
                       + f'>{escape(case_label(r))}</option>')
        articles.append(f'<article id="scenario-{i}"' + ("" if active else " hidden")
                        + ">" + detail(r, old[key(r)]) + "</article>")
    return section("ledger", "逐场景账本",
                   '<p>场景列表随上方的负载和名义 SU 筛选条件更新。</p>'
                   '<label class="wide">场景<select id="scenario">' + "".join(options) + "</select></label>"
                   + "".join(articles))


SCRIPT = """
(() => {
  const el = id => document.getElementById(id);
  const select = el("scenario");
  const options = Array.from(select.options);
  const articles = Array.from(document.querySelectorAll("#ledger article"));
  function showCase() {
    for (const item of articles) item.hidden = item.id !== "scenario-" + select.value;
  }
  function showSlice() {
    const cut = el("workload").value + "-" + el("package").value;
    for (const matrix of document.querySelectorAll("[data-slice]")) matrix.hidden = matrix.dataset.slice !== cut;
    const visible = options.filter(option => option.dataset.cut === cut);
    const prior = select.value;
    const peer = select.selectedOptions[0]?.dataset.peer;
    select.replaceChildren(...visible);
    if (visible.some(option => option.value === prior)) select.value = prior;
    else if (visible.some(option => option.dataset.peer === peer)) select.value = visible.find(option => option.dataset.peer === peer).value;
    showCase();
  }
  el("workload").addEventListener("change", showSlice);
  el("package").addEventListener("change", showSlice);
  select.addEventListener("change", showCase);
  showSlice();
})();
"""


def data_panel(folder):
    files = [
        ("metrics.csv", "逐层更新 · 每场景指标 CSV"), ("results.json", "逐层更新 · 逐层时刻与完整账本"),
        ("candidates.csv", "逐层更新 · HSDP 与调度候选 CSV"),
        ("baseline/metrics.csv", "集中更新 · 每场景指标 CSV"),
        ("baseline/results.json", "集中更新 · 完整账本"), ("baseline/candidates.csv", "集中更新 · 布局候选 CSV"),
        ("historical/metrics.csv", "历史整步口径 · 同拓扑原结果复现"),
        ("su128_pairs.csv", "SU128 / SU1024 同负载配对"),
        ("exposure-10t-102400.csv", "10T / 102,400 卡通信暴露专项"),
        ("verification.json", "准入、服务量和关键路径校验"),
    ]
    def links(entries):
        return "<ul>" + "".join(f'<li><a href="{escape(str(path), quote=True)}">{escape(label)}</a></li>'
                                for path, label in entries) + "</ul>"
    inputs = sorted(p for p in (folder/"inputs").rglob("*") if p.is_file())
    input_files = [(p.relative_to(folder).as_posix(), p.name) for p in inputs]
    return section("data", "原始数据与复跑", links(files) +
                   "<details><summary>模型、硬件与路由输入</summary>" + links(input_files) + "</details>"
                   "<p>在仓库根目录运行下列命令。训练模型与负载读取自 12 月 8 日 UBL 研究目录，"
                   "集群接线读取自 PC16 Clos 硬件配置。本轮同时写出集中更新和逐层更新两组结果。</p>"
                   "<pre>python scripts/run_ubl_layer_study.py</pre>")


def render(folder, rows, baseline_rows, exposure_html):
    """Render a standalone report; all calculations come from this paired run."""
    folder = Path(folder)
    old = {key(r): r for r in baseline_rows}
    if len(old) != len(rows) or {key(r) for r in rows} != old.keys():
        raise ValueError("Expected one baseline result per layerwise workload")
    default = next(r for r in rows if r["model"] == "10T" and r["installed"] == 102400 and r["su"] == 128
                   and r["bucket"] == "64Ki" and r["local_sequence_length"] == 4096)
    base = old[key(default)]
    with (folder/"exposure-10t-102400.csv").open(encoding="utf-8-sig", newline="") as source:
        focus = next(r for r in csv.DictReader(source) if int(r["su"]) == default["su"]
                     and r["bucket"] == default["bucket"]
                     and int(r["local_sequence_length"]) == default["local_sequence_length"])
    recovery = default["recovery"]
    balanced = "global_rail_effective_Bps" in default
    title = "共享 16 轨 SO 上联的逐层更新与通信暴露" if balanced else "逐层更新下的 PC16 集群训练与通信暴露"
    if balanced:
        fleets = json.loads((folder / "inputs/group-layout.json").read_text(encoding="utf-8"))["fleets"]
        fleet = fleets[0]
        lower, upper = fleet["level1_per_group"], fleet["level2"]
        if "active_ports_per_switch" in upper:
            title = f'{upper["common_rails"]} 轨交换机 {upper["port_Bps"]/1e9:g} GB/s 端口配置下的训练与通信暴露'
            port_summary = (
                f'每轨 {upper["switches_per_rail"]} 台交换机，每台配置 {upper["ports_per_switch"]} 个 '
                f'{upper["port_Bps"]/1e9:g} GB/s 口，启用 {upper["active_ports_per_switch"]} 个。'
                f'全网 {upper["installed_switches"]:,} 台交换机共启用 {upper["fleet_active_ports"]:,} 个物理口。'
            )
        else:
            port_summary = (f'全域每轨共用 {upper["total_800G_ports_per_rail"]} 个 {upper["port_Bps"]/1e9:g} GB/s 等效入口，'
                            f'每轨交换机位置上限为 {upper["switch_positions_per_rail"]} 台。')
        top_info = (f'每张 NPU 的 SO 出口标称 {fleet["npu_port_nominal_Bps"]/1e9:g} GB/s，'
                    f'有效 {fleet["npu_port_effective_Bps"]/1e9:g} GB/s。'
                    f'每组 {fleet["ubls_per_group"]} 个 UBL、{fleet["cards_per_group"]:,} 张卡，'
                    f'接入与 {lower["uplinks"]} × {lower["port_Bps"]/1e9:g} GB/s 上联均为单向标称 '
                    f'{lower["nominal_access_Bps"]/1e12:g} TB/s，按 {fleet["so_efficiency"]:.0%} 利用率各为 '
                    f'{lower["effective_access_Bps"]/1e12:g} TB/s。'
                    '仿真将相邻两个 PC16 位置分配给同一下层接入单元，并保留同号隔离。'
                    '所有组访问相同的 16 轨。' + port_summary
                    + '计时按单向聚合容量和实际跨组字节计算。')
        bandwidth_table = table(
            ["group 数", "组侧上联总计 TB/s", "上层已启用总计 TB/s", "组侧 / 上层容量", "均衡跨组 GB/s/卡"],
            [(f["groups"], num(f["all_group_egress_effective_Bps"]/1e12, 2),
              num(f["level2"]["total_effective_Bps"]/1e12, 2),
              f'{f["group_to_upper_oversubscription"]:g}∶1', num(f["balanced_cross_group_Bps_per_card"]/1e9, 2))
             for f in fleets])
    else:
        bandwidth_table = ""
        top_info = ('每张卡将 4 个 SO 口聚合到一个 x4 下行口，单向有效接入 80 GB/s。'
                    '每 group 每轨一根全双工 400G 上联，单向有效 40 GB/s。'
                    '64 张同号卡均衡跨组时，每卡均分 0.625 GB/s。')
    counts = Counter("feasible" if r["status"] == "feasible" else "rail" if r.get("blocked_collective")
                     else r.get("reason", "other") for r in rows)
    def metric(label, value, context):
        return f'<div><small>{label}</small><b>{value}</b><span>{context}</span></div>'
    hero = ('<header class="hero"><div class="hero-in"><div class="meta">2026-12-11 · 950DT 训练仿真</div>'
            f'<h1>{title}</h1>'
            '<p class="lead">10T 模型使用 102,400 张卡，完整序列 64 Ki、本地 4 Ki，'
            f'CP{default["cp"]}。固定 HSDP{default["hsdp"]} 和{SCHEDULES[default["schedule"]]}，'
            f'集中更新与逐层更新的健康步时分别为 {num(float(focus["fixed_baseline_step_time_s"]), 3)} 秒和 '
            f'{num(default["step_time_s"], 3)} 秒。两次均使用同一分阶段计时口径。</p>'
            + '<div class="metrics">' + metric("逐层更新健康步时", num(default["step_time_s"])+" s",
                                               f'HSDP{default["hsdp"]} · {SCHEDULES[default["schedule"]]}')
            + metric("通信暴露", num(default["comm_exposed_s"])+" s",
                     f'每步中占 {pct(default["comm_exposed_fraction"])}')
            + metric("已掩盖的梯度同步", num(default["gradient_comm_hidden_s"],3)+" s",
                     f'Adam 更新另掩盖 {num(default["optimizer_hidden_s"],4)} s')
            + '</div></div></header>')
    ids = [("exposure-10t", "10T 通信暴露"), ("update", "逐层调度"), ("matrix", "集群与模型"),
           ("layout", "硬件与负载"), ("recovery", "故障重放"), ("ledger", "逐场景账本"), ("data", "数据与复跑")]
    nav = '<nav aria-label="报告目录">' + "".join(f'<a href="#{a}">{label}</a>' for a,label in ids) + '</nav>'
    phases = default["phase_schedule"]
    budget = table(["阶段", "模型算子 s", "CP / EP / 参数聚合服务 s", "与算子重叠 s", "阶段用时 s"],
                   ([label, num(p["compute_s"], 3), num(p["foreground_service_s"], 3),
                     num(p["foreground_hidden_s"], 3), num(p["duration_s"], 3)]
                    for name, label in (("forward", "前向"), ("replay", "反向前重算"), ("backward", "反向"))
                    for p in [phases[name]]))
    schedule = section("update", "反向计算、梯度同步与 Adam 更新",
        '<p>仿真将每层反向梯度就绪设为同步起点的前置条件。该层完成 FSDP 梯度分片与 DP 副本同步后，'
        'Adam 使用完整的本层梯度更新权重。下一层的反向可与前一层的同步并行，'
        '计算与 HBM 有可用的互补资源时，还可与前一层 Adam 并行。'
        '最后一层的同步与权重更新全部排空后计为一步完成。</p>'
        '<p>采用同质层近似，全层重算下前向、重算与反向的模型计算量按 1∶1∶2 分配。'
        '两种更新方案共用各阶段的计算与网络预算。CP、EP 和参数预取先占用本阶段可用的计算窗口，'
        '后继层反向的剩余窗口用于梯度通信。每次至多保留一层待更新梯度，'
        '继续使用原来的单层未分片梯度缓冲。DP 梯度按层拆桶，发送字节保持一致，通信按每桶重新支付启动时间。</p>'
        + '<h3>前向、重算与反向的服务预算</h3>'
          '<p>下表为逐层方案入选配置的单步累计时间。预取的参数聚合按实际发起阶段计入；梯度同步与 Adam 单列在专项表中。'
          '同一拓扑的整步计时也已重放，原口径的指标可在数据区下载。</p>'
        + budget + timeline(default) + comparison(default,base))
    layout = section("layout", "硬件、模型与负载",
        f'<p>本轮复跑 {len(rows)} 个布置，其中 {counts["feasible"]} 个可行、{counts["rail"]} 个触及轨间隔离、'
        f'{counts["HBM capacity"]} 个 HBM 容量越界。研究覆盖 2T、10T、20T 模型、四档集群和五组完整／本地序列长度。'
        '名义 SU128 与 SU1024 均使用 128 卡物理 UBL。候选按故障调整后的有效 MFU 择优，'
        '保留 HSDP2048、4096、8192 和三个预取调度的准入结果。</p>'
        + table(["实际卡数", "SO 拓扑", "跨 UBL 可达范围"],
                [("8,192 / 16,384", "8 轨共享脊层", "全互通"),
                 ("102,400", "100 个 group，16 条独立轨", "仅同 PC16 位置编号"),
                 ("204,800", "200 个 group，16 条独立轨", "仅同 PC16 位置编号")])
        + f'<p>{top_info}</p>' + bandwidth_table)
    recovery_panel = section("recovery", "故障重放与有效 MFU",
        '<p>对可行的训练布置使用相同的故障与恢复设置重新评分。健康步通信暴露采用无故障步时作为分母，'
        '有效 MFU 等于健康 MFU 乘以故障与恢复重放得到的 TTR。'
        f'下表选取 10T、102,400 卡、64 Ki / 本地 4 Ki，种子 {recovery["seed"]}，每种方案 '
        f'{recovery["trials"]} 个 {num(recovery["mean_wall_s"]/3600,0)} 小时试验窗。</p>'
        + table(["更新方案", "健康步时 s", "SO 降速步时 s", "SO 降速保留比例", "健康 MFU", "TTR", "有效 MFU"],
                ([label, num(r["step_time_s"]), num(r["degraded_step_time_s"]), pct(r["impaired_so_fraction"]),
                  pct(r["mfu"]), pct(r["ttr"]), pct(r["effective_mfu"])] for label,r in (
                      ("集中更新",base),("逐层更新",default)))))
    css = (ARCHIVE/"report.css").read_text(encoding="utf-8")
    css += """
    .timeline{width:100%;display:block;min-width:540px}.timeline text{font:14px 'Segoe UI','Microsoft YaHei',sans-serif;fill:#344f52}
    .plot{overflow:auto}.metrics span{line-height:1.5}.controls{margin-bottom:12px}article[hidden]{display:none}
    #data ul{line-height:1.8}article{scroll-margin:75px}.hero h1{max-width:1050px}
    """
    body = (exposure_html + schedule + matrix_panel(rows, default) + layout + recovery_panel
            + ledger(rows, old, default) + data_panel(folder))
    page = ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{title}</title><style>' + css + '</style></head><body>'
            + hero + nav + '<main>' + body + '</main><script>' + SCRIPT + '</script></body></html>')
    output = folder/"report.html"
    output.write_text(page, encoding="utf-8")
    return output


def check_links(folder):
    """Check every local link and every navigation target in the finished report."""
    folder = Path(folder)
    class Targets(HTMLParser):
        def __init__(self):
            super().__init__()
            self.ids, self.links = set(), []

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if "id" in attrs:
                if attrs["id"] in self.ids:
                    raise ValueError(f'Duplicate report target: {attrs["id"]}')
                self.ids.add(attrs["id"])
            if tag == "a" and "href" in attrs:
                self.links.append(attrs["href"])

    parser = Targets()
    parser.feed((folder/"report.html").read_text(encoding="utf-8"))
    parser.close()
    for link in parser.links:
        parts = urlsplit(link)
        if parts.scheme or parts.netloc:
            raise ValueError(f"Expected an offline report link: {link}")
        if parts.path:
            if not (folder/unquote(parts.path)).is_file():
                raise FileNotFoundError(link)
        elif parts.fragment not in parser.ids:
            raise ValueError(f"Missing report target: {link}")
    return {"local_links_checked": len(parser.links), "html_ids_checked": len(parser.ids)}
