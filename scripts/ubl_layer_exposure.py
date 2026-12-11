"""Communication on the healthy-step critical path for 10T at 102,400 NPUs."""
from __future__ import annotations

import csv
from html import escape
from math import isclose
from pathlib import Path


CSV_NAME = "exposure-10t-102400.csv"


def _focus(record):
    return (record.get("model") == "10T" and str(record.get("installed")) == "102400"
            and record.get("hardware") == "950DT" and record.get("variant") == "wired")


def _key(record):
    return tuple(int(record[field]) for field in ("sequence_length", "local_sequence_length", "su"))


def _strategy(record):
    return int(record["hsdp"]), record["schedule"]


def _balance(record, expected, actual, field):
    if not isclose(expected, actual, rel_tol=2e-9, abs_tol=2e-7):
        raise ValueError(f"10T exposure ledger {record.get('id')} {field}: {expected} != {actual}")


def _audit(record, layered):
    if record["status"] != "feasible":
        if record.get("step_time_s") is not None or record.get("comm_exposed_s") is not None:
            raise ValueError("An infeasible placement has timing metrics")
        return
    service = record["comm_service_s"]
    exposed = record["comm_exposed_s"]
    hidden = record["comm_hidden_s"]
    step = record["step_time_s"]
    _balance(record, service, hidden + exposed, "communications")
    _balance(record, service, sum(record["comm_service_by_collective_s"].values()), "collective service")
    _balance(record, exposed, sum(record["comm_exposed_by_collective_s"].values()), "collective exposure")
    _balance(record, exposed, sum(a["exposed_s"] for a in record["traffic_by_axis"].values()), "axes")
    _balance(record, exposed, record["su_exposed_s"] + record["so_exposed_s"], "fabrics")
    _balance(record, exposed / step, record["comm_exposed_fraction"], "exposure fraction")
    _balance(record, step, record["raw_service_sum_s"] - record["total_overlap_s"], "step")
    transfers = []
    for name, call in record["comm_by_collective"].items():
        access_time = call["so_bytes"] / record["effective_so_Bps"]
        uplink_time = call["cross_group_so_bytes"] / record["cross_group_effective_Bps_per_card"]
        transfers.append(max(access_time, uplink_time))
        independent_service = call["su_bytes"] / record["effective_su_Bps"] + transfers[-1] + call["startup_s"]
        _balance(record, independent_service, record["comm_service_by_collective_s"][name], name)
    _balance(record, sum(transfers), record["so_transfer_s"], "SO serialization")
    if layered:
        _balance(record, record["optimizer_service_s"],
                 record["optimizer_exposed_s"] + record["optimizer_hidden_s"], "optimizer")
        _balance(record, record["gradient_comm_service_s"],
                 record["gradient_comm_exposed_s"] + record["gradient_comm_hidden_s"], "gradients")


def _comparison(row, baseline, matched):
    result = {field: row.get(field) for field in (
        "model", "hardware", "installed", "su", "physical_su", "bucket", "sequence_length",
        "local_sequence_length", "cp", "status", "reason", "blocked_collective", "hsdp", "schedule",
        "step_time_s", "comm_service_s", "comm_hidden_s", "comm_exposed_s", "comm_exposed_fraction",
        "su_exposed_s", "so_exposed_s", "gradient_comm_service_s", "gradient_comm_hidden_s",
        "gradient_comm_exposed_s", "optimizer_service_s", "optimizer_hidden_s", "optimizer_exposed_s",
        "dp_extra_startup_s", "cross_group_so_bytes", "cross_group_effective_Bps_per_card",
        "group_rail_effective_Bps", "global_rail_effective_Bps",
        "group_uplink_share_Bps_per_card", "global_rail_share_Bps_per_card",
        "group_uplink_extra_serialization_s", "upper_rail_extra_serialization_s",
    )}
    result.update({f"baseline_{key}": baseline.get(key) for key in (
        "status", "hsdp", "schedule", "step_time_s", "comm_exposed_s", "comm_exposed_fraction",
    )})
    for current, layered in ((row, True), (baseline, False)):
        _audit(current, layered)
    if row["status"] != "feasible":
        return result
    for axis, values in row["traffic_by_axis"].items():
        result[f"{axis}_exposed_s"] = values["exposed_s"]
    for collective, time_s in row["comm_exposed_by_collective_s"].items():
        result[f"{collective}_exposed_s"] = time_s
    result["dominant_axis"] = max(row["traffic_by_axis"], key=lambda k: row["traffic_by_axis"][k]["exposed_s"])
    result["dominant_axis_share_of_exposure"] = (
        result[result["dominant_axis"] + "_exposed_s"] / row["comm_exposed_s"] if row["comm_exposed_s"] else 0.0
    )
    so_calls = [c for c in row["comm_by_collective"].values() if c["so_bytes"] > 0]
    result["so_collectives"] = len(so_calls)
    group_rate = row.get("group_uplink_share_Bps_per_card", row["cross_group_effective_Bps_per_card"])
    global_rate = row.get("global_rail_share_Bps_per_card")
    group_limited = global_limited = 0
    for call in so_calls:
        access_time = call["so_bytes"] / row["effective_so_Bps"]
        group_time = call["cross_group_so_bytes"] / group_rate
        global_time = call["cross_group_so_bytes"] / global_rate if global_rate else 0.
        if global_time > max(access_time, group_time):
            global_limited += 1
        elif group_time > access_time:
            group_limited += 1
    result["group_uplink_limited_collectives"] = group_limited
    result["global_rail_limited_collectives"] = global_limited
    result["expert_ag_rs_exposed_s"] = result["fsdp_ag_expert_exposed_s"] + result["fsdp_rs_expert_exposed_s"]
    result["expert_ag_rs_share_of_exposure"] = result["expert_ag_rs_exposed_s"] / row["comm_exposed_s"]
    if baseline["status"] == "feasible":
        result["best_exposure_reduction_s"] = baseline["comm_exposed_s"] - row["comm_exposed_s"]
        result["best_step_reduction_s"] = baseline["step_time_s"] - row["step_time_s"]
        result["best_exposure_share_change_pp"] = 100 * (
            row["comm_exposed_fraction"] - baseline["comm_exposed_fraction"]
        )
    if matched is None:
        raise ValueError(f"No synchronous baseline for {_key(row)} / {_strategy(row)}")
    if matched["status"] != "feasible":
        raise ValueError("Matched baseline was infeasible")
    for field in ("step_time_s", "comm_exposed_s", "comm_hidden_s", "comm_service_s",
                  "cross_group_so_bytes", "su_sent_bytes", "so_sent_bytes"):
        result["fixed_baseline_" + field] = float(matched[field])
    for field in ("cross_group_so_bytes", "su_sent_bytes", "so_sent_bytes"):
        _balance(row, row[field], float(matched[field]), f"fixed candidate {field}")
    result["fixed_step_reduction_s"] = float(matched["step_time_s"]) - row["step_time_s"]
    result["fixed_exposure_reduction_s"] = float(matched["comm_exposed_s"]) - row["comm_exposed_s"]
    return result


def _find_domain_tie(row):
    if row["status"] != "feasible" or "recovery" not in row:
        return None
    retained = row["recovery"]["mean_full_batch_equivalent_steps"]
    for peer in row["by_domain"]:
        if peer["status"] == "feasible" and peer["hsdp"] != row["hsdp"]:
            if (peer["recovery"]["mean_full_batch_equivalent_steps"] == retained
                    and isclose(row["effective_mfu"], peer["effective_mfu"], rel_tol=1e-12)):
                return retained
    return None


def _table(columns, rows):
    def cells(values, tag):
        return "".join(f"<{tag}>{escape(str(value))}</{tag}>" for value in values)
    return ('<div class="table-wrap"><table><thead><tr>' + cells(columns, "th") + '</tr></thead><tbody>'
            + "".join("<tr>" + cells(row, "td") + "</tr>" for row in rows) + "</tbody></table></div>")


def _load(row):
    return f'{row["bucket"]} / {int(row["local_sequence_length"]) // 1024} Ki'


def _section(records):
    feasible = [r for r in records if r["status"] == "feasible"]
    comparisons = []
    for r in feasible:
        comparisons.append((_load(r), r["cp"], f'{r["hsdp"]} / {r["schedule"]}',
                            f'{r["fixed_baseline_step_time_s"]:.2f} → {r["step_time_s"]:.2f}',
                            f'{r["fixed_baseline_comm_exposed_s"]:.2f} → {r["comm_exposed_s"]:.2f}',
                            f'{100 * r["comm_exposed_fraction"]:.2f}%',
                            f'{r["fixed_exposure_reduction_s"]:+.3f}'))
    source_rows = [(_load(r), f'{r["su_exposed_s"]:.2f}', f'{r["so_exposed_s"]:.2f}',
                    f'{r["cp_exposed_s"]:.2f}', f'{r["ep_exposed_s"]:.2f}',
                    f'{r["fsdp_exposed_s"]:.2f}', f'{r["dp_exposed_s"]:.2f}',
                    f'{r["fsdp_ag_expert_exposed_s"]:.2f}', f'{r["fsdp_rs_expert_exposed_s"]:.2f}')
                   for r in feasible]
    update_rows = [(_load(r), f'{r["comm_service_s"]:.3f}', f'{r["comm_hidden_s"]:.3f}',
                    f'{r["gradient_comm_service_s"]:.3f}', f'{r["gradient_comm_hidden_s"]:.3f}',
                    f'{r["gradient_comm_exposed_s"]:.3f}', f'{r["optimizer_hidden_s"]:.6f}',
                    f'{r["dp_extra_startup_s"]:.6f}') for r in feasible]
    blocked = [f'{_load(r)}（CP{r["cp"]}）' for r in records if r.get("blocked_collective") == "cp_kv_and_dkv"]
    blocked_note = ""
    if blocked:
        blocked_note = ("<p>" + "、".join(blocked)
                        + " 的连续 CP 组跨越 128 卡 UBL，含不同槽内编号，16 轨 SO 无法完成这类交换。</p>")
    volumes = [r["cross_group_so_bytes"] / 1e9 for r in feasible]
    rates = {r["cross_group_effective_Bps_per_card"] / 1e9 for r in feasible}
    shares = [100 * r["expert_ag_rs_share_of_exposure"] for r in feasible]
    if len(rates) != 1:
        raise ValueError("The focal candidates use different cross-group port rates")
    bottleneck = (
        f'<p>每卡每步跨 group 发送 {min(volumes):.1f}–{max(volumes):.1f} GB。'
        f'每组每轨的上联预算为 {feasible[0]["group_rail_effective_Bps"]/1e9:g} GB/s。'
        + (f'全域单轨入口合计 {feasible[0]["global_rail_effective_Bps"]/1e12:g} TB/s。'
           if feasible[0].get("global_rail_effective_Bps") is not None else '')
        + f'全群均衡跨组时，每卡有效份额为 {rates.pop():g} GB/s。'
        f'三个布置共 {sum(r["so_collectives"] for r in feasible)} 个有 SO 负载的集合通信类别中，'
        f'{sum(r["group_uplink_limited_collectives"] for r in feasible)} 个受组侧上联限速，'
        f'{sum(r["global_rail_limited_collectives"] for r in feasible)} 个受全网上层轨共享容量限速。'
        f'仅专家 FSDP 权重聚合与梯度归约分片就占全部暴露的 {min(shares):.1f}%–{max(shares):.1f}%。</p>')
    milliseconds = "、".join(f'{1000 * r["fixed_exposure_reduction_s"]:.1f}' for r in feasible)
    selected = []
    for r in feasible:
        if (r["hsdp"], r["schedule"]) == (r["baseline_hsdp"], r["baseline_schedule"]):
            continue
        tie = r["layered_domain_tie_steps"]
        tie_note = (f'。逐层回放的两个可行 HSDP 均保留 {tie:g} 个整批等价步，比较分数仅在浮点末位有差异'
                    if tie is not None else '')
        selected.append(f'<li>{_load(r)} 的 HSDP 从 {r["baseline_hsdp"]} 变为 {r["hsdp"]}，'
                        f'调度 {r["baseline_schedule"]} → {r["schedule"]}，'
                        f'健康步时 {r["baseline_step_time_s"]:.3f} → {r["step_time_s"]:.3f} 秒，'
                        f'通信暴露 {r["baseline_comm_exposed_s"]:.3f} → {r["comm_exposed_s"]:.3f} 秒{tie_note}。</li>')
    selected_note = ('<h3>两种更新方式各自搜索 HSDP 与调度</h3><p>原候选排序优先选择故障回放后的有效 MFU。'
                     '健康步时和暴露随入选配置改变。</p><ul>' + ''.join(selected) + '</ul>') if selected else ''
    return ('<section id="exposure-10t"><h2>10T 在 102,400 卡上的通信暴露</h2>'
            '<p>950DT、100 个 group、物理 SU128。SU128 与 SU1024 有线配置的结果一致。表内时间为健康训练秒/步。'
            '暴露通信是未被计算覆盖且占据关键路径的通信时间，占比以完整健康步时为分母。'
            '左右两项使用相同 HSDP 与算子调度，依次为步末集中更新和逐层更新。'
            '正的减少量表示逐层更新后暴露缩短。</p>'
            + _table(("上下文 / 本地长度", "CP", "HSDP / 调度", "步时（前 → 后）", "通信暴露（前 → 后）",
                      "逐层后占步时", "暴露减少（秒）"), comparisons)
            + blocked_note + '<h3>暴露来自哪些链路与集合通信</h3>' + bottleneck
            + '<p>SU 与 SO 可相加得到总暴露，CP、EP、FSDP 与 DP 从并行语义给出同一总量。'
              '专家参数聚合（AG）与梯度归约分片（RS）列是 FSDP 的子项。</p>'
            + _table(("上下文 / 本地长度", "SU", "SO", "CP", "EP", "FSDP", "DP", "其中专家 AG", "其中专家 RS"),
                     source_rows)
            + '<h3>通信与优化器各自掩盖了多少时间</h3>'
            + _table(("上下文 / 本地长度", "全部通信服务", "全部通信掩盖", "梯度通信服务", "梯度通信掩盖",
                      "梯度通信暴露", "Adam 掩盖", "DP 分层新增启动"), update_rows)
            + '<p>梯度通信含 FSDP RS 与 DP/HSDP 同步；梯度通信掩盖已含在全部通信掩盖中。'
              'Adam 掩盖单独核算。'
            + f'固定 HSDP 与调度，三个负载的通信暴露依次净减少 {milliseconds} 毫秒。</p>' + selected_note
            + f'<p><a href="{CSV_NAME}">下载两种名义 SU 的专项明细与同策略基线</a>。</p></section>')


def write_exposure(out, layered_rows, baseline_rows, baseline_candidates=None):
    """Write an audit CSV and return the HTML section for the main report."""
    out = Path(out)
    new = {_key(r): r for r in layered_rows if _focus(r)}
    old = {_key(r): r for r in baseline_rows if _focus(r)}
    if not new or new.keys() != old.keys():
        raise ValueError("The 10T/102400 wired baseline and layerwise cases must match")
    same = {}
    for r in old.values():
        for candidate in [r, *r.get("by_domain", [])]:
            if candidate.get("status") == "feasible":
                same[_key(r), _strategy(candidate)] = candidate
    needed = {(_key(r), _strategy(r)) for r in new.values() if r["status"] == "feasible"} - same.keys()
    def add_missing(candidates):
        for candidate in candidates:
            if _focus(candidate) and candidate.get("status") == "feasible":
                key = _key(candidate), _strategy(candidate)
                if key in needed:
                    same[key] = candidate
    if needed:
        if baseline_candidates is not None:
            add_missing(baseline_candidates)
        elif (out / "baseline/candidates.csv").exists():
            with (out / "baseline/candidates.csv").open(encoding="utf-8-sig", newline="") as stream:
                add_missing(csv.DictReader(stream))
    records = []
    for k, r in sorted(new.items()):
        matched = same.get((k, _strategy(r))) if r["status"] == "feasible" else None
        compared = _comparison(r, old[k], matched)
        compared["layered_domain_tie_steps"] = _find_domain_tie(r)
        records.append(compared)
        if r["su"] == 1024:
            twin_key = (_key(r)[0], _key(r)[1], 128)
            for arm in (new, old):
                twin, nominal = arm[twin_key], arm[k]
                if nominal["status"] != twin["status"]:
                    raise ValueError("Nominal SU pair disagrees on feasibility")
                if nominal["status"] == "feasible":
                    if _strategy(nominal) != _strategy(twin):
                        raise ValueError("Nominal SU pair selected different strategies")
                    _balance(nominal, nominal["comm_exposed_s"], twin["comm_exposed_s"], "physical SU")
    fields = list(dict.fromkeys(key for r in records for key in r))
    with (out / CSV_NAME).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(records)
    return _section([r for r in records if r["su"] == 128])
