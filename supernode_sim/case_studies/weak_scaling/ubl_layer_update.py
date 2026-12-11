"""Phase-constrained UBL step timing with optional one-layer-lag gradient updates.

The reference assumes homogeneous layers and one checkpoint replay. Its 8P
model FLOPs decompose into forward/replay/backward in a 2P/2P/4P ratio.
Both policies reserve activation and prefetch work in the pass where it runs.
The layerwise policy overlaps a ready layer's gradient synchronization and
Adam with the following layer's backward compute, using one pending gradient.
"""
from math import isclose

from .inputs import Hardware, Model, Schedule


def _layer_buckets(traffic, layers):
    """FSDP is already layer-bucketed. Split each replica sync, keeping its bytes."""
    rows = {name: dict(entry) for name, entry in traffic.items()}
    extra_startup = 0.
    for name, entry in rows.items():
        if name.startswith("dp_"):
            extra_startup += (layers - 1) * entry["startup_s"]
            entry["calls"] *= layers
            for key in ("startup_s", "so_startup_s", "su_startup_s"):
                entry[key] *= layers
    return rows, extra_startup


def _phase_plan(services, resources, layers, tiles, chunks, qos, prefetch):
    """Per-layer compute and communications, including the origin of each prefetched gather."""
    model = sum(op["service_s"] for name, op in resources.items() if name != "adam")
    gather = sum(v for k, v in services.items() if k.startswith("fsdp_ag_")) / (2 * layers)
    phases = {}
    for name, fraction, cp_fraction in (("forward", .25, .25), ("replay", .25, .25), ("backward", .5, .5)):
        compute = fraction * model / layers
        cp = cp_fraction * services["cp_kv_and_dkv"] / layers
        ep = services["ep_dispatch_combine"] / (3 * layers)
        cp_credit = qos * (1 - 1 / tiles) * min(cp, fraction * resources["causal_attention"]["service_s"] / layers)
        ep_credit = qos * (1 - 1 / chunks) * min(ep, fraction * resources["routed_experts"]["service_s"] / layers)
        phases[name] = dict(compute=compute, activation=cp + ep, cp_credit=cp_credit, ep_credit=ep_credit,
                            activation_wait=cp + ep - cp_credit - ep_credit, free=compute - cp_credit - ep_credit)
    forward, replay, backward = phases.values()
    # First layer of each sweep pays the full gather. The next backward layer's
    # replay gather may use the current layer's replay and backward compute,
    # in that order, provided capacity remains after its activation collectives.
    budget = qos * gather if prefetch else 0.
    fg = min(budget, qos * forward["free"])
    rg = min(budget, qos * replay["free"])
    bg = min(budget - rg, qos * backward["free"])
    pass_ledger = {}
    for name, phase, current_gather, next_prefetch, borrowed in (
        ("forward", forward, gather, fg, fg),
        ("replay", replay, gather, rg, rg + bg),
        ("backward", backward, 0., bg, 0.),
    ):
        compute = layers * phase["compute"]
        issued = layers * (phase["activation"] + current_gather) + (layers - 1) * (next_prefetch - borrowed)
        hidden = layers * (phase["cp_credit"] + phase["ep_credit"]) + (layers - 1) * next_prefetch
        pass_ledger[name] = dict(compute_s=compute, foreground_service_s=issued, foreground_hidden_s=hidden,
                                 duration_s=compute + issued - hidden,
                                 successor_ag_prefetched_s=(layers - 1) * next_prefetch)
    activation_credits = {"cp": layers * sum(p["cp_credit"] for p in phases.values()),
                          "ep": layers * sum(p["ep_credit"] for p in phases.values())}
    return phases, pass_ledger, activation_credits, gather, (fg, rg, bg)


def _reserved_intervals(compute_intervals, network_free_at, needed):
    """Place already-credited foreground network work in real, disjoint compute windows."""
    reserved = []
    for start, end in compute_intervals:
        start = max(start, network_free_at)
        if start < end and needed > 0:
            amount = min(needed, end - start)
            reserved.append([start, start + amount])
            needed -= amount
    if needed > 1e-9:
        raise ArithmeticError("Backward foreground communication does not fit its reserved window")
    return reserved


def _schedule_updates(phases, ledger, gather, prefetches, resources, layers, qos, grad, host, trace):
    """Carry a ready gradient through sync, optional host I/O and Adam while its successor runs."""
    _, replay, backward = phases.values()
    _, rg, bg = prefetches
    bwd = backward["compute"]
    model_time = sum(op["service_s"] for name, op in resources.items() if name != "adam")
    model_compute_tail = sum(op["compute_only_s"] for name, op in resources.items() if name != "adam") / model_time
    model_hbm_tail = sum(op["hbm_only_s"] for name, op in resources.items() if name != "adam") / model_time
    adam = resources["adam"]
    update = adam["service_s"] / layers
    # KV/dispatch prerequisites and dKV/combine completions bracket the backward
    # compute. Each symmetric pair owns half of the exposed activation service.
    before = after = backward["activation_wait"] / 2
    prep = replay["compute"] + replay["activation_wait"] + gather
    start = ledger["forward"]["duration_s"] + prep + before
    intervals = [[start, start + bwd]]
    network_free_at = start
    ready = start + bwd + after
    records, credits = [], []
    for layer in reversed(range(layers)):
        successor = layer > 0
        # A warm replay gather has already borrowed rg + bg seconds from the
        # preceding layer. The last backward kernel needs no following gather.
        sync_start = ready + (prep - rg - bg + before if successor else 0.)
        sync_end = sync_start + grad
        adam_start = sync_end + .5 * host
        adam_end = adam_start + update
        drained = adam_end + .5 * host
        next_bg = bg if layer > 1 else 0.
        free = max(0., backward["free"] - next_bg)
        grad_credit = qos * min(grad, free) if successor else 0.
        # The gradient must finish before Adam can use complementary FP/HBM
        # tails. Only the still outstanding portion of the successor is eligible.
        remaining = bwd - grad_credit if successor else 0.
        adam_credit = qos * (min(adam["hbm_only_s"] / layers, remaining * model_compute_tail)
                             + min(adam["compute_only_s"] / layers, remaining * model_hbm_tail))
        credits.append((grad_credit, adam_credit))
        if trace:
            reserve = backward["cp_credit"] + backward["ep_credit"] + (bg if successor else 0.)
            records.append(dict(layer=layer, backward_start_s=intervals[0][0],
                                backward_compute_intervals_s=intervals, gradient_ready_s=ready,
                                backward_foreground_network_intervals_s=_reserved_intervals(intervals, network_free_at, reserve),
                                sync_start_s=sync_start, sync_end_s=sync_end, adam_start_s=adam_start,
                                update_done_s=adam_end, update_drained_s=drained,
                                gradient_comm_hidden_s=grad_credit, optimizer_hidden_s=adam_credit,
                                successor_backward_start_s=None))
        if successor:
            end = drained + max(0., remaining - adam_credit)
            intervals = [[a, b] for a, b in ((sync_start, sync_start + grad_credit),
                                              (adam_end - adam_credit, adam_end), (drained, end)) if b > a]
            if trace:
                records[-1]["successor_backward_start_s"] = intervals[0][0]
            ready = end + after
            network_free_at = sync_end
    return credits, records, drained


def _layer_schedule(times, rows, resources, layers, qos, su_rate, host_time, tiles, chunks, prefetch,
                    *, layerwise, trace):
    services = times["comm_service_by_collective_s"]
    gradients = [key for key in rows if key.startswith(("fsdp_rs_", "dp_"))]
    gradient_service = sum(services[key] for key in gradients)
    phases, ledger, activations, gather, prefetches = _phase_plan(services, resources, layers, tiles, chunks,
                                                                 qos, prefetch)
    credits, records = [], []
    if layerwise:
        credits, records, drained = _schedule_updates(phases, ledger, gather, prefetches, resources, layers, qos,
                                                       gradient_service / layers, host_time / layers, trace)
    grad_hidden = sum(g for g, a in credits)
    adam_hidden = sum(a for g, a in credits)
    ag_hidden = (layers - 1) * sum(prefetches)
    total_ag = 2 * layers * gather
    concealed = {key: 0. for key in rows}
    for key in services:
        if key.startswith("fsdp_ag_") and total_ag:
            concealed[key] = ag_hidden * services[key] / total_ag
    concealed["cp_kv_and_dkv"] = activations["cp"]
    concealed["ep_dispatch_combine"] = activations["ep"]
    su_work = {key: row["su_bytes"] / su_rate + row["su_startup_s"] for key, row in rows.items()}
    # Inherit proportional fabric attribution for the existing overlaps. New
    # gradient overlap covers the actual SU-then-SO prefix of the bucket.
    su_hidden = sum(concealed[k] * su_work[k] / v for k, v in services.items() if v)
    for grad_credit, _ in credits:
        remaining = grad_credit
        for key in gradients:
            hidden = min(services[key] / layers, remaining)
            concealed[key] += hidden
            su_hidden += min(su_work[key] / layers, hidden)
            remaining = max(0., remaining - hidden)

    overlap = {axis: sum(v for k, v in concealed.items() if k.startswith(axis + "_"))
               for axis in times["traffic_by_axis"]}
    exposed_ops = {k: max(0., v - concealed[k]) for k, v in services.items()}
    for axis, row in times["traffic_by_axis"].items():
        row["exposed_s"] = sum(v for k, v in exposed_ops.items() if k.startswith(axis + "_"))
    exposed = sum(exposed_ops.values())
    hidden = sum(overlap.values())
    su_exposed = times["su_service_s"] - su_hidden
    so_exposed = times["so_service_s"] - (hidden - su_hidden)
    optimizer = resources["adam"]["service_s"]
    step = times["compute_service_s"] + host_time + exposed - adam_hidden
    times.update(step_time_s=step, comm_exposed_s=exposed, comm_hidden_s=hidden, overlap_s=overlap,
                 comm_exposed_by_collective_s=exposed_ops, comm_exposed_fraction=exposed / step,
                 comm_service_over_step=times["comm_service_s"] / step, su_exposed_s=su_exposed,
                 so_exposed_s=so_exposed, su_exposed_fraction=su_exposed / step, so_exposed_fraction=so_exposed / step,
                 gradient_comm_service_s=gradient_service, gradient_comm_hidden_s=grad_hidden,
                 gradient_comm_exposed_s=gradient_service - grad_hidden, optimizer_service_s=optimizer,
                 optimizer_hidden_s=adam_hidden, optimizer_exposed_s=optimizer - adam_hidden,
                 gradient_bucket_count=layers if layerwise else 1, phase_schedule=ledger,
                 backward_free_network_window_s_per_layer=phases["backward"]["free"] - prefetches[2])
    if layerwise and trace:
        if not isclose(drained, step, rel_tol=1e-11, abs_tol=1e-9):
            raise ArithmeticError("Layer timeline does not close at step completion")
        times["layer_update_trace"] = records
    return times


def evaluate_layerwise(reference_evaluate, timing, model, hardware, assumptions, schedule, work, *, layerwise=True, **kwargs):
    """Reuse physical admission, operators and traffic of the archived UBL evaluator."""
    result = reference_evaluate(model, hardware, assumptions, schedule, work, **kwargs)
    result["update_policy"] = "layerwise" if layerwise else "phase_consistent_step_end"
    if result["status"] != "feasible":
        return result
    model = Model.model_validate(model)
    hardware = Hardware.model_validate(hardware)
    schedule = Schedule.model_validate(schedule)
    layers = model.layers
    rows, extra = (_layer_buckets(result["comm_by_collective"], layers) if layerwise else
                   (result["comm_by_collective"], 0.))
    su_rate = result["effective_su_Bps"]
    host_time = result["ddr_transfer_s"]
    tiles = min(schedule.attention_tiles, work["local_sequence_length"])
    chunks = min(schedule.moe_chunks, max(1, int(work["processed_tokens"] / result["cards"])))
    qos = schedule.overlap_efficiency if result["allow_comm_overlap"] else 0.

    def run(retained, *, trace):
        base = timing(rows, result["operator_service_s"], schedule, layers, tiles, chunks, su_rate,
                      result["effective_so_Bps"] * retained, host_time, result["inter_module_fraction"],
                      result["allow_comm_overlap"])
        return _layer_schedule(base, rows, result["operator_resources"], layers, qos, su_rate, host_time,
                               tiles, chunks, schedule.prefetch_layers, layerwise=layerwise, trace=trace)

    times = run(1., trace=True)
    degraded = run(result["impaired_so_fraction"], trace=False)
    step = times["step_time_s"]
    hidden = times["optimizer_hidden_s"]
    result.update(times, comm_by_collective=rows, dp_extra_startup_s=extra,
                  degraded_step_time_s=degraded["step_time_s"],
                  # Moving an HBM-only tail into a compute-only window replaces
                  # the two exclusive intervals by a single joint interval.
                  compute_only_s=result["compute_only_s"]-hidden, hbm_only_s=result["hbm_only_s"]-hidden,
                  compute_hbm_overlap_s=result["compute_hbm_overlap_s"]+hidden,
                  raw_service_sum_s=result["compute_raw_s"]+result["hbm_raw_s"]+times["comm_service_s"]+host_time,
                  total_overlap_s=result["compute_hbm_overlap_s"]+hidden+times["comm_hidden_s"],
                  mfu=result["useful_flops_per_rank"]/(hardware.fp8_flops*step),
                  per_card_tokens_s=work["effective_tokens"]/result["cards"]/step,
                  throughput_tokens_s=work["effective_tokens"]/step)
    repeatable = (times["compute_service_s"] - times["optimizer_service_s"]
                  + sum(times["traffic_by_axis"][k]["exposed_s"] for k in ("cp", "ep")))
    result["redistributable_step_fraction"] = repeatable / step
    return result
