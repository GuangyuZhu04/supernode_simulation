"""Isolate shared uplinks for one Issue 6 vision gradient bucket.

The host count, device count, cabinet count and plane count come from the
report. All placements, bandwidth budgets, algorithms and simultaneous starts
are assumptions. Only the graph and resource inputs are read, never step times.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_schedule import DagSchedule
from supernode_sim.fidelity_ports import PortModel
from supernode_sim.training_fidelity import FidelityStudy, load_fidelity_study

BASE = ROOT / "outputs/pangu-accuracy-v2/issue6/panels-replay/L4"
DEST = ROOT / "outputs/pangu-schedule-v3/racks"
OP = "vision_grad_ar"
RACK_HOSTS = (4, 4, 4, 4, 5, 5, 6)
LAYOUTS = ("contiguous", "interleaved")
ALGORITHMS = ("ring", "recursive", "hierarchical")
GROUP_COUNTS = (1, 2, 4, 8)


def save_json(path, doc):
    path.write_bytes(
        json.dumps(
            doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    )


def placement(layout, groups):
    """Use the first g local devices on each of the same 32 physical hosts."""
    if layout not in LAYOUTS or groups not in GROUP_COUNTS:
        raise ValueError("Unknown seven-rack scenario")
    rack_ids = [r for r, count in enumerate(RACK_HOSTS) for _ in range(count)]
    rows = []
    for h in range(32):
        slot = h if layout == "contiguous" else h // 2 + 16 * (h % 2)
        for local in range(groups):
            rows.append(
                dict(
                    rank=h * groups + local,
                    host=f"h{h}",
                    rack=f"r{rack_ids[slot]}",
                    plane=f"p{slot // 16}",
                    su=f"su{slot // 8}",
                )
            )
    return rows


def scenario(study, recipe, layout, groups, algorithm):
    """A view of the active devices, preserving the per-host uplink at every width."""
    if (
        algorithm not in ALGORITHMS
        or recipe.kind != "allreduce"
        or recipe.group != "visual_dp"
    ):
        raise ValueError("Expected the vision DP AllReduce")
    if not all(x == recipe.buckets[0] for x in recipe.buckets):
        raise ValueError("Choose a specific bucket when payloads differ")
    active = groups * 32
    peers = [[h * groups + local for h in range(32)] for local in range(groups)]
    # Cards not participating in this probe have no events. Renumber the active
    # subset densely so that the normal CLI can replay the reduced graphs.
    doc = study.model_dump()
    doc.update(cards=[active], su_size=groups * 8, fsdp=active)
    doc["hardware"]["su_rtt_us"][groups * 8] = study.hardware.su_rtt_us[study.su_size]
    resolved = FidelityStudy.model_validate(doc)
    source = dict(
        status="assumed",
        description=(
            "Issue 6 vision DP32. Single equal-sized gradient bucket. Synchronized release. "
            "32 hosts and 7 racks in 2 planes. Placement, domains, rates and algorithm are hypotheses."
        ),
        uri="https://github.com/GuangyuZhu04/supernode_simulation/issues/6",
    )
    graph = Graph(
        source=source,
        cards=active,
        rank=0,
        positions=1,
        groups={"visual_dp": peers[0]},
        recipes={OP: recipe.model_copy(update={"buckets": recipe.buckets[:1]})},
        nodes=[dict(id=0, op=OP, recipe=OP, stream="grad", phase="vision_backward")],
    )
    policy = {"algorithm": algorithm}
    if algorithm == "hierarchical":
        # Unequal rack populations cannot form equal-radix shards. The two
        # planes can. Physical rack and host ports remain shared in each leg.
        policy["levels"] = ["plane"]
    plan = DagSchedule(
        source=source,
        ranks=dict(mode="full", sync_ops=[OP], communicators={"visual_dp": peers}),
        physical=dict(
            source=source,
            placement=placement(layout, groups),
            endpoint_Bps=160e9,
            host_Bps=320e9,
            rack_Bps=1.28e12,
            plane_Bps=1.28e12,
            collectives={OP: policy},
        ),
    )
    ports = PortModel(keep_intervals=False)
    return resolved, graph, plan, ports


def measure(study, recipe, layout, groups, algorithm, folder=None):
    s, graph, plan, ports = scenario(study, recipe, layout, groups, algorithm)
    compiler = Compiler(s, graph, 4, Mechanisms.detailed(), schedule=plan, ports=ports)
    result, _ = compiler.run(audit=True)
    data, audit = result["physical"], result["port_summary"]
    payload = graph.cards * recipe.buckets[0]
    if (
        len(compiler.rank_events) != graph.cards
        or data["collectives"] != groups
        or result["mgraph_max_error_s"] > 1e-10
        or result["port_scope"] != "all_physical_ranks"
    ):
        raise ArithmeticError("Incomplete physical replay")
    for amount in (
        data["payload_bytes"],
        data["hbm_bytes"] / 2,
        data["cross_host_bytes"],
        audit["integrated_payload_bytes"],
        audit["payload_bytes"],
        fsum(r["rx_bytes"] for r in data["rank_work"].values()),
    ):
        if not isclose(amount, payload, rel_tol=1e-10):
            raise ArithmeticError("Incorrect all-group payload")
    bounds = data["resource_bounds_s"]
    by_level = Counter()
    for key, duration in bounds.items():
        segment = key.split(".")[1]
        by_level[segment] = max(by_level[segment], duration)
    elapsed = result["global_step_s"]
    if not (
        0 < max(bounds.values()) <= elapsed + 1e-12
        and 0 <= data["cross_plane_bytes"] <= data["cross_rack_bytes"] <= payload
    ):
        raise ArithmeticError("Invalid physical bound or hierarchy")
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
        for name, model in [
            ("study", s),
            ("graph", graph),
            ("schedule", plan),
            ("ports", ports),
        ]:
            save_json(
                folder / (name + ".json"),
                model.model_dump(mode="json", exclude_none=True),
            )
        save_json(folder / "summary.json", result)
    return dict(
        layout=layout,
        algorithm=algorithm,
        groups=groups,
        ranks=graph.cards,
        rounds=data["max_stages"],
        per_rank_bytes=recipe.buckets[0],
        payload_bytes=payload,
        wire_bytes=data["wire_bytes"],
        cross_rack_bytes=data["cross_rack_bytes"],
        cross_plane_bytes=data["cross_plane_bytes"],
        cross_plane_pct=100 * data["cross_plane_bytes"] / payload,
        global_us=elapsed * 1e6,
        first_finish_us=min(x["step_s"] for x in result["rank_activity"]) * 1e6,
        endpoint_bound_us=by_level["endpoint"] * 1e6,
        host_bound_us=by_level["host"] * 1e6,
        rack_bound_us=by_level["rack"] * 1e6,
        plane_bound_us=by_level["plane"] * 1e6,
        integral_error_bytes=audit["max_integral_error_bytes"],
        clock_error_ns=result["mgraph_max_error_s"] * 1e9,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=BASE)
    p.add_argument("-o", "--output", type=Path, default=DEST)
    args = p.parse_args(argv)
    study = load_fidelity_study(args.inputs / "study.json", targets_only=True)
    graph = Graph.model_validate_json(
        gzip.decompress((args.inputs / "graph.json.gz").read_bytes())
    )
    if graph.cards != 256 or graph.groups["visual_dp"] != list(range(0, 256, 8)):
        raise ValueError("The original vision group has changed")
    (node,) = [n for n in graph.nodes if n.op == OP]
    recipe = graph.recipes[node.recipe]
    if len(recipe.buckets) != 24:
        raise ValueError("Expected 24 vision gradient buckets")
    rows = []
    for layout in LAYOUTS:
        for algorithm in ALGORITHMS:
            for groups in GROUP_COUNTS:
                name = f"{layout}-{algorithm}-{groups}"
                row = measure(
                    study, recipe, layout, groups, algorithm, args.output / name
                )
                if groups == 1:
                    isolated = row["global_us"]
                row["relative_to_one"] = row["global_us"] / isolated
                rows.append(row)
                print(
                    name,
                    round(row["global_us"], 3),
                    "us",
                    round(row["cross_plane_pct"], 3),
                    "%",
                    flush=True,
                )
    save_json(args.output / "comparison.json", rows)
    with (args.output / "comparison.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = dict(
        evidence="https://github.com/GuangyuZhu04/supernode_simulation/issues/6",
        observed=dict(cards=256, hosts=32, racks=7, planes=2),
        assumed=dict(
            hosts_by_rack=RACK_HOSTS,
            hosts_per_su=8,
            hosts_per_plane=16,
            logical_rank="8 * h + local",
            active_rank="groups * h + local",
            aligned_starts=True,
            control_and_host_submission=False,
        ),
        inputs={
            k: sha256((args.inputs / k).read_bytes()).hexdigest()
            for k in ["study.json", "graph.json.gz"]
        },
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        files={
            p.relative_to(args.output).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in [
                args.output / "comparison.csv",
                args.output / "comparison.json",
                *sorted(args.output.glob("*-*-*/*.json")),
            ]
        },
    )
    save_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
