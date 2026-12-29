"""Layer-ready vision gradients and physical windows for the matched CP4 DAG.

The topology is the regular host/rack scenario from the V3 study. Membership
comes from the untimed graph. The recursive schedule is an assumption, not a
measurement of the installed HCCL algorithm. No observation clocks are inputs.
"""

from __future__ import annotations

from math import fsum, isclose

from scripts.pangu_schedule_cases import visual_hooks
from supernode_sim.fidelity_ascend import resolve_rates
from supernode_sim.fidelity_kernels import WIDTH


_VISION = "视觉梯度 AR"
_AG = "稠密 AG"
_RS = "稠密 RS"
_HOST_SIZE = 8


def _fabric(study, op, members, mesh, group):
    """Resolve one communicator in local-index order, retaining physical locality."""
    width = len(members)
    su = study.su_size
    if (
        width & (width - 1)
        or su & (su - 1)
        or width < _HOST_SIZE
        or su < _HOST_SIZE
        or members != list(range(width))
    ):
        raise ValueError("Expected natural rank order and complete binary host groups")
    # For a contiguous, aligned primary group the default XOR placement
    # produces identical team-local fabrics. Reject other explicit layouts.
    for team in mesh.get("communicators", {}).get(group, []):
        if not team or team[0] % width or team != list(range(team[0], team[0] + width)):
            raise ValueError("Explicit communicators must preserve the aligned primary rank order")
    hw, eff, _ = resolve_rates(study)
    endpoint = hw.su_Bps * eff.su_efficiency
    if width > su and not isclose(endpoint, hw.so_Bps * eff.so_efficiency):
        raise ValueError("This physical window assumes identical effective SU and SO rates")
    # V3 assumes one 8-card host, one rack per SU, two racks per plane.
    # Host and rack aggregation are respectively 2 and 8 endpoint rates.
    # Shared uplinks constrain the same bytes, they are not serial delays.
    return dict(
        source=dict(
            status="assumed",
            description="Contiguous 8-card hosts, one SU per rack, two racks per plane. "
            "Recursive halving/doubling in communicator order, V3 regular uplink scenario.",
        ),
        placement=[
            dict(
                rank=i,
                host=f"h{r // _HOST_SIZE}",
                rack=f"r{r // su}",
                plane=f"p{r // (2 * su)}",
                su=f"su{r // su}",
            )
            for i, r in enumerate(members)
        ],
        endpoint_Bps=endpoint,
        host_Bps=2 * endpoint,
        rack_Bps=8 * endpoint,
        plane_Bps=8 * endpoint,
        collectives={op: dict(algorithm="recursive")},
    )


def apply_external(study, graph, ports, plan, *, vocabulary=True):
    """Mutate the matched graph and plain schedule before compiler construction.

    Select every layer-external vocabulary weight gather and gradient scatter,
    including those overlapping compute. The balanced-window mechanism replaces
    the original transport only. Both its physical service and the outer live
    contention constrain progress on each round, with just one HBM byte ledger.
    """
    if not ports.staged or ports.isolate != "none" or plan.get("windows") or plan.get("physical"):
        raise ValueError("Use the shared staged port baseline without pre-existing physical windows")
    mesh = plan.get("ranks")
    if not mesh or mesh["mode"] != "adaptive" or graph.rank != 0 or len(study.models) != 1:
        raise ValueError("Expected one matched model, adaptive rank classes and rank 0")
    if (plan.get("host") or {}).get("order"):
        raise ValueError("Layer expansion requires host submission in graph order")
    model, = study.models.values()
    roles = {_VISION: ("visual_gradients", "allreduce", None)}
    if vocabulary:
        roles[_AG] = ("vocab_weights", "allgather", study.operator_model.weight_dtype)
        roles[_RS] = ("vocab_gradients", "reducescatter", study.operator_model.gradient_dtype)
    windows = []
    metadata = {}
    for op, (name, kind, dtype) in roles.items():
        route = ports.routes.get(op)
        if route and (route.tx or route.rx):
            raise ValueError("Masked virtual lanes cannot be mapped onto a physical window")
        nodes = [n for n in graph.nodes if n.op == op and n.layer == -1]
        if not nodes or (op == _VISION and len(nodes) != 1):
            raise ValueError(f"Unexpected layer-external nodes for {op}")
        recipes = [graph.recipes[n.recipe] for n in nodes]
        group = recipes[0].group
        if any(r.group != group or r.kind != kind or r.fused for r in recipes):
            raise ValueError(f"Incompatible transfer family for {op}")
        members = graph.groups[group]
        width = len(members)
        if op == _VISION:
            if width != graph.cards:
                raise ValueError("The matched visual gradient group must cover all cards")
        else:
            # Inputs carry the per-rank sent bytes, not the full vocabulary.
            expected = model.vocab * model.hidden * WIDTH[dtype] * (width - 1) / width
            if any(len(r.buckets) != 1 or not isclose(r.buckets[0], expected) for r in recipes):
                raise ValueError(f"Unrecognized layer-external vocabulary transfer for {op}")
        windows.append(
            dict(
                name=name,
                nodes=[n.id for n in nodes],
                fabric=_fabric(study, op, members, mesh, group),
            )
        )
        metadata[name] = dict(
            group=group,
            participants=width,
            buckets=sum(len(r.buckets) for r in recipes),
            per_rank_bytes=fsum(b for r in recipes for b in r.buckets),
        )
    if vocabulary and graph.groups[metadata["vocab_weights"]["group"]] != graph.groups[metadata["vocab_gradients"]["group"]]:
        raise ValueError("Vocabulary AG and RS groups must have the same ordered membership")
    visual_hooks(graph, False)
    windows[0]["nodes"] = [n.id for n in graph.nodes if n.op == _VISION]
    plan["windows"] = windows
    # Leave all ordinary transformer layer collectives and asymmetric
    # broadcasts on their original policies. Synchronize window nodes only.
    sync = mesh.setdefault("sync_nodes", [])
    for op, w in zip(roles, windows, strict=True):
        if op not in mesh["sync_ops"]:
            sync.extend(i for i in w["nodes"] if i not in sync)
    return metadata
