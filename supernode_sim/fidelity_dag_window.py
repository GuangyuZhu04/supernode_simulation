"""Project balanced, phase-homogeneous physical collectives into a larger DAG.

An isolated, fully expanded group determines the per-round transport floors.
Only the selected buckets are replaced. Arrival, control submission and live
competition on the outer endpoint and HBM remain owned by the full step.
No observed duration, fixed latency residual or end-to-end multiplier enters.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from math import fsum, isclose

from pydantic import Field

from .config import Spec
from .fidelity_kernels import Label, Nonnegative
from .fidelity_physical import PhysicalPlan
from .fidelity_ports import PortModel


class CollectiveWindow(Spec):
    name: Label
    nodes: list[Nonnegative] = Field(min_length=1)
    fabric: PhysicalPlan


def _probe(outer, window, node, width, amount):
    from .fidelity_dag import Compiler, Graph, Node
    from .fidelity_dag_schedule import DagSchedule

    rec = outer.graph.recipes[node.recipe].model_copy(update={'buckets': [amount]})
    rank = outer.graph.groups[rec.group].index(outer.graph.rank)
    group = list(range(width))
    graph = Graph(
        source=window.fabric.source,
        cards=width,
        rank=rank,
        positions=1,
        groups={rec.group: group},
        recipes={node.recipe: rec},
        nodes=[Node(id=0, op=node.op, phase=node.phase, stream='probe', recipe=node.recipe)],
    )
    schedule = DagSchedule(
        source=window.fabric.source, physical=window.fabric, ranks=dict(mode='full', sync_ops=[node.op])
    )
    # Only the physical communicator is materialized. Retain the hardware
    # of the parent, including its SU latency reference and OUT scope.
    study = outer.est_study.model_copy(update={'cards': [width]})
    c = Compiler(
        study, graph, outer.level, outer.policy, schedule=schedule, ports=PortModel(keep_intervals=False)
    )
    summary, _ = c.run(audit=False)
    by_bucket = defaultdict(list)
    for e in c.rank_events:
        by_bucket[e['bucket']].append(e)
    result = {}
    for bucket, events in by_bucket.items():
        first = events[0]
        count = first['rounds']
        rounds = []
        ranks = []
        for e in events:
            streams = [[] for _ in range(count)]
            for leg in e['legs']:
                streams[leg['stage']].append(leg)
            ranks.append(streams)
        for stage in range(count):
            emitted = [s[stage] for s in ranks]
            if not all(emitted):
                raise ValueError('Idle participants need full physical scheduling')
            amounts = [
                (fsum(t['size'] for t in legs), fsum(t['wire_bytes'] for t in legs)) for legs in emitted
            ]
            size, wire = amounts[0]
            if any(not (isclose(a, size) and isclose(b, wire)) for a, b in amounts):
                raise ValueError('Unequal per-rank window traffic requires full physical scheduling')
            lanes = {leg['lane'] for legs in emitted for leg in legs}
            if len(lanes) != 1:
                raise ValueError('Mixed-domain window stages require full physical scheduling')
            # Elapsed transfer span only. The gaps are handed back separately.
            duration = max(x['end_s'] - x['start_s'] for legs in emitted for x in legs)
            rounds.append((next(iter(lanes)), size, wire, duration, stage, emitted[0][0]['step']))
        if not isclose(
            first['startup_s'] + fsum(first['phase_delays_s']) + fsum(x[3] for x in rounds),
            first['end_s'] - first['start_s'],
            rel_tol=1e-8,
            abs_tol=1e-12,
        ):
            raise ArithmeticError('Physical window phase accounting mismatch')
        result[bucket] = dict(
            algorithm=first['algorithm'],
            rounds=count,
            startup_s=first['startup_s'],
            phase_delays_s=first['phase_delays_s'],
            segments=rounds,
            isolated_transport_s=first['end_s'] - first['start_s'],
        )
    info = summary['physical']
    transfers = info['rank_work']
    ref = transfers[str(rank)]
    if any(
        not isclose(v[k], ref[k], rel_tol=1e-9, abs_tol=1e-6)
        for v in transfers.values()
        for k in ('tx_bytes', 'rx_bytes', 'SU', 'SO')
    ):
        raise ValueError('Unequal physical traffic requires full expansion')
    return info, result.get(0), ref


def apply_windows(compiler, config, jobs, first, last):
    if not compiler.ports or not compiler.ports.staged or compiler.ports.isolate != 'none':
        raise ValueError('Collective windows need staged, shared directed ports')
    selected = set()
    names = set()
    nodes = {n.id: n for n in compiler.graph.nodes}
    report = []
    emitted = sum(len(j['legs']) for j in jobs)
    for w in config:
        if w.name in names:
            raise ValueError('Repeated physical window name')
        names.add(w.name)
        loads = Counter()
        cache = {}
        group = None
        for node_id in w.nodes:
            if node_id not in nodes or node_id in selected:
                raise ValueError('Unknown or overlapping physical window node')
            selected.add(node_id)
            n = nodes[node_id]
            rec = compiler.graph.recipes[n.recipe]
            if getattr(rec, 'kind', None) not in ('reducescatter', 'allgather', 'allreduce') or rec.fused:
                raise ValueError('Use full physical mode for asymmetric or non-sharded windows')
            if group and group != rec.group:
                raise ValueError('One physical window must use one communicator family')
            group = rec.group
            members = compiler.graph.groups[group]
            if len(members) != len(w.fabric.placement):
                raise ValueError('Window placement must use local group indices')
            mesh = compiler.schedule.ranks
            if mesh and n.op not in mesh.sync_ops and node_id not in mesh.sync_nodes:
                raise ValueError('Window requires a synchronized outer call')
            if compiler.rank_layout and any(
                group in keys for keys in compiler.rank_layout.different.values()
            ):
                raise ValueError('Use full expansion for unequal rank-local route geometry')
            # Distinct bucket sizes are priced once. In particular, a visual
            # gradient sequence need not materialize 24 identical rank graphs.
            for job in jobs[first[node_id] : last[node_id] + 1]:
                amount = rec.buckets[job['bucket']]
                token = (n.op, rec.kind, rec.algorithm, amount)
                if token not in cache:
                    cache[token] = _probe(compiler, w, n, len(members), amount)
                info, profile, endpoint = cache[token]
                loads.update(info['resource_bounds_s'])
                if profile:
                    steps = profile['segments']
                else:
                    # L0 accounts for the actual physical byte split. It has no
                    # phase service, wait or co-scheduling.
                    steps = [
                        (
                            lane,
                            endpoint[lane],
                            endpoint[lane],
                            endpoint[lane] / compiler.bandwidth[lane],
                            0,
                            rec.kind,
                        )
                        for lane in ('SU', 'SO')
                        if endpoint[lane]
                    ]
                route = compiler.fabric.classify(job)
                if route.tx or route.rx:
                    raise ValueError('Do not combine virtual lane masks and physical windows')
                updated = [compiler.fabric._leg(job, route, *step) for step in steps]
                emitted += len(updated) - len(job['legs'])
                if emitted > compiler.ports.max_legs:
                    raise ValueError('Window expansion exceeds max_legs')
                if not isclose(fsum(x['size'] for x in updated), amount):
                    raise ArithmeticError('A window changed the original endpoint payload')
                for lane in ('SU', 'SO'):
                    previous = fsum(x['size'] for x in job['legs'] if x['lane'] == lane)
                    current = fsum(x['size'] for x in updated if x['lane'] == lane)
                    if not isclose(current, endpoint[lane], abs_tol=1e-6):
                        raise ArithmeticError('Physical domain payload disagrees with projected traffic')
                    compiler.ledger[lane] += current - previous
                job.update(legs=updated, window=w.name)
                if profile:
                    job.update({k: v for k, v in profile.items() if k != 'segments'})
                report.append(
                    dict(
                        name=w.name,
                        node=node_id,
                        bucket=job['bucket'],
                        group=group,
                        op=n.op,
                        participants=len(members),
                        payload_bytes=amount,
                        su_sent_bytes=endpoint['SU'],
                        so_sent_bytes=endpoint['SO'],
                        algorithm=job['algorithm'] if profile else 'bound',
                        rounds=job['rounds'] if profile else 0,
                        isolated_transport_s=job.get('isolated_transport_s'),
                        cross_host_bytes_per_call=info['cross_host_bytes'],
                        cross_rack_bytes_per_call=info['cross_rack_bytes'],
                        cross_plane_bytes_per_call=info['cross_plane_bytes'],
                    )
                )
        # The isolated group is shared only inside each call. For a sequence
        # with concurrent calls, avoid inferring additional shared capacity.
        if len({nodes[i].stream for i in w.nodes}) == 1:
            compiler.bounds['window:' + w.name] = max(loads.values())
    return report
