"""Rank classes for untimed graphs. Compression preserves each synchronized peer set.

A representative has its own compute and endpoint resources. A physical fabric
requires full expansion: multiplicities cannot preserve independent queue states.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import fsum
from typing import Literal

from pydantic import Field, model_validator

from .config import Spec
from .fidelity_kernels import Count, Label, Nonnegative


class RankVariant(Spec):
    rank: Nonnegative
    replace: dict[Label, Label] = Field(default_factory=dict)
    # Explicit node selection distinguishes uses of one recipe in several layers.
    by_node: dict[Nonnegative, Label] = Field(default_factory=dict)

    @model_validator(mode='before')
    @classmethod
    def json_keys(cls, doc):
        if isinstance(doc, dict) and isinstance(doc.get('by_node'), dict):
            keys = doc['by_node']
            normalized = {
                (int(k) if isinstance(k, str) and k.isascii() and k.isdecimal() else k): v
                for k, v in keys.items()
            }
            if len(normalized) != len(keys):
                raise ValueError('Duplicate rank-local node ID')
            return dict(doc, by_node=normalized)
        return doc

    @model_validator(mode='after')
    def has_change(self):
        if not self.replace and not self.by_node:
            raise ValueError('Provide at least one structural rank change')
        return self


class RankMesh(Spec):
    mode: Literal['mask', 'adaptive', 'full'] = 'mask'
    mask: Count | None = None
    sync_ops: list[Label] = Field(default_factory=list)
    sync_nodes: list[Nonnegative] = Field(default_factory=list)
    variants: list[RankVariant] = Field(default_factory=list)
    # One ordered partition per logical communicator type. The primary group
    # must match Graph.groups, including the order used by transfer recipes.
    communicators: dict[Label, list[list[Nonnegative]]] = Field(default_factory=dict)
    class_keys: list[Label] | None = None
    max_events: Count = 250_000
    max_legs: Count = 4_000_000
    max_partition_ranks: Count = 1_000_000

    @model_validator(mode='after')
    def mode_fields(self):
        if self.mode == 'mask':
            if not (self.sync_ops or self.sync_nodes) or self.mask is None:
                raise ValueError('Legacy mask mode requires mask and sync_ops')
            if self.communicators or self.class_keys is not None:
                raise ValueError('Explicit layouts require adaptive or full mode')
        elif self.mask is not None:
            raise ValueError('Do not combine a manual mask with adaptive or full mode')
        if len(set(self.sync_ops)) != len(self.sync_ops):
            raise ValueError('Duplicate synchronization operation')
        if len(set(self.sync_nodes)) != len(self.sync_nodes):
            raise ValueError('Duplicate synchronization node')
        return self


@dataclass
class Layout:
    representatives: list[int]
    multiplicity: dict[int, int]
    members: dict[int, dict[str, list[int]]]
    peers: dict[int, dict[str, dict[int, int]]]
    variants: dict[int, RankVariant]
    # Only recompile remote protocols if route geometry genuinely differs.
    different: dict[int, set[str]]
    iterations: int = 0
    labels: list[int] | None = None


def _basis(members, root):
    offsets = {r ^ root for r in members}
    pivots = {}
    for v in offsets:
        while v and v.bit_length() in pivots:
            v ^= pivots[v.bit_length()]
        if v:
            pivots[v.bit_length()] = v
    if len(offsets) != 1 << len(pivots):
        raise ValueError('Need an XOR subgroup or an explicit communicator partition')
    return offsets


def _partition(mesh, graph, key):
    """Explicit, possibly non-binary layouts; regular XOR is the fallback."""
    n = graph.cards
    base = graph.groups[key]
    teams = mesh.communicators.get(key)
    if teams is None:
        if len(base) == n:
            teams = [base]
        else:
            if n & (n - 1):
                raise ValueError(f'Need explicit communicators for {key} on non-binary layouts')
            _basis(base, graph.rank)
            seen = set()
            teams = [base]
            seen.update(base)
            for rank in range(n):
                if rank not in seen:
                    team = [x ^ base[0] ^ rank for x in base]
                    teams.append(team)
                    seen.update(team)
    if len(teams) * len(base) != n:
        raise ValueError(f'Incomplete communicator partition for {key}')
    owners = [None] * n
    for team in teams:
        if len(team) != len(base):
            raise ValueError(f'Group size mismatch for {key}')
        for rank in team:
            if rank >= n or owners[rank] is not None:
                raise ValueError(f'Invalid or duplicate rank in {key}')
            owners[rank] = team
    if owners[graph.rank] != base:
        raise ValueError(f'Ordered primary membership differs for {key}')
    return teams, owners


def _route_keys(teams, su, n, explicit_peers, varying_latency):
    """Sufficient statistics for SU/SO load, recursive exchange, tree and notices."""
    keys = [None] * n
    for team in teams:
        width = len(team)
        bins = Counter(rank // su for rank in team)
        # The hierarchical broadcast template depends on group count and
        # widest local fanout. Avoid hashing a world-sized tuple per rank.
        shape = len(bins), max(bins.values())
        local = defaultdict(list)
        if explicit_peers and len(bins) > 1:
            for i, rank in enumerate(team):
                local[rank // su].append(i)
        local = {key: tuple(value) for key, value in local.items()}
        depth = (width - 1).bit_length()
        for i, rank in enumerate(team):
            here = rank // su
            partners = (
                tuple(team[i ^ (1 << k)] // su == here for k in range(depth)) if width == 1 << depth else ()
            )
            notices = (
                tuple(
                    (team[(i - (1 << k)) % width] // su == here, team[(i + (1 << k)) % width] // su == here)
                    for k in range(depth)
                )
                if varying_latency
                else ()
            )
            pattern = (i, local[here]) if local else ()
            keys[rank] = (bins[here], shape, partners, notices, pattern)
    return keys


def _labels(keys, base):
    ids = {keys[base]: base}
    return [ids.setdefault(key, r) for r, key in enumerate(keys)]


def _refine(colors, families, base):
    """Partition refinement for max-arrival coupling. Never merge previous states."""
    it = 0
    while True:
        changed = False
        for teams in families:
            keys = [None] * len(colors)
            intern = {}
            for team in teams:
                peer_colors = tuple(sorted(Counter(colors[r] for r in team).items()))
                code = intern.setdefault(peer_colors, len(intern))
                for r in team:
                    keys[r] = colors[r], code
            updated = _labels(keys, base)
            if updated != colors:
                colors = updated
                changed = True
        if not changed:
            return colors, it
        it += 1


def _budget(mesh, count, jobs):
    if count * len(jobs) > mesh.max_events:
        raise ValueError('Rank expansion exceeds max_events')
    if count * sum(len(j['legs']) for j in jobs) > mesh.max_legs:
        raise ValueError('Rank expansion exceeds max_legs')


def rank_domains(mesh, graph, jobs, su_size, *, varying_latency=True, physical=False):
    n, base = graph.cards, graph.rank
    local = {j['node']: j['recipe'] for j in jobs if j['kind'] == 'compute'}
    recipes = set(local.values())
    variants = {}
    for v in mesh.variants:
        if v.rank >= n or v.rank == base or v.rank in variants:
            raise ValueError('Select distinct non-primary rank classes for recipe changes')
        if (
            v.replace.keys() - recipes
            or v.by_node.keys() - local.keys()
            or any(
                not hasattr(graph.recipes.get(k), 'parts')
                for k in (*v.replace.values(), *v.by_node.values())
            )
        ):
            raise ValueError('Rank variants may replace only existing local compute recipes')
        if any(local[k] in v.replace for k in v.by_node):
            raise ValueError('Ambiguous simultaneous per-node and per-recipe rank changes')
        variants[v.rank] = v
    sync = set(mesh.sync_ops)
    specific = set(mesh.sync_nodes)
    matched = [j for j in jobs if j['op'] in sync or j['node'] in specific]
    if specific - {j['node'] for j in matched}:
        raise ValueError('Unknown synchronization node')
    if any(j['kind'] != 'hccl' or j['collective'] == 'p2p' for j in matched):
        raise ValueError('Only explicit external collectives can rendezvous')
    if sync - {j['op'] for j in matched}:
        raise ValueError('Unknown synchronization operation')
    groups = sorted({j['group'] for j in matched})
    changed = defaultdict(set)
    iterations = 0
    if mesh.mode == 'mask':
        if n & (n - 1) or mesh.mask >= n or su_size & (su_size - 1):
            raise ValueError('Rank compression needs a binary mesh, power-of-two SU and in-range mask')
        count = 1 << mesh.mask.bit_count()
        _budget(mesh, count, jobs)
        reps = [base]
        for bit in range(mesh.mask.bit_length()):
            if mesh.mask & (1 << bit):
                reps += [r ^ (1 << bit) for r in reps]
        if variants.keys() - set(reps):
            raise ValueError('Variant must select a representative rank')
        for g in groups:
            offsets = _basis(graph.groups[g], base)
            if len({x & mesh.mask for x in offsets}) < 2:
                raise ValueError(f'Synchronized group {g} does not span rank classes')

        def color(r):
            return (r & mesh.mask) | (base & ~mesh.mask)

        labels = None
        multiplicity = {r: n // len(reps) for r in reps}
        # Mask mode never uses the order of the translated team to reprice
        # transfers. Share the membership list for equal XOR cosets.
        members = {}
        for r in reps:
            members[r] = {}
        for k, v in graph.groups.items():
            by_member = {}
            for r in reps:
                if r not in by_member:
                    team = [x ^ base ^ r for x in v]
                    if k in groups:
                        by_member.update(dict.fromkeys(team, team))
                    elif len(v) == n:
                        by_member.update(dict.fromkeys(v, v))
                    else:
                        by_member[r] = team
                members[r][k] = by_member[r]
    else:
        if n > mesh.max_partition_ranks:
            raise ValueError('Rank layout exceeds max_partition_ranks')
        if mesh.communicators.keys() - graph.groups.keys():
            raise ValueError('Unknown group in communicator partition')
        if mesh.class_keys is not None and len(mesh.class_keys) != n:
            raise ValueError('Expected one class key per physical rank')
        if mesh.mode == 'full':
            _budget(mesh, n, jobs)
        used = sorted({j['group'] for j in jobs if 'group' in j} | set(mesh.communicators))
        matrices = {r.group for r in graph.recipes.values() if getattr(r, 'peer_bytes', None) is not None}
        layouts = {k: _partition(mesh, graph, k) for k in used}
        routes = (
            {}
            if physical
            else {k: _route_keys(layouts[k][0], su_size, n, k in matrices, varying_latency) for k in used}
        )

        def profile(rank):
            v = variants.get(rank)
            work = (tuple(sorted(v.replace.items())), tuple(sorted(v.by_node.items()))) if v else ()
            return (
                work,
                mesh.class_keys[rank] if mesh.class_keys else '',
                tuple(routes[k][rank] for k in used),
            )

        if mesh.mode == 'full':
            labels = list(range(n))
        else:
            initial = _labels([profile(r) for r in range(n)], base)
            labels, iterations = _refine(initial, [layouts[k][0] for k in groups], base)
        color = labels.__getitem__
        multiplicity = dict(Counter(labels))
        reps = [base] + [r for r in sorted(multiplicity) if r != base]
        _budget(mesh, len(reps), jobs)
        members = {r: {k: layouts[k][1][r] for k in used} for r in reps}
        for rank in reps:
            changed[rank] = {k for k in routes if routes[k][rank] != routes[k][base]}
    peers = {}
    cached = {}
    for rank in reps:
        peers[rank] = {}
        for key, team in members[rank].items():
            if id(team) not in cached:
                witnesses = {}
                for r in team:
                    rep = color(r)
                    if rep == r or rep not in witnesses:
                        witnesses[rep] = r
                cached[id(team)] = witnesses
            peers[rank][key] = cached[id(team)]
    return Layout(reps, multiplicity, members, peers, variants, dict(changed), iterations, labels)


def rank_bounds(jobs, capacities, bounds):
    """Resource lower bounds across independent representative devices.

    Keep work rank-local. Taking the longest demand across the devices
    avoids multiplying it by the equivalence-class population.
    """
    amounts = defaultdict(float)
    for j in jobs:
        for leg in j['legs']:
            for key, demand in leg['work'].items():
                amounts[key] += demand
    for key, amount in amounts.items():
        local = key.split('/', 1)[-1]
        seconds = amount / capacities[key]
        bounds[local] = max(bounds[local], seconds)
        if local.startswith('port:'):
            plane = local.split('.')[0][5:]
            category = 'inject' if plane == 'access' else plane
            bounds[category] = max(bounds[category], seconds)


def arrival_rows(events):
    """Group by collective and bucket, never by proximity in the timeline."""
    groups = defaultdict(list)
    memberships = {}
    for e in events:
        if 'cohort' in e:
            groups[e['cohort']].append(e)
    for key, members in groups.items():
        ref = members[0]
        width = len(members)
        first = min(e['start_s'] for e in members)
        last = max(e['start_s'] for e in members)
        for e in members:
            if id(e['ranks']) not in memberships:
                memberships[id(e['ranks'])] = set(e['ranks'])
        if len({e['rank'] for e in members}) != width or any(
            e['body_start_s'] != last or e['last_arrival_rank'] not in memberships[id(e['ranks'])]
            for e in members
        ):
            raise ArithmeticError('Invalid participant set or arrival clock')
        yield dict(
            cohort=key,
            node=ref['node'],
            phase=ref['phase'],
            layer=ref['layer'],
            op=ref['op'],
            group=ref['group'],
            bucket=ref['bucket'],
            physical_ranks=len(ref['ranks']),
            classes=width,
            representative=ref['rank'],
            first_s=first,
            last_s=last,
            arrival_span_s=last - first if width > 1 else None,
            last_arrival_class=ref['last_arrival_class'] if width > 1 else None,
            witness_rank=ref['last_arrival_rank'] if width > 1 else None,
            body_tail_s=max(e['end_s'] for e in members) - last,
        )


def coverage(jobs, layout, graph, *, physical=False):
    """No arrival estimates for a group collapsed to one representative."""
    grouped = defaultdict(list)
    for job in jobs:
        if 'group' in job:
            grouped[
                job['op'], job['group'], job['collective'], job['kind'], 'cohort' in job, job.get('window')
            ].append(job)
    result = []
    for (op, group, kind, owner, enabled, window), rows in grouped.items():
        n = len(graph.groups[group])
        counts = [len(layout.peers[r][group]) for r in layout.representatives] if layout else [1]
        classes = counts[0]
        timed = 'end_s' in rows[0]
        state = (
            'peer_phases'
            if physical and 'phase_group' in rows[0] and not enabled
            else 'fused_ep'
            if owner == 'ep'
            else 'point_to_point'
            if kind == 'p2p'
            else 'one_class'
            if classes == 1
            else 'rendezvous'
            if enabled
            else 'independent'
        )
        result.append(
            dict(
                op=op,
                group=group,
                kind=kind,
                physical_ranks=n,
                primary_classes=classes,
                min_classes=min(counts),
                max_classes=max(counts),
                mode=state,
                window=window,
                calls=sum(j['calls'] for j in rows),
                payload_bytes=fsum(leg['size'] for j in rows for leg in j['legs']),
                window_s=fsum(j['end_s'] - j['start_s'] for j in rows) if timed else None,
                rank_wait_s=fsum(j['rendezvous_wait_s'] for j in rows)
                if timed and enabled and classes > 1
                else None,
                phase_wait_s=fsum(j.get('phase_wait_s', 0) for j in rows)
                if timed and 'phase_group' in rows[0]
                else None,
            )
        )
    return result
