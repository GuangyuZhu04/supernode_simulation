"""Ordered physical peers and rounds for the full-rank training fabric.

Each yielded round consists of directed (source, destination, payload, channel)
tuples. The payload is an endpoint send. Forwarding and headers belong to
the route compiler. A round finishes only after every active send is done.
"""

from __future__ import annotations

from itertools import chain, zip_longest
from math import fsum, isclose


def _order(members, order):
    if not order:
        return tuple(members)
    allowed = set(members)
    result = tuple(rank for rank in order if rank in allowed)
    if len(result) != len(allowed):
        raise ValueError('The permutation must cover each participant in the physical communicator')
    return result


def _phases(kind):
    return ('reducescatter', 'allgather') if kind == 'allreduce' else (kind,)


def _ring_stage(channels, sizes):
    for channel, (ring, amount) in enumerate(zip(channels, sizes, strict=True)):
        for pos, src in enumerate(ring):
            yield src, ring[(pos + 1) % len(ring)], amount, channel


def _ring(kind, order, rings, amount):
    channels = [_order(order, ring) for ring in rings] or [order]
    n = len(order)
    phases = _phases(kind)
    block = amount / (len(phases) * (n - 1))
    if block.is_integer():
        if block < len(channels):
            raise ValueError('Each ring must carry a nonempty shard')
        width, tail = divmod(int(block), len(channels))
        sizes = [width + int(i < tail) for i in range(len(channels))]
    else:
        sizes = [block / len(channels)] * len(channels)
    for phase in phases:
        for _ in range(n - 1):
            yield phase, _ring_stage(channels, sizes)


def _xor_stage(order, shift, amount):
    for i, src in enumerate(order):
        yield src, order[i ^ shift], amount, 0


def _recursive(kind, order, tensor):
    n = len(order)
    if n & (n - 1):
        raise ValueError('Recursive physical exchange needs a power-of-two communicator')
    for phase in _phases(kind):
        bits = range(n.bit_length() - 1)
        for bit in bits if phase == 'allgather' else reversed(bits):
            shift = 1 << bit
            yield phase, _xor_stage(order, shift, tensor * shift / n)


def _tree(order, tensor):
    # A binary fan-out. A sender's two children share its TX serializer.
    for level in range(1, len(order).bit_length()):
        yield [
            (order[(child - 1) // 2], order[child], tensor, 0)
            for child in range((1 << level) - 1, min((1 << (level + 1)) - 1, len(order)))
        ]


def _layers(order, place, levels):
    blocks = [(rank,) for rank in order]
    for field in (*levels, 'global'):
        parents = {}
        for block in blocks:
            name = getattr(place[block[0]], field) if field != 'global' else 'global'
            parents.setdefault(name, []).append(block)
        blocks = [tuple(chain.from_iterable(children)) for children in parents.values()]
        if any(len(p) > 1 for p in parents.values()):
            yield field, list(parents.values())


def _broadcast(order, tensor, place, levels):
    # The first rank in each subtree is its leader. Higher-level leaders
    # distribute first, then the local leader forwards within its subtree.
    for scope, parents in reversed(list(_layers(order, place, levels))):
        trees = [_tree([block[0] for block in children], tensor) for children in parents]
        for groups in zip_longest(*trees, fillvalue=()):
            yield scope + '.broadcast', chain.from_iterable(groups)


def _parallel_rings(groups, size):
    for team in groups:
        for i, src in enumerate(team):
            yield src, team[(i + 1) % len(team)], size, 0


def _hierarchical(kind, order, tensor, place, levels):
    # A local reduce-scatter leaves 1/radix of the previous tensor on
    # each rank. Equal local offsets then form independent outer rings.
    # AllGather reverses these exact axes, conserving T*(n-1)/n per rank.
    sequence = []
    width = tensor
    for name, parents in _layers(order, place, levels):
        radix = len(parents[0])
        if any(len(children) != radix for children in parents):
            raise ValueError('Hierarchical shard exchange requires equal subgroups at every level')
        width /= radix
        groups = [lane for children in parents for lane in zip(*children, strict=True)]
        sequence.append((name, width, radix, groups))
    for phase in _phases(kind):
        for name, size, radix, groups in sequence if phase == 'reducescatter' else reversed(sequence):
            for _ in range(radix - 1):
                yield name + '.' + phase, _parallel_rings(groups, size)


def _traffic(order, amount, matrix):
    if matrix is None:
        share = amount / (len(order) - 1)
        return ((src, dst, share, 0) for src in order for dst in order if src != dst)
    if len(matrix) != len(order) or not isclose(
        fsum(map(sum, matrix)), amount * len(order), rel_tol=1e-12, abs_tol=1e-6
    ):
        raise ValueError('AllToAllV matrix does not conserve aggregate bucket sends')
    return (
        (order[i], order[j], size, 0) for i, row in enumerate(matrix) for j, size in enumerate(row) if size
    )


def physical_rounds(plan, policy, place, members, recipe, bucket):
    """Resolve a protocol from untimed recipe data and the ordered group."""
    kind = recipe.kind
    n = len(members)
    order = _order(members, policy.order)
    amount = recipe.buckets[bucket]
    tensor = amount / len(_phases(kind)) * n / (n - 1)
    algorithm = policy.algorithm
    if algorithm == 'auto':
        algorithm = 'ring' if policy.rings else recipe.algorithm
    if algorithm == 'auto':
        algorithm = {'broadcast': 'tree', 'p2p': 'direct', 'alltoallv': 'direct'}.get(
            kind, 'recursive' if not n & (n - 1) and tensor <= plan.recursive_threshold_bytes else 'ring'
        )
    if policy.root is not None:
        if policy.root not in order or not (
            (kind == 'broadcast' and algorithm in ('tree', 'hierarchical'))
            or (kind == 'allreduce' and algorithm == 'tree')
        ):
            raise ValueError('Invalid tree root for collective')
        order = (policy.root, *(rank for rank in order if rank != policy.root))
    if policy.shift is not None and kind != 'p2p':
        raise ValueError('Only P2P supports a shift')
    if policy.matrices and kind != 'alltoallv':
        raise ValueError('Only AllToAllV supports a peer traffic matrix')
    if kind == 'broadcast' or (kind == 'allreduce' and algorithm == 'tree'):
        if algorithm not in ('tree', 'hierarchical'):
            raise ValueError('Expected a physical tree or a hierarchical broadcast')
        if algorithm == 'hierarchical':
            return algorithm, _broadcast(order, tensor, place, policy.levels)
        else:
            edges = list(_tree(order, tensor))
            reduce = (
                [
                    ('reduce', [(dst, src, size, c) for src, dst, size, c in stage])
                    for stage in reversed(edges)
                ]
                if kind == 'allreduce'
                else []
            )
            return algorithm, chain(reduce, (('broadcast', stage) for stage in edges))
    if algorithm == 'direct':
        if kind == 'p2p':
            shift = (policy.shift or 1) % n
            if not shift:
                raise ValueError('P2P shift cannot select the sending rank')
            return algorithm, [
                ('p2p', ((src, order[(i + shift) % n], amount, 0) for i, src in enumerate(order)))
            ]
        if kind != 'alltoallv':
            raise ValueError('Direct exchange supports only AllToAllV and P2P')
        matrix = None
        if policy.matrices:
            if len(policy.matrices) != len(recipe.buckets):
                raise ValueError('Provide one AllToAllV matrix per bucket')
            matrix = policy.matrices[bucket]
        elif recipe.peer_bytes is not None and n > 2:
            raise ValueError('A single peer_bytes row cannot determine a full AllToAllV matrix')
        return algorithm, [('alltoallv', _traffic(order, amount, matrix))]
    if kind not in ('allgather', 'reducescatter', 'allreduce'):
        raise ValueError(f'Algorithm {algorithm} does not implement {kind}')
    if algorithm == 'ring':
        return algorithm, _ring(kind, order, policy.rings, amount)
    if algorithm == 'recursive':
        return algorithm, _recursive(kind, order, tensor)
    if algorithm == 'hierarchical':
        return algorithm, _hierarchical(kind, order, tensor, place, policy.levels)
    raise ValueError('Tree reduction requires AllReduce or broadcast')
