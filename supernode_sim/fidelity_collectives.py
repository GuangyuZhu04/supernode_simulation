"""Communication protocol projections for a representative-rank contention DAG.

The caller owns the *sent* bytes on each rail, including the two phases of
AllReduce.  The model never multiplies those bytes by the number of peers.
It separates link work from the elapsed dependency path.  The resulting
`startup_s` is an equivalent idle interval for fidelity_contention.replay:
it includes uncovered propagation, control and waiting for other ranks.
It does not claim those intervals actually occur at the front of the call.

The templates describe algorithms, not a measured HCCL implementation.
Use fidelity_replay for explicit per-rank order, skew and shared queues.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from functools import lru_cache
import math

from .fidelity_network import NetworkSpec, network_probe


_ALGORITHMS = {
    'allreduce': ('recursive', 'ring'),
    'allgather': ('recursive', 'ring'),
    'reducescatter': ('recursive', 'ring'),
    'broadcast': ('tree',),
    'alltoallv': ('direct',),
    'p2p': ('direct',),
}


@lru_cache(maxsize=4096)
def _sample(network, level, domain, size, rate, latency, peers):
    # Cache immutable summaries, never a profile or mutable result owned by
    # the caller. Repeated layers typically have identical packet trains.
    spec = NetworkSpec.model_validate_json(network)
    q = network_probe(
        spec,
        level=level,
        domain=domain,
        payload_bytes=size,
        bandwidth_Bps=rate,
        latency_s=latency,
        peers=peers,
    )
    return tuple(q.items())


def _valid(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _tree(nodes, latency, transmit):
    """One binary broadcast chunk. Each parent sends left then right.

    A node's 1-based heap index encodes its path. Each right edge costs
    a second serialization. The rightmost completed level may finish later
    than the last, partly filled level. No explicit tree is materialized.
    """
    depth = nodes.bit_length() - 1
    if depth == 0:
        return 0.0
    rights = (nodes - (1 << depth) + 1).bit_length() - 1
    return max((depth - 1) * (latency + 2 * transmit), depth * latency + (depth + rights) * transmit)


def collective_probe(
    spec: NetworkSpec,
    *,
    level: int,
    kind: str,
    ranks: Sequence[int],
    rank: int,
    su_size: int,
    payload_bytes: Mapping[str, float],
    bandwidth_Bps: Mapping[str, float],
    latency_s: float | Mapping[str, float],
    calls: int = 1,
    chunk_bytes: int = 1 << 20,
    rendezvous: bool = False,
    algorithm: str = 'auto',
    emit_stages: bool = False,
    direct_peers: Mapping[str, Sequence[float]] | None = None,
) -> dict:
    """Project like-sized calls, with independent SU and SO work.

    Supply *total per-rank sends across all calls*, including for broadcast
    where a tree's total sends are averaged over participants. For unequal
    buckets invoke the probe separately. `latency_s` is one-way propagation.
    Use the returned leg durations as shared path seconds (capacity 1),
    and each leg's payload for endpoint injection and HBM accounting.

    L0 returns only the fluid lower bound. L1 schedules the protocol. L2–L4
    use network_probe on individual messages with packet tails, finite FIFO
    and credit policies selected by level. The optional rendezvous is a
    dissemination barrier of zero-payload readiness signals, once per call.
    No host overhead, rank delay distribution or measured residual is added.
    """
    if type(level) is not int or level not in range(5) or kind not in _ALGORITHMS:
        raise ValueError('Expected L0 through L4 and a supported collective kind')
    if algorithm != 'auto' and algorithm not in _ALGORITHMS[kind]:
        raise ValueError(f'Unsupported {kind} algorithm: {algorithm}')
    if any(type(x) is not int or x <= 0 for x in (su_size, calls, chunk_bytes)):
        raise ValueError('su_size, calls and chunk_bytes must be positive integers')
    if type(rendezvous) is not bool:
        raise ValueError('rendezvous must be a boolean')
    members = tuple(ranks)
    n = len(members)
    if (
        type(rank) is not int
        or any(type(x) is not int or x < 0 for x in members)
        or len(set(members)) != n
        or rank not in members
    ):
        raise ValueError('Expected distinct nonnegative rank IDs including rank')
    if (
        not isinstance(payload_bytes, Mapping)
        or set(payload_bytes) - {'SU', 'SO'}
        or not all(_valid(v) for v in payload_bytes.values())
    ):
        raise ValueError('Expected finite nonnegative SU/SO payload_bytes')
    payload = {d: b / calls for d, b in payload_bytes.items() if b}
    latency = latency_s if isinstance(latency_s, Mapping) else dict.fromkeys(payload, latency_s)
    pos = members.index(rank)

    def domain(i):
        return 'SU' if members[i] // su_size == rank // su_size else 'SO'

    peers = Counter(domain(i) for i in range(n) if i != pos)
    for d in payload:
        if not peers[d]:
            raise ValueError(f'No {d} peer for a nonzero payload')
        if not _valid(bandwidth_Bps.get(d)) or not bandwidth_Bps[d] or not _valid(latency.get(d)):
            raise ValueError(f'Expected positive {d} bandwidth and nonnegative one-way latency')
    total = math.fsum(payload.values())
    phases = 2 if kind == 'allreduce' else 1
    depth = (n - 1).bit_length()
    legs = {
        d: dict(
            domain=d,
            payload_bytes=payload_bytes[d],
            duration_s=0.0,
            wire_bytes=0,
            packet_count=0,
            messages=0,
            queue_excess_s=0.0,
        )
        for d in payload
    }
    if direct_peers is not None:
        if kind != 'alltoallv' or calls != 1 or set(direct_peers) != set(payload):
            raise ValueError('An explicit peer vector requires one AllToAllV bucket and matching rails')
        for d, sizes in direct_peers.items():
            if (
                not sizes
                or len(sizes) > peers[d]
                or any(not _valid(size) or not size for size in sizes)
                or not math.isclose(math.fsum(sizes), payload[d], rel_tol=1e-12)
            ):
                raise ValueError('Invalid AllToAllV per-peer sizes')
    if not total or level == 0:
        for d, leg in legs.items():
            leg['duration_s'] = payload_bytes[d] / bandwidth_Bps[d]
        return dict(
            kind=kind,
            algorithm='fluid' if not level else 'empty',
            calls=calls,
            rounds=0,
            rendezvous_s=0.0,
            startup_s=0.0,
            legs=legs,
            samples=[],
            service_s=max((x['duration_s'] for x in legs.values()), default=0.0),
        )

    network = spec.model_dump_json() if level >= 2 else None
    samples = {}

    def train(d, size, repeat=1, sources=1):
        """Return serialization and end-to-end fill of one data message."""
        leg = legs[d]
        rate = bandwidth_Bps[d]
        tx, fill = size / rate, latency[d]
        if level >= 2:
            key = (d, size, sources)
            if key not in samples:
                q = dict(_sample(network, level, d, size, rate, latency[d], sources))
                samples[key] = dict(domain=d, payload_bytes=size, peers=sources, repeats=0, probe=q)
            record = samples[key]
            record['repeats'] += repeat * calls
            q = record['probe']
            leg['packet_count'] += repeat * q['packet_count']
            leg['wire_bytes'] += repeat * q['wire_bytes']
            # Match the fill convention in network_probe, including one
            # short packet or one flit on credit-controlled routes.
            unit = (
                spec.flit_bytes
                if level == 4 and d in spec.l4_credit_domains
                else min(size, spec.payload_bytes) + spec.header_bytes
            )
            fill += (q['hops'] - 1) * unit / rate
            wire_s = q['wire_bytes'] / q['hops'] / rate
            tx = max(wire_s, q['service_s'] - fill)
            leg['queue_excess_s'] += repeat * (tx - wire_s)
        leg['duration_s'] += repeat * tx
        leg['messages'] += repeat
        return tx, fill

    def chunks(d, amount, repeat=1, sources=1):
        """Serialize a train of full chunks and the true remainder.

        Only two probe shapes per train even for multi-GB messages.
        Return all serialization, first chunk serialization and path fill.
        """
        count, tail = divmod(amount, chunk_bytes)
        count = int(count)
        if not count:
            tx, fill = train(d, amount, repeat, sources)
            return tx, tx, fill
        first, fill = train(d, chunk_bytes, count * repeat, sources)
        last = train(d, tail, repeat, sources)[0] if tail else 0.0
        return count * first + last, first, fill

    # The halving/doubling schedule uses XOR partners and power-of-two
    # shard lengths. It is only possible if the supplied rail split agrees
    # with those partners. Arbitrary rank permutations can fail this test.
    stages = []
    if kind in ('allreduce', 'allgather', 'reducescatter') and n == 1 << depth:
        stages = [(domain(pos ^ (1 << i)), 1 << i) for i in range(depth)]
        weights = Counter()
        for d, shards in stages:
            weights[d] += shards
        if set(weights) != set(payload) or any(
            not math.isclose(total * w / (n - 1), payload[d]) for d, w in weights.items()
        ):
            stages = []
    if algorithm == 'auto':
        if len(_ALGORITHMS[kind]) == 1:
            algorithm = _ALGORITHMS[kind][0]
        else:
            tensor = total / phases * n / (n - 1)
            algorithm = 'recursive' if stages and tensor <= chunk_bytes else 'ring'

    # Compact train templates, not one record per packet. For a recursive
    # exchange the XOR partner and rail can change at every dependent step.
    train_steps = []
    if algorithm == 'recursive':
        if not stages:
            raise ValueError('Recursive exchange needs a power-of-two group with matching rail volumes')
        # ReduceScatter visits the largest halves first. AllGather
        # reverses the order. The next partner needs the previous answer.
        steps = (stages[::-1] if kind != 'allgather' else []) + (stages if kind != 'reducescatter' else [])
        rounds = len(steps)
        elapsed = 0.0
        for d, shards in steps:
            size = payload[d] / phases * shards / weights[d]
            before = legs[d]['wire_bytes']
            tx, _, fill = chunks(d, size)
            if emit_stages:
                train_steps.append(
                    dict(
                        domain=d,
                        payload_bytes=size,
                        duration_s=tx,
                        fill_s=fill,
                        wire_bytes=legs[d]['wire_bytes'] - before,
                    )
                )
            elapsed += tx + fill
    elif algorithm == 'ring':
        # A mixture of rings is represented by independent rail stripes,
        # preserving the caller's allocation. For equal rounds the first
        # forwarded chunk is ready after first+fill. The port can start it
        # as soon as both it and the previous round's serializer are done.
        rounds = (n - 1) * phases
        elapsed = 0.0
        for d, amount in payload.items():
            tx, first, fill = chunks(d, amount / rounds, rounds)
            elapsed = max(elapsed, tx + fill + (rounds - 1) * max(tx, first + fill))
    elif algorithm == 'tree':
        # Distribution to frame leaders then to local members. The critical
        # branch carries an entire tensor, although per-card link work is
        # the caller's average. Chunk pipelining bounds the root serializer.
        frames = Counter(m // su_size for m in members)
        groups = (
            [('SO', len(frames)), ('SU', max(frames.values()))]
            if len(payload) == 2
            else [(next(iter(payload)), n)]
        )
        tensor = total * n / (n - 1)
        rounds = 0
        elapsed = 0.0
        for d, nodes in groups:
            # Represent the average number of edge messages. A one-byte
            # broadcast to 2 ranks contributes half a packet per rank.
            tx, first, fill = chunks(d, tensor, payload[d] / tensor)
            rounds += nodes.bit_length() - 1
            elapsed += _tree(nodes, fill, first) + min(nodes - 1, 2) * (tx - first)
    else:
        # Independent direct transfers have no forwarding dependency. Each
        # peer contributes a distinct final packet, sharing one serializer.
        rounds = 1
        elapsed = 0.0
        for d, amount in payload.items():
            if direct_peers is not None:
                # Each nonempty peer owns its packet tail. Sharing is per
                # collective and rail, not a separate fair share for every peer.
                sizes = direct_peers[d]
                service = fill = 0.0
                for size, repeats in Counter(sizes).items():
                    tx, _, initial = chunks(d, size, repeats, len(sizes))
                    service += tx * repeats
                    fill = max(fill, initial)
                elapsed = max(elapsed, service + fill)
            else:
                count = peers[d] if kind == 'alltoallv' else 1
                tx, _, fill = chunks(d, amount / count, count, count)
                elapsed = max(elapsed, count * tx + fill)

    # Optional one-way, zero-data group readiness dissemination. No
    # additional network payload, launch constants or invented late ranks.
    sync = 0.0
    if rendezvous:
        for i in range(depth if kind != 'p2p' else 1):
            sync += max(
                latency.get(domain((pos + sign * (1 << i)) % n), max(latency[d] for d in payload))
                for sign in (-1, 1)
            )
    for leg in legs.values():
        for k in ('duration_s', 'wire_bytes', 'packet_count', 'messages', 'queue_excess_s'):
            leg[k] *= calls
    busy = max(leg['duration_s'] for leg in legs.values())
    idle = max(0.0, elapsed * calls - busy)
    startup = sync * calls + idle
    if not math.isfinite(busy + startup):
        raise ValueError('Non-finite projected collective service')
    return dict(
        kind=kind,
        algorithm=algorithm,
        calls=calls,
        rounds=rounds * calls,
        service_s=startup + busy,
        startup_s=startup,
        rendezvous_s=sync * calls,
        legs=legs,
        samples=list(samples.values()),
        **({'recursive_steps': train_steps} if emit_stages and train_steps else {}),
    )
