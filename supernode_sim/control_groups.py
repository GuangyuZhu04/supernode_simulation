"""Communication domains on the original active slots, before spare remapping."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable

from .core import Graph


class CommunicationGroups:
    def __init__(self, active: int, source: str):
        if type(active) is not int or active < 1:
            raise ValueError('The active slot count must be a positive integer')
        self.source = source
        self._active = active
        self._counts = Counter()
        self._members = []
        self._by_slot = defaultdict(list)
        self._families = Counter()
        self._peers = None

    @classmethod
    def from_graph(cls, graph: Graph, active: int, *, track_transports: bool = False) -> CommunicationGroups:
        """Repeated sends, layers and steps reuse the same ordered communicator."""
        index = cls(active, 'graph')
        if track_transports:
            index._peers = defaultdict(set)
        seen = {}
        for event in graph.events:
            meta = event.metadata
            ranks = tuple(meta.get('communicator') or ())
            if len(ranks) <= 1:
                continue
            group = seen.get(ranks)
            if group is None:
                if any(not isinstance(rank, str) or not rank.startswith('npu') or not rank[3:].isdigit()
                       for rank in ranks):
                    raise ValueError('Expected physical npu indices in communicator')
                members = tuple(int(rank[3:]) for rank in ranks)
                if max(members) >= active or len(set(members)) != len(members):
                    raise ValueError('Communicator must contain distinct active slots')
                group = seen[ranks] = len(index._members)
                for slot in members:
                    index._by_slot[slot].append(group)
                index._members.append(members)
                index._counts[len(members)] += 1
            if track_transports:
                src, dst = meta.get('src'), meta.get('dst')
                if src is None or dst is None or src == dst or meta.get('payload_bytes') == 0:
                    continue
                if src not in ranks or dst not in ranks:
                    raise ValueError('Transport endpoints must belong to the communicator')
                a, b = int(src[3:]), int(dst[3:])
                index._peers[a].add((group, b))
                index._peers[b].add((group, a))
        return index

    @classmethod
    def from_sizes(cls, sizes: list[int], active: int) -> CommunicationGroups:
        """Each supplied size denotes one independent family of contiguous partitions."""
        index = cls(active, 'contiguous' if sizes else 'world')
        for size in sizes or [active]:
            if type(size) is not int or size < 1 or active % size:
                raise ValueError('Communicator sizes must be positive integers dividing the active slot count')
            if size > 1:
                index._families[size] += 1
                index._counts[size] += active // size
        return index

    def _slots(self, slots):
        selected = set(slots)
        if any(type(slot) is not int or not 0 <= slot < self._active for slot in selected):
            raise ValueError('Selected slot outside the active layout')
        return selected

    def _groups(self, slots):
        return {group for slot in slots for group in self._by_slot.get(slot, ())}

    def hccl_scope(self, slots: Iterable[int] | None = None) -> dict[str, int]:
        """Count affected domains and undirected per-domain transports on active slots.

        One full-size group represents the world. In its absence the world is
        implicit and has no additional transports. Maxima are per recovering rank.
        """
        selected = None if slots is None else self._slots(slots)
        recovering = self._active if selected is None else len(selected)
        world = int(recovering > 0 and self._active in self._counts)
        if self.source == 'graph':
            if self._peers is None:
                raise ValueError('HCCL scope requires from_graph(..., track_transports=True)')
            if selected is None:
                groups = len(self._members)
                largest = max(map(len, self._by_slot.values()), default=0)
                degree = max(map(len, self._peers.values()), default=0)
                pairs = sum(map(len, self._peers.values())) // 2
            else:
                groups = len(self._groups(selected))
                largest = max((len(self._by_slot.get(i, ())) for i in selected), default=0)
                degree = max((len(self._peers.get(i, ())) for i in selected), default=0)
                pairs = sum(1 for i in selected for _, peer in self._peers.get(i, ())
                            if peer not in selected or i < peer)
        else:
            histogram = self.histogram(selected)
            groups = sum(histogram.values())
            largest = sum(self._families.values()) if recovering else 0
            degree = pairs = 0
            for size, count in histogram.items():
                copies = self._families[size]
                if size == 2:
                    degree += copies
                    pairs += count
                else:
                    degree += 2 * copies
                    if selected is None:
                        pairs += count * size
                    else:
                        # Each selected ring slot contributes two edges. Subtract
                        # one for every edge whose successor is also recovering.
                        internal = sum((i - i % size + (i + 1) % size) in selected for i in selected)
                        pairs += copies * (2 * recovering - internal)
        return dict(world_size=self._active, subcomm_count=groups - world, max_subcomms=largest - world,
                    transport_pairs=pairs, max_peers=degree, recovering_ranks=recovering)

    def histogram(self, slots: Iterable[int] | None = None) -> dict[int, int]:
        """Count distinct groups, optionally restricted to those touching selected slots."""
        if slots is None:
            return dict(self._counts)
        slots = self._slots(slots)
        if not slots:
            return {}
        if self.source == 'graph':
            return dict(Counter(len(self._members[group]) for group in self._groups(slots)))
        return {size: copies * len({slot // size for slot in slots})
                for size, copies in self._families.items()}

    def participants(self, slots: Iterable[int] | None) -> int:
        """Union of the affected slots and their direct peers, without transitive expansion."""
        if slots is None:
            return self._active
        slots = self._slots(slots)
        if not slots or not self._counts:
            return len(slots)
        if self._active in self._counts:
            return self._active
        if self.source == 'graph':
            for group in self._groups(slots):
                slots.update(self._members[group])
            return len(slots)
        # Merge touched intervals without enumerating potentially 200k member slots.
        intervals = {(slot // size * size, (slot // size + 1) * size)
                     for size in self._families for slot in slots}
        covered = end = 0
        for left, right in sorted(intervals):
            if right > end:
                covered += right - max(left, end)
                end = right
        return covered
