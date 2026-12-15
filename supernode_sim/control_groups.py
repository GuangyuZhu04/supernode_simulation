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

    @classmethod
    def from_graph(cls, graph: Graph, active: int) -> CommunicationGroups:
        """Repeated sends, layers and steps reuse the same ordered communicator."""
        index = cls(active, 'graph')
        seen = set()
        for event in graph.events:
            ranks = tuple(event.metadata.get('communicator') or ())
            if len(ranks) <= 1 or ranks in seen:
                continue
            seen.add(ranks)
            if any(not isinstance(rank, str) or not rank.startswith('npu') or not rank[3:].isdigit()
                   for rank in ranks):
                raise ValueError('Expected physical npu indices in communicator')
            members = tuple(int(rank[3:]) for rank in ranks)
            if max(members) >= active or len(set(members)) != len(members):
                raise ValueError('Communicator must contain distinct active slots')
            group = len(index._members)
            for slot in members:
                index._by_slot[slot].append(group)
            index._members.append(members)
            index._counts[len(members)] += 1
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
