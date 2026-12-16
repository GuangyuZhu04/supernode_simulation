"""Store-and-forward scheduling on the event engine's clock.

A parent transfer retains its slots and allocations through the final delivery.
Only the heads of directed link queues compete in the normal resource solver.
The remaining packets at the source are represented by one cursor per message.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import heapq

from .core import Event


@dataclass(eq=False, slots=True)
class Hop:
    event_id: str
    packet_index: int
    hop_index: int
    arrival_s: float
    start_s: float
    payload_bytes: float
    work: dict[str, float]
    remaining: float = 1.0


def _endpoint_work(event: Event):
    """Preserve endpoint and bridge charges, including bidirectional I/O groups."""
    meta = event.metadata
    first, last = {}, {}
    for key, amount in event.work.items():
        if key.startswith(('link:', 'shared:', 'io:')):
            continue
        target = last if key.endswith('.rx') or key.startswith(meta['dst'] + '.') else first
        target[key] = amount / meta['payload_bytes']
    for charge in meta.get('io_group_charges', ()):
        target = first if charge['direction'] == 'tx' else last
        key = charge['resource']
        target[key] = target.get(key, 0) + 1
    return first, last


def packet_plan(events):
    """Size the replay without materializing packets or touching a queue."""
    count = hops = 0
    for event in events:
        if 'packet_route' in event.metadata:
            n = event.metadata['packet_count']
            count += n
            hops += n * len(event.metadata['packet_route'])
    return {'packet_count': count, 'packet_hops': hops}


class PacketNetwork:
    def __init__(self, events: dict[str, Event], settings: dict):
        self.events = events
        self.size = settings['payload_bytes']
        self.header = settings['header_bytes']
        self.trace_limit = settings['trace_limit']
        required = packet_plan(events.values())['packet_hops']
        if required > settings['max_packet_hops']:
            raise ValueError(f"packet_simulation needs {required} packet hops, exceeding "
                             f"max_packet_hops={settings['max_packet_hops']}. Reduce the workload "
                             "or explicitly increase the budget.")
        self.pending = []
        self.queues = defaultdict(list)
        self.backlog = defaultdict(int)
        self.endpoints = {}
        self.outstanding = {}
        self.running: dict[str, Hop] = {}
        self.stats = dict(packet_count=0, packet_hops=0, wire_bytes=0.0, queue_wait_s=0.0,
                          trace_truncated=False, hops=[], links={})

    def admit(self, event: Event, now: float):
        meta = event.metadata
        # Link propagation is paid after each hop. Keep any I/O setup or
        # application latency once, before injection of the message.
        setup = max(0., event.startup_s - sum(edge['latency_s'] for edge in meta['packet_route']))
        self.endpoints[event.id] = _endpoint_work(event)
        self.outstanding[event.id] = meta['packet_count']
        heapq.heappush(self.pending, (now + setup, 0, event.id, 0))

    def advance(self, now: float):
        """Retire serialization, enqueue arrivals and signal whole messages."""
        for resource, hop in list(self.running.items()):
            if hop.remaining > 0:
                continue
            del self.running[resource]
            self.backlog[resource] -= 1
            edge = self.events[hop.event_id].metadata['packet_route'][hop.hop_index]
            delivery = now + edge['latency_s']
            heapq.heappush(self.pending, (delivery, hop.packet_index, hop.event_id, hop.hop_index + 1))
            wire = hop.work[resource]
            wait = hop.start_s - hop.arrival_s
            link = self.stats['links'][resource]
            for totals in (self.stats, link):
                totals['packet_hops'] += 1
                totals['wire_bytes'] += wire
                totals['queue_wait_s'] += wait
            link['max_queue_wait_s'] = max(link['max_queue_wait_s'], wait)
            if len(self.stats['hops']) < self.trace_limit:
                self.stats['hops'].append(dict(
                    event_id=hop.event_id, packet_index=hop.packet_index, hop_index=hop.hop_index,
                    link=edge['id'], payload_bytes=hop.payload_bytes, wire_bytes=wire,
                    arrival_s=hop.arrival_s, start_s=hop.start_s, end_s=now,
                    delivery_s=delivery, queue_wait_s=wait))
            else:
                self.stats['trace_truncated'] = True
        while self.pending and self.pending[0][0] <= now:
            item = heapq.heappop(self.pending)
            _, _, eid, step = item
            meta = self.events[eid].metadata
            route = meta['packet_route']
            if step == len(route):
                self.stats['packet_count'] += 1
                self.outstanding[eid] -= 1
                if not self.outstanding[eid]:
                    del self.outstanding[eid], self.endpoints[eid]
                    yield eid
                continue
            key = route[step]['resource']
            heapq.heappush(self.queues[key], item)
            link = self.stats['links'].setdefault(key, dict(
                packet_hops=0, wire_bytes=0., queue_wait_s=0., max_queue_wait_s=0., peak_backlog_packets=0))
            # Waiting plus in-service packets, before same-time dispatch.
            self.backlog[key] += meta['packet_count'] if step == 0 else 1
            link['peak_backlog_packets'] = max(link['peak_backlog_packets'], self.backlog[key])

    def dispatch(self, now: float):
        """FIFO by arrival, then packet index, event ID and hop for exact ties."""
        for key in list(self.queues):
            if key in self.running:
                continue
            queue = self.queues[key]
            arrival, index, eid, step = heapq.heappop(queue)
            meta = self.events[eid].metadata
            route = meta['packet_route']
            if not step and index + 1 < meta['packet_count']:
                heapq.heappush(queue, (arrival, index + 1, eid, 0))
            if not queue:
                del self.queues[key]
            payload = min(self.size, meta['payload_bytes'] - index * self.size)
            work = {key: payload + self.header}
            shared = route[step]['shared_resource']
            if shared:
                work[shared] = work[key]
            first, last = self.endpoints[eid]
            for charges in (first if step == 0 else {}, last if step == len(route) - 1 else {}):
                for resource, factor in charges.items():
                    work[resource] = work.get(resource, 0.) + factor * payload
            self.running[key] = Hop(eid, index, step, arrival, now, payload, work)
