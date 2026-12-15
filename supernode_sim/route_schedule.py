"""Link failover windows and service for the unconfirmed suffix of a transfer."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
from math import floor, inf, nextafter, ulp

from .core import Event


@dataclass(frozen=True, slots=True)
class RouteWindow:
    fault: str
    start: float
    ready: float
    end: float
    chunk_bytes: int
    transfers: dict[str, Event]
    roundoff_s: float = 0.
    end_roundoff_s: float = 0.
    absolute_cut_s: float | None = None

    def backup(self, eid, now, progress=None, rate=0.):
        """Keep one dependency/slot lifetime, with a new service demand on the backup."""
        event = self.transfers[eid]
        size = event.metadata['payload_bytes']
        sent = size * progress if progress is not None else 0.
        # Subtracting a large wall-clock step start can lose more than one
        # local ULP. Translate timestamp resolution with the last service rate.
        tolerance = min(self.chunk_bytes / 2, 4 * ulp(sent) + size * rate * self.roundoff_s)
        confirmed = floor((sent + tolerance) / self.chunk_bytes) * self.chunk_bytes
        if confirmed >= size:
            # A completed event has already left the active set. Even if
            # accumulated progress rounds to one, its last chunk is pending.
            confirmed = floor(nextafter(size, 0.) / self.chunk_bytes) * self.chunk_bytes
        suffix = size - confirmed
        scale = suffix / size
        wait = max(0., self.ready - now)
        meta = dict(event.metadata, route_fault=self.fault, route_cut_s=self.absolute_cut_s,
                    route_stage='alternate' if progress is None else 'retry',
                    payload_offset_bytes=confirmed, payload_bytes=suffix, reroute_wait_s=wait,
                    duplicate_prefix_bytes=sent - confirmed if sent - confirmed > tolerance else 0.)
        meta['physical_bytes'] *= scale
        meta['physical_bytes_by_domain'] = {k: v * scale for k, v in meta['physical_bytes_by_domain'].items()}
        if 'io_group_charges' in meta:
            meta['io_group_charges'] = [dict(charge, bytes=charge['bytes'] * scale)
                                        for charge in meta['io_group_charges']]
        return replace(event, metadata=meta, startup_s=wait + event.startup_s,
                       work={key: amount * scale for key, amount in event.work.items()})


def steady_routes(model, names):
    return tuple(RouteWindow(name, 0., 0., inf, model.campaign.faults[name].reroute.chunk_bytes,
                             model.alternates[name]) for name in names)


class RouteCalendar:
    """Physical time is absolute. A step graph sees time relative to its own start."""

    def __init__(self, model, events):
        windows = {}
        for event in events:
            fault = model.campaign.faults[event.name]
            if not fault.reroute:
                continue
            detected = event.at_s + event.detect_s
            start = event.at_s if fault.bandwidth_fraction == 0 else detected
            end = detected + event.repair_s
            if end <= start:
                continue
            # An already diverted message waits for the actual backup, even
            # when the primary recovers first and accepts new messages.
            ready = detected + event.queue_s + event.dispatch_s + fault.reroute.switch_s
            windows.setdefault(event.name, []).append(RouteWindow(
                event.name, start, ready, end, fault.reroute.chunk_bytes, model.alternates[event.name]))
        self.windows = {}
        for name, group in windows.items():
            merged = []
            for window in sorted(group, key=lambda w: w.start):
                if merged and window.start <= merged[-1].end:
                    merged[-1] = replace(merged[-1], ready=min(merged[-1].ready, window.ready),
                                         end=max(merged[-1].end, window.end))
                else:
                    merged.append(window)
            self.windows[name] = ([w.end for w in merged], merged)
        self.boundaries = sorted({time for _, group in self.windows.values() for w in group
                                  for time in (w.start, min(w.ready, w.end), w.end)})

    def window_for_cut(self, fault, cut):
        """Look up the merged failover, including any earlier switch triggered by another alarm."""
        ends, group = self.windows[fault]
        return group[bisect_right(ends, cut)]

    def epoch(self, now):
        active = []
        switching = False
        for ends, group in self.windows.values():
            pos = bisect_right(ends, now)
            if pos < len(group) and group[pos].start <= now:
                active.append(group[pos].fault)
                switching |= now < group[pos].ready
        i = bisect_right(self.boundaries, now)
        return tuple(sorted(active)), switching, self.boundaries[i] if i < len(self.boundaries) else inf

    def relative(self, start):
        return tuple(replace(w, absolute_cut_s=w.start, start=max(0., w.start - start), ready=max(0., w.ready - start),
                             end=w.end - start, roundoff_s=ulp(start) + ulp(w.start),
                             end_roundoff_s=ulp(start) + ulp(w.end))
                     for ends, group in self.windows.values() for w in group[bisect_right(ends, start):])
