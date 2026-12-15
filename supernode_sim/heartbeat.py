"""Detection delay for periodic probes, without materializing the probe stream."""
from __future__ import annotations

from math import remainder, ulp

from .config import Heartbeat


def heartbeat_delay(heartbeat: Heartbeat, at_s: float, target: int, count: int) -> tuple[float, float]:
    """Return (alarm delay, time to first missed probe) from the onset of an outage."""
    if not 0 <= target < count:
        raise ValueError('Heartbeat target outside the monitored population')
    period = heartbeat.interval_s
    phase = heartbeat.phase_s
    if heartbeat.stagger:
        phase += period * (target / count)
    # Reduce the clock first to preserve sub-period offsets on long traces.
    # Equivalent timestamps such as 0.3 and 3 * 0.1 can straddle a probe.
    distance = remainder(phase - remainder(at_s, period), period)
    if abs(distance) <= 2 * (ulp(at_s) + ulp(phase)):
        wait = 0.
    else:
        wait = distance if distance > 0 else period + distance
    return wait + (heartbeat.missed - 1) * period + heartbeat.timeout_s, wait
