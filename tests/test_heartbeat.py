"""Periodic liveness checks and their fault configuration boundaries."""
import math

import pytest

from supernode_sim.config import Heartbeat, TrainingFault
from supernode_sim.heartbeat import heartbeat_delay


@pytest.mark.parametrize(('at_s', 'wait_s'), [
    (0., .25), (.249, .001), (.25, 0.), (.251, .999), (7.25, 0.), (7.75, .5),
])
def test_outage_at_probe_counts_as_first_miss(at_s, wait_s):
    heartbeat = Heartbeat(interval_s=1, missed=3, phase_s=.25, timeout_s=.125)
    delay, first = heartbeat_delay(heartbeat, at_s, target=0, count=1)
    assert first == pytest.approx(wait_s)
    assert delay == pytest.approx(wait_s + 2 + .125)


def test_decimal_probe_ties_and_long_trace_keep_the_phase():
    heartbeat = Heartbeat(interval_s=.1, missed=1)
    for at_s in (0., .3, .1 * 3, 1_000_000.3):
        assert heartbeat_delay(heartbeat, at_s, 0, 1) == (0., 0.)
    assert heartbeat_delay(heartbeat, .3 + 1e-9, 0, 1) == pytest.approx((.1 - 1e-9,) * 2, abs=1e-15)
    assert heartbeat_delay(heartbeat, .3 - 1e-9, 0, 1) == pytest.approx((1e-9,) * 2, abs=1e-15)


def test_target_stagger_wraps_phase_and_preserves_nonstaggered_clock():
    h = Heartbeat(interval_s=4, phase_s=3, missed=2, stagger=True)
    assert [heartbeat_delay(h, 0, i, 4) for i in range(4)] == [(7, 3), (4, 0), (5, 1), (6, 2)]
    common = Heartbeat(interval_s=4, phase_s=3, missed=2)
    assert [heartbeat_delay(common, 0, i, 4) for i in range(4)] == [(7, 3)] * 4
    with pytest.raises(ValueError, match='target'):
        heartbeat_delay(h, 0, 4, 4)


@pytest.mark.parametrize('invalid', [
    {'interval_s': 0}, {'interval_s': math.inf}, {'phase_s': -1}, {'phase_s': 1},
    {'timeout_s': -1}, {'missed': 0}, {'missed': 1.5}, {'missed': True}, {'stagger': 1},
])
def test_invalid_probe_configuration(invalid):
    with pytest.raises(ValueError):
        Heartbeat.model_validate({'interval_s': 1, 'missed': 2, **invalid})


def test_detection_sources_and_legacy_roundtrip():
    spec = dict(scope='card', repair_s=0)
    fault = TrainingFault(**spec)
    assert 'heartbeat' not in fault.model_dump()
    probe = dict(interval_s=.5, missed=2)
    monitored = TrainingFault(**spec, heartbeat=probe)
    assert TrainingFault.model_validate_json(monitored.model_dump_json()) == monitored
    with pytest.raises(ValueError, match='detect_s'):
        TrainingFault(**spec, heartbeat=probe, detect_s=.5)
    with pytest.raises(ValueError, match='silent_corruption'):
        TrainingFault(**spec, heartbeat=probe, behavior='silent_corruption')
