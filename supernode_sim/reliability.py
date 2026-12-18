"""Pretraining progress on a wall-clock fault calendar. Times are in seconds."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
from math import ceil, floor, inf, isclose, isfinite, nextafter, ulp
from random import Random

from .config import (FaultCampaign, GlobalMaintenance, GradientBucketRetry, ProcessRestart,
                     ReplicaRestart, StepRetry, TrainingRecovery)
from .control_groups import CommunicationGroups
from .control_plane import ControlTiming, schedule_alarms
from .hccl_recovery import observe_hccl_stages
from .heartbeat import heartbeat_delay
from .recovery_latency import record_plane_latency


@dataclass(frozen=True)
class Placement:
    installed: int
    su_size: int
    cards_per_host: int
    spares_per_su: int
    # Active slots are in physical order, omitting reserved cards at each SU's end.
    unit_of_slot: tuple[int, ...]
    tokens_by_unit: tuple[int, ...]

    def count(self, scope):
        if scope == 'card':
            return self.installed
        if scope == 'host':
            return ceil(self.installed / self.cards_per_host)
        return self.installed // self.su_size if scope == 'su' else 1

    def members(self, scope, target):
        if scope == 'job':
            return range(self.installed)
        width = {'card': 1, 'host': self.cards_per_host, 'su': self.su_size}[scope]
        return range(target * width, min(self.installed, (target + 1) * width))

    def slot(self, card):
        domain, offset = divmod(card, self.su_size)
        width = self.su_size - self.spares_per_su
        slot = domain * width + offset
        return slot if offset < width and slot < len(self.unit_of_slot) else None

    def unit(self, card):
        slot = self.slot(card)
        return self.unit_of_slot[slot] if slot is not None else None


@dataclass(frozen=True, order=True, slots=True)
class Incident:
    at_s: float
    name: str
    target: int
    detect_s: float
    repair_s: float
    origin: str
    probe_wait_s: float | None = field(default=None, compare=False)
    queue_s: float = field(default=0., compare=False)
    dispatch_s: float = field(default=0., compare=False)


def _random_incidents(name, fault, count, horizon, rate, seed, keep=1.0):
    if not isfinite(rate):
        raise ValueError(f'Aggregate fault rate for {name} exceeds numeric range')
    if not rate or not keep:
        return
    rng = Random(seed)
    marks = Random('thin:' + seed)
    at = rng.expovariate(rate)
    while at <= horizon:
        target = rng.randrange(count)
        if keep == 1 or marks.random() < keep:
            yield Incident(at, name, target, fault.detect_s, fault.repair_s, 'poisson')
        following = at + rng.expovariate(rate)
        if following <= at:
            raise ValueError(f'Fault interarrival for {name} is below clock resolution')
        at = following


def fault_trace(spec: FaultCampaign, layout: Placement, trial: int, card_rate_factor=1.0):
    """Sample installed physical units on calendar time, independently of job policy."""
    events = []

    def resolve(event):
        fault = spec.faults[event.name]
        if not fault.heartbeat:
            return event
        delay, wait = heartbeat_delay(fault.heartbeat, event.at_s, event.target, layout.count(fault.scope))
        return replace(event, detect_s=delay, probe_wait_s=wait)

    for event in spec.trace:
        fault = spec.faults[event.fault]
        if event.target >= layout.count(fault.scope):
            raise ValueError(f'Fault {event.fault}: physical target {event.target} outside the installed layout')
        incident = Incident(event.at_s, event.fault, event.target,
                            fault.detect_s if event.detect_s is None else event.detect_s,
                            fault.repair_s if event.repair_s is None else event.repair_s, 'trace')
        events.append(resolve(incident) if event.detect_s is None else incident)
    for name, fault in sorted(spec.faults.items()):
        count = layout.count(fault.scope)
        rate = fault.rate_per_unit_hour * count / 3600
        factor = card_rate_factor if fault.scope == 'card' else 1
        seed = f'{spec.seed}/{trial}/{name}'
        # Couple sensitivities by thinning the baseline or superposing an independent stream.
        # The surviving baseline incidents retain both their timestamps and physical targets.
        events.extend(map(resolve, _random_incidents(name, fault, count, spec.horizon_s, rate, seed, min(1, factor))))
        if factor > 1:
            events.extend(map(resolve, _random_incidents(name, fault, count, spec.horizon_s,
                                                       (factor - 1) * rate, 'extra:' + seed)))
    events.sort()
    return events


@dataclass(slots=True)
class ReplicaStepProfile:
    active_replicas: int
    tokens_per_step: int
    global_microbatches_per_step: int | None
    max_microbatches_per_replica_step: int | None
    extra_step_s: float
    execution_s: float = 0.0
    committed_steps: int = 0
    retained_tokens: int = 0
    saved_tokens: int = 0

    def report(self):
        return {'active_replicas': self.active_replicas, 'tokens_per_step': self.tokens_per_step,
                'global_microbatches_per_step': self.global_microbatches_per_step,
                'max_microbatches_per_replica_step': self.max_microbatches_per_replica_step,
                'extra_step_s': self.extra_step_s, 'execution_s': self.execution_s,
                'committed_steps': self.committed_steps, 'retained_tokens': self.retained_tokens}


class Progress:
    """Only finished optimizer steps advance the data cursor. Checkpoints commit atomically."""

    def __init__(self, target, interval, write_s):
        self.target = target
        self.interval = interval
        self.write_s = write_s
        self.tokens = self.steps = self.saved_tokens = self.saved_steps = 0
        self.partial = 0.0
        self.partial_width = 0
        self.partial_profile = None
        self.partial_excluded = frozenset()
        self.profiles = {}
        self.write_left: float | None = 0.0
        self.checkpoints = 0
        self.writing_s = 0.0
        self.rollback_tokens = 0
        self.partial_lost = 0.0
        self.committed_widths = set()

    def _save(self, count=1):
        self.saved_tokens, self.saved_steps = self.tokens, self.steps
        self.checkpoints += count
        for profile in self.profiles.values():
            profile.saved_tokens = profile.retained_tokens

    def _record_steps(self, steps, width, profile):
        self.committed_widths.add(width)
        self.steps += steps
        committed = min(self.target - self.tokens, steps * width)
        self.tokens += committed
        if profile is not None:
            profile.committed_steps += steps
            profile.retained_tokens += committed

    def _commit(self, steps, width, profile):
        self._record_steps(steps, width, profile)
        if self.tokens < self.target and self.interval and self.steps % self.interval == 0:
            self.write_left = self.write_s
            if not self.write_left:
                self._save()

    def interrupt(self, *, rollback):
        self.partial_lost += self.partial * self.partial_width
        self.partial = 0.0
        if rollback:
            self.rollback_tokens += self.tokens - self.saved_tokens
            self.tokens, self.steps = self.saved_tokens, self.saved_steps
            for profile in self.profiles.values():
                profile.retained_tokens = profile.saved_tokens if self.saved_steps else 0
            self.write_left = 0.0
        elif self.write_left:
            # Retry the whole save with the writers present when training resumes.
            self.write_left = None

    def advance(self, now, end, routed_step_s, width, profile=None, excluded=()):
        """Batch complete steps and checkpoint cycles until the next external transition."""
        step_s = routed_step_s + (profile.extra_step_s if profile is not None else 0.0)
        if self.write_left is None:
            self.write_left = self.write_s
        first_commit = None
        first_start = None
        while now < end and self.tokens < self.target:
            available = end - now
            if self.write_left:
                spent = min(available, self.write_left)
                self.writing_s += spent
                self.write_left -= spent
                now = min(end, now + spent)
                if not self.write_left:
                    self._save()
                continue
            if self.partial:
                # Repaired replicas rejoin at the next step. Link rates can change mid-step.
                previous = self.partial_profile
                partial_step_s = routed_step_s + (previous.extra_step_s if previous is not None else 0.0)
                remaining = (1 - self.partial) * partial_step_s
                if previous is not None:
                    previous.execution_s += min(available, remaining)
                if available < remaining:
                    self.partial = min(nextafter(1.0, 0.0), self.partial + available / partial_step_s)
                    return end, first_commit, first_start
                now = min(end, now + remaining)
                self._commit(1, self.partial_width, previous)
                self.partial = 0.0
                if first_commit is None:
                    first_commit = now
                continue

            if first_start is None:
                first_start = now
            to_goal = (self.target - self.tokens + width - 1) // width
            if self.interval and self.steps == self.saved_steps:
                cycle_s = self.interval * step_s + self.write_s
                cycles = min(floor(available / cycle_s), (to_goal - 1) // self.interval)
                if cycles:
                    if first_commit is None:
                        first_commit = now + step_s
                    count = cycles * self.interval
                    self._record_steps(count, width, profile)
                    self._save(cycles)
                    if profile is not None:
                        profile.execution_s += count * step_s
                    self.writing_s += cycles * self.write_s
                    now = min(end, now + cycles * cycle_s)
                    continue
            count = min(to_goal, floor(nextafter(available / step_s, inf)))
            if self.interval:
                count = min(count, self.interval - self.steps % self.interval)
            if not count:
                self.partial = min(nextafter(1.0, 0.0), available / step_s)
                self.partial_width = width
                self.partial_profile = profile
                self.partial_excluded = frozenset(excluded)
                if profile is not None:
                    profile.execution_s += available
                return end, first_commit, first_start
            if first_commit is None:
                first_commit = min(end, now + step_s)
            now = min(end, now + count * step_s)
            self._commit(count, width, profile)
            if profile is not None:
                profile.execution_s += count * step_s
        return now, first_commit, first_start


@dataclass(frozen=True, slots=True)
class Worker:
    unit: int
    available: float
    swapped: bool


class Recovery:
    """Map physical outages to the currently bound workers and runnable recovery units."""

    def __init__(self, layout: Placement, policy: TrainingRecovery, scale, host_checkpoint=None, operators=None,
                 *, control_plane_factor=1., data_plane_factor=1., groups=None):
        self.layout, self.policy = layout, policy
        self.control_scale = scale * control_plane_factor
        self.data_scale = scale * data_plane_factor
        # A faster controller does not shorten the physical repair itself.
        self.repair_scale = scale
        if policy.control_plane and groups is None:
            groups = CommunicationGroups.from_sizes([], len(layout.unit_of_slot))
        self.timing = ControlTiming(policy.control_plane, groups, self.control_scale)
        self.host_checkpoint = host_checkpoint
        self.operators = operators
        self.checkpoint_lost_at = None
        self.contaminations = []
        self.detection_at = inf
        self.barrier = 0.0
        self.global_restart = False
        self.units = {}  # unavailable recovery unit -> earliest time it can contribute
        self.degradations = {}  # named compute or link impairment -> physical repair time
        self.binding = {}  # physical card -> original active slot after swaps
        self.free_spares = {}
        self.physical_down = {}
        self.swaps = self.spare_misses = 0

    def refresh(self, now):
        if self.operators is not None:
            ready = self.operators.peer_until
            if 0 < ready - now <= ulp(now) + ulp(ready):
                # Equivalent sums of control durations can differ by one ULP.
                if self.barrier == ready:
                    self.barrier = now
                self.operators.peer_until = now
            self.operators.observe_copy(now)
        self.units = {unit: at for unit, at in self.units.items() if at > now}
        self.degradations = {name: at for name, at in self.degradations.items() if at > now}
        if self.barrier <= now:
            self.global_restart = False

    def next_transition(self, now):
        local = max(self.operators.bucket_until, self.operators.peer_until) if self.operators else 0.
        return min((t for t in (self.barrier, self.detection_at, local, *self.units.values(), *self.degradations.values())
                    if t > now), default=inf)

    def at_full_capacity(self, now):
        return (not (self.units or self.degradations or self.contaminations) and self.barrier <= now
                and (self.operators is None or max(self.operators.bucket_until, self.operators.peer_until) <= now))

    def _pool(self, domain):
        if domain not in self.free_spares:
            end = (domain + 1) * self.layout.su_size
            self.free_spares[domain] = set(range(end - self.layout.spares_per_su, end))
        return self.free_spares[domain]

    def _slot(self, card):
        return self.binding.get(card, self.layout.slot(card))

    def mark_outages(self, now, simultaneous, faults):
        """A spare hit by another root cause at this instant cannot be reserved."""
        if self.operators is not None and self.operators.replica is not None:
            losses = [e for e in simultaneous if not faults[e.name].is_degradation]
            self.offline = {rank for event in losses
                            for rank in self.layout.members(faults[event.name].scope, event.target)}
            self.peer_batch = ()
            self.peer_leader = None
            if len(losses) > 1 and all(isinstance(self.policy.actions[e.name], ReplicaRestart) for e in losses):
                self.peer_batch = losses
        if self.policy.spares_per_su:
            for event in simultaneous:
                fault = faults[event.name]
                if not fault.is_degradation and fault.scope != 'job' and fault.behavior != 'silent_corruption':
                    repaired = now + event.detect_s * self.control_scale + event.repair_s * self.repair_scale
                    for card in self.layout.members(fault.scope, event.target):
                        self.physical_down[card] = max(self.physical_down.get(card, 0), repaired)

    def _spare_batch(self, members, now, control, repaired, cold_s, link_saving, standby_override):
        """Minimize the last worker's readiness including the remaining launch waves."""
        available = {}
        for card in members:
            if self._slot(card) is not None:
                available[card] = max(control, repaired, self.physical_down.get(card, 0))
        prepare = cold_s + max(0., link_saving)
        slots = self.policy.control_plane.launch_parallelism or len(available)
        switch = control + self.policy.swap_s * self.control_scale
        # For any given number of swaps, replace the slowest eligible workers first.
        pools = {}
        candidates = []
        fixed = control
        for card in sorted(available, key=available.get, reverse=True):
            su = card // self.layout.su_size
            if su not in pools:
                pools[su] = sorted((p for p in self._pool(su) if p not in members and
                                    self.physical_down.get(p, -inf) + prepare <= now), reverse=True)
            if pools[su]:
                candidates.append((card, pools[su].pop()))
            else:
                fixed = max(fixed, available[card])
        self.spare_misses += len(available) - len(candidates)

        def finish(swaps):
            last = available[candidates[swaps][0]] if swaps < len(candidates) else control
            cold = len(available) - swaps
            launch = ceil(cold / slots) * cold_s if cold else 0.
            delta = -link_saving if not cold and standby_override else self.timing.swap_delta_s(swaps)
            return max(fixed, last, switch if swaps else control) + launch + delta

        count = min(range(len(candidates) + 1), key=finish)
        return dict(candidates[:count])

    def _workers(self, now, control, repaired, members, *, use_spares=False, standby=None):
        """Reserve healthy local spares, comparing time to usable workers on each path."""
        cold_s = standby.restart_s * self.control_scale if standby else 0.0
        link_saving = ((standby.rebuild_s - standby.standby_rebuild_s) * self.control_scale
                       if standby and standby.standby_rebuild_s is not None else 0.0)
        prepare_s = cold_s + max(0.0, link_saving)
        batch = None
        if use_spares and self.policy.control_plane and (self.timing.snapshot_setup or
                (standby and self.policy.control_plane.launch_parallelism and len(members) > 1)):
            batch = self._spare_batch(members, now, control, repaired, cold_s, link_saving,
                                      standby is not None and standby.standby_rebuild_s is not None)
        workers = []
        for card in members:
            slot = self._slot(card)
            if slot is None:
                continue
            unit = self.layout.unit_of_slot[slot]
            available = max(control, repaired, self.physical_down.get(card, 0))
            swapped = False
            if use_spares:
                spares = self._pool(card // self.layout.su_size)
                # A returned standby must finish prewarming after its last physical outage.
                spare = (batch.get(card) if batch is not None else
                         min((p for p in spares if self.physical_down.get(p, -inf) + prepare_s <= now
                              and p not in members), default=None))
                switch_at = control + self.policy.swap_s * self.control_scale
                if spare is not None and (batch is not None or switch_at < available + cold_s + link_saving):
                    self.binding[card], self.binding[spare] = None, slot
                    spares.remove(spare)
                    spares.add(card)
                    self.swaps += 1
                    available = switch_at
                    swapped = True
                elif spare is None and batch is None:
                    self.spare_misses += 1
            workers.append(Worker(unit, available, swapped))
        return workers

    def _tiered_fault(self, record, action, progress):
        now, detected = record['at_s'], record['detection_due_s']
        repaired = record['physical_repair_due_s']
        dispatch = record.get('dispatch_due_s', detected)
        if isinstance(action, ReplicaRestart) and self.peer_batch:
            repaired = max(now + e.detect_s + e.repair_s for e in self.peer_batch)
            dispatch = max(now + e.detect_s + e.queue_s + e.dispatch_s for e in self.peer_batch)
            actions = [self.policy.actions[e.name] for e in self.peer_batch]
            action = action.model_copy(update={'restart_s': max(a.restart_s for a in actions),
                                               'rebuild_s': max(a.rebuild_s for a in actions)})
            record['recovery_targets'] = sorted(self.offline)
        conflicting = self.operators is not None and self.operators.peer_until > now
        if conflicting:
            # The new interruption invalidates the outstanding peer generation.
            # Finish repairing the slot and recover a single durable version.
            self.operators.observe_copy(now, stop=True)
            self.barrier = max(now, self.operators.peer_control_until)
        if isinstance(action, GradientBucketRetry):
            if not conflicting and self.operators.retry_bucket(record, action, self.timing):
                return record
            # No recoverable collective in flight. The transient fault still
            # permits recovery at the previous resident optimizer boundary.
            action = StepRetry(kind='step_retry', rollback_s=action.rebuild_s)
        # Repairs run on calendar time. Collective membership / checkpoint transitions are serialized.
        control = max(dispatch, self.barrier)
        if self.operators is not None:
            control = max(control, self.operators.bucket_control_until)
        active = len(self.layout.unit_of_slot)
        members = record.get('recovery_targets') or self.layout.members(record['scope'], record['target'])
        slots = None
        if record['scope'] != 'job':
            slots = [slot for card in members if (slot := self._slot(card)) is not None]
            if not slots:
                return {**record, 'effect': 'standby_only'}
        if isinstance(action, GlobalMaintenance):
            slots = None
        control, rebuild_s = self.timing.plan(record, control, slots, getattr(action, 'rebuild_s', None))
        if isinstance(action, ReplicaRestart):
            if self.peer_batch:
                control = max(control, repaired)
            launch = self.timing.launch(record, len(slots), action.restart_s)
            planned = action.model_copy(update={'restart_s': launch, 'rebuild_s': rebuild_s})
            if self.operators.recover_replica(record, planned, self.offline, control, conflicting or self.barrier > now):
                targets = record.get('recovery_targets', [record['target']])
                record['affected_units'] = sorted({self.layout.unit(rank) for rank in targets})
                if record['effect'] == 'replica_restart':
                    self.barrier = self.operators.peer_until
                return record
            action = ProcessRestart(kind='process_restart', restart_s=action.restart_s, rebuild_s=rebuild_s)
        process = isinstance(action, ProcessRestart)
        if record['scope'] == 'job':
            n_affected, n_swapped = active, 0
            affected_units = range(len(self.layout.tokens_by_unit))
            available = max(control, repaired)
        else:
            standby = (action.model_copy(update={'rebuild_s': rebuild_s})
                       if process and action.replacement == 'hot_standby' else None)
            workers = self._workers(now, control, repaired, members,
                                    use_spares=process and action.replacement != 'in_place',
                                    standby=standby)
            n_affected, n_swapped = len(workers), sum(w.swapped for w in workers)
            affected_units = sorted({w.unit for w in workers})
            available = max(w.available for w in workers)

        readers, restarted = n_affected, 0
        rollback_s = maintenance_s = reschedule_s = restart_s = 0.0
        if isinstance(action, StepRetry):
            rollback_s = action.rollback_s
            if action.state_source == 'resident':
                readers = 0
        elif isinstance(action, GlobalMaintenance):
            restarted = readers = active
            maintenance_s = action.maintenance_s
            restart_s = self.timing.launch(record, restarted, action.restart_s)
            reschedule_s = action.reschedule_s
        else:
            warm = n_swapped if action.replacement == 'hot_standby' else 0
            restarted = n_affected - warm
            restart_s = self.timing.launch(record, restarted, action.restart_s)
            if not restarted and action.standby_rebuild_s is not None:
                rebuild_s = action.standby_rebuild_s
                if 'control_detail' in record:
                    detail = record['control_detail']
                    detail.update(rebuild_s=rebuild_s * self.control_scale, standby_override=True)
                    detail.pop('rebuild_bytes', None)
                    detail.pop('rebuild_waves', None)
                    detail.pop('hccl', None)
            elif n_swapped:
                rebuild_s = self.timing.after_swaps(record, slots, n_swapped, rebuild_s)
        # Surviving ranks can keep their state only if it matches the completed host generation.
        if (conflicting or record.get('fallback_reason') == 'optimizer_update_in_progress'
                or (readers and progress.steps != progress.saved_steps)):
            readers = active
        previous_steps, previous_tokens = progress.steps, progress.tokens
        interrupted_step = progress.steps + 1 if progress.partial else None
        partial_before = progress.partial_lost
        progress.interrupt(rollback=bool(readers))
        phases = {
            'detection': detected - now, 'control_wait': control - detected, 'worker_wait_or_switch': available - control,
            'step_rollback': rollback_s * self.control_scale, 'maintenance': maintenance_s * self.control_scale,
            'reschedule': reschedule_s * self.control_scale, 'process_restart': restart_s * self.control_scale,
            'rebuild': rebuild_s * self.control_scale,
        }
        process_ready = available + phases['step_rollback'] + phases['maintenance'] + phases['reschedule'] + phases['process_restart']
        linked = process_ready + phases['rebuild']
        if self.operators is not None and readers:
            ranks = tuple(range(active)) if readers == active else tuple(members)
            phases['host_load'], restored_bytes = self.operators.restore(linked, ranks)
        else:
            phases['host_load'] = self.host_checkpoint.transfer_s(readers) * self.data_scale if readers else 0.0
            restored_bytes = readers * self.host_checkpoint.shard_bytes if readers else 0
        self.barrier = linked + phases['host_load']
        return {**record, 'effect': action.kind, 'affected_units': list(affected_units),
                'affected_ranks': n_affected, 'swapped_ranks': n_swapped, 'restarted_ranks': restarted,
                'host_restore_ranks': readers, 'host_restore_bytes': restored_bytes,
                'interrupted_step': interrupted_step, 'resume_step': progress.steps, 'resume_tokens': progress.tokens,
                'rollback_steps': previous_steps - progress.steps, 'rollback_tokens': previous_tokens - progress.tokens,
                'discarded_partial_token_equivalent': progress.partial_lost - partial_before,
                'phase_durations_s': phases, 'workers_available_due_s': available, 'process_ready_due_s': process_ready,
                'communication_ready_due_s': linked, 'state_loaded_due_s': self.barrier}

    def _contaminate(self, record, progress):
        members = self.layout.members(record['scope'], record['target'])
        affected = [self.layout.unit_of_slot[slot] for card in members if (slot := self._slot(card)) is not None]
        if not affected:
            return {**record, 'effect': 'standby_only'}
        first = self.contaminations[0] if self.contaminations else None
        record.update(effect='trusted_rollback', affected_ranks=len(affected), affected_units=sorted(set(affected)),
                      quarantined_at_s=None,
                      trusted_checkpoint_step=first['trusted_checkpoint_step'] if first else progress.saved_steps,
                      trusted_checkpoint_tokens=first['trusted_checkpoint_tokens'] if first else progress.saved_tokens)
        self.contaminations.append(record)
        self.detection_at = min(self.detection_at, record['detection_due_s'])
        return record

    def detect_corruption(self, now, progress):
        if now < self.detection_at:
            return
        # All descendants share the last trusted generation. Quarantine at the first alarm,
        # then wait for every implicated source to be diagnosed and corrected before loading it.
        first = self.contaminations[0]
        prev_steps, prev_tokens = progress.steps, progress.tokens
        latest_written = progress.saved_steps
        progress.saved_steps = first['trusted_checkpoint_step']
        progress.saved_tokens = first['trusted_checkpoint_tokens']
        partial_before = progress.partial_lost
        progress.interrupt(rollback=True)
        dispatch = max(row.get('dispatch_due_s', row['detection_due_s']) for row in self.contaminations)
        fixed = max(self.policy.actions[row['fault']].rebuild_s for row in self.contaminations)
        decision, rebuild = self.timing.plan(first, max(self.barrier, dispatch), None, fixed)
        available = max(decision, max(row['physical_repair_due_s'] for row in self.contaminations))
        rebuild_s = rebuild * self.control_scale
        readers = len(self.layout.unit_of_slot)
        linked = available + rebuild_s
        load_s = self.host_checkpoint.transfer_s(readers) * self.data_scale
        self.barrier = linked + load_s
        for row in self.contaminations:
            if row is not first:
                self._share_plan(row, first)
            row.update(quarantined_at_s=now, resume_step=progress.steps, resume_tokens=progress.tokens,
                       latest_written_checkpoint_at_quarantine=latest_written,
                       phase_durations_s={'latent': now - row['at_s'], 'quarantine_wait': available - now,
                                          'rebuild': rebuild_s, 'host_load': load_s},
                       rollback_steps=prev_steps - progress.steps if row is first else 0,
                       rollback_tokens=prev_tokens - progress.tokens if row is first else 0,
                       discarded_partial_token_equivalent=progress.partial_lost - partial_before if row is first else 0,
                       host_restore_ranks=readers if row is first else 0,
                       host_restore_bytes=readers * self.host_checkpoint.shard_bytes if row is first else 0,
                       workers_available_due_s=available, communication_ready_due_s=linked, state_loaded_due_s=self.barrier)
        self.contaminations.clear()
        self.detection_at = inf

    @staticmethod
    def _share_plan(record, leader):
        # Alarms have individual detection and dispatch times, then a common recovery.
        if 'control_detail' in leader and 'control_detail' in record:
            individual = {'detection_source', 'detection_s', 'probe_wait_s', 'queue_s', 'dispatch_s', 'barrier_wait_s'}
            record['control_detail'].update({k: v for k, v in leader['control_detail'].items() if k not in individual})
        if 'decision_start_due_s' in leader and 'dispatch_due_s' in record:
            record['decision_start_due_s'] = leader['decision_start_due_s']
            record['control_detail']['barrier_wait_s'] = leader['decision_start_due_s'] - record['dispatch_due_s']
        if 'membership_ready_due_s' in leader:
            record['membership_ready_due_s'] = leader['membership_ready_due_s']

    def fault(self, event, fault, progress):
        now = event.at_s
        detected = now + event.detect_s * self.control_scale
        repaired = detected + event.repair_s * self.repair_scale
        record = {'at_s': now, 'fault': event.name, 'scope': fault.scope, 'target': event.target, 'origin': event.origin,
                  'detection_due_s': detected, 'physical_repair_due_s': repaired,
                  'first_commit_at_s': None, 'full_capacity_at_s': None, 'full_throughput_at_s': None}
        dispatch = detected + event.queue_s + event.dispatch_s
        if self.policy.control_plane or fault.heartbeat:
            source = 'fixed'
            if fault.heartbeat:
                source = 'heartbeat' if event.probe_wait_s is not None else 'trace_override'
            detail = dict(detection_source=source, detection_s=event.detect_s * self.control_scale)
            if event.probe_wait_s is not None:
                detail['probe_wait_s'] = event.probe_wait_s * self.control_scale
            if not fault.is_degradation or fault.reroute:
                detail.update(queue_s=event.queue_s, dispatch_s=event.dispatch_s)
                record['dispatch_start_due_s'] = detected + event.queue_s
                record['dispatch_due_s'] = dispatch
            record['control_detail'] = detail
        if self.checkpoint_lost_at is not None:
            return {**record, 'effect': 'job_unrecoverable'}
        if fault.destroys_host_checkpoint:
            self.checkpoint_lost_at = now
            self.contaminations.clear()
            self.detection_at = inf
            self.barrier = inf
            lost = progress.tokens
            progress.saved_steps = progress.saved_tokens = 0
            progress.interrupt(rollback=True)
            return {**record, 'effect': 'host_checkpoint_lost', 'rollback_tokens': lost}
        if fault.behavior == 'silent_corruption':
            return self._contaminate(record, progress)
        if fault.is_degradation:
            self.degradations[event.name] = max(self.degradations.get(event.name, 0), repaired)
            effect = 'bandwidth_degraded' if fault.scope == 'link' else 'compute_degraded'
            if fault.reroute is not None:
                cut = now if fault.bandwidth_fraction == 0 else detected
                if cut < repaired:
                    record.update(route_cut_due_s=cut, backup_ready_due_s=dispatch + fault.reroute.switch_s,
                                  chunk_bytes=fault.reroute.chunk_bytes)
                    effect = 'link_reroute'
            return {**record, 'effect': effect}
        if self.policy.mode == 'tiered':
            action = self.policy.actions[event.name]
            if isinstance(action, ReplicaRestart) and self.peer_batch:
                if self.peer_leader is not None:
                    # Count a shared recovery once, but keep per-root milestones.
                    index, leader = self.peer_leader
                    self._share_plan(record, leader)
                    record.update(effect=leader['effect'], shared_recovery_with=index,
                                  host_restore_bytes=0, host_restore_ranks=0, rollback_tokens=0, rollback_steps=0)
                    if 'donors_by_target' in leader:
                        record['donors'] = leader['donors_by_target'][str(event.target)]
                    if 'fallback_reason' in leader:
                        record['fallback_reason'] = leader['fallback_reason']
                    return record
                result = self._tiered_fault(record, action, progress)
                self.peer_leader = self.operators.incident, result
                return result
            return self._tiered_fault(record, action, progress)
        members = self.layout.members(fault.scope, event.target)
        slots = [slot for card in members if (slot := self._slot(card)) is not None]
        if not slots:
            return {**record, 'effect': 'standby_only'}
        newly_out = {self.layout.unit_of_slot[slot] for slot in slots} - self.units.keys()
        global_restart = (self.policy.mode != 'replica_isolation' or self.global_restart
                          or len(self.units) + len(newly_out) == len(self.layout.tokens_by_unit))
        isolate = not global_restart and bool(newly_out) and not (progress.partial and newly_out <= progress.partial_excluded)
        start = max(dispatch, self.barrier) if global_restart and self.policy.control_plane else dispatch
        decision, rebuild = self.timing.plan(record, start, None if global_restart else slots,
                                             self.policy.rebuild_s, job_membership=isolate)
        # Survivor membership change can overlap repair and catch-up of the failed domain.
        workers = self._workers(now, dispatch if isolate else decision, repaired, members,
                                use_spares=self.policy.mode == 'local_spare' and fault.scope != 'job')
        ready = {}
        for worker in workers:
            ready[worker.unit] = max(ready.get(worker.unit, 0), worker.available)
        if self.policy.mode == 'local_spare':
            rebuild = self.timing.after_swaps(record, None, sum(w.swapped for w in workers), rebuild)
        rebuild_s = rebuild * self.control_scale
        restore_s = self.policy.restore_s
        if global_restart and self.operators is not None:
            # A second recovery uses the same communicator and checkpoint resources.
            active = len(self.layout.unit_of_slot)
            available = max(self.barrier, max(ready.values()))
            before = progress.steps
            progress.interrupt(rollback=True)
            restore_s, size = self.operators.restore(available + rebuild_s, tuple(range(active)))
            record.update(host_restore_ranks=active, host_restore_bytes=size, rollback_steps=before - progress.steps)
            ready = dict.fromkeys(ready, available)
        elif global_restart and self.host_checkpoint:
            restore_s = self.host_checkpoint.transfer_s(len(self.layout.unit_of_slot))
        load_s = restore_s * self.data_scale
        for unit, at in ready.items():
            self.units[unit] = max(self.units.get(unit, 0), at + rebuild_s + load_s)
        if global_restart:
            self.global_restart = True
            self.barrier = max(self.barrier, *self.units.values())
            if self.operators is None:
                progress.interrupt(rollback=True)
        elif isolate:
            # A repaired replica may fail again before joining the in-flight step.
            record['isolation_ready_due_s'] = decision + self.policy.isolate_s * self.control_scale
            self.barrier = max(self.barrier, record['isolation_ready_due_s'])
            progress.interrupt(rollback=False)
        available = max(ready.values())
        return {**record, 'workers_available_due_s': available,
                'communication_ready_due_s': available + rebuild_s,
                'state_loaded_due_s': available + rebuild_s + load_s,
                'effect': 'global_restart' if global_restart else 'replica_offline',
                'affected_units': sorted(ready)}


def _replica_profile(policy, profiles, total, live, width, healthy_width, healthy_step_s):
    """Freeze integer microbatch assignment when the optimizer step starts."""
    key = live, width
    if key not in profiles:
        microbatches = policy.microbatches_per_replica_step
        global_count = live * microbatches if microbatches is not None else None
        maximum = microbatches
        extra_s = 0.0
        if policy.isolation_batch_policy == 'fixed_reshuffle' and live < total:
            width = healthy_width
            global_count = total * microbatches
            maximum = (global_count + live - 1) // live
            extra_s = (healthy_step_s * policy.redistributable_step_fraction * (maximum / microbatches - 1)
                       + policy.reshuffle_overhead_s)
        profiles[key] = ReplicaStepProfile(live, width, global_count, maximum, extra_s)
    return profiles[key]


def _observe_runnable(pending, now):
    latent = []
    for record in pending:
        interruption = record.get('quarantined_at_s') if record['effect'] == 'trusted_rollback' else record['at_s']
        if interruption is None:
            latent.append(record)
        else:
            record['training_runnable_at_s'] = now
            record['interruption_stall_s'] = now - interruption
    return latent


def simulate_trial(campaign, policy, layout, target, step_time, events, *, recovery_factor=1.0, operators=None,
                   control_plane_factor=1., data_plane_factor=1., groups=None):
    """Replay one installed-fleet trace; repairs and faults continue during job stalls."""
    campaign.check_policy(policy)
    host = campaign.host_checkpoint
    if operators is not None and (recovery_factor, control_plane_factor, data_plane_factor) != (1., 1., 1.):
        raise ValueError('Recovery time factors require a step-based study. Configure operator resource rates directly.')
    recovery = Recovery(layout, policy, recovery_factor, host, operators,
                        control_plane_factor=control_plane_factor, data_plane_factor=data_plane_factor, groups=groups)
    if policy.control_plane:
        events = schedule_alarms(events, campaign.faults, layout, policy.control_plane.scheduler, recovery.control_scale)
    if operators is not None:
        operators.bind_routes(events)
    active = len(layout.unit_of_slot)
    replicas = len(layout.tokens_by_unit)
    isolated = policy.mode == 'replica_isolation'
    wait_for_all = policy.isolation_batch_policy == 'wait_for_all'
    if policy.isolation_batch_policy == 'fixed_reshuffle' and len(set(layout.tokens_by_unit)) != 1:
        raise ValueError('fixed_reshuffle requires equal healthy token contributions per replica')
    write_s = host.transfer_s(active, write=True) if host else campaign.checkpoint_write_s
    shards_by_unit = (Counter(layout.unit_of_slot)
                      if host and isolated and not wait_for_all else None)
    work = operators if operators is not None else Progress(target, campaign.checkpoint_interval_steps, write_s)
    healthy_width = sum(layout.tokens_by_unit)
    healthy_step_s = step_time(())
    now = stalled = degraded = 0.0
    verification_wait = 0.0
    stall_episodes = 0
    was_stalled = False
    index = 0
    records, wait_commit, wait_full, wait_step = [], [], [], []
    wait_runnable = []
    effects = defaultdict(int)
    while now < campaign.horizon_s and (work.tokens < target or recovery.contaminations):
        recovery.refresh(now)
        start = index
        while index < len(events) and events[index].at_s <= now:
            index += 1
        simultaneous = events[start:index]
        recovery.mark_outages(now, simultaneous, campaign.faults)
        for event in simultaneous:
            if operators is not None:
                operators.incident = len(records) + 1
            row = recovery.fault(event, campaign.faults[event.name], work)
            effects[row['effect']] += 1
            records.append(row)
            if row['effect'] != 'standby_only':
                row.update(training_runnable_at_s=None, interruption_stall_s=None)
                wait_runnable.append(row)
                wait_commit.append(row)
                wait_full.append(row)
                wait_step.append(row)
        recovery.detect_corruption(now, work)
        recovery.refresh(now)
        if recovery.at_full_capacity(now):
            for row in wait_full:
                row['full_capacity_at_s'] = now
            wait_full.clear()
        stop = min(campaign.horizon_s, recovery.next_transition(now),
                   events[index].at_s if index < len(events) else inf)
        if operators is not None and operators.network is not None:
            operators.active_routes, operators.switching, boundary = operators.calendar.epoch(now)
            stop = min(stop, boundary)
        if recovery.barrier > now or (wait_for_all and recovery.units):
            if not was_stalled:
                stall_episodes += 1
            was_stalled = True
            stalled += stop - now
            now = stop
            continue
        was_stalled = False
        if wait_runnable:
            wait_runnable = _observe_runnable(wait_runnable, now)
        if work.tokens == target:
            # A nominally finished run still needs its silent-corruption check.
            verification_wait += stop - now
            now = stop
            continue
        width = healthy_width - sum(layout.tokens_by_unit[u] for u in recovery.units)
        degradations = tuple(sorted(recovery.degradations))
        duration = (step_time(degradations, operators.active_routes)
                    if operators is not None and operators.active_routes else step_time(degradations))
        profile = None
        if isolated:
            profile = _replica_profile(policy, work.profiles, replicas, replicas - len(recovery.units),
                                       width, healthy_width, healthy_step_s)
            width = profile.tokens_per_step
        first_width = work.partial_width if work.partial else width
        if shards_by_unit is not None:
            writers = active - sum(shards_by_unit[u] for u in recovery.units)
            work.write_s = host.transfer_s(writers, write=True)
        if operators is not None:
            operators.degradations = degradations
        end, first_commit, first_start = work.advance(now, stop, duration, width, profile, recovery.units)
        if recovery.units or recovery.degradations or (operators and max(operators.bucket_until, operators.peer_until) > now):
            degraded += end - now
        elif first_start is not None and not recovery.contaminations:
            for row in wait_step:
                row['full_throughput_at_s'] = first_start
            wait_step.clear()
        if first_commit is not None and not recovery.contaminations:
            for row in wait_commit:
                row['first_commit_at_s'] = first_commit
                row['first_commit_tokens'] = first_width
            wait_commit.clear()
        now = end
    recovery.detect_corruption(now, work)
    recovery.refresh(now)
    if recovery.barrier <= now and not (wait_for_all and recovery.units):
        _observe_runnable(wait_runnable, now)
    if recovery.at_full_capacity(now):
        for incident in wait_full:
            incident['full_capacity_at_s'] = now
    recovery_cutoff = now if recovery.checkpoint_lost_at is None else recovery.checkpoint_lost_at
    if operators is not None:
        # Close any partial attempt before reading local completion times.
        ledger = operators.finish(now, healthy_width)
        if operators.network is not None:
            operators.observe_reroutes(records, recovery_cutoff)
    for incident in records:
        if 'shared_recovery_with' in incident:
            leader = records[incident['shared_recovery_with'] - 1]
            for key in ('workers_available_at_s', 'process_ready_at_s', 'communication_ready_at_s',
                        'state_loaded_at_s', 'rejoined_at_s', 'resume_step', 'resume_tokens'):
                incident[key] = leader.get(key)
        for observed, due in (('detected_at_s', 'detection_due_s'), ('physical_repaired_at_s', 'physical_repair_due_s'),
                              ('dispatch_started_at_s', 'dispatch_start_due_s'), ('dispatched_at_s', 'dispatch_due_s'),
                              ('decision_started_at_s', 'decision_start_due_s'), ('membership_ready_at_s', 'membership_ready_due_s'),
                              ('workers_available_at_s', 'workers_available_due_s'), ('process_ready_at_s', 'process_ready_due_s'),
                              ('communication_ready_at_s', 'communication_ready_due_s'), ('state_loaded_at_s', 'state_loaded_due_s'),
                              ('isolation_ready_at_s', 'isolation_ready_due_s'),
                              ('route_cut_at_s', 'route_cut_due_s'), ('backup_ready_at_s', 'backup_ready_due_s')):
            if due in incident:
                cutoff = now if observed in ('detected_at_s', 'physical_repaired_at_s') else recovery_cutoff
                incident[observed] = incident[due] if incident[due] <= cutoff else None
        observe_hccl_stages(incident, recovery_cutoff)
        record_plane_latency(incident)
    trusted = recovery.contaminations[0]['trusted_checkpoint_tokens'] if recovery.contaminations else None
    retained_tokens = work.tokens if trusted is None else trusted
    ideal_s = retained_tokens * healthy_step_s / healthy_width
    idle_spare_hours = (layout.installed - active) * now / 3600
    reserved_hours = layout.installed // layout.su_size * layout.spares_per_su * now / 3600
    active_loss_hours = active * (now - ideal_s) / 3600
    if active_loss_hours < 0 and isclose(now, ideal_s, rel_tol=1e-14):
        active_loss_hours = 0.0
    row = {'completed': retained_tokens == target, 'unrecoverable': recovery.checkpoint_lost_at is not None,
           'wall_s': now, 'net_tokens': retained_tokens,
           'net_tokens_s': retained_tokens / now, 'effective_training_fraction': ideal_s / now,
           'lost_card_hours': idle_spare_hours + active_loss_hours, 'reserved_card_hours': reserved_hours,
           'unassigned_card_hours': idle_spare_hours - reserved_hours,
           'active_loss_card_hours': active_loss_hours,
           'rollback_tokens': work.rollback_tokens, 'discarded_partial_token_equivalent': work.partial_lost,
           'observed_tokens_per_committed_step': sorted(work.committed_widths),
           'checkpoint_write_s': work.writing_s, 'durable_checkpoints': work.checkpoints,
           'durable_tokens': work.saved_tokens if trusted is None else trusted,
           'global_stall_s': stalled, 'global_stall_episodes': stall_episodes,
           'degraded_window_s': degraded,
           'faults_observed': index, 'effects': dict(effects), 'spare_swaps': recovery.swaps,
           'spare_misses': recovery.spare_misses}
    if isolated:
        row['replica_step_profiles'] = [p.report() for _, p in sorted(work.profiles.items()) if p.execution_s > 0]
    if any(f.behavior == 'silent_corruption' for f in campaign.faults.values()):
        row.update(pending_rollback_tokens=work.tokens - retained_tokens, verification_wait_s=verification_wait)
    if operators is not None:
        row['operator_recovery'] = ledger
    return row, records


def trace_digest(events):
    digest = sha256()
    for e in events:
        digest.update(json.dumps((e.at_s, e.name, e.target, e.detect_s, e.repair_s, e.origin),
                                 separators=(',', ':')).encode())
        digest.update(b'\n')
    return digest.hexdigest()


def summarize(trials):
    """Censored and unrecoverable trials sort beyond all observed completions."""
    result = {'trials': len(trials), 'completed': sum(r['completed'] for r in trials)}
    result['unrecoverable'] = sum(r.get('unrecoverable', False) for r in trials)
    result['censored'] = result['trials'] - result['completed'] - result['unrecoverable']
    for key in ('wall_s', 'net_tokens_s', 'effective_training_fraction', 'lost_card_hours', 'rollback_tokens',
                'global_stall_s', 'checkpoint_write_s'):
        values = sorted(r[key] for r in trials if key != 'wall_s' or r['completed'])
        for label, q in (('p50', 0.50), ('p95', 0.95)):
            rank = ceil(q * len(trials))
            result[f'{key}_{label}'] = values[rank - 1] if rank <= len(values) else None
    return result
