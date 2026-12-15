"""Operator accounting near physical failures, with bulk advancement between them."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace
from heapq import merge
from itertools import islice
from math import floor, inf, isclose, nextafter, ulp
from operator import itemgetter

from .bucket_retry import BucketWork, retry_graph
from .config import GradientBucketRetry, ReplicaRestart, StepRetry
from .core import Graph
from .engine import simulate
from .expert_recovery import ReplicaWork, replay_graph
from .expert_snapshots import protect_experts
from .gradient_buckets import protect_buckets
from .recovery_transfers import RecoveryTransfers
from .replica_transfers import ReplicaTransfers
from .reliability import Progress
from .reroute_routes import alternate_transfers
from .route_schedule import RouteCalendar, steady_routes


WORK = ('npu_flops', 'hbm_bytes', 'host_dram_bytes', 'network_payload_bytes',
        'network_physical_bytes', 'h2d_bytes', 'd2h_bytes')


def resource_limits(campaign, names):
    limits = {}
    for name in names:
        fault = campaign.faults[name]
        for key in fault.resources:
            fraction = fault.capacity_fraction or fault.bandwidth_fraction
            # A complete outage moves all matching sends off this resource
            # immediately. No zero-capacity resource is handed to the engine.
            if fraction:
                limits[key] = min(limits.get(key, 1.), fraction)
    return limits


@dataclass
class Execution:
    duration: float
    count: int
    totals: dict
    rows: list
    network: dict | None
    buckets: BucketWork | None
    replica: ReplicaWork | None
    retries: dict[tuple[str, float], tuple[int, float | None]]


def _network_counters():
    return dict(interrupted_flows=0, rerouted_flows=0, rerouted_payload_bytes=0.,
                retransmitted_bytes=0., link_bytes={})


def _add_network(target, source, count):
    if source is None or not count:
        return
    for key, value in source.items():
        if key == 'link_bytes':
            links = target[key]
            for name, amount in value.items():
                links[name] = links.get(name, 0.) + amount * count
        else:
            target[key] += value * count


def _execute(graph, limit, stop=None, *, windows=(), track_links=False):
    """Keep the engine's service fraction, including contended, partially sent flows."""
    result = simulate(graph, retain_event_payload=False, stop_at_s=stop, reroutes=windows)
    if result['status'] not in ('feasible', 'interrupted'):
        raise ValueError(f"Operator recovery execution failed: {result['diagnostics']}")
    events = {e.id: e for e in graph.events}
    totals = dict.fromkeys(WORK, 0.)
    net = _network_counters() if track_links else None
    buckets = BucketWork(WORK) if graph.metadata.get('gradient_snapshots') else None
    replica = ReplicaWork(WORK) if graph.metadata.get('replica_recovery') else None
    backups = {w.fault: w.transfers for w in windows}
    retries = {}
    rows = []
    for row in result['trace']:
        event = events[row['id']]
        meta = row['metadata']
        p = row.get('progress', 1.)
        physical = meta.get('physical_bytes_by_domain', {})
        network = physical.get('SU', 0) + physical.get('SO', 0)
        payload = meta.get('payload_bytes', 0) * p
        segment = {}
        service = p
        if net is not None and network:
            for edge in meta['path']:
                net['link_bytes'][edge] = net['link_bytes'].get(edge, 0.) + payload
            stage = meta.get('route_stage')
            if stage:
                duplicate = min(payload, meta.get('duplicate_prefix_bytes', 0.))
                if stage == 'primary':
                    net['interrupted_flows'] += 1
                else:
                    event = backups[meta['route_fault']][event.id]
                    service = payload / event.metadata['payload_bytes']
                    net['rerouted_flows'] += 1
                    net['rerouted_payload_bytes'] += payload
                    net['retransmitted_bytes'] += duplicate
                    if stage == 'retry':
                        # Only sends already in flight at the cut belong to recovery.
                        key = meta['route_fault'], meta['route_cut_s']
                        count, last = retries.get(key, (0, 0.))
                        last = None if last is None or row.get('interrupted') else max(last, row['end_s'])
                        retries[key] = count + 1, last
                segment = dict(route_stage=stage, route_fault=meta['route_fault'],
                               payload_offset_bytes=meta.get('payload_offset_bytes', 0),
                               acknowledged_bytes=meta.get('acknowledged_bytes'),
                               retransmitted_bytes=duplicate,
                               reroute_wait_s=min(row['duration_s'], meta.get('reroute_wait_s', 0.)))
        work = dict(
            npu_flops=sum(v for k, v in event.work.items()
                          if k.startswith('npu') and graph.resources[k].unit == 'FLOP/s') * service,
            hbm_bytes=sum(v for k, v in event.work.items() if k.endswith('.hbm')) * service,
            host_dram_bytes=sum(v for k, v in event.work.items() if k.endswith('.dram')) * service,
            network_payload_bytes=payload if network else 0, network_physical_bytes=network * p,
            h2d_bytes=payload if 'H2D' in physical else 0, d2h_bytes=payload if 'D2H' in physical else 0)
        for key in WORK:
            totals[key] += work[key]
        if replica is not None:
            segment.update(replica.record(event, row, work))
        if buckets is not None and meta.get('bucket_stage'):
            buckets.record(event, row, work)
            segment.update({k: meta.get(k) for k in ('gradient_bucket', 'bucket_stage', 'bucket_generation',
                                                      'bucket_bytes', 'layer')})
            segment['rank'] = meta.get('rank', meta.get('src'))
            generation = meta['bucket_generation'] + int(meta['bucket_stage'] == 'aborted')
            if generation:
                segment['incident'] = graph.metadata['bucket_causes'][meta['gradient_bucket'], generation]
            elif meta['bucket_stage'] == 'snapshot':
                segment['incident'] = None
        if len(rows) < limit:
            rows.append(dict(event=event.id, start_s=row['start_s'], end_s=row['end_s'],
                             duration_s=row['duration_s'], progress=p, interrupted=row.get('interrupted', False),
                             src=meta.get('src'), dst=meta.get('dst'), path=meta.get('path', []), **segment, **work))
    if buckets is not None:
        buckets.finish(result)
    if replica is not None:
        replica.finish(graph, result)
    return Execution(result['duration_s'], len(result['trace']), totals, rows, net, buckets, replica, retries)


def _capacity_changes(campaign, events):
    """Absolute epochs. End one incident without canceling other caps on the same resource."""
    boundaries = defaultdict(list)
    for index, event in enumerate(events):
        fault = campaign.faults[event.name]
        if not fault.is_degradation or fault.bandwidth_fraction == 0:
            continue
        end = event.at_s + event.detect_s + event.repair_s
        if end <= event.at_s:
            continue
        for key in fault.resources:
            boundaries[key].append((event.at_s, index, fault.capacity_fraction or fault.bandwidth_fraction))
            boundaries[key].append((end, index, None))
    changes = {}
    for key, points in boundaries.items():
        live, schedule = {}, {}
        for time, index, fraction in sorted(points):
            if fraction is None:
                del live[index]
            else:
                live[index] = fraction
            schedule[time] = min(live.values(), default=1.)
        changes[key] = list(schedule.items())
    return changes


def _scheduled(graph, changes, start):
    """Translate the wall-clock fault calendar into the local time of one graph."""
    resources = {}
    for key, schedule in changes.items():
        if key not in graph.resources:
            continue
        resource = graph.resources[key]
        pos = bisect_right(schedule, (start, inf))
        fraction = schedule[pos - 1][1] if pos else 1.
        future = tuple((at - start, resource.capacity * cap) for at, cap in schedule[pos:])
        if fraction < 1 or future:
            resources[key] = replace(resource, capacity=resource.capacity * fraction, capacity_schedule=future)
    return replace(graph, resources={**graph.resources, **resources}) if resources else graph


class OperatorModel:
    """One repeatable optimizer step. No persistent full-run event graph is built."""

    def __init__(self, config, graph):
        self.campaign = config.workload.training.pretrain.reliability
        self.limit = self.campaign.operator_recovery.max_trace_events
        self.unprotected_s = None
        actions = tuple(self.campaign.policy.actions.values())
        self.peers = None
        if any(isinstance(a, GradientBucketRetry) for a in self.campaign.policy.actions.values()):
            self.unprotected_s = _execute(graph, 0).duration
            graph = replace(protect_buckets(graph), metadata=dict(graph.metadata, gradient_snapshots=True))
        self.before_mirroring_s = None
        if any(isinstance(a, ReplicaRestart) for a in actions):
            self.peers = ReplicaTransfers(config, graph)
            if any(isinstance(a, ReplicaRestart) and a.expert_replay for a in actions):
                self.before_mirroring_s = _execute(graph, 0).duration
                graph = protect_experts(config, graph, self.peers)
            graph = replace(graph, metadata=dict(graph.metadata, replica_recovery=True))
        self.graph = graph
        self.alternates = alternate_transfers(config, graph)
        self.healthy = _execute(graph, self.limit, track_links=bool(self.alternates))
        if self.before_mirroring_s is None:
            self.before_mirroring_s = self.healthy.duration
        self.transfers = RecoveryTransfers(config, graph)
        self.ranks = tuple(range(len(self.transfers.shard_bytes)))
        def needs_host(action):
            if isinstance(action, StepRetry):
                return action.state_source == 'host_memory'
            return not isinstance(action, (GradientBucketRetry, ReplicaRestart))

        reads = any(not fault.is_degradation and needs_host(self.campaign.policy.actions.get(name))
                    for name, fault in self.campaign.faults.items())
        self.write_graph = (self.transfers.graph_for(self.ranks, write=True)
                            if self.campaign.checkpoint_interval_steps else Graph())
        self.read_graph = self.transfers.graph_for(self.ranks, write=False) if reads else Graph()
        self.write = _execute(self.write_graph, self.limit)
        self._last_limits = ({}, ())
        self._last_pair = self.healthy, self.write

    def steady(self, limits, routes=()):
        """Cache one degraded pair, not a full trace for every fault combination."""
        if not limits and not routes:
            return self.healthy, self.write
        if (limits, routes) != self._last_limits:
            def capped(graph, original, *, training=False):
                updates = {key: replace(graph.resources[key], capacity=graph.resources[key].capacity * fraction)
                           for key, fraction in limits.items() if key in graph.resources}
                if not updates and not (training and routes):
                    return original
                return _execute(replace(graph, resources={**graph.resources, **updates}), self.limit,
                                windows=steady_routes(self, routes) if training else (),
                                track_links=training and bool(self.alternates))
            self._last_pair = capped(self.graph, self.healthy, training=True), capped(self.write_graph, self.write)
            self._last_limits = (limits, routes)
        return self._last_pair

    def checkpoint_profile(self):
        sizes = self.transfers.shard_bytes
        host = self.campaign.host_checkpoint
        return dict(storage='host_memory', timing='routed_local_transfers',
                    shard_source='configured' if host else 'resident_hbm_state',
                    shards=len(sizes), shard_bytes=list(sizes), snapshot_bytes=sum(sizes),
                    full_write_s=self.write.duration if self.write_graph.events else None,
                    full_load_s=_execute(self.read_graph, 0).duration if self.read_graph.events else None)


class OperatorProgress(Progress):
    """Reuse the calendar's atomic commits and rollbacks. Only boundary steps need a new schedule."""

    def __init__(self, model, target, events, trial):
        super().__init__(target, model.campaign.checkpoint_interval_steps, model.write.duration)
        self.model = model
        self.horizon = model.campaign.horizon_s
        self.changes = _capacity_changes(model.campaign, events)
        self.calendar = None
        self.retries = {}
        self.active_routes = ()
        self.switching = False
        self.network = _network_counters() if model.alternates else None
        self.retained_delta = dict.fromkeys(WORK, 0.)
        self.buckets = BucketWork(WORK) if model.healthy.buckets else None
        self.bucket_until = self.bucket_control_until = 0.
        self.bucket_records = {}
        self.retry_count = self.fallback_count = 0
        self.replica = ReplicaWork(WORK) if model.peers is not None else None
        self.peer_restarts = self.host_fallbacks = self.expert_replays = 0
        self.peer_until = self.peer_control_until = 0.
        self.peer_records = {}
        self.pending_copy = None
        self.detailed_steps = 0
        self.limit = model.limit if trial == 0 else 0
        self.incident = 0
        self.replay_incident = None
        self.attempt = 0
        self.replay_until = 0
        self.pending = None
        self.unsaved = []
        self.provisional_rows = 0
        self.by_phase = {}
        self.rows = []
        self.event_count = 0
        self.degradations = ()

    def bind_routes(self, events):
        # Route switching must use the same queued dispatch time as the fault calendar.
        self.calendar = RouteCalendar(self.model, events)

    def _record(self, phase, execution, start, step, attempt, count=1, *, incident=None,
                stride=1, period=None, gap_s=0.):
        stats = self.by_phase.setdefault(phase, dict.fromkeys((*WORK, 'duration_s'), 0.))
        for key in WORK:
            stats[key] += execution.totals[key] * count
        stats['duration_s'] += execution.duration * count
        self.event_count += execution.count * count
        retained = phase in ('disrupted', 'replay', 'bucket_retry', 'expert_replay')
        if retained:
            self.detailed_steps += count
        if self.buckets is not None:
            self.buckets.add(execution.buckets, count, retained)
        if self.replica is not None:
            self.replica.add(execution.replica, count, retained)
        if self.network is not None:
            _add_network(self.network, execution.network, count)
            # A cut can interrupt only one live step. Record its actual execution
            # (or discarded prefix) before applying the first-trial trace budget.
            for key, (flows, last) in execution.retries.items():
                self.retries[key] = flows, None if last is None else start + last
            if retained:
                for key in WORK:
                    local = execution.buckets.delta[key] if execution.buckets else 0.
                    self.retained_delta[key] += count * (execution.totals[key] - self.model.healthy.totals[key] - local)
        # Never expand a long run beyond the first-trial event budget.
        if not execution.rows or not self.limit:
            return
        cause = None if phase == 'checkpoint' else incident or self.incident or None

        def rows():
            for i in range(count):
                offset = start + i * (period if period is not None else execution.duration)
                if gap_s:
                    offset += (i // self.interval) * gap_s
                for row in execution.rows:
                    yield dict(row, trial=0, incident=row.get('incident', cause), step=step + i * stride,
                               attempt=attempt + i * stride, phase=phase,
                               start_s=offset + row['start_s'], end_s=offset + row['end_s'])
        # A later rollback can reveal older attempts. Preserve a bounded time-ordered prefix.
        if self.rows and start < self.rows[-1]['start_s']:
            self.rows = list(islice(merge(self.rows, rows(), key=itemgetter('start_s')), self.limit))
        else:
            self.rows.extend(islice(rows(), self.limit - len(self.rows)))

    def restore(self, start, ranks):
        """Control phases serialize restoration. The planned load may extend beyond the horizon."""
        graph = (self.model.read_graph if ranks == self.model.ranks and self.model.read_graph.events
                 else self.model.transfers.graph_for(ranks, write=False))
        graph = _scheduled(graph, self.changes, start)
        full = _execute(graph, self.limit)
        if self.horizon > start:
            actual = full if start + full.duration <= self.horizon else _execute(graph, self.limit, self.horizon - start)
            self._record('restore', actual, start, self.saved_steps, self.attempt + 1)
        return full.duration, sum(self.model.transfers.shard_bytes[i] for i in ranks)

    def recover_replica(self, record, action, unavailable, control, busy):
        """Select all state sources before deciding whether to discard the current step."""
        now, target = record['at_s'], record['target']
        active = self.pending is not None and not self.pending[3]
        if active:
            start, timed, execution, _, windows = self.pending
            cut = now - start
            tolerance = ulp(now) + ulp(start)
        if busy:
            reason = 'overlapping_recovery'
        elif active and cut > execution.replica.first_update + tolerance:
            # A survivor may already have applied some optimizer writes.
            reason = 'optimizer_update_in_progress'
        else:
            targets = record.get('recovery_targets', [target])
            plans = {rank: self.model.peers.plan(rank, unavailable) for rank in targets}
            reason = None if all(plans.values()) else 'no_complete_replica'
        if reason:
            self.host_fallbacks += 1
            record.update(fallback_reason=reason)
            return False

        plan = plans[target]
        copies, donors = plan
        if len(targets) > 1:
            # All affected ranks copy together, sharing the real injection ports.
            copies = Graph(resources={k: r for g, _ in plans.values() for k, r in g.resources.items()},
                           events=[event for g, _ in plans.values() for event in g.events])
            record['donors_by_target'] = {str(rank): pick[1] for rank, pick in plans.items()}
        available = max(control, record['physical_repair_due_s'])
        process = available + action.restart_s
        linked = process + action.rebuild_s
        detected = record['detection_due_s']
        record.update(donors=donors, affected_ranks=len(targets), restarted_ranks=len(targets), swapped_ranks=0,
                      host_restore_ranks=0, host_restore_bytes=0, rollback_tokens=0, rollback_steps=0,
                      interrupted_step=self.steps + 1 if active else None,
                      resume_step=self.steps, resume_tokens=self.tokens, workers_available_due_s=available,
                      process_ready_due_s=process, communication_ready_due_s=linked,
                      state_loaded_at_s=None, rejoined_at_s=None, expert_done_at_s=None,
                      phase_durations_s=dict(detection=detected - now, control_wait=control - detected,
                                             worker_wait_or_switch=available - control,
                                             process_restart=action.restart_s, rebuild=action.rebuild_s))
        if action.expert_replay and active and len(targets) == 1:
            rank = f'npu{target}'
            for (owner, eid), (begin, end, donor) in execution.replica.kernels.items():
                if owner != rank or not begin + tolerance < cut < end - tolerance:
                    continue
                if donor != f"npu{donors.get('expert')}":
                    break
                kernel = next(e for e in timed.events if e.id == eid)
                if action.expert_layers is not None and kernel.metadata['layer'] not in action.expert_layers:
                    break
                revised = replay_graph(timed, eid, plan, self.model.peers, cut,
                                       control - start, linked - start, self.incident)
                # The pending graph already has wall-clock resource caps. Rebuild
                # from nominal capacities before scheduling new recovery links.
                nominal = self.model.graph.resources
                topology = self.model.peers.topology.resources
                resources = {k: nominal[k] if k in nominal else topology[k] for k in revised.resources}
                revised = _scheduled(replace(revised, resources=resources), self.changes, start)
                result = _execute(revised, self.limit)
                self.pending = (start, revised, result, False, windows)
                self.partial = cut / result.duration
                self.expert_replays += 1
                self.peer_records[self.incident] = record
                self.peer_until = start + result.replica.milestones[self.incident]['rejoined_at_s']
                self.peer_control_until = linked
                record.update(effect='expert_replay', expert_kernel=eid, layer=kernel.metadata['layer'],
                              expert_partition=kernel.metadata['expert_partition'], expert_count=kernel.metadata['expert_count'],
                              discarded_partial_token_equivalent=0., rejoin_due_s=self.peer_until)
                return True

        if action.expert_replay:
            record['fallback_reason'] = ('simultaneous_rank_losses' if len(targets) > 1
                                         else 'no_active_mirrored_expert')
        # Same-generation peer copies do not require an older Host checkpoint.
        lost = self.partial_lost
        self.interrupt(rollback=False)
        copies.metadata['replica_recovery'] = True
        graph = _scheduled(copies, self.changes, linked)
        migration = _execute(graph, self.limit)
        self.peer_restarts += 1
        self.peer_until = linked + migration.duration
        self.peer_control_until = linked
        record.update(effect='replica_restart', discarded_partial_token_equivalent=self.partial_lost - lost,
                      rejoin_due_s=self.peer_until)
        record['phase_durations_s']['replica_load'] = migration.duration
        self.pending_copy = (record, self.incident, linked, graph, migration)
        return True

    def observe_copy(self, now, *, stop=False):
        """Charge only service actually received before a second loss or the horizon."""
        if self.pending_copy is None:
            return
        record, cause, linked, graph, migration = self.pending_copy
        if now < self.peer_until and not stop:
            return
        if now >= self.peer_until:
            record.update(state_loaded_at_s=self.peer_until, rejoined_at_s=self.peer_until)
        elif now > linked:
            migration = _execute(graph, self.limit, now - linked)
        if now > linked:
            self._record('replica_restore', migration, linked, self.steps, self.attempt + 1, incident=cause)
        self.pending_copy = None

    def retry_bucket(self, record, action, timing):
        """Modify the current attempt. Its data cursor and unaffected DPs stay live."""
        def delay(group_size):
            decision, rebuild = timing.plan(record, record.get('dispatch_due_s', record['detection_due_s']),
                                            None, action.rebuild_s, bucket_size=group_size)
            ready = max(decision, record['physical_repair_due_s']) + rebuild
            record['communication_ready_due_s'] = ready
            return ready - record['at_s']

        reason = 'no_active_step'
        retry = None
        if self.pending is not None:
            start, graph, _, saving, windows = self.pending
            if saving:
                reason = 'checkpoint_in_progress'
            else:
                cut = record['at_s'] - start
                retry, reason = retry_graph(graph, windows, cut, record['target'], delay,
                                            incident=self.incident, tolerance=ulp(start) + ulp(record['at_s']))
        if retry is None:
            self.fallback_count += 1
            record.update(fallback_reason=reason)
            return False
        graph, windows, meta = retry
        result = _execute(graph, self.limit, windows=windows, track_links=self.network is not None)
        self.pending = (start, graph, result, False, windows)
        self.partial = cut / result.duration
        self.retry_count += 1
        self.bucket_control_until = max(self.bucket_control_until, record['communication_ready_due_s'])
        record.update(**meta, effect='gradient_bucket_retry', interrupted_step=self.steps + 1,
                      bucket_restored_at_s=None, bucket_commit_at_s=None)
        self.bucket_records[meta['gradient_bucket'], meta['bucket_generation']] = record
        # A concurrent recovery may change contention for an earlier bucket.
        self.bucket_until = start + max(result.buckets.committed.values())
        return True

    def _observe_local(self, start, execution):
        # Use the final execution or its actual prefix, never a previous plan:
        # another fault can invalidate a previously predicted completion.
        for key, record in self.bucket_records.items():
            if key in execution.buckets.restored:
                record['bucket_restored_at_s'] = start + execution.buckets.restored[key]
            if key in execution.buckets.committed:
                record['bucket_commit_at_s'] = start + execution.buckets.committed[key]
        self.bucket_records.clear()
        for cause, record in self.peer_records.items():
            for key, offset in execution.replica.milestones.get(cause, {}).items():
                record[key] = start + offset
        self.peer_records.clear()

    def _cut(self, now, phase):
        if self.pending is None:
            return
        start, graph, _, saving, windows = self.pending
        prefix = _execute(graph, self.limit, now - start, windows=windows,
                          track_links=not saving and self.network is not None)
        self._observe_local(start, prefix)
        if saving:
            phase = 'aborted_checkpoint' if phase == 'discarded' else 'checkpoint'
        self._record(phase, prefix, start, self.steps + int(not saving), self.attempt + int(not saving))
        if not saving:
            self.attempt += 1
        self.pending = None

    def interrupt(self, *, rollback):
        self.bucket_until = self.bucket_control_until = 0.
        self.peer_until = self.peer_control_until = 0.
        self.replay_incident = self.incident
        self.replay_until = max(self.replay_until, self.steps + int(bool(self.partial)))
        if rollback:
            self._classify(rollback=True)
        if self.pending:
            self._cut(self.observed_until, 'discarded')
        super().interrupt(rollback=rollback)
        self.replay_until = max(self.replay_until, self.steps + 1)

    def _steps(self, start, count, width, execution, disrupted):
        phase = 'replay' if self.steps < self.replay_until else 'disrupted' if disrupted else None
        if execution.buckets and execution.buckets.committed_retries and phase != 'replay':
            phase = 'bucket_retry'
        if execution.replica and execution.replica.milestones and phase != 'replay':
            phase = 'expert_replay'
        incident = self.replay_incident if phase == 'replay' else self.incident
        # Until a save, a long series of transient faults could otherwise retain
        # a full step trace per transition. Only a common prefix can be exported
        # under either outcome (commit or rollback).
        if phase:
            room = max(0, self.limit - self.provisional_rows - len(self.rows))
            if room < len(execution.rows):
                execution = replace(execution, rows=execution.rows[:room])
            self.provisional_rows += execution.count * count
        self.unsaved.append((phase, incident, execution, start, self.steps + 1, self.attempt + 1, count))
        self.attempt += count
        self._commit(count, width, None)

    def _classify(self, *, rollback=False):
        # A committed replay may itself be lost before the next durable snapshot.
        # Classify each executed attempt exactly once when its fate is known.
        for phase, incident, *batch in self.unsaved:
            if rollback:
                self._record('rolled_back', *batch)
            elif phase:
                self._record(phase, *batch, incident=incident)
        self.unsaved.clear()
        self.provisional_rows = 0

    def _save(self, count=1):
        self._classify()
        super()._save(count)

    def _begin(self, start, saving):
        graph = self.model.write_graph if saving else self.model.graph
        timed = _scheduled(graph, self.changes, start)
        windows = () if saving else self.calendar.relative(start)
        if timed is graph and not windows:
            execution = self.model.write if saving else self.model.healthy
        else:
            execution = _execute(timed, self.limit, windows=windows,
                                 track_links=not saving and self.network is not None)
        self.pending = (start, timed, execution, saving, windows)

    def advance(self, now, end, routed_step_s, width, profile=None, excluded=()):
        # The calendar splits calls at every impairment onset and repair. A graph
        # crossing such a split keeps its original start and piecewise service curve.
        self.observed_until = end
        first_start = first_commit = None
        steady, write = self.model.steady(resource_limits(self.model.campaign, self.degradations), self.active_routes)
        while now < end and self.tokens < self.target:
            if self.pending is None and self.write_left != 0:
                self._begin(now, True)
            if self.pending is not None:
                start, graph, execution, saving, _ = self.pending
                finish = start + execution.duration
                if saving:
                    self.writing_s += min(end, finish) - now
                    self.write_left = max(0., finish - end)
                if finish > end:
                    if not saving:
                        self.partial = (end - start) / execution.duration
                        self.partial_width = width
                    return end, first_commit, first_start
                self.pending = None
                now = finish
                if saving:
                    self._save()
                    self._record('checkpoint', execution, start, self.steps, self.attempt)
                else:
                    self.partial = 0.
                    self._observe_local(start, execution)
                    self._steps(start, 1, width, execution, disrupted=True)
                    if first_commit is None:
                        first_commit = now
                continue

            if first_start is None:
                first_start = now
            if self.switching:
                self._begin(now, False)
                continue
            goal = (self.target - self.tokens + width - 1) // width
            remaining = end - now
            # In an ordinary long interval, advance complete save cycles in O(1).
            if self.interval and self.steps == self.saved_steps and self.steps >= self.replay_until:
                period = self.interval * routed_step_s + write.duration
                cycles = min(floor(nextafter(remaining / period, inf)), (goal - 1) // self.interval)
                if cycles:
                    if first_commit is None:
                        first_commit = now + routed_step_s
                    if self.degradations:
                        self._record('disrupted', steady, now, self.steps + 1, self.attempt + 1,
                                     cycles * self.interval, gap_s=write.duration)
                    self._record('checkpoint', write, now + self.interval * routed_step_s,
                                 self.steps + self.interval, self.attempt + self.interval,
                                 cycles, stride=self.interval, period=period)
                    self._record_steps(cycles * self.interval, width, None)
                    self.attempt += cycles * self.interval
                    self._save(cycles)
                    self.writing_s += cycles * write.duration
                    now = min(end, now + cycles * period)
                    continue
            count = min(goal, floor(nextafter(remaining / routed_step_s, inf)))
            if self.interval:
                count = min(count, self.interval - self.steps % self.interval)
            if self.steps < self.replay_until:
                count = min(count, self.replay_until - self.steps)
            if count:
                if first_commit is None:
                    first_commit = min(end, now + routed_step_s)
                self._steps(now, count, width, steady, bool(self.degradations))
                now = min(end, now + count * routed_step_s)
            else:
                self._begin(now, False)
        return now, first_commit, first_start

    def finish(self, now, width):
        self.observe_copy(now, stop=True)
        self._classify()
        self._cut(now, 'incomplete')
        lost = ('discarded', 'rolled_back', 'aborted_checkpoint', 'restore', 'replica_restore')
        extra = {key: sum(self.by_phase.get(phase, {}).get(key, 0) for phase in lost) for key in WORK}
        # Retained commits pay only their actual difference from a healthy
        # step. Lost steps and clipped prefixes already include all retries.
        observed = {key: self.steps * self.model.healthy.totals[key] + self.retained_delta[key] + extra[key]
                    + sum(self.by_phase.get(phase, {}).get(key, 0) for phase in ('checkpoint', 'incomplete'))
                    for key in WORK}
        steps = (self.target + width - 1) // width
        saves = (steps - 1) // self.interval if self.interval else 0
        baseline = steps * self.model.healthy.duration + saves * self.model.write.duration
        delta = 0. if isclose(now, baseline, rel_tol=1e-14) else now - baseline
        ledger = dict(by_phase=self.by_phase, extra_work=extra, observed_work=observed,
                      baseline_wall_s=baseline, extra_wall_s=delta if self.tokens == self.target else None)
        if self.network is not None:
            _add_network(self.network, self.model.healthy.network, self.steps - self.detailed_steps)
            ledger['network_recovery'] = dict(self.network, retained_work_delta=self.retained_delta)
        if self.buckets is not None:
            self.buckets.add(self.model.healthy.buckets, self.steps - self.detailed_steps, retained=True)
            for key in WORK:
                observed[key] += self.buckets.delta[key]
            ledger['bucket_recovery'] = self.buckets.summary(self.model, self.retry_count, self.fallback_count)
        if self.replica is not None:
            self.replica.add(self.model.healthy.replica, self.steps - self.detailed_steps, retained=True)
            for key in WORK:
                observed[key] += self.replica.delta[key]
            ledger['replica_recovery'] = self.replica.summary(
                self.model, self.peer_restarts, self.host_fallbacks, self.expert_replays)
        return ledger

    def observe_reroutes(self, records, cutoff):
        """Attach observed switch and last in-flight completion to each alarm."""
        for row in records:
            if row['effect'] != 'link_reroute':
                continue
            window = self.calendar.window_for_cut(row['fault'], row['route_cut_due_s'])
            flows, last = self.retries.get((window.fault, window.start), (0, window.ready))
            # A repeated alarm shares the switch. If the path or all affected
            # flows were already ready at its onset, its residual wait is zero.
            ready = max(row['at_s'], window.ready)
            done = max(ready, last) if last is not None else None
            row.update(route_ready_at_s=ready if ready <= cutoff else None,
                       retry_complete_at_s=done if done is not None and done <= cutoff else None,
                       interrupted_flows=flows if window.start <= cutoff else None)

    def trace(self):
        return dict(events=self.rows, event_count=self.event_count, truncated=len(self.rows) < self.event_count)
