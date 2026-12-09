"""Replay the existing pretraining fault calendar against a candidate's own step time."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from math import ceil

from ...config import FaultCampaign, TrainingRecovery
from ...reliability import Placement, fault_trace, simulate_trial, trace_digest


@dataclass(frozen=True)
class Policy:
    mttr: int = 180
    mode: str = 'global_restart'
    spares: int = 0
    full_batch: bool = False  # Legacy flag for waiting for the original DP members.
    rebuild_override: int | None = None
    rate_factor: float = 1.
    checkpoint_factor: float = 1.
    batch_policy: str | None = None


@lru_cache(maxsize=8)
def _unit_slots(active, width):
    return tuple(slot//width for slot in range(active))


class Replay:
    def __init__(self, assumptions):
        self.a = assumptions
        self.calendars = {}

    def calendar(self, policy, layout):
        a = self.a
        # Save intervals and recovery policy cannot alter the sampled root causes.
        key = (layout.installed, layout.su_size, policy.rate_factor)
        if key not in self.calendars:
            faults = {}
            for name, scope, mtbf in [('device', 'card', a.card_mtbf_hours),
                                      ('process', 'card', a.process_mtbf_hours),
                                      ('supernode', 'su', a.su_mtbf_hours),
                                      ('network', 'link', a.network_group_mtbf_hours)]:
                faults[name] = dict(scope=scope, rate_per_unit_hour=policy.rate_factor/mtbf,
                                    **getattr(a.fault_timings, name).model_dump())
            faults['network'].update(resources=['scale_out'], bandwidth_fraction=a.network_bandwidth_fraction)
            campaign = FaultCampaign(horizon_s=a.horizon_s, seed=a.seed, trials=a.trials, faults=faults,
                                     checkpoint_interval_steps=a.checkpoint_steps, checkpoint_write_s=a.checkpoint_write_s)
            traces = [fault_trace(campaign, layout, trial) for trial in range(a.trials)]
            roots = [sha256(json.dumps([(e.at_s,e.name,e.target) for e in t]).encode()).hexdigest() for t in traces]
            self.calendars[key] = campaign, traces, [trace_digest(t) for t in traces], roots
        return self.calendars[key]

    def evaluate(self, layout_args, policy, row, degraded_s, *, detail=False):
        installed, su, active, width = layout_args
        step, tokens = row['step_time_s'], row['effective_tokens']
        units = active//width
        layout = Placement(installed, su, 8, policy.spares, _unit_slots(active, width), (tokens//units,)*units)
        if sum(layout.tokens_by_unit) != tokens:
            raise ValueError('Effective tokens must partition exactly across recoverable units')
        campaign, traces, hashes, roots = self.calendar(policy, layout)
        campaign = campaign.model_copy(update={'checkpoint_interval_steps': max(1, round(self.a.checkpoint_steps*policy.checkpoint_factor))})
        # Split the time left after device detection between replacement, rebuild and load.
        # At a 180 s target and 15 s detection this allows 60/60/45 s, respectively.
        device = self.a.fault_timings.device
        remaining = max(0., policy.mttr - device.detect_s)
        rebuild = remaining*4/11 if policy.rebuild_override is None else policy.rebuild_override
        local_options = {}
        if policy.batch_policy:
            local_options = dict(batch_policy=policy.batch_policy,
                                 microbatches_per_replica_step=row['gradient_accumulation'])
            if policy.batch_policy == 'fixed_reshuffle':
                local_options['redistributable_step_fraction'] = row['redistributable_step_fraction']
        strategy = TrainingRecovery(mode=policy.mode, spares_per_su=policy.spares, wait_for_full_batch=policy.full_batch,
                                    swap_s=remaining*4/11 if policy.spares else 0,
                                    isolate_s=policy.mttr/12 if policy.mode == 'replica_isolation' else 0,
                                    rebuild_s=rebuild, restore_s=remaining*3/11, **local_options)
        # Always observe the whole window; final incomplete steps produce no committed tokens.
        target = (ceil(campaign.horizon_s/step)+2)*tokens
        trials = []
        incidents = []
        milestones = {k: [] for k in ('first_commit_at_s', 'full_capacity_at_s', 'full_throughput_at_s')}
        for index, events in enumerate(traces):
            trial, records = simulate_trial(campaign, strategy, layout, target,
                                           lambda links: degraded_s if links else step, events)
            trials.append(trial)
            if detail:
                if index == 0:
                    incidents = records
                for incident in records:
                    if incident['effect'] == 'standby_only':
                        continue
                    for milestone, values in milestones.items():
                        at = incident[milestone]
                        values.append(None if at is None else at-incident['at_s'])
        wall = sum(t['wall_s'] for t in trials)
        retained = sum(t['net_tokens'] for t in trials)
        ttr = (retained/tokens)*step/wall
        effective_mfu = row['mfu']*ttr
        score = dict(ttr=ttr, effective_mfu=effective_mfu, fleet_effective_mfu=effective_mfu*active/installed)
        if detail:
            stall = sum(t['global_stall_s'] for t in trials)/wall
            checkpoint = sum(t['checkpoint_write_s'] for t in trials)/wall
            tokens_per_row = tokens//row['global_batch_size']
            latency = {}
            for key, times in milestones.items():
                observed = sorted(t for t in times if t is not None)
                n = len(observed)
                latency[key] = dict(observed=n, censored=len(times)-n,
                                    p50=observed[ceil(.5*n)-1] if n else None,
                                    p95=observed[ceil(.95*n)-1] if n else None)
            batches = sorted({w//tokens_per_row for t in trials for w in t['observed_tokens_per_committed_step']})
            workers_ready = min(strategy.swap_s, device.repair_s) if policy.spares else device.repair_s
            card_ready = device.detect_s + workers_ready + rebuild + strategy.restore_s
            score.update(batch_invariant=policy.mode != 'replica_isolation' or strategy.isolation_batch_policy != 'shrink',
                         observed_global_batch_sizes=batches, trace_sha256=hashes, root_calendar_sha256=roots,
                         trials=trials, first_trial_incidents=incidents,
                         first_commit_latency_s=latency['first_commit_at_s'],
                         full_capacity_latency_s=latency['full_capacity_at_s'],
                         full_throughput_latency_s=latency['full_throughput_at_s'],
                         degraded_window_fraction=sum(t['degraded_window_s'] for t in trials)/wall,
                         recovery_policy=strategy.model_dump(), checkpoint_interval_steps=campaign.checkpoint_interval_steps,
                         root_events_per_hour={name: layout.count(f.scope)*f.rate_per_unit_hour for name,f in campaign.faults.items()},
                         single_card_state_ready_budget_s=card_ready, single_fault_restart_budget_s=card_ready,
                         recovery_wall_fractions={'effective': ttr, 'stalled': stall, 'checkpoint': checkpoint,
                            'rollback_degraded_and_partial': max(0., 1-ttr-stall-checkpoint)},
                         mean_effective_s=ttr*wall/len(trials), mean_wall_s=wall/len(trials),
                         net_tokens_s=retained/wall)
        return score
