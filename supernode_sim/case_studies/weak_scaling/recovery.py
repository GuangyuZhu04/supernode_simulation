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
    full_batch: bool = False
    rebuild_override: int | None = None
    rate_factor: float = 1.
    checkpoint_factor: float = 1.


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
        key = (layout.installed, layout.su_size, policy.mttr, policy.rate_factor)
        if key not in self.calendars:
            faults = {}
            for name, scope, mtbf in [('device', 'card', a.card_mtbf_hours),
                                      ('process', 'card', a.process_mtbf_hours),
                                      ('supernode', 'su', a.su_mtbf_hours),
                                      ('network', 'link', a.network_group_mtbf_hours)]:
                faults[name] = dict(scope=scope, rate_per_unit_hour=policy.rate_factor/mtbf,
                                    detect_s=policy.mttr/12, repair_s=policy.mttr/3)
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
        rebuild = policy.mttr/3 if policy.rebuild_override is None else policy.rebuild_override
        strategy = TrainingRecovery(mode=policy.mode, wait_for_full_batch=policy.full_batch, spares_per_su=policy.spares,
                                    swap_s=policy.mttr/12 if policy.spares else 0,
                                    isolate_s=policy.mttr/12 if policy.mode == 'replica_isolation' else 0,
                                    rebuild_s=rebuild, restore_s=policy.mttr/4)
        # Always observe the whole window; final incomplete steps produce no committed tokens.
        target = (ceil(campaign.horizon_s/step)+2)*tokens
        trials = []
        incidents = []
        commit_latencies = []
        censored_commits = 0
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
                    if incident['first_commit_at_s'] is None:
                        censored_commits += 1
                    else:
                        commit_latencies.append(incident['first_commit_at_s']-incident['at_s'])
        wall = sum(t['wall_s'] for t in trials)
        retained = sum(t['net_tokens'] for t in trials)
        ttr = (retained/tokens)*step/wall
        effective_mfu = row['mfu']*ttr
        score = dict(ttr=ttr, effective_mfu=effective_mfu, fleet_effective_mfu=effective_mfu*active/installed)
        if detail:
            stall = sum(t['global_stall_s'] for t in trials)/wall
            checkpoint = sum(t['checkpoint_write_s'] for t in trials)/wall
            tokens_per_row = tokens//row['global_batch_size']
            commit_latencies.sort()
            batches = sorted({w//tokens_per_row for t in trials for w in t['observed_tokens_per_committed_step']})
            score.update(batch_invariant=(policy.mode != 'replica_isolation' or policy.full_batch),
                         observed_global_batch_sizes=batches, trace_sha256=hashes, root_calendar_sha256=roots,
                         trials=trials, first_trial_incidents=incidents,
                         first_commit_latency_s={'observed': len(commit_latencies), 'censored': censored_commits,
                            'p50': commit_latencies[ceil(.5*len(commit_latencies))-1] if commit_latencies else None,
                            'p95': commit_latencies[ceil(.95*len(commit_latencies))-1] if commit_latencies else None},
                         recovery_policy=strategy.model_dump(), checkpoint_interval_steps=campaign.checkpoint_interval_steps,
                         root_events_per_hour={name: layout.count(f.scope)*f.rate_per_unit_hour for name,f in campaign.faults.items()},
                         single_fault_restart_budget_s=policy.mttr*2/3+rebuild,
                         recovery_wall_fractions={'effective': ttr, 'stalled': stall, 'checkpoint': checkpoint,
                            'rollback_degraded_and_partial': max(0., 1-ttr-stall-checkpoint)},
                         mean_effective_s=ttr*wall/len(trials), mean_wall_s=wall/len(trials),
                         net_tokens_s=retained/wall)
        return score
