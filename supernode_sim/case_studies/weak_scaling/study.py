"""Expand the five research questions and select layouts on retained training work."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from itertools import product
from math import lcm

from .inputs import installation, recovery_width
from .performance import healthy
from .recovery import Policy, Replay


@dataclass(frozen=True)
class Point:
    model: str = '10T'
    hardware: str = '950DT'
    target: int = 100_000
    su: int = 1024
    variant: str = 'reference'
    policy: Policy = Policy()


def design(study):
    matrix = {}

    def add(case, point):
        matrix.setdefault(point, []).append(case)

    for model, cards in product(study.models, (10_000, 100_000, 200_000)):
        point = Point(model=model, target=cards)
        add(3, point)
        if model == '10T':
            add(1, point)
    base = Point()
    for su in study.hardware['950DT'].su_rtt_us:
        add(2, replace(base, su=su))
    for su in study.hypothetical_950_su_rtt_us:
        add(2, replace(base, su=su, variant='hypothetical_su'))
    for name in study.hardware:
        add(4, replace(base, hardware=name))
    for su_bw, so_bw in product((400, 800, 1600), (100, 200)):
        if (su_bw*1e9, so_bw*1e9) != (study.hardware['970DT'].su_Bps, study.hardware['970DT'].so_Bps):
            add(4, replace(base, hardware='970DT', variant=f'su{su_bw}_so{so_bw}'))
    for variant in ('half_hbm_capacity', 'half_hbm_bandwidth', 'half_hbm_ddr', 'double_compute',
                    'hbm_limit_85', 'lower_overlap', 'no_overlap'):
        add(4, replace(base, hardware='970DT', variant=variant))
    for name in ('960DT', '970DT'):
        equal = round(base.target*study.hardware['950DT'].fp8_flops/study.hardware[name].fp8_flops)
        add(4, replace(base, hardware=name, target=equal, variant='equal_peak'))
    # Sweep fast recovery at the same installed fleet and spare reserve.
    fast_spares = min(study.recovery.spares_per_su)
    regimes = {f'mttr_{v}s': Policy(mttr=v, mode='local_spare', spares=fast_spares)
               for v in study.recovery.mttr_s if v != 180}
    regimes.update(rebuild_30s=Policy(rebuild_override=30), rebuild_120s=Policy(rebuild_override=120),
                   local_fixed=Policy(mode='replica_isolation', full_batch=True, batch_policy='wait_for_all'),
                   local_fixed_reshuffle=Policy(mode='replica_isolation', batch_policy='fixed_reshuffle'),
                   local_elastic=Policy(mode='replica_isolation', batch_policy='shrink'), half_mtbf=Policy(rate_factor=2),
                   twice_checkpoint_interval=Policy(checkpoint_factor=2))
    for n in study.recovery.spares_per_su:
        regimes[f'spares_{n}'] = Policy(mode='local_spare', spares=n)
    for model, cards in [('2T', 10_000), ('10T', 100_000), ('10T', 200_000), ('20T', 200_000)]:
        point = Point(model=model, target=cards)
        add(5, point)
        for name, regime in regimes.items():
            add(5, replace(point, variant=name, policy=regime))
    return matrix


def point_hardware(study, point):
    hw = study.hardware[point.hardware]
    changes = {}
    if point.variant.startswith('su') and '_so' in point.variant:
        su, so = point.variant[2:].split('_so')
        changes.update(su_Bps=float(su)*1e9, so_Bps=float(so)*1e9)
    if point.variant in ('half_hbm_capacity', 'half_hbm_ddr'):
        changes['hbm_bytes'] = hw.hbm_bytes/2
    if point.variant == 'half_hbm_bandwidth':
        changes['hbm_Bps'] = hw.hbm_Bps/2
    if point.variant == 'double_compute':
        changes['fp8_flops'] = 2*hw.fp8_flops
    hw = hw.model_copy(update=changes)
    rtt = (study.hypothetical_950_su_rtt_us if point.variant == 'hypothetical_su' else hw.su_rtt_us)[point.su]
    return hw, rtt


def point_id(point, local, bucket):
    return f'{point.model}/{point.hardware}/{point.target}/SU{point.su}/{point.variant}/{local}/{bucket}'


class Experiment:
    def __init__(self, study, dataset, emit):
        self.study, self.dataset, self.emit = study, dataset, emit
        self.inventory = {name: model.inventory() for name, model in study.models.items()}
        self.replay = Replay(study.recovery)

    def evaluate(self, point, bucket, local, domains, *, installed=None, exact=False, fixed_layout=None):
        study, model = self.study, self.study.models[point.model]
        ident = point_id(point, local, bucket.name)
        row = dict(id=ident, model=point.model, hardware=point.hardware, target=point.target, su=point.su,
                   variant=point.variant, bucket=bucket.name, local_sequence_length=local, sequence_length=bucket.sequence_length,
                   status='infeasible', policy=asdict(point.policy))
        cp, rem = divmod(bucket.sequence_length, local)
        if not cp or rem:
            return dict(row, reason='Sequence Length / Local Sequence Length is not a positive integer')
        hw, rtt = point_hardware(study, point)
        rates = study.assumptions.model_copy(update=hw.calibrated_efficiencies)
        best_key, best = None, None
        by_domain, reasons = {}, Counter()
        tested = 0
        for fsdp in domains:
            fleet = installed if installed is not None else installation(point.target, point.su, cp, fsdp, study.rounding)
            if not fleet or (exact and fleet != point.target):
                reasons['No complete installation at this card budget'] += 1
                continue
            spares = point.policy.spares
            usable_su = point.su-spares
            unit = recovery_width(cp, fsdp)
            available = fleet//point.su*usable_su
            active = available//unit*unit
            if usable_su < 1 or active < unit:
                reasons['Insufficient active cards for one recovery unit after reserving spares'] += 1
                continue
            work = bucket.workload(local, active, self.dataset.max_documents_per_step)
            geometry = (fleet, point.su, active, unit)
            for ep, mapping, (sname, schedule) in product(study.ep_sizes, ('contiguous_ep', 'striped_ep'), study.schedules.items()):
                if fixed_layout and (ep, mapping, sname) != fixed_layout:
                    continue
                if model.experts % ep or fsdp % ep:
                    reasons['EP must divide routed experts and the physical HSDP island in this placement'] += 1
                    continue
                if mapping == 'striped_ep' and (ep == 1 or ep == fsdp):
                    continue
                if point.variant in ('lower_overlap', 'no_overlap'):
                    factor = .5 if point.variant == 'lower_overlap' else 0
                    schedule = schedule.model_copy(update={'overlap_efficiency': factor*schedule.overlap_efficiency})
                perf, timing = healthy(model, self.inventory[point.model], hw, rates, schedule, work, cards=active,
                    su=usable_su, rtt_us=rtt, ep=ep, fsdp=fsdp, mapping=mapping, ddr=point.variant=='half_hbm_ddr',
                    hbm_limit=.85 if point.variant=='hbm_limit_85' else rates.hbm_limit)
                tested += 1
                trial = dict(id=ident, target=point.target, installed=fleet, active=active, resource_utilization=active/fleet,
                             target_delta=fleet-point.target, reserved_cards=fleet//point.su*spares, idle_cards=available-active,
                             cp=cp, ep=ep, fsdp=fsdp, expert_fsdp=fsdp//ep, outer_dp=active//fsdp, recovery_unit=unit,
                             mapping=mapping, schedule=sname, status=perf['status'], hbm_peak_bytes=perf['hbm_peak_bytes'],
                             hbm_limit_bytes=perf['hbm_limit_bytes'], global_batch_size=work['global_batch_size'],
                             effective_tokens=work['effective_tokens'])
                if timing is None:
                    reasons[perf['reason']] += 1
                    self.emit(dict(trial, reason=perf['reason']))
                    continue
                degraded = timing(study.recovery.network_bandwidth_fraction)['step_time_s']
                # Forward/backward and exposed CP/EP traffic repeat with the busiest replica's
                # microbatches. The optimizer, FSDP/DP sync and offload retain one charge per step.
                repeatable_s = (perf['compute_service_s'] - perf['operator_service_s']['adam']
                                + sum(perf['traffic_by_axis'][axis]['exposed_s'] for axis in ('cp', 'ep')))
                trial.update(step_time_s=perf['step_time_s'], mfu=perf['mfu'],
                             gradient_accumulation=work['gradient_accumulation'],
                             redistributable_step_fraction=repeatable_s/perf['step_time_s'])
                trial.update(self.replay.evaluate(geometry, point.policy, trial, degraded))
                self.emit(trial)
                # Closest feasible installation first. Rank strategies by Effective MFU on that installation.
                key = (abs(fleet-point.target), available-active, -trial['effective_mfu'], -trial['fleet_effective_mfu'], fleet)
                if fsdp not in by_domain or key < by_domain[fsdp][0]:
                    by_domain[fsdp] = key, trial
                if best_key is None or key < best_key:
                    best_key = key
                    best = (trial, perf, work, geometry, degraded, schedule)
        row.update(candidates_evaluated=tested, rejected=dict(reasons),
                   best_by_fsdp={k: v[1] for k, v in by_domain.items()})
        if best is None:
            return dict(row, reason='; '.join(reasons) or 'Empty candidate set')
        trial, perf, work, geometry, degraded, schedule = best
        reliability = self.replay.evaluate(geometry, point.policy, trial, degraded, detail=True)
        n = trial['active']
        rate = work['effective_tokens']/perf['step_time_s']/n
        return dict(row, **{**work, **perf, **trial, **reliability}, schedule_settings=schedule.model_dump(),
                    su_peer_stride_ep=(1 if trial['mapping']=='contiguous_ep' else trial['expert_fsdp']),
                    throughput_tokens_s=rate*n, per_card_tokens_s=rate, effective_per_card_tokens_s=rate*trial['ttr'],
                    installed_peak_flops=trial['installed']*hw.fp8_flops,
                    effective_flops_s=perf['training_flops_per_step']/perf['step_time_s']*trial['ttr'],
                    effective_flops_s_at_reference_peak=100000*study.hardware['950DT'].fp8_flops*trial['fleet_effective_mfu'])

    def baseline(self, model, bucket, local):
        cp, remainder = divmod(bucket.sequence_length, local)
        domains = sorted({1024, *self.study.fsdp_sizes})
        sizes = sorted({1024, *(lcm(1024, cp, f) for f in domains if cp and not remainder)})
        attempts = []
        for size in sizes:
            row = self.evaluate(Point(model=model, target=size, variant='baseline'), bucket, local,
                                [f for f in domains if size%f == 0], exact=True)
            attempts.append({'target': size, 'status': row['status'], 'reason': row.get('reason')})
            if row['status'] == 'feasible':
                break
        row.update(baseline_attempts=attempts, cases=[])
        return row

    def run(self, matrix):
        results = []
        for bucket, local in product(self.dataset.buckets, self.study.local_sequence_lengths):
            baselines = {m: self.baseline(m, bucket, local) for m in self.study.models}
            cache = {}
            for point, cases in matrix.items():
                fleet = None
                fixed_layout = None
                domains = self.study.fsdp_sizes
                if point.policy != Policy():
                    reference = cache[replace(point, variant='reference', policy=Policy())]
                    fleet = reference.get('installed')
                    if fleet is None:
                        failed = dict(reference, id=point_id(point, local, bucket.name), variant=point.variant,
                                      policy=asdict(point.policy), reason='No feasible reference installation')
                        cache[point] = dict(failed, cases=cases)
                        continue
                    if point.policy.mode == 'replica_isolation':
                        # Vary only DP membership and batch semantics on the reference candidate.
                        domains = [reference['fsdp']]
                        fixed_layout = (reference['ep'], reference['mapping'], reference['schedule'])
                row = self.evaluate(point, bucket, local, domains, installed=fleet, fixed_layout=fixed_layout)
                cache[point] = row
                row['cases'] = cases
            for row in [*baselines.values(), *cache.values()]:
                base = baselines[row['model']]
                row.update(baseline_id=base['id'], linearity=None, effective_linearity=None)
                if row['status'] == base['status'] == 'feasible':
                    row['linearity'] = row['per_card_tokens_s']/base['per_card_tokens_s']
                    if base['effective_per_card_tokens_s'] > 0:
                        row['effective_linearity'] = row['effective_per_card_tokens_s']/base['effective_per_card_tokens_s']
                results.append(row)
        return results
