"""Run the December 8 UBL workload and placement on the current two-tier SO Clos."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from supernode_sim.case_studies.weak_scaling.ubl_group_timing import group_bandwidths, group_timing, group_traffic
from supernode_sim.case_studies.weak_scaling.ubl_layer_update import evaluate_layerwise
from supernode_sim.case_studies.weak_scaling.ubl_rails import (
    GROUPED_FLEETS, STUDY_FLEETS, byte_rail_scale_out, rail_settings,
)


REFERENCE = ROOT / "outputs" / "ascend-ubl-study-100pct-20261208"
OUTPUT = ROOT / "outputs" / "ascend-ubl-16rail-GBps-clos" / "study"


def _archive_module(name):
    """Isolate the frozen runner's module-level dependencies from other imports."""
    spec = spec_from_file_location(f"_ubl_group_study_{name}", REFERENCE / f"{name}.py")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_runner(out, scale_out=None, *, small_scale_out=None, layerwise_update=False, phase_consistent=False):
    # The frozen sources import their siblings by name. Resolve those imports
    # here so a caller can construct a runner without configuring sys.path.
    prior_path = sys.path.copy()
    try:
        sys.path.insert(0, str(REFERENCE))
        reference = _archive_module("reproduce")
        reference.reliability_model = _archive_module("reliability_model")
        performance = _archive_module("performance_model")
    finally:
        sys.path[:] = prior_path
    if scale_out is None and small_scale_out is None:
        small_scale_out = byte_rail_scale_out(STUDY_FLEETS[0])
    so = byte_rail_scale_out() if scale_out is None else scale_out
    rates_by_fleet = {n: group_bandwidths(so, cards=n) for n in GROUPED_FLEETS}
    first_fleet = GROUPED_FLEETS[0]
    original_traffic, original_timing = performance._traffic, performance._timing

    def traffic(*args, **kwargs):
        rows, tiles, chunks = original_traffic(*args, **kwargs)
        cards = kwargs["cards"]
        if cards in rates_by_fleet:
            group_traffic(rows, cards=cards, su=kwargs["su"], rates=rates_by_fleet[cards],
                          rtt_us=kwargs["rtt_us"], so_rtt_us=kwargs["so_rtt_us"])
        return rows, tiles, chunks

    def timing(rows, *args):
        entry = next(iter(rows.values()))
        if "cross_group_so_bytes" not in entry:
            return original_timing(rows, *args)
        # Before fleet-wide rail sharing, the rate was identical at both sizes.
        rates = rates_by_fleet[entry.get("upper_rail_fleet_cards", first_fleet)]
        return group_timing(original_timing, rates, rows, *args)

    # Keep the original candidate selection, memory admission, compute ledgers,
    # overlap and fault replay. Only this runner's private transport model changes.
    performance._traffic, performance._timing = traffic, timing
    if layerwise_update or phase_consistent:
        performance.evaluate = partial(evaluate_layerwise, performance.evaluate, timing, layerwise=layerwise_update)
    reference.performance_model = performance

    class GroupRunner(reference.Runner):
        def group_rates_for(self, cards):
            return rates_by_fleet[cards]

        @property
        def group_rates(self):
            """Legacy interface for profiles whose service is independent of fleet size."""
            if so["group_clos"].get("uplink_fabric") is not None:
                raise ValueError("Upper rail service depends on fleet size; use group_rates_for(cards)")
            return rates_by_fleet[first_fleet]

        def settings(self, point):
            hw, assumptions, model, kwargs = super().settings(point)
            if point.target in GROUPED_FLEETS:
                rates = self.group_rates_for(point.target)
                hw = hw.model_copy(update={"so_Bps": rates["so_Bps"]})
                assumptions = assumptions.model_copy(update={"so_efficiency": rates["so_efficiency"]})
            elif point.target in STUDY_FLEETS and small_scale_out is not None:
                hw = hw.model_copy(update={"so_Bps": small_scale_out["injection_Bps"]})
                assumptions = assumptions.model_copy(update={"so_efficiency": small_scale_out["efficiency"]})
            return hw, assumptions, model, kwargs

    return reference, GroupRunner(out)


def evaluate_point(runner, point, bucket, local):
    """Admit the reference rank placement, then select a schedule using its original policy."""
    cards = point.target
    rails = rail_settings(cards)
    network = dict(rails)
    if cards in GROUPED_FLEETS:
        network.update(runner.group_rates_for(cards))
    hardware, _, _, settings = runner.settings(point)
    topology = settings["topology"]
    physical_su = runner.module["ubl"] if topology == "ubl" else point.su
    work = bucket.workload(local, cards, runner.ds.max_documents_per_step)
    cp = work["cp"]
    # EP and dense FSDP fit inside a UBL. Forced-SO expert FSDP and all replica
    # collectives have strides divisible by the slot width. Only contiguous CP
    # can require an unequal-number peer in a different physical SU.
    split_cp = cards % physical_su == 0 and physical_su < cards and physical_su % cp != 0
    if split_cp and rails["rail_connectivity"] == "same_number":
        src, dst = physical_su - 1, physical_su
        return {
            **work, **network, "status": "infeasible", "reason": (
                f"CP{cp} requires ranks {src} and {dst} in different physical SU domains "
                f"to communicate on different SO rails ({src % rails['rail_count']} and "
                f"{dst % rails['rail_count']})"
            ),
            "blocked_collective": "cp_kv_and_dkv", "model": point.model, "hardware": point.hardware,
            "installed": cards, "su": point.su, "physical_su": physical_su, "topology": topology,
            "so_Bps": hardware.so_Bps, "su_Bps": hardware.su_Bps,
            "variant": point.variant, "bucket": bucket.name,
        }
    return {**runner.point(point, bucket, local, [], fixed=True), **network}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, nargs="+", choices=STUDY_FLEETS, default=STUDY_FLEETS,
                        help="Actual installed fleet sizes (default: all four).")
    parser.add_argument("--su", type=int, nargs="+",
                        help="Nominal SU sizes (default: the study's SU128 and SU1024).")
    parser.add_argument("--variant", choices=("wired", "merged_su"), default="wired",
                        help="wired keeps 128-card UBLs; merged_su uses the nominal SU physically.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    out = args.output.resolve()
    if out == REFERENCE:
        parser.error("Choose a separate directory for the new metrics.csv and results.json.")
    if not (REFERENCE / "reproduce.py").is_file():
        parser.error(f"The reference simulation inputs and scripts are required at {REFERENCE}")

    sys.dont_write_bytecode = True
    reproduce, runner = make_runner(out)
    su_sizes = args.su or runner.cfg["primary_su_sizes"]
    if any(su not in runner.cfg["counterfactual_su"] for su in su_sizes):
        parser.error(f"Reference SU sizes are {runner.cfg['counterfactual_su']}")
    rows = []
    for bucket in runner.ds.buckets:
        extras = runner.cfg["extra_local_lengths_per_context"].get(str(bucket.sequence_length), [])
        for local, cards, su, model in product(
            [*runner.cfg["local_lengths"], *extras], args.cards, su_sizes, runner.study.models,
        ):
            point = reproduce.Point(target=cards, su=su, variant=args.variant, model=model)
            rows.append(evaluate_point(runner, point, bucket, local))
    out.mkdir(parents=True, exist_ok=True)
    reproduce.dump(out / "results.json", rows)
    fields = ("installed", "rail_count", "rail_connectivity", "model", "hardware", "variant", "su",
              "physical_su", "bucket", "local_sequence_length", "cp", "hsdp", "schedule", "status",
              "reason", "blocked_collective", "step_time_s", "mfu", "effective_mfu", "so_Bps", "su_Bps",
              "so_efficiency", "so_links_per_card", "card_so_ports_per_attachment", "so_line_effective_Bps",
              "card_lines_nominal_Bps", "card_lines_effective_Bps",
              "leaf_down_port_effective_Bps", "effective_so_Bps", "group_rail_effective_Bps",
              "cross_group_effective_Bps_per_card", "group_uplink_share_Bps_per_card",
              "global_rail_effective_Bps", "global_rail_share_Bps_per_card", "cross_group_so_bytes",
              "group_uplink_extra_serialization_s", "upper_rail_extra_serialization_s")
    reproduce.csv_dump(out / "metrics.csv", [{key: row.get(key) for key in fields} for row in rows])
    counts = Counter(row["status"] for row in rows)
    blocked = sum("blocked_collective" in row for row in rows)
    print(f"{len(rows)} placements, {counts['feasible']} feasible, {blocked} blocked by SO rails. {out}")


if __name__ == "__main__":
    main()
