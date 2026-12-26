"""Regression checks for the rounded #5 data and the two depth holdouts."""
import pytest

from scripts.analyze_training_issue5 import baselines, diagnose, evaluate, observations, score, sensitivity
from supernode_sim.training_fidelity import LEVELS


@pytest.fixture(scope="module")
def sims():
    return baselines()


def test_issue5_reproduction_and_time_accounting(sims):
    for r in observations():
        b = sims[r["layers"]]
        for level in LEVELS:
            assert b[level] == pytest.approx(r[level + "_ms"], abs=0.005)
        assert b["L4_no_credit"] < b["L4"]
        d = diagnose(r, b)
        assert d["wall_gap"] == pytest.approx(
            d["adam_delta"] + d["rest_compute_delta"] + d["exposed_delta"]
            + d["free"] + d["median_residual"] + d["wall_minus_stage"])
        assert abs(d["serial_2B"] - r["comm_ms"]) < 1
        assert d["serial_4B"] > r["comm_kernels_ms"]


def test_v2_rerun_replaces_rather_than_adds_adam(sims):
    rows = observations()
    rerun = baselines(v2=True)
    for r in rows:
        b, v = sims[r["layers"]], rerun[r["layers"]]
        for level in LEVELS:
            assert v[level] == pytest.approx(r["v2_" + level + "_ms"], abs=0.005)
        assert v["L1"] - b["L1"] == pytest.approx(v["adam"] - b["adam"])
        assert v["exposed"] == b["exposed"]
    old, _ = evaluate(rows, sims)
    new, _ = evaluate(rows, rerun)
    for before, after in zip(old, new, strict=True):
        for key in ("adam_only", "split", "pooled"):
            assert after[key] == pytest.approx(before[key])
    assert diagnose(rows[0], rerun[1])["l2_rest_compute_delta"] == pytest.approx(-27.80, abs=0.005)


def test_v2_rate_and_sampling_controls():
    checks = sensitivity()
    for model, v2 in checks["v2"].items():
        assert checks["hbm_only"][model]["L1"] == pytest.approx(v2["L1"])
        assert checks["hbm_only"][model]["L2"] == pytest.approx(v2["L2"], abs=0.1)
        assert checks["fp32_only"][model]["L1"] == pytest.approx(checks["v1"][model]["L1"])
        assert checks["tiles_1"][model]["L3"] > v2["L2"] > v2["L3"]
        assert checks["tiles_8"][model]["L3"] == v2["L3"]
        assert checks["chunks_4"][model]["routed_ms"] == v2["routed_ms"]


@pytest.mark.parametrize("depth", [1, 2])
def test_holdout_predictions_do_not_depend_on_target_measurements(sims, depth):
    rows = observations()
    predictions, _ = evaluate(rows, sims)
    scores = score(rows, predictions)
    assert scores["wall_scores"]["split"]["mape_pct"] == pytest.approx(2.41, abs=0.005)
    assert scores["split_scores"]["exposed"]["mape_pct"] == pytest.approx(22.51, abs=0.005)
    targets = {r["case"] for r in rows if r["layers"] == depth}
    for r in rows:
        if r["case"] in targets:
            for k in r.keys() - {"case", "layers"}:
                r[k] *= 2
    changed, _ = evaluate(rows, sims)
    for before, after in zip(predictions, changed, strict=True):
        if before["case"] in targets:
            assert before["wall_ms"] != after["wall_ms"]
            for k in ("multiplier", "adam_only", "pooled", "adam", "compute", "exposed", "stage", "split"):
                assert before[k] == after[k]
