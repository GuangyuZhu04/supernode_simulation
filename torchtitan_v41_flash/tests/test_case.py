"""Exercise the real engine, input isolation and accounting of the portable case."""
from collections import Counter
import json
from math import isclose
from statistics import mean

import pytest

from torchtitan_v41_flash import engine, framework, model, run
from torchtitan_v41_flash.model import Job, geometry


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    folder = tmp_path_factory.mktemp("issue5")
    # A complete forecast with the evaluation file unavailable.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run, "TEST", folder / "absent.csv")
        patch.setattr(run, "COUNTS", folder / "absent_counts.csv")
        run.forecast(folder)
    run.score(folder)
    return folder


def test_crops_and_attention_ownership():
    expected = {(0,): 28.09, (2,): 28.11, (2, 3): 53.73, (20, 24): 53.73}
    work = {ids: geometry(Job(ids, 8192, True)) for ids in expected}
    for ids, state in expected.items():
        x = work[ids]
        assert x["state_gib"] == pytest.approx(state, abs=0.005)
        assert x["routed_params"] / 8 == len(ids) * 1_698_693_120
        assert x["adam_gb"] == pytest.approx(28 * x["owned_params"] / 1e9)
    assert work[0,]["index_pairs"] == work[0,]["sparse_pairs"] == 0
    assert work[2, 3]["index_pairs"] == work[2,]["index_pairs"] == 4096**2
    assert work[2, 3]["sparse_pairs"] == 2 * work[2,]["sparse_pairs"]
    assert work[20, 24]["index_pairs"] == 8192 * 8193
    assert work[20, 24]["attention_tflop"] > work[2, 3]["attention_tflop"]


@pytest.mark.parametrize("ids", [(3,), (24,), (0, 24), (2, 2), (2, 0), (99,)])
def test_fail_closed_on_unsupported_crops(ids):
    with pytest.raises(ValueError):
        Job(ids, 8192, True)


def test_current_engine_and_adam_control(results):
    baseline = run.read_csv(results / "baseline.csv")
    assert Counter(r["level"] for r in baseline) == dict.fromkeys(["L0", "L1", "L2", "L3", "L4"], 6)
    raw = [r for r in baseline if r["level"] == "L4"]
    for b, a in zip(raw, run.read_csv(results / "adam_only.csv"), strict=True):
        assert (a["seq"], a["depth"]) == (b["seq"], b["depth"])
        assert int(b["seq"]) == 2 * int(b["local_tokens"])
        assert int(b["tokens_per_step"]) == 4 * int(b["seq"])
        assert float(b["so_bytes"]) == 0
        assert float(b["effective_bf16_TFps"]) == 216
        assert float(b["effective_hbm_GBps"]) == pytest.approx(1310.72)
        for name in ("head_no_replay_ms", "moe_ms", "exposed_ms", "peak_gib"):
            assert a[name] == b[name]
        change = float(a["wall_ms"]) - float(b["wall_ms"])
        assert change == pytest.approx(float(a["adam_ms"]) - float(b["adam_ms"]))
    assert float(raw[-1]["wall_ms"]) == pytest.approx(391.23, abs=0.005)


def test_calibration_needs_neither_total_latency_nor_validation():
    train = run.indexed(run.read_csv(run.TRAIN))
    raw = {(8192, r["depth"]): r for r in engine.simulate([8192]) if r["level"] == "L4"}
    fitted = framework.fit(train, raw)
    old = model.fit(train, raw)
    for obs in train.values():
        del obs["wall_ms"], obs["stage_ms"]
    for row in raw.values():
        del row["wall_ms"]
    assert framework.fit(train, raw) == fitted
    assert model.fit(train, raw) == old
    assert fitted["adam_GBps"] == pytest.approx(316.67, abs=0.01)
    train[Job((2,), 4096, True)] = next(iter(train.values()))
    with pytest.raises(ValueError, match="round-one"):
        framework.fit(train, raw)


def test_unmeasured_length_and_crop_without_timing_inputs(results):
    factors = json.loads((results / "coefficients.json").read_text())
    base = engine.simulate([5120])[-1]
    del base["wall_ms"]
    x = framework.predict(Job((0, 20), 5120, True), base, factors)
    assert x["roles"] == "window+full"
    assert x["tokens_per_step"] == 20480
    assert 0 < x["adam_ms"] < x["compute_ms"] < x["wall_ms"]


def test_accounting_and_decoder_only_replay(results):
    forecasts = run.indexed(run.read_csv(results / "predictions.csv"))
    for job, row in forecasts.items():
        x = {k: float(v) for k, v in row.items() if k.endswith("_ms")}
        assert isclose(x["comm_ms"], x["exposed_ms"] + x["overlap_ms"])
        assert isclose(x["wall_ms"], x["compute_ms"] + x["exposed_ms"] + x["free_ms"])
        assert isclose(x["comm_ms"], sum(x[k + "_ms"] for k in ("ag", "rs", "ep", "cp")))
        assert isclose(x["compute_ms"] + x["family_gap_ms"], sum(x[k + "_ms"] for k in
                       ("adam", "head", "attention", "routed", "shared_router", "local",
                        "vector_other", "mhc", "norm", "miscellaneous")))
        assert bool(row["peak_gib"]) == job.full_ac
    on, off = (forecasts[Job((2,), 8192, flag)] for flag in (True, False))
    for k in ("adam_ms", "head_ms", "owned_params", "ag_ms", "rs_ms", "local_ms"):
        assert on[k] == off[k]
    for k in ("cp_ms", "ep_ms", "routed_ms", "attention_ms", "wall_ms"):
        assert float(off[k]) < float(on[k])
    assert forecasts[Job((2,), 4096, True)]["adam_ms"] == on["adam_ms"]


def test_validation_groups_and_error_recomputation(results):
    run.check(results, run.PLAN)
    rows = run.read_csv(results / "comparison.csv")
    assert len(rows) == 38
    local = [r for r in rows if r["method"] == "case"]
    assert Counter(r["group"] for r in local) == dict(repeat=4, length=4, composition=1, ac_off=1)
    assert {r["method"] for r in rows if r["full_ac"] == "off"} == {"v1", "case"}
    summary = run.read_csv(results / "summary.csv")
    assert not any(r["group"] == "ac_off" and r["metric"] == "peak_gib" for r in summary)
    for method in ("L4", "adam_only", "v1", "case"):
        sample = [r for r in rows if r["method"] == method and r["full_ac"] == "on"]
        truth = run.indexed(run.read_csv(run.TEST))
        errors = [abs(float(r["pred_wall_ms"]) / float(truth[run.key(r)]["wall_ms"]) - 1) for r in sample]
        reported = next(r for r in summary if r["method"] == method and r["group"] == "full_ac"
                        and r["metric"] == "wall_ms")
        assert len(errors) == int(reported["n"]) == 9
        assert mean(errors) * 100 == pytest.approx(float(reported["mape_pct"]))


def test_frozen_recipe_sensitivities(results):
    predictions = run.indexed(run.read_csv(results / "predictions.csv"))
    rows = run.read_csv(results / "sensitivity.csv")
    assert len(rows) == 2 * len(predictions)
    for row in rows:
        ref = predictions[run.key(row)]
        if row["variant"] == "four_chunks":
            assert row["local_ms"] == ref["local_ms"]
            assert int(row["logits_fp32_bytes"]) == 2 * int(ref["logits_fp32_bytes"])
            changed = "head_ms"
        else:
            assert row["variant"] == "copy_only" and row["head_ms"] == ref["head_ms"]
            assert float(row["local_ms"]) == pytest.approx(float(ref["local_ms"]) * 46 / 54)
            changed = "local_ms"
        assert float(row["delta_ms"]) == pytest.approx(float(row[changed]) - float(ref[changed]))


def test_round_two_uses_counts_only_after_prediction(results):
    rows = run.read_csv(results / "structure.csv")
    assert len(rows) == 5
    assert all(int(r["delta"]) == 0 for r in rows)
    assert rows[-1]["metric"] == "ep_cp_vs_hcom_change"
    assert int(rows[-1]["predicted"]) == 8


def test_refuse_tampering_before_accessing_measurements(results, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "TEST", tmp_path / "not_read.csv")
    for name in (*run.FILES, "freeze.json"):
        (tmp_path / name).write_bytes((results / name).read_bytes())
    with (tmp_path / "predictions.csv").open("a") as f:
        f.write("changed")
    with pytest.raises(ValueError, match="Changed since prediction"):
        run.score(tmp_path)


def test_duplicate_or_missing_validation_rejected(results, tmp_path, monkeypatch):
    obs = run.read_csv(run.TEST)
    monkeypatch.setattr(run, "TEST", tmp_path / "bad.csv")
    for bad in (obs[:-1], obs + [obs[0]]):
        run.write_csv(run.TEST, bad)
        with pytest.raises(ValueError, match="duplicate|match all"):
            run.score(results)


def test_reject_measurements_in_plan(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("- {layer_ids: [2], seq: 8192, full_ac: true, wall_ms: 5}", encoding="utf-8")
    with pytest.raises(ValueError, match="Plan entries"):
        run.plan_jobs(path)
