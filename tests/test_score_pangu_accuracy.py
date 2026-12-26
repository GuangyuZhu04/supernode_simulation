"""Independent tests of the evidence boundary, interval algebra and scores."""

from __future__ import annotations

import gzip
import hashlib
import json
import pytest

from scripts import score_pangu_accuracy as sc


def event(op, start, end, kind="hccl", phase="F2", layer=15):
    return dict(
        op=op,
        kind=kind,
        phase=phase,
        layer=layer,
        start_s=start / 1000,
        end_s=end / 1000,
        calls=1,
        recipe="demo",
    )


def frozen(root, dataset="matched", step="base"):
    path = root / dataset / step / "L4"
    path.mkdir(parents=True)
    contents = {
        "events.json.gz": [event("gemm", 1, 3, "compute"), event("ag", 2, 5)],
        "summary.json": dict(
            events=2,
            level="L4",
            step_s=0.005,
            compute_s=0.002,
            device_s=0.004,
            idle_s=0.001,
            exposed_s=0.002,
            overlap_s=0.001,
            comm_s=0.003,
            global_step_s=0.006,
        ),
        "recipes.json.gz": {"demo": []},
        "extra.json": {"disposition": "covered by hash even though not required by scoring"},
    }
    manifest = dict(dataset=dataset, step=step, level=4, outputs={})
    for name, item in contents.items():
        raw = json.dumps(item).encode()
        if name.endswith(".gz"):
            raw = gzip.compress(raw)
        (path / name).write_bytes(raw)
        manifest["outputs"][name] = hashlib.sha256(raw).hexdigest()
    (path / "frozen.json").write_text(json.dumps(manifest), encoding="utf8")
    return path


def observation():
    return dict(
        step=[dict(metric="device", name="device", exp8_ms=4, exp9_ms=5, matched_l4_ms=4, issue6_l4_ms=4)],
        comm=[
            dict(
                key="dense_ag",
                op="AG",
                match="同族",
                old_mapping="ag",
                new_mapping="ag",
                exp8_ms=2,
                exp9_ms=4,
                exp8_calls=1,
                exp9_calls=1,
                **{
                    prefix + "_" + field: value
                    for prefix in ("old", "new")
                    for field, value in dict(
                        ms=3, exposed_ms=2, only_exposed_ms=2, overlap_ms=1, mean_us=3000
                    ).items()
                },
            )
        ],
        comm_pairs=[],
        compute=[],
        gemm=[],
        issue6_wall=[dict(name="P50", wall_ms=8)],
    )


def test_check_all_outputs_before_score_and_discover_only_l4(tmp_path):
    folder = frozen(tmp_path)
    extra = frozen(tmp_path, "issue6", "unusual-balanced-depth3")
    (tmp_path / "matched/incomplete/L4").mkdir(parents=True)
    (folder.parent / "L0").mkdir()
    (folder.parent / "L0/frozen.json").write_text("{}")
    assert sc.discover(tmp_path) == [folder, extra]
    assert sc.read_frozen(folder)[0]["events"] == 2
    (folder / "extra.json").write_text("{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        sc.score(folder, observation())
    (folder / "extra.json").unlink()
    with pytest.raises(ValueError, match="missing frozen"):
        sc.read_frozen(folder)


def test_rank_clock_and_global_host_target_are_not_exchanged(tmp_path):
    ref = observation()
    s, d = sc.score(frozen(tmp_path), ref)
    assert s["device_ms"] == 4 and s["step_ms"] == 5 and s["global_step_ms"] == 6
    assert s["device_err9_pct"] == pytest.approx(-20)
    assert s["base_checks"] == 6 and s["host_p50_ms"] is None
    assert s["comm_wape8_pct"] is None  # One known call cannot stand in for 22 families.
    sole = next(r for r in d if r["metric"] == "only_exposed")
    assert sole["pred"] == 2 and sole["real8"] is None
    new, rows = sc.score(frozen(tmp_path, "issue6"), ref)
    assert new["host_p50_ms"] == 8 and new["host_err_pct"] == -25
    assert all(r["real8"] is None and r["real9"] is None for r in rows)
    ref["step"][0]["matched_l4_ms"] = 4.1
    with pytest.raises(ValueError, match="device"):
        sc.score(tmp_path / "matched/base/L4", ref)


def test_family_intersections_not_pair_sums_and_no_duplicate_p2p():
    events = [
        event("x", 0, 6),
        event("a", 0, 3),
        event("b", 1, 4),
        event("fused", 2, 3, "ep"),
        event("p", 6, 7),
    ]
    totals, ops, pairs = sc.intervals(events, dict(x="cp", a="dense_ag", b="expert_rs", p="p2p"))
    assert totals["aw"] == totals["cpw"] == 4
    assert pairs["cp", "dense_ag"] + pairs["cp", "expert_rs"] == 6
    assert totals["one"] == 3 and totals["multi_exposed"] == 3
    assert totals["device"] == 7 and totals["compute"] == 1
    assert ops["p2p"]["calls"] == 1 and ops["p2p"]["only_exposed"] == 1
    assert ops["cp"]["window"] == 6 and ops["cp"]["overlap"] == 1


def test_fused_union_and_exact_window_restriction():
    events = [
        event("shared", 0, 2, "compute"),
        event("ep_in", 1, 3, "ep"),
        event("routed", 3, 5, "compute"),
        event("routed", 5, 9, "compute", "F1"),
        event("engram", 9, 10, "compute", layer=12),
        event("engram", 10, 13, "compute", layer=1),
        event("engram", 13, 14, "compute", layer=3),
    ]
    labels = [
        dict(operator="MegaMoE 前向", windows="全部微批", scope="全步融合核"),
        dict(operator="MegaMoE 前向", windows="F15", scope="层窗合计"),
        dict(operator="Engram 前向", windows="F1,F15", scope="层窗合计"),
    ]
    full, window, engram = list(sc.compute_windows(events, labels, False))
    assert full[:3] == ("moe_f", 9, 2)
    assert window[:3] == ("moe_window_f", 5, 1)
    assert engram[:3] == ("engram_f", 4, 2)
    assert list(sc.compute_windows(events, labels, True))[-1][1] is None


def test_gemm_uses_single_service_and_complete_signature_set():
    g = dict(kind="gemm", phase="dgrad", m=3, n=4, k=5, dtype="fp8", output="bf16", service_s=0.002)
    part = dict(result=g, fraction=0.5, repeat=4)
    times, counts = sc.gemms([event("x", 0, 4, "compute")], {"demo": [part]})
    sig = ("dgrad", 3, 4, 5, "fp8", "bf16")
    assert times[sig] == 2000 and counts[sig] == 2
    records = [dict(real8=5, delta8=1, pred=6), dict(real8=15, delta8=-2, pred=13)]
    assert sc.wape(records, "8", 2) == 15
    assert sc.wape(records, "8", 3) is None
    records[1]["pred"] = None
    assert sc.wape(records, "8", 2) is None


@pytest.mark.skipif(
    not (sc.RUNS / "matched/base/L4/frozen.json").is_file() or not (sc.REFERENCE / "step.csv").is_file(),
    reason="local PanGu artifacts not present",
)
def test_local_baseline_matches_previous_report():
    s, _ = sc.score(sc.RUNS / "matched/base/L4", sc.references(sc.REFERENCE))
    assert s["base_checks"] >= 230 and s["base_max_abs_diff"] < 1e-6
    assert s["comm_groups"] == 22 and s["gemm_shapes"] == 31
    assert s["comm_wape9_pct"] == pytest.approx(42.7614744267)
    assert s["gemm_wape8_pct"] == pytest.approx(3.9776900831)
