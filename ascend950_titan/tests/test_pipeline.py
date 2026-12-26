from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
from types import SimpleNamespace
import sys
import shutil
import unittest
from unittest.mock import patch
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run
from experiment import ROOT, Workload, token_window
from tools import probe_expert_step, project, simulate, trace_fit, weights


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class PipelineTests(unittest.TestCase):
    def test_issue5_expert_probe(self):
        spec = probe_expert_step.plan()
        self.assertEqual(sum(math.prod(shape) for shape in spec["shapes"]), spec["numel"])
        self.assertEqual(spec["numel"], simulate.inventory(Workload(1))["routed"] // 8)
        self.assertEqual(spec["one_fp32_buffer_gib"], 6.328125)
        traffic = spec["logical_gb"]
        self.assertAlmostEqual(traffic["divide_one_copy"] - traffic["copy_only"], 13.58954496)
        self.assertEqual(probe_expert_step.plan(1)["numel"] * 48, spec["numel"])
        with self.assertRaises(ValueError):
            probe_expert_step.plan(0)

    def test_probe_excludes_warmup_and_drains_each_sample(self):
        events = []
        result = probe_expert_step.measure(lambda: events.append("run"), lambda: events.append("sync"), 2, 3)
        self.assertEqual(events, ["run", "run", "sync"] + ["run", "sync"] * 3)
        self.assertEqual(len(result["wall_ms"]), 3)
        self.assertEqual(result["median_ms"], sorted(result["wall_ms"])[1])

    def setUp(self):
        root = ROOT / "outputs"
        root.mkdir(exist_ok=True)
        self.dir = root / f"test-{uuid.uuid4().hex}"
        self.dir.mkdir()
        self.addCleanup(shutil.rmtree, self.dir)

    def invoke(self, *argv):
        with redirect_stdout(StringIO()) as capture:
            run.main(list(map(str, argv)))
        return capture.getvalue()

    def test_crop_retains_real_topology(self):
        for n in (1, 2, 3, 4):
            layers = [SimpleNamespace(moe=SimpleNamespace(num_experts=384), engram=i in (1, 14))
                      for i in range(40)]
            model = SimpleNamespace(dim=5120, n_layers=40, layers=layers,
                                    compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20,
                                    kv_source_layers=(2, 8, 14, 20), index_source_layers=(2, 8, 14, 20, 24))
            Workload(n).crop(model)
            self.assertEqual(len(model.layers), n)
            self.assertEqual(model.kv_source_layers, (2,) if n >= 3 else ())
            self.assertEqual(model.index_source_layers, model.kv_source_layers)
            self.assertTrue(all(layer.engram is None for layer in model.layers))
            self.assertEqual(model.candidate_source_layer, -1)
            # Original FP32 mHC and sinks, plus FP32 routing-bias buffers.
            stored = 2 * simulate.inventory(Workload(n))["total"] + n * (2 * (2 * (24 * 20480 + 27) + 64) + 4 * 384)
            self.assertEqual(stored, weights.plan(n)["output_tensor_bytes"])

    def test_causal_windows_and_guardrails(self):
        ids = [7, 10, 9]
        self.assertEqual(token_window(ids, 8, 5), [9, 7, 10, 9, 7, 10])
        self.assertEqual(token_window(ids, 0, 1), [7, 10])
        with self.assertRaises(ValueError):
            token_window([], 0, 1)
        with self.assertRaises(ValueError):
            self.invoke("plan", "--seq-len", 230)
        with self.assertRaisesRegex(ValueError, "warmup"):
            self.invoke("profile", "--steps", 3)
        with self.assertRaisesRegex(ValueError, "profile ranks"):
            self.invoke("plan", "--profile-ranks", "0,8")
        with self.assertRaisesRegex(ValueError, "Missing"):
            Workload().check_weights(self.dir)

    def test_random_mode_is_offline_and_never_implicit(self):
        preview = json.loads(self.invoke("plan", "--random-init", "--steps", 1))
        self.assertIsNone(preview["weights"])
        self.assertIsNone(preview["run"]["assets"])
        self.assertIn("torchtitan_npu.train", preview["run"]["command"])
        with patch.object(run, "execute") as proc, patch.object(run, "prepare") as prepare:
            with self.assertRaisesRegex(ValueError, "Missing"):
                self.invoke("train", "--assets", self.dir / "absent", "--out", self.dir / "missing")
            self.assertEqual(proc.call_count, 1)  # only check.py ran
            prepare.assert_not_called()

    def test_all_three_offline_routes(self):
        for mode in ("random", "local-bf16", "local-quantized"):
            out = self.dir / mode
            options = ["--random-init"] if mode == "random" else ["--local-weights", self.dir / "snapshot"]
            calls = []

            def execute(cmd, log, env):
                calls.append(log.name)
                self.assertEqual(env["HF_HUB_OFFLINE"], "1")
                if log.name != "train.log":
                    return
                spec = read(out / "run.json")
                self.assertEqual(spec["initialization"], mode)
                self.assertEqual(spec["command"], cmd)
                self.assertEqual(bool(spec["assets"]), mode != "random")
                self.assertEqual(spec["profile"], [4, 8])
                run.synthetic_trace(out, Workload())
                spec.pop("steps")  # this fixture has metrics only for the four profiled steps
                run.write_json(out / "run.json", spec)

            with patch.object(run, "execute", side_effect=execute), patch.object(run, "prepare") as prepare, \
                    patch("tools.local_weights.link_prefix", return_value={"quantized": mode == "local-quantized"}) as link:
                self.invoke("all", "--offline", "--profile-ranks", "0,1", "--out", out, *options)
                prepare.assert_not_called()
                self.assertEqual(link.called, mode != "random")
            self.assertEqual(calls, ["env.log", "config.log", "train.log"])
            self.assertEqual(read(out / "fit/report.json")["initialization"], mode)

    def test_simulator_all_prefixes_and_geometries(self):
        hw = read(ROOT / "config/950dt.json")
        for n in (1, 2, 3, 4):
            for cards in (4, 8):
                for length in (512, 2048, 4096):
                    w = Workload(n, cards, length)
                    case = simulate.estimate(w, hw)
                    self.assertEqual(case["workload"]["effective_tokens"], length * cards)
                    self.assertEqual(case["comm_by_collective"]["ep_dispatch_combine"]["calls"], 6 * n)
                    self.assertTrue(math.isclose(case["step_time_s"], case["compute_service_s"] +
                                                 case["comm_service_s"] - case["overlap_s"]["fsdp"]))

    def test_fit_projection_holdout_and_frozen_transfer(self):
        one, two = self.dir / "one", self.dir / "two"
        self.invoke("demo", "--out", one)
        report = read(one / "fit/report.json")
        self.assertTrue(report["synthetic"])
        self.assertEqual(report["training"][0]["ranks"], 8)
        self.assertEqual(report["holdout_steps"], [7])
        factors = project.parameters(report)
        for sample in report["samples"]:
            if sample["step"] == 7:
                sample["compute_ms"] *= 999
                sample["unclassified_ms"] += 100
        self.assertEqual(factors, project.parameters(report))
        self.invoke("demo", "--out", two, "--seq-len", 1024, "--layers", 2, "--calibration", one)
        projected = read(two / "fit/projection.json")
        self.assertEqual(projected["factors"], factors)
        self.assertEqual(projected["eval_steps"], [4, 5, 6, 7])
        pred = trace_fit.simulation(two / "fit/calibrated.trace.json")
        self.assertAlmostEqual(pred["wall_ms"], pred["compute_ms"] + pred["communication_ms"]
                               - pred["overlap_ms"] + factors["gap_ms"])
        self.assertNotIn("__REPORT_DATA__", (two / "fit/report.html").read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ValueError, "new --out"):
            self.invoke("demo", "--out", one)


if __name__ == "__main__":
    unittest.main()
