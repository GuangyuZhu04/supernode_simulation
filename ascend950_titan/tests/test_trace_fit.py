"""Offline trace tests. No torch, Ascend device or browser required."""
import contextlib
import csv
import gzip
import io
import json
from pathlib import Path
import re
import shutil
import sys
import unittest
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import trace_fit


def event(name, ts, dur, cat="Kernel", **args):
    return dict(ph="X", pid=4, tid=7, name=name, ts=ts, dur=dur, cat=cat, args=args)


def simulated(level="L1"):
    return [
        event("modeled step", 0, 1000, "training.step", level=level),
        event("matmul", 0, 600, "training.compute", operator="dense_and_shared"),
        event("EP", 500, 500, "training.communication", operator="ep_dispatch_combine"),
        event("duplicate", 0, 1000, "training.attribution", operator="ignored"),
        event("parts", 0, 1000, "training.estimate", operator="ignored"),
    ]


def measured(step, duration):
    a = step * 10000
    return [
        event(f"TrainStep#{step}", a, duration, "user_annotation"),
        event(f"ProfilerStep#{step}", a - 1, duration + 2, "cpu_op"),
        event("MatMul", a - 50, 650),
        event("MatMul", a + 100, 400),
        event("HcomAllReduce", a + 450, 500, "Communication"),
        event("hcclAllReduce", a + 600, 250, "Kernel"),
        event("c10d::allreduce_", a, duration, "cpu_op"),
        event("memcpy", a, duration),
        event("Unknown", a, duration, "Node"),
    ]


class TraceFitTests(unittest.TestCase):
    def setUp(self):
        # Use normal inherited ACLs on Windows, including restricted test hosts.
        self.root = Path(__file__).resolve().parent / (".trace_tmp_" + uuid.uuid4().hex)
        self.root.mkdir()

    def tearDown(self):
        target = self.root.resolve()
        if target.parent != Path(__file__).resolve().parent or not target.name.startswith(".trace_tmp_"):
            raise RuntimeError("Unexpected trace test directory")
        shutil.rmtree(target)

    def write(self, name, rows, wrapped=True):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        doc = {"schemaVersion": 1, "traceEvents": rows, "displayTimeUnit": "ms"} if wrapped else rows
        with (gzip.open if name.endswith(".gz") else open)(path, "wt", encoding="utf-8") as f:
            json.dump(doc, f)
        return path

    def report(self, real, *args):
        out = self.root / "report"
        with contextlib.redirect_stdout(io.StringIO()):
            report = trace_fit.main(["--real", str(real), "--out", str(out), *map(str, args)])
        self.assertEqual(report, json.loads((out / "report.json").read_text(encoding="utf-8")))
        return report

    def test_training_metrics_separate_from_profiled_ranks(self):
        for rank in range(2):
            path = self.root / f"metrics.rank{rank}.jsonl"
            rows = [dict(rank=rank, step=step, loss=5-step+rank, grad_norm=.1+rank,
                         wall_ms=100+rank*100, peak_gib=20-rank) for step in (1, 2)]
            path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
        sim_rows = simulated()
        sim_rows[0]["args"]["tokens"] = 1000
        sim = self.write("sim.json", sim_rows)
        real = self.write("rank0.json", measured(2, 2000))
        report = self.report(real, "--sim", sim, "--metrics", self.root)
        self.assertEqual(len(report["samples"]), 1)
        self.assertEqual(len(report["training"]), 2)
        self.assertEqual(report["samples"][0]["wall_ms"], 2)
        self.assertEqual(report["training"][0], dict(step=1, ranks=2, loss=4, grad_norm=.1, peak_gib=20,
                                                   wall_ms=200, slowest_rank=1, tokens_per_s=5000))
        self.assertTrue((self.root / "report/training.csv").exists())
        report = self.report(real, "--sim", sim, "--metrics", self.root, "--tokens", 2000)
        self.assertEqual(report["training"][1]["tokens_per_s"], 10000)
        path.write_text(json.dumps(rows[0]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            trace_fit.training_metrics(self.root, 1000)

    def test_run_provenance_and_capture_validation(self):
        workload = dict(layers=2, cards=2, seq_len=2048)
        run = dict(initialization="random", workload=workload, steps=3, profile=[2, 4], profile_ranks=[0])
        for rank in range(2):
            rows = [dict(rank=rank, step=n, loss=5., grad_norm=.1, wall_ms=10, peak_gib=2) for n in range(1, 4)]
            (self.root / f"metrics.rank{rank}.jsonl").write_text(
                "".join(json.dumps(row)+"\n" for row in rows), encoding="utf-8")
        real = self.write("rank0.json", measured(2, 1200) + measured(3, 1300))
        self.write("run.json", run, False)
        report = self.report(real, "--metrics", self.root, "--skip", 1)
        cal = json.loads((self.root / "report/calibration.json").read_text(encoding="utf-8"))
        for doc in (report, cal):
            self.assertEqual(doc["initialization"], "random")
            self.assertEqual(doc["workload"], workload)
        html = (self.root / "report/report.html").read_text(encoding="utf-8")
        self.assertIn("随机初始化，仅用于性能测试", html)

        for patch in (dict(steps=4), dict(workload={**workload, "cards": 3}),
                      dict(profile=[1, 3]), dict(profile=[1, 4]), dict(profile_ranks=[0, 1])):
            self.write("run.json", {**run, **patch}, False)
            with self.subTest(patch=patch), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.report(real, "--metrics", self.root)
        self.write("run.json", dict(initialization="demo", workload=workload), False)
        self.assertTrue(self.report(real, "--metrics", self.root)["synthetic"])

    def test_split_by_global_step_and_last_step_holdout(self):
        sim = self.write("sim.json", simulated())
        for i, durations in enumerate(([8000, 1200, 2200, 2000], [9000, 1600, 2000, 4000])):
            rows = [e for step, d in enumerate(durations) for e in measured(step, d)]
            self.write(f"run/rank_{i}/ASCEND_PROFILER_OUTPUT/trace_view.json", rows, wrapped=bool(i))
        report = self.report(self.root / "run", "--sim", sim, "--skip", 1, "--synthetic")
        self.assertTrue(report["synthetic"])
        self.assertEqual(report["train_steps"], [1, 2])
        self.assertEqual(report["holdout_steps"], [3])
        self.assertEqual(report["simulation"]["wall_ms"], 1)
        self.assertAlmostEqual(report["simulation"]["overlap_ms"], .1)
        metrics = report["metrics"]["wall_ms"]
        self.assertAlmostEqual(metrics["scale"], 1.9)
        self.assertEqual(metrics["holdout"]["before"]["mape_pct"], 75)
        self.assertAlmostEqual(metrics["holdout"]["after"]["mae_ms"], 2.1)
        for row in report["samples"]:
            self.assertAlmostEqual(row["compute_ms"], .6)
            self.assertAlmostEqual(row["communication_ms"], .5)
            self.assertAlmostEqual(row["overlap_ms"], .15)
            self.assertAlmostEqual(row["unclassified_ms"], row["wall_ms"] - .95)
        self.assertEqual(report["sources"][0]["counts"]["unknown"], 4)
        with (self.root / "report/steps.csv").open(encoding="utf-8-sig", newline="") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 8)
        self.assertTrue((self.root / "report/calibration.json").exists())

    def test_gzip_b_e_epochs_metadata_at_end_and_html_escaping(self):
        t = 1700000000000000
        rows = [
            dict(ph="B", pid=1, tid=3, name="ProfilerStep#8", ts=t),
            event("</script><img src=x>", t + 10, 20, "Node"),
            dict(ph="E", pid=1, tid=3, ts=t + 100),
            dict(ph="M", pid=4, tid=7, name="process_name", args=dict(name="Ascend Hardware")),
        ]
        self.write("run worker/worker.pt.trace.json.gz", rows, wrapped=False)
        report = self.report(self.root / "run worker")
        self.assertIsNone(report["simulation"])
        self.assertEqual(report["samples"][0]["step"], 8)
        self.assertEqual(report["samples"][0]["compute_ms"], .02)
        html = (self.root / "report/report.html").read_text(encoding="utf-8")
        self.assertNotIn("</script><img", html)
        blob = re.search(r'id="data">(.*?)</script>', html).group(1)
        self.assertEqual(json.loads(blob), report)

    def test_single_envelope_explicit_mapping_ns_and_zero_basis(self):
        epoch = 1700000000000000000
        rows = [event("CustomGem", epoch+1, 20, "Node"), event("Ring", str(epoch+19), 10, "Node")]
        path = self.write("msprof_1.json", rows)
        mapping = self.write("rules.json", {"communication": "Ring", "compute": "CustomGem"}, False)
        sim = self.write("sim.json", simulated()[:2])
        report = self.report(path, "--sim", sim, "--real-unit", "ns", "--single-step", "--mapping", mapping)
        self.assertEqual(report["train_steps"], [])
        self.assertEqual(report["holdout_steps"], [])
        self.assertAlmostEqual(report["samples"][0]["wall_ms"], 28e-6)
        self.assertAlmostEqual(report["samples"][0]["overlap_ms"], 2e-6)
        report = self.report(path, "--sim", sim, "--single-step", "--mapping", mapping, "--holdout", 0)
        self.assertIsNone(report["metrics"]["communication_ms"]["scale"])
        self.assertAlmostEqual(report["metrics"]["wall_ms"]["scale"], .028)

    def test_fail_closed_on_bad_steps_and_ambiguous_sim(self):
        rows = measured(1, 1200)
        self.write("run/rank0.json", rows)
        self.write("run/rank1.json", rows + measured(2, 1100))
        for real in (self.root / "run", self.write("no_markers.json", rows[2:]),
                     self.write("overlap.json", rows + measured(1, 1000)),
                     self.write("no_device.json", rows[:2])):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.report(real)
        with self.assertRaisesRegex(ValueError, "L0"):
            trace_fit.simulation(self.write("l0.json", simulated("L0")))
        path = self.write("sim.json", simulated() + [dict(r, pid=5) for r in simulated()])
        with self.assertRaisesRegex(ValueError, "case-id"):
            trace_fit.simulation(path)
        self.assertEqual(trace_fit.simulation(path, case_id=5)["case_id"], 5)

    def test_missing_hccl_is_not_fitted_as_zero_cost(self):
        sim = self.write("sim.json", simulated())
        rows = [r for step in (1, 2) for r in measured(step, 1500)[:4]]
        rows[0]["args"]["synthetic"] = True
        report = self.report(self.write("real.json", rows), "--sim", sim)
        self.assertTrue(report["synthetic"])
        self.assertIsNone(report["metrics"]["communication_ms"]["scale"])
        self.assertEqual(report["metrics"]["overlap_ms"]["missing_lanes"], ["communication_ms"])

    def test_discrete_rank_and_selected_step(self):
        rows = [
            event("train.step0.done", 1000, 0), event("train.step1.done", 3000, 0),
            event("kernel", 800, 1000, kernel="matmul", rank="npu0"),
            event("other", 1000, 2000, kernel="matmul", rank="npu1"),
            event("send", 1500, 600, src="npu0", dst="npu1", collective="all_gather"),
            event("offload", 1800, 1000, src="npu0", dst="cpu0"),
        ]
        sim = trace_fit.simulation(self.write("timeline.json", rows))
        self.assertEqual(sim["step"], 1)
        self.assertAlmostEqual(sim["wall_ms"], 2.)
        self.assertAlmostEqual(sim["compute_ms"], .8)
        self.assertAlmostEqual(sim["communication_ms"], .6)
        self.assertAlmostEqual(sim["overlap_ms"], .3)

    def test_streaming_json_split_across_chunks(self):
        rows = [event("abc" * 400000, 1, 2), event("last", 3, 4)]
        self.assertEqual(list(trace_fit.events(self.write("large.json", rows))), rows)
        path = self.root / "broken.json"
        path.write_text('{"traceEvents":[{"name": "cut', encoding="utf-8")
        with self.assertRaises(ValueError):
            list(trace_fit.events(path))


if __name__ == "__main__":
    unittest.main()
