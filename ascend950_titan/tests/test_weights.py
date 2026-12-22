"""Offline tests. The CPU round-trip uses the same torch/safetensors as the image."""
import contextlib
import hashlib
import io
from pathlib import Path
import shutil
import sys
import unittest
from unittest import mock
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import weights

try:
    import torch
    from safetensors.torch import load_file, save_file
except ImportError:
    torch = None


class WeightTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).parent / f".weights-{uuid.uuid4().hex}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)

    def test_offline_plans_match_hub_headers(self):
        for layers in range(1, 5):
            request = weights.plan(layers)
            names = {name for name in request["files"] if name.endswith(".safetensors")}
            self.assertEqual(names, {f"model-{n:05d}-of-00048.safetensors"
                                     for n in [2, 43, *range(3, layers + 3)]})
            self.assertEqual(request["output_tensors"], 3 + 1173 * layers + 7 * (layers >= 3))
        self.assertEqual(weights.plan(1)["source_bytes"], 10051297675)
        self.assertEqual(weights.plan(1)["output_tensor_bytes"], 30158654936)
        with self.assertRaises(ValueError):
            weights.plan(5)

    def test_index_filter(self):
        keep = ["embed.weight", "head.weight", "norm.weight", "layers.0.hc_attn_scale",
                "layers.1.ffn.experts.383.w3.weight", "layers.1.ffn.experts.383.w3.scale",
                "layers.1.ffn.gate.bias"]
        drop = ["layers.1.ffn.gate.bias_vl", "layers.1.engram.wkv.weight", "layers.2.hc_attn_base",
                "mtp.0.norm.weight", "vision.foo.weight", "image_start"]
        self.assertEqual(list(weights.select_keys(dict.fromkeys(keep + drop, "x"), 2)), keep)
        with self.assertRaisesRegex(ValueError, "misplaced"):
            weights.select_keys({"layers.0.attn.wq_a.scale": "x"}, 1)

    def test_resume_verify_and_offline(self):
        spec = {"bytes": 5, "sha256": hashlib.sha256(b"abcde").hexdigest()}
        path = self.root / "raw"
        path.with_suffix(".part").write_bytes(b"ab")
        response = io.BytesIO(b"cde")
        response.status = 206
        response.headers = {"Content-Range": "bytes 2-4/5"}
        with mock.patch.object(weights, "urlopen", return_value=response) as open_url:
            weights.fetch(path, spec, "https://example.invalid", False)
            self.assertEqual(open_url.call_args.args[0].get_header("Range"), "bytes=2-")
            self.assertEqual(path.read_bytes(), b"abcde")
            weights.fetch(path, spec, "", True)
            with self.assertRaises(FileNotFoundError):
                weights.fetch(self.root / "absent", spec, "", True)
            path.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                weights.fetch(path, spec, "", True)
            open_url.assert_called_once()

    @unittest.skipUnless(torch is not None and hasattr(torch, "float8_e8m0fnu"),
                         "Requires the CPU torch and safetensors in the A5 image")
    def test_offline_decode_roundtrip(self):
        raw, out = self.root / "raw", self.root / "bf16"
        raw.mkdir()
        block = "layers.0.attn.wq_a"
        expert = "layers.0.ffn.experts.0.w1"
        scales = torch.tensor([[1., 2.], [4., 8.]]).to(torch.float8_e8m0fnu)
        data = {
            "embed.weight": torch.ones(2, 2, dtype=torch.bfloat16),
            "layers.0.hc_attn_scale": torch.ones(3, dtype=torch.float32),
            block + ".weight": torch.full((64, 64), 1.5).to(torch.float8_e4m3fn),
            block + ".scale": scales,
            expert + ".weight": torch.full((2, 32), -39, dtype=torch.int8),  # 0xD9 -> -0.5, -3
            expert + ".scale": scales.clone(),
            "layers.1.hc_attn_scale": torch.zeros(3, dtype=torch.float32),
        }
        shard = "model-00003-of-00048.safetensors"
        save_file(data, raw / shard)
        weights.write_json(raw / weights.INDEX, {"weight_map": dict.fromkeys(data, shard)})
        weights.write_json(raw / "config.json", {
            "quantization_config": {"quant_method": "fp8"},
            "text_config": {"compress_ratios": [0, 0, 2], "num_hidden_layers": 3,
                            "kv_source_layer_ids": [2], "index_source_layer_ids": [2]},
        })
        for asset in ("tokenizer.json", "tokenizer_config.json", "LICENSE"):
            (raw / asset).write_bytes(b"{}")
        files = {p.name: {"bytes": p.stat().st_size, "sha256": weights.sha256(p)}
                 for p in raw.iterdir()}
        files[shard].update(output_tensors=4, output_tensor_bytes=8 + 12 + 2 * (4096 + 128))
        args = ["--source", str(raw), "--output", str(out), "--offline"]
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        with mock.patch.dict(weights.MANIFEST, files=files), mock.patch.object(weights, "SHARD_LIMIT", 64):
            with contextlib.redirect_stdout(io.StringIO()):
                weights.main(args)
                weights.main([*args, "--verify-output"])
            cfg = weights.read_json(out / "config.json")
            self.assertNotIn("quantization_config", cfg)
            self.assertEqual(cfg["text_config"]["compress_ratios"], [0])
            index = weights.read_json(out / weights.INDEX)
            self.assertEqual(index["metadata"]["total_size"], files[shard]["output_tensor_bytes"])
            result = {}
            for filename in set(index["weight_map"].values()):
                result.update(load_file(out / filename))
            self.assertEqual(len(result), 4)
            self.assertEqual(result["layers.0.hc_attn_scale"].dtype, torch.float32)
            self.assertEqual(result[block + ".weight"].dtype, torch.bfloat16)
            self.assertEqual(result[block + ".weight"][::32, ::32].tolist(), [[1.5, 3.], [6., 12.]])
            self.assertEqual(result[expert + ".weight"][:, [0, 1, 32, 33]].tolist(),
                             [[-.5, -3., -1., -6.], [-2., -12., -4., -24.]])
            # TorchTitan-NPU delegates text BF16 checkpoints to this DCP reader.
            import torch.distributed.checkpoint as dcp
            state = {key: torch.empty_like(value) for key, value in result.items()}
            reader = dcp.HuggingFaceStorageReader(str(out))
            dcp.load(state, storage_reader=reader, no_dist=True)
            for key, value in result.items():
                torch.testing.assert_close(state[key], value)
            (out / "tokenizer.json").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                weights.main([*args, "--verify-output"])


if __name__ == "__main__":
    unittest.main()
