"""Exercise native HF header selection without allocating multi-GiB payloads."""
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import unittest
from unittest import mock
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import local_weights as local, weights


class LocalWeightTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).parent.resolve() / f".local-hf-{uuid.uuid4().hex}"
        self.source = self.root / "snapshot"
        self.dest = self.root / "run" / "local-hf"
        self.source.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.root)
        config = dict(model_type="deepseek_v41", quantization_config={"quant_method": "fp8"},
                      text_config=dict(hidden_size=5120, vocab_size=129280, n_routed_experts=384,
                                       num_experts_per_tok=6, moe_intermediate_size=2304,
                                       num_attention_heads=64, head_dim=512, num_hidden_layers=40,
                                       compress_ratios=[0, 0, 2, 2], kv_source_layer_ids=[2, 8],
                                       index_source_layer_ids=[2, 8]))
        weights.write_json(self.source / "config.json", config)
        for name in ("tokenizer.json", "tokenizer_config.json"):
            (self.source / name).write_text("{}", encoding="utf-8")

    def snapshot(self, layers=1, quantized=False, mutate=None):
        """Use real headers but fake the stat size of the unallocated payload."""
        layout = local._layout(layers, quantized)
        if mutate:
            mutate(layout)
        shard = self.source / "shard.safetensors"
        # These extra entries in a full checkpoint must never be opened.
        mapping = dict.fromkeys(layout, shard.name)
        for name in ("layers.1.engram.embed.weight", "mtp.0.norm.weight", "layers.0.ffn.gate.bias_vl",
                     "vision.patch_embed.weight", "layers.4.hc_ffn_fn"):
            mapping[name] = "not-mounted.safetensors"
        weights.write_json(self.source / weights.INDEX, {"weight_map": mapping})
        end, header = 0, {}
        for key, (shape, dtype) in layout.items():
            size = math.prod(shape) * {"F32": 4, "BF16": 2}.get(dtype, 1)
            header[key] = dict(shape=shape, dtype=dtype, data_offsets=[end, end + size])
            end += size
        encoded = json.dumps(header).encode()
        shard.write_bytes(struct.pack("<Q", len(encoded)) + encoded)
        original = Path.stat

        def stat(path, *args, **kwargs):
            value = original(path, *args, **kwargs)
            if path == shard:
                return os.stat_result((*value[:6], value.st_size + end, *value[7:]))
            return value

        patch = mock.patch.object(Path, "stat", stat)
        patch.start()
        self.addCleanup(patch.stop)

    def test_prefix_layout_matches_hub_header_totals(self):
        for n in (1, 2, 3, 4):
            layout = local._layout(n, False)
            count = sum(math.prod(shape) * (4 if dtype == "F32" else 2)
                        for shape, dtype in layout.values())
            self.assertEqual(count, weights.plan(n)["output_tensor_bytes"])
            self.assertEqual(len(layout), weights.plan(n)["output_tensors"])
            raw = local._layout(n, True)
            self.assertEqual(raw["layers.0.ffn.experts.383.w2.weight"], ((5120, 1152), "I8"))
            self.assertEqual(raw["layers.0.attn.wq_a.scale"], ((40, 160), "F8_E8M0"))

    def test_local_bf16_with_stale_quantization_flag(self):
        self.snapshot(3)
        before = weights.sha256(self.source / "config.json")
        with mock.patch.object(Path, "symlink_to", autospec=True) as link:
            report = local.link_prefix(self.source, self.dest, 2)
        self.assertFalse(report["quantized"])
        self.assertEqual(link.call_count, 3)
        self.assertEqual(report["files"], ["shard.safetensors"])
        self.assertEqual(report["index_sha256"], weights.sha256(self.source / weights.INDEX))
        self.assertEqual(weights.sha256(self.source / "config.json"), before)
        view = weights.read_json(self.dest / "config.json")
        self.assertNotIn("quantization_config", view)
        self.assertEqual(view["text_config"]["num_hidden_layers"], 2)
        index = weights.read_json(self.dest / weights.INDEX)
        self.assertEqual(index["metadata"]["total_size"], weights.plan(2)["output_tensor_bytes"])
        self.assertEqual(len(index["weight_map"]), weights.plan(2)["output_tensors"])

    def test_quantized_links_and_external_tokenizer(self):
        self.snapshot(3, True)
        tokenizer = self.root / "tokenizer"
        tokenizer.mkdir()
        for name in ("tokenizer.json", "tokenizer_config.json"):
            (self.source / name).rename(tokenizer / name)
        with self.assertRaisesRegex(ValueError, "tokenizer directory"):
            local.link_prefix(self.source, self.dest, 3)
        try:
            report = local.link_prefix(self.source, self.dest, 3, tokenizer)
        except OSError as exc:
            if getattr(exc, "winerror", 0) != 1314:
                raise
            # Windows without developer mode cannot create symlinks. Exercise
            # the full raw path and check exactly which links were requested.
            with mock.patch.object(Path, "symlink_to", autospec=True) as link:
                report = local.link_prefix(self.source, self.dest, 3, tokenizer)
            link.assert_any_call(self.dest / "tokenizer.json", tokenizer / "tokenizer.json")
            link.assert_any_call(self.dest / "model-00001-of-00001.safetensors",
                                 self.source / "shard.safetensors")
        else:
            self.assertTrue((self.dest / "tokenizer.json").is_symlink())
            link = self.dest / "model-00001-of-00001.safetensors"
            self.assertTrue(link.is_symlink())
            self.assertEqual(link.resolve(), self.source / "shard.safetensors")
        self.assertTrue(report["quantized"])
        index = weights.read_json(self.dest / weights.INDEX)["weight_map"]
        self.assertIn("layers.2.attn.indexer.wq_b.scale", index)
        self.assertNotIn("layers.1.engram.embed.weight", index)
        self.assertEqual(weights.read_json(self.dest / "config.json")["quantization_config"]["expert_dtype"], "fp4")

    def test_missing_scale(self):
        self.snapshot(1, True, lambda x: x.pop("layers.0.ffn.experts.383.w3.scale"))
        with self.assertRaisesRegex(ValueError, "383.w3.scale"):
            local.link_prefix(self.source, self.dest, 1)
        self.assertFalse(self.dest.exists())

    def test_wrong_shape_and_source_protection(self):
        self.snapshot(mutate=lambda x: x.update({"head.weight": ((5120, 129280), "BF16")}))
        with self.assertRaisesRegex(ValueError, "head.weight"):
            local.link_prefix(self.source, self.dest, 1)
        with self.assertRaisesRegex(ValueError, "outside"):
            local.link_prefix(self.source, self.source / "dest", 1)

    def test_wrong_dtype(self):
        self.snapshot(mutate=lambda x: x.update({"norm.weight": ((5120,), "F16")}))
        with self.assertRaisesRegex(ValueError, "Wrong dtype"):
            local.link_prefix(self.source, self.dest, 1)

    def test_truncated_header(self):
        file = self.root / "broken.safetensors"
        file.write_bytes(struct.pack("<Q", 2048) + b"{}")
        with self.assertRaisesRegex(ValueError, "header length"):
            local._header(file)


if __name__ == "__main__":
    unittest.main()
