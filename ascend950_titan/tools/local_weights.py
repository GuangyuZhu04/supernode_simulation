"""Build a read-only, zero-copy view of a local DeepSeek-V4.1-Flash HF snapshot.

Only the source index, config and selected safetensors headers are inspected.
This validates structure, not payload checksums or the identity of a release.
"""
import hashlib
import json
import math
from pathlib import Path
import struct

from . import weights


def _layout(layers, quantized):
    """Expected text keys, stored shapes and dtypes from the release headers."""
    result = {
        "embed.weight": ((129280, 5120), "BF16"),
        "head.weight": ((129280, 5120), "BF16"),
        "norm.weight": ((5120,), "BF16"),
    }
    for i in range(layers):
        prefix = f"layers.{i}."
        plain = {
            "attn.kv_norm.weight": (512,), "attn.q_norm.weight": (1280,),
            "attn_norm.weight": (5120,), "ffn_norm.weight": (5120,),
            "ffn.gate.weight": (384, 5120),
        }
        fp32 = {"attn.attn_sink": (64,), "ffn.gate.bias": (384,)}
        for branch in ("attn", "ffn"):
            fp32[f"hc_{branch}_base"] = (24,)
            fp32[f"hc_{branch}_fn"] = (24, 20480)
            fp32[f"hc_{branch}_scale"] = (3,)
        matrices = {
            "attn.wq_a": (1280, 5120), "attn.wq_b": (32768, 1280),
            "attn.wkv": (512, 5120), "attn.wo_a": (8192, 4096), "attn.wo_b": (5120, 8192),
        }
        # Only layer 2 owns the compressed KV and indexer in the supported prefix.
        if i == 2:
            plain.update({
                "attn.compressor.norm.weight": (512,), "attn.compressor.wkv.weight": (512, 5120),
                "attn.compressor.wgate.weight": (512, 5120), "attn.indexer.wk.weight": (128, 512),
                "attn.indexer.k_norm.weight": (128,), "attn.indexer.weights_proj.weight": (32, 5120),
            })
            matrices["attn.indexer.wq_b"] = (4096, 1280)
        for key, shape in plain.items():
            result[prefix + key] = (shape, "BF16")
        for key, shape in fp32.items():
            result[prefix + key] = (shape, "F32")
        for proj in ("w1", "w2", "w3"):
            shape = (5120, 2304) if proj == "w2" else (2304, 5120)
            matrices[f"ffn.shared_experts.{proj}"] = shape
            for expert in range(384):
                matrices[f"ffn.experts.{expert}.{proj}"] = shape
        for key, (rows, cols) in matrices.items():
            packed = key.startswith("ffn.experts.")
            if quantized:
                result[prefix + key + ".weight"] = (
                    ((rows, cols // 2), "I8") if packed else ((rows, cols), "F8_E4M3")
                )
                scale_rows = rows if packed else rows // 32
                result[prefix + key + ".scale"] = ((scale_rows, cols // 32), "F8_E8M0")
            else:
                result[prefix + key + ".weight"] = ((rows, cols), "BF16")
    return result


def _header(path):
    size = path.stat().st_size
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        length, = struct.unpack("<Q", raw)
        if not 2 <= length <= min(size - 8, 100_000_000):
            raise ValueError(f"Invalid safetensors header length: {path}")
        header = json.loads(f.read(length))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header: {path}")
    header.pop("__metadata__", None)
    spans = []
    for key, info in header.items():
        offsets = info.get("data_offsets") if isinstance(info, dict) else None
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(v) is not int for v in offsets) or offsets[0] > offsets[1]):
            raise ValueError(f"Invalid data_offsets for {key} in {path}")
        spans.append(offsets)
    end = 0
    for start, stop in sorted(spans):
        if start != end:
            raise ValueError(f"Overlapping or missing tensor bytes in {path}")
        end = stop
    if end + length + 8 != size:
        raise ValueError(f"Safetensors size does not match header: {path}")
    return header


def _inspect(source, layers):
    index = source / weights.INDEX
    headers = {}
    if index.is_file():
        raw = index.read_bytes()
        mapping = json.loads(raw)["weight_map"]
        digest = hashlib.sha256(raw).hexdigest()
    else:
        single = "model.safetensors"
        headers[single] = _header(source / single)
        mapping = dict.fromkeys(headers[single], single)
        digest = None

    def shard_for(key):
        name = mapping.get(key)
        if not name:
            raise ValueError(f"Missing {key} in {source}. Expected native V4.1-Flash HF keys.")
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Invalid shard name for {key}: {name}")
        return name

    # Some BF16 conversions retain an obsolete quantization_config. Inspect
    # the stored data type first, then verify the complete layout including scales.
    probe = "layers.0.attn.wq_a.weight"
    first = shard_for(probe)
    if first not in headers:
        headers[first] = _header(source / first)
    quantized = headers[first].get(probe, {}).get("dtype") == "F8_E4M3"
    layout = _layout(layers, quantized)
    selected = {key: shard_for(key) for key in layout}
    for shard in sorted(set(selected.values())):
        if shard not in headers:
            headers[shard] = _header(source / shard)
        for key in headers[shard].keys() & selected.keys():
            if selected[key] != shard:
                raise ValueError(f"Duplicate or misindexed tensor {key} in {shard}")
    total = 0
    for key, (shape, dtype) in layout.items():
        info = headers[selected[key]].get(key)
        if info is None or info.get("shape") != list(shape):
            raise ValueError(f"Missing or incompatible tensor {key} in {selected[key]}, expected {shape}")
        stored = info.get("dtype")
        # Some user conversions cast the original FP32 sinks, biases and mHC to BF16.
        if stored != dtype and not (not quantized and dtype == "F32" and stored == "BF16"):
            raise ValueError(f"Wrong dtype for {key}: {stored}, expected {dtype}")
        lo, hi = info["data_offsets"]
        if hi - lo != math.prod(shape) * {"F32": 4, "BF16": 2}.get(stored, 1):
            raise ValueError(f"Invalid tensor length for {key}")
        total += hi - lo
    return quantized, selected, total, digest


def link_prefix(source: Path, dest: Path, layers: int, tokenizer_path: Path | None = None) -> dict:
    """Link required local shards into a fresh, run-specific HF directory."""
    if layers not in (1, 2, 3, 4):
        raise ValueError("Choose 1 to 4 layers")
    source = Path(source).resolve(strict=True)
    dest = Path(dest).resolve()
    tokenizer = Path(tokenizer_path).resolve(strict=True) if tokenizer_path else source
    if dest.is_relative_to(source) or dest.is_relative_to(tokenizer):
        raise ValueError("Keep the run directory outside the source and tokenizer directories")
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"Use a fresh local HF directory: {dest}")
    cfg = weights.read_json(source / "config.json")
    text = cfg.get("text_config", {})
    expected = dict(hidden_size=5120, vocab_size=129280, n_routed_experts=384,
                    num_experts_per_tok=6, moe_intermediate_size=2304,
                    num_attention_heads=64, head_dim=512)
    if (cfg.get("model_type") != "deepseek_v41" or text.get("num_hidden_layers", 0) < layers
            or any(text.get(k) != v for k, v in expected.items())
            or text.get("compress_ratios", [])[:layers] != [0, 0, 2, 2][:layers]):
        raise ValueError(f"Incompatible DeepSeek-V4.1-Flash config for {layers} layer(s): {source}")
    links = {}
    for name in ("tokenizer.json", "tokenizer_config.json"):
        path = tokenizer / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty {path}. Specify a local tokenizer directory.")
        links[name] = path
    quantized, selected, total, digest = _inspect(source, layers)
    files = sorted(set(selected.values()))
    aliases = {name: f"model-{i:05d}-of-{len(files):05d}.safetensors"
               for i, name in enumerate(files, 1)}
    links.update({alias: source / name for name, alias in aliases.items()})
    cfg = weights.cropped_config(cfg, layers)
    if quantized:
        cfg["quantization_config"] = {
            "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0", "expert_dtype": "fp4",
        }
    dest.mkdir(parents=True, exist_ok=True)
    for alias, path in links.items():
        (dest / alias).symlink_to(path)
    weights.write_json(dest / "config.json", cfg)
    weights.write_json(dest / weights.INDEX, {
        "metadata": {"total_size": total},
        "weight_map": {key: aliases[shard] for key, shard in selected.items()},
    })
    return {
        "source": str(source), "tokenizer_path": str(tokenizer), "layers": layers,
        "files": files, "quantized": quantized, "index_sha256": digest,
        "tensor_count": len(selected), "tensor_bytes": total,
    }
