"""Prepare the native DeepSeek-V4.1-Flash text prefix for TorchTitan-NPU.

The manifest pins the Hub LFS SHA-256s, hashes of the small files and decoded
payload sizes calculated from the original safetensors headers. No Hub client,
network access or torch import is needed for --plan. Conversion uses the A5
image's CPU PyTorch and safetensors. Layout reference (Apache-2.0):
https://gitcode.com/cann/cann-recipes-train/blob/master/llm_pretrain/deepseek_v4_1/utils/convert_bf16.py
"""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from urllib.request import Request, urlopen


MANIFEST = json.loads(Path(__file__).with_name("weights_manifest.json").read_text(encoding="utf-8"))
INDEX = "model.safetensors.index.json"
ASSETS = ("config.json", INDEX, "LICENSE", "tokenizer.json", "tokenizer_config.json")
RECEIPT = "reduced_checkpoint.json"
SHARD_LIMIT = 512 << 20


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def plan(layers):
    if layers not in (1, 2, 3, 4):
        raise ValueError("Supported text prefixes have 1 to 4 layers")
    files = {k: v for k, v in MANIFEST["files"].items() if v.get("layer", -1) < layers}
    return {
        "repo": MANIFEST["repo"], "revision": MANIFEST["revision"], "layers": layers,
        "files": list(files),
        "source_bytes": sum(f["bytes"] for f in files.values()),
        "output_tensor_bytes": sum(f.get("output_tensor_bytes", 0) for f in files.values()),
        "output_tensors": sum(f.get("output_tensors", 0) for f in files.values()),
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(4 << 20):
            digest.update(data)
    return digest.hexdigest()


def check_file(path, spec):
    if path.stat().st_size != spec["bytes"] or sha256(path) != spec["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch: {path}. Check revision or move the bad file aside.")


def fetch(path, spec, url, offline):
    """Resume .part downloads. Recheck the digest even for existing snapshots."""
    if path.is_file():
        check_file(path, spec)
        return
    if offline:
        raise FileNotFoundError(f"Missing offline weight asset: {path}")
    part = path.with_suffix(path.suffix + ".part")
    if part.is_symlink() or path.is_symlink():
        raise ValueError(f"Refusing a symlink download target for {path}")
    for attempt in range(5):
        offset = part.stat().st_size if part.exists() else 0
        if offset >= spec["bytes"]:
            break
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        print(f"Downloading {path.name} ({offset}/{spec['bytes']} bytes)", flush=True)
        try:
            with urlopen(Request(url, headers=headers), timeout=120) as response:
                if response.status == 206:
                    expected = f"bytes {offset}-{spec['bytes'] - 1}/{spec['bytes']}"
                    if response.headers.get("Content-Range") != expected:
                        raise ValueError(f"Unexpected Content-Range for {path}")
                elif response.status == 200:
                    offset = 0  # Server ignored Range. Restart instead of appending.
                else:
                    raise OSError(f"Unexpected HTTP status {response.status}")
                with part.open("ab" if offset else "wb") as out:
                    while data := response.read(4 << 20):
                        if out.tell() + len(data) > spec["bytes"]:
                            raise ValueError(f"Response too large for {path}")
                        out.write(data)
            if part.stat().st_size == spec["bytes"]:
                break
            raise OSError(f"Truncated response for {path}")
        except (OSError, http.client.HTTPException) as exc:
            if attempt == 4:
                raise
            print(f"{exc}. Retrying...", flush=True)
            time.sleep(2 ** attempt)
    check_file(part, spec)
    part.replace(path)


def select_keys(weight_map, layers):
    prefix = tuple(f"layers.{i}." for i in range(layers))
    selected = {k: v for k, v in weight_map.items() if (
        k in ("embed.weight", "norm.weight", "head.weight")
        or k.startswith(prefix) and ".engram." not in k and not k.endswith(".bias_vl")
    )}
    for key, shard in selected.items():
        if key.endswith(".scale") and selected.get(key[:-6] + ".weight") != shard:
            raise ValueError(f"Missing or misplaced weight for {key}")
    return selected


def acquire(source, request, endpoint, offline):
    if not offline:
        source.mkdir(parents=True, exist_ok=True)
    base = f"{endpoint.rstrip('/')}/{request['repo']}/resolve/{request['revision']}"
    for name in ASSETS:
        fetch(source / name, MANIFEST["files"][name], f"{base}/{name}", offline)
    keys = select_keys(read_json(source / INDEX)["weight_map"], request["layers"])
    shards = set(keys.values())
    if shards != set(request["files"]).difference(ASSETS):
        raise ValueError("Selected shard list conflicts with the pinned revision")
    for name in sorted(shards):
        fetch(source / name, MANIFEST["files"][name], f"{base}/{name}", offline)
    return keys


def decode(weight, scale):
    """Decode one matrix in row tiles. E2M1 packs the low nibble first."""
    import torch

    if weight.dtype in (torch.float32, torch.bfloat16) and scale is None:
        return weight  # mHC, sinks and routing biases retain their FP32 values.
    if scale is None or scale.dtype != torch.float8_e8m0fnu:
        raise ValueError("Missing or invalid UE8M0 scale")
    packed = weight.dtype == torch.int8
    if not packed and weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"Unexpected quantized tensor dtype {weight.dtype}")
    rows, width = weight.shape
    cols = width * (2 if packed else 1)
    block_rows = 1 if packed else 32
    if rows % block_rows or cols % 32 or scale.shape != (rows // block_rows, cols // 32):
        raise ValueError(f"Unexpected scale {scale.shape} for {weight.shape}")
    if packed:
        values = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], dtype=torch.float32)
        lut = torch.cat((values, -values))
    result = torch.empty((rows, cols), dtype=torch.bfloat16)
    for start in range(0, rows, 256):
        end = min(start + 256, rows)
        tile = weight[start:end]
        if packed:
            raw = tile.view(torch.uint8)
            codes = torch.stack((raw & 15, raw >> 4), dim=-1)
            tile = lut[codes.long()]
        else:
            tile = tile.float()
        factor = scale[start // block_rows:end // block_rows].float()
        tile = tile.reshape(-1, block_rows, cols // 32, 32)
        tile.mul_(factor[:, None, :, None])
        result[start:end].copy_(tile.reshape(-1, cols))
    return result


def cropped_config(config, layers):
    config.pop("quantization_config", None)
    config.pop("vision_config", None)
    text = config["text_config"]
    text["num_hidden_layers"] = layers
    text["compress_ratios"] = text["compress_ratios"][:layers]
    for key in ("kv_source_layer_ids", "index_source_layer_ids"):
        text[key] = [i for i in text[key] if i < layers]
    text.update(engram_layer_ids=[], engram_num_embeddings=[], candidate_source_layer_id=-1,
                num_nextn_predict_layers=0, dspark_target_layer_ids=[])
    return config


def convert(source, dest, request, keys):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    # Avoid a large thread-pool launch for every small CPU tile.
    torch.set_num_threads(min(8, torch.get_num_threads()))
    batches = []
    total = 0
    for shard in sorted(set(keys.values())):
        print(f"Converting {shard}", flush=True)
        batch = {}
        size = 0
        with safe_open(source / shard, framework="pt", device="cpu") as handle:
            names = [k for k, v in keys.items() if v == shard and not k.endswith(".scale")]
            for i, name in enumerate(names):
                scale_key = name.removesuffix(".weight") + ".scale"
                scale = handle.get_tensor(scale_key) if scale_key in keys else None
                weight = decode(handle.get_tensor(name), scale)
                batch[name] = weight
                size += weight.nbytes
                if size >= SHARD_LIMIT or i + 1 == len(names):
                    part = dest / f"batch-{len(batches)}.part"
                    save_file(batch, part, metadata={"format": "pt"})
                    batches.append((part, list(batch)))
                    total += size
                    batch.clear()
                    size = 0

    weight_map = {}
    for n, (part, names) in enumerate(batches, 1):
        filename = f"model-{n:05d}-of-{len(batches):05d}.safetensors"
        part.rename(dest / filename)
        weight_map.update(dict.fromkeys(names, filename))
    if total != request["output_tensor_bytes"] or len(weight_map) != request["output_tensors"]:
        raise ValueError("Decoded byte count or tensor count differs from the pinned headers")
    for name in ("tokenizer.json", "tokenizer_config.json", "LICENSE"):
        shutil.copyfile(source / name, dest / name)
    write_json(dest / "config.json", cropped_config(read_json(source / "config.json"), request["layers"]))
    write_json(dest / INDEX, {"metadata": {"total_size": total}, "weight_map": weight_map})
    hashes = {p.name: sha256(p) for p in dest.iterdir()}
    write_json(dest / RECEIPT, {**request, "sha256": hashes})


def verify_output(dest, request):
    record = read_json(dest / RECEIPT)
    if any(record.get(k) != v for k, v in request.items()):
        raise ValueError("Output is for a different checkpoint or layer count. Use a new output path.")
    expected = set(ASSETS) | set(read_json(dest / INDEX)["weight_map"].values())
    if set(record["sha256"]) != expected:
        raise ValueError("Checkpoint manifest does not match the index")
    for name, digest in record["sha256"].items():
        if name != Path(name).name or sha256(dest / name) != digest:
            raise ValueError(f"Output checksum mismatch: {name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=1, choices=(1, 2, 3, 4))
    parser.add_argument("--source", type=Path, default=Path("weights/raw"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--endpoint", default=os.getenv("HF_ENDPOINT", "https://huggingface.co"))
    parser.add_argument("--offline", action="store_true", help="Use only verified files in --source")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Print file list and byte counts offline")
    mode.add_argument("--download-only", action="store_true", help="Download and verify without torch")
    mode.add_argument("--verify-output", action="store_true", help="Check every converted output SHA-256")
    args = parser.parse_args(argv)
    request = plan(args.layers)
    if args.plan:
        print(json.dumps(request, indent=2))
        return
    output = args.output or Path(f"weights/bf16-{args.layers}")
    if not args.download_only:
        if args.source.resolve() == output.resolve():
            parser.error("Keep the source and converted checkpoint in distinct directories")
        if args.verify_output or (output / RECEIPT).exists():
            verify_output(output, request)
            print(f"Verified {output}")
            return
        if output.exists() and any(output.iterdir()):
            parser.error(f"Refusing to mix files in nonempty output directory: {output}")
    keys = acquire(args.source, request, args.endpoint, args.offline)
    print(f"Verified {args.source}", flush=True)
    if args.download_only:
        return
    output.parent.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(output.parent).free < request["output_tensor_bytes"] + (32 << 20):
        raise OSError(f"Insufficient free space for {request['output_tensor_bytes']} tensor bytes")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as stage:
        convert(args.source, Path(stage), request, keys)
        Path(stage).rename(output)
    print(f"Prepared {output}")


if __name__ == "__main__":
    main()
