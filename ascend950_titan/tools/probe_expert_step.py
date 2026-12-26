"""Local expert-shard probes for issue #5. Without --npu, print logical sizes only.

Run inside the original Ascend container, on one otherwise idle card. No
checkpoint, distributed group, training code, or weight files are needed.
"""
import argparse
import json
from statistics import median
from time import perf_counter


def plan(experts=48):
    if not 1 <= experts <= 48:
        raise ValueError("Expected 1..48 local experts")
    d, h = 5120, 2304
    n = 3 * experts * d * h
    # Count logical reads and writes. No assertion about actual HBM transactions.
    per_element = {
        "unshard_once": 4 + 2 + 2 + 2,  # FP32 -> BF16 and copy
        "pack_grad": 2 + 4,             # BF16 -> FP32 chunk_cat
        "divide_one_copy": 4 + 4 + 4 + 4,
        "copy_only": 4 + 4,             # alternative to divide_one_copy
        "clip_local": 4 + 4 + 4,        # norm, then scale
        "adamw": 4 * 7,                 # p/g/m/v in, p/m/v out
    }
    return {
        "local_experts": experts,
        "shapes": [(experts, h, d), (experts, d, h), (experts, h, d)],
        "numel": n,
        "one_fp32_buffer_gib": n * 4 / 2**30,
        "optimizer_with_param_grad_gib": n * 16 / 2**30,
        "logical_gb": {key: size * n / 1e9 for key, size in per_element.items()},
    }


def measure(operation, synchronize, warmup, repeats):
    for _ in range(warmup):
        operation()
    synchronize()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        operation()
        synchronize()
        times.append(1000 * (perf_counter() - start))
    return {"wall_ms": times, "median_ms": median(times)}


def replay(spec, device_id, warmup, repeats):
    import torch
    import torch_npu
    import torch.distributed.fsdp  # register fsdp.chunk_cat

    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)
    samples = {}

    def bench(key, operation):
        samples[key] = measure(operation, torch.npu.synchronize, warmup, repeats)

    # Separate phases so the FSDP buffers and Adam moments do not coexist.
    with torch.no_grad():
        params = [torch.nn.Parameter(torch.full(shape, 0.02, dtype=torch.float32, device=device))
                  for shape in spec["shapes"]]
        local = [torch.empty_like(p, dtype=torch.bfloat16) for p in params]

        def unshard():
            for target, source in zip(local, params):
                target.copy_(source.to(torch.bfloat16))

        bench("unshard_once", unshard)
        del params
        # The BF16 buffers now stand in for synthetic BF16 gradients.
        packed = torch.empty((1, spec["numel"]), dtype=torch.float32, device=device)
        bench("pack_grad", lambda: torch.ops.fsdp.chunk_cat(local, dim=0, num_chunks=1, out=packed))
        del local
        output = torch.empty_like(packed)
        bench("divide_one_copy", lambda: output.copy_(packed / 1.0))
        bench("copy_only", lambda: output.copy_(packed))
        del packed, output
        torch.npu.empty_cache()

        params = [torch.nn.Parameter(torch.full(shape, 0.02, dtype=torch.float32, device=device))
                  for shape in spec["shapes"]]
        for p in params:
            p.grad = torch.full_like(p, 1e-5)
        # Local norm/scale only, no DTensor or global reductions.
        bench("clip_local", lambda: torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True))
        optimizer = torch.optim.AdamW(params, lr=1e-5, betas=(0.9, 0.95), eps=1e-6,
                                      weight_decay=0.1, fused=True, foreach=False)
        # The first warmup initializes moments and is excluded from the sample.
        bench("adamw", optimizer.step)
        if any(int(optimizer.state[p]["step"].item()) != warmup + repeats for p in params):
            raise RuntimeError("Unexpected AdamW step count")

    return {
        "measurement": "synchronized single-card wall time, synthetic tensors, no DTensor/HCCL",
        "torch": str(torch.__version__), "torch_npu": str(torch_npu.__version__),
        "device": device, "warmup": warmup, "repeats": repeats, "samples": samples,
        "divide_minus_copy_ms": samples["divide_one_copy"]["median_ms"] - samples["copy_only"]["median_ms"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", type=int, help="Run on this visible NPU index. Omit for a CPU-only size report.")
    parser.add_argument("--experts", type=int, default=48, help="Use 1 for a smoke test, 48 for the issue #5 shard.")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1 or (args.npu is not None and args.npu < 0):
        parser.error("Need positive warmup and repeats, and a nonnegative device index")
    result = plan(args.experts)
    if args.npu is not None:
        result.update(replay(result, args.npu, args.warmup, args.repeats))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
