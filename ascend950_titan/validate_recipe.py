"""Parse the same registry, CLI and NPU overrides as torchrun before spawning workers."""
import json
import os
from pathlib import Path


def validate(cfg, spec):
    from titan_recipe import CheckedCheckpoint, LocalText, TraceTrainer
    from torchtitan.config.override import apply_overrides
    from torchtitan.distributed.utils import set_spmd_backend
    from experiment import EXPERTS, RATIOS

    shape = spec["workload"]
    count, cards = shape["layers"], shape["cards"]
    model = cfg.model_spec.model
    ck = cfg.checkpoint
    parallel = cfg.parallelism
    checks = {
        "trainer": cfg._owner is TraceTrainer and cfg.dataloader._owner is LocalText,
        "layers": model.n_layers == len(model.layers) == count and tuple(model.compress_ratios) == RATIOS[:count],
        "moe": all(layer.moe.num_experts == EXPERTS and layer.engram is None for layer in model.layers),
        "optimizer": all(g.optimizer_name == "AdamW" for g in cfg.optimizer.param_groups),
        "parallelism": cards == parallel.data_parallel_shard_degree == parallel.expert_parallel_degree,
        "training": (cfg.training.global_batch_size == cards and cfg.training.local_batch_size == 1
                     and cfg.training.seq_len == shape["seq_len"] and cfg.training.steps == spec["steps"]),
        "checkpoint": (ck._owner is CheckedCheckpoint and ck.initial_load_path == spec["assets"]
                       and ck.initial_load_in_hf == bool(spec["assets"])
                       and ck.initial_load_in_hf_quantized == (spec["initialization"] == "local-quantized")
                       and ck.enable == bool(spec["assets"] or spec["save"])),
        "profiler": cfg.profiler.enable_profiling == bool(spec["profile"]),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"TorchTitan config mismatch: {failed}")
    if ck.initial_load_in_hf_quantized:
        import torch_npu
        if not all(hasattr(torch_npu, op) for op in ("npu_anti_mx_quant", "float4_e2m1fn_x2")):
            raise RuntimeError("Missing MX dequantization support. Use prepare --offline with the pinned snapshot.")
    set_spmd_backend(parallel.spmd_backend)
    model.update_from_config(config=cfg)
    replacements = apply_overrides(cfg.override, cfg)
    if not replacements:
        raise ValueError("No Ascend overrides were applied")
    tokenizer = cfg.tokenizer.build(tokenizer_path=cfg.hf_assets_path)
    loader = cfg.dataloader.build(dp_world_size=cards, dp_rank=0, tokenizer=tokenizer,
                                  seq_len=shape["seq_len"], local_batch_size=1, snapshot_every_n_steps=None)
    row, labels = next(iter(loader))
    if row["input"].shape != (1, shape["seq_len"]) or not row["input"][:, 1:].equal(labels[:, :-1]):
        raise ValueError("Input and next-token target mismatch")
    print(f"Config OK: {count} layers, {cards} ranks, {len(replacements)} NPU overrides, "
          f"init={spec['initialization']}, profile={spec['profile']}")


if __name__ == "__main__":
    from torchtitan.train import ConfigManager
    import torchtitan_npu  # Registers NPU extensions in the launcher's import order.

    validate(ConfigManager().parse_args(), json.loads(Path(os.environ["A5_RUN_SPEC"]).read_text(encoding="utf-8")))
