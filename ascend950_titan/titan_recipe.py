"""TorchTitan 0.3.0 config registry, imported by torchtitan_npu.train."""
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import time

import torch
from torchtitan.components.dataloader import BaseDataLoader
from torchtitan.components.metrics import BaseLogger, LoggerContainer
from torchtitan.components.optimizer import default_adamw
from torchtitan.components.tokenizer import BaseTokenizer
from torchtitan.config import derive
from torchtitan_npu.config import OptimizerConfig
from torchtitan_npu.extensions.torchtitan.components.checkpoint import CheckpointManager
from torchtitan_npu.models.deepseek_v4_1.config_registry import (
    DeepSeekV41Trainer, deepseek_v4_1_flash_text,
)

from experiment import VOCAB, Workload, token_window


class SmokeTokenizer(BaseTokenizer):
    """Byte IDs are used exclusively in the explicitly untrained smoke test."""
    @dataclass(kw_only=True, slots=True)
    class Config(BaseTokenizer.Config):
        pass

    def __init__(self, config, *, tokenizer_path):
        super().__init__()

    def encode(self, text, **kwargs):
        return [b + 3 for b in text.encode("utf-8")]

    def decode(self, ids, **kwargs):
        return bytes(i - 3 for i in ids if 3 <= i < 259).decode("utf-8", "replace")

    def get_vocab_size(self):
        return VOCAB


class LocalText(BaseDataLoader):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        pass

    def __init__(self, config, *, dp_world_size, dp_rank, tokenizer, seq_len,
                 local_batch_size, snapshot_every_n_steps):
        if local_batch_size != 1:
            raise ValueError("Each rank must process exactly one sequence")
        text = Path(config.dataset_path).read_text(encoding="utf-8-sig")
        self.ids = tokenizer.encode(text, add_bos=False, add_eos=False)
        if not self.ids or min(self.ids) < 0 or max(self.ids) >= VOCAB:
            raise ValueError("Empty corpus or IDs outside the model vocabulary")
        self.length = seq_len
        self.cursor = dp_rank * seq_len
        self.stride = dp_world_size * seq_len

    def __iter__(self):
        while True:
            ids = token_window(self.ids, self.cursor, self.length)
            self.cursor += self.stride
            row = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
            yield {"input": row[:, :-1].clone(),
                   "positions": torch.arange(self.length).unsqueeze(0)}, row[:, 1:].clone()

    def state_dict(self):
        return {"cursor": self.cursor}

    def load_state_dict(self, state_dict):
        self.cursor = state_dict["cursor"]


class CheckedCheckpoint(CheckpointManager):
    @dataclass(kw_only=True, slots=True)
    class Config(CheckpointManager.Config):
        pass

    def _load(self, step):
        loaded = super()._load(step)
        if self.initial_load_path and not loaded:
            raise RuntimeError("TorchTitan did not load the requested HF prefix")
        return loaded


class StepMetrics(BaseLogger):
    def log(self, metrics, step):
        self.last = dict(step=step, loss=metrics["loss_metrics/global_avg_loss"],
                         grad_norm=metrics["grad_norm"],
                         peak_gib=metrics["memory/max_active(GiB)"])


class TraceTrainer(DeepSeekV41Trainer):
    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV41Trainer.Config):
        pass

    def __init__(self, config):
        super().__init__(config)
        self.rank = torch.distributed.get_rank()
        self.observer = StepMetrics()
        loggers = LoggerContainer()
        loggers.add_logger(self.metrics_processor.logger)
        loggers.add_logger(self.observer)
        self.metrics_processor.logger = loggers

    def train_step(self, data_iterator):
        # Drain the previous step before opening the CPU marker. Include
        # queued optimizer work, exclude trace parsing and checkpoint I/O.
        torch.npu.synchronize()
        start = time.perf_counter()
        with torch.profiler.record_function(f"TrainStep#{self.step}"):
            result = super().train_step(data_iterator)
            torch.npu.synchronize()
        elapsed = time.perf_counter() - start
        row = self.observer.last
        if row["step"] != self.step:
            raise RuntimeError("Expected TorchTitan metrics at every step")
        row.update(rank=self.rank, wall_ms=elapsed * 1000)
        path = Path(self.config.dump_folder) / f"metrics.rank{self.rank}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        return result


def flash_prefix():
    spec = json.loads(Path(os.environ["A5_RUN_SPEC"]).read_text(encoding="utf-8"))
    shape = Workload(**spec["workload"])
    cfg = deepseek_v4_1_flash_text()
    shape.crop(cfg.model_spec.model)
    cfg.training = replace(cfg.training, steps=spec["steps"], seq_len=shape.seq_len,
                           local_batch_size=1, global_batch_size=shape.cards,
                           disable_cuda_graphs=True, dtype="float32",
                           mixed_precision_param="bfloat16", mixed_precision_reduce="float32")
    cfg.parallelism = replace(
        cfg.parallelism, spmd_backend="spmd_types", data_parallel_shard_degree=shape.cards,
        data_parallel_replicate_degree=1, expert_parallel_degree=shape.cards,
        tensor_parallel_degree=1, pipeline_parallel_degree=1, context_parallel_degree=1,
        fsdp_reshard_after_forward="always", enable_sequence_parallel=True,
    )
    cfg.dump_folder = spec["output"]
    cfg.debug.seed = spec["seed"]
    cfg.metrics.log_freq = 1
    cfg.comm.init_timeout_seconds = 3600
    cfg.comm.train_timeout_seconds = 600
    cfg.lr_scheduler.total_steps = spec["steps"]
    cfg.lr_scheduler.warmup_steps = min(2, spec["steps"] - 1)
    cfg.lr_scheduler.min_lr_factor = 0.01
    cfg.compile.enable = False
    cfg.dataloader = LocalText.Config(dataset="local", dataset_path=spec["text"])
    if spec["random_init"]:
        cfg.tokenizer = SmokeTokenizer.Config()
    cfg.hf_assets_path = spec["assets"] or spec["output"]
    cfg.checkpoint = derive(
        cfg.checkpoint, CheckedCheckpoint.Config, enable=bool(spec["assets"] or spec["save"]),
        folder="checkpoint", load_only=not spec["save"], interval=spec["steps"],
        initial_load_path=spec["assets"], initial_load_model_only=True,
        initial_load_in_hf=bool(spec["assets"]),
        initial_load_in_hf_quantized=spec["initialization"] == "local-quantized",
        last_save_model_only=True,
        last_save_in_hf=False, export_dtype="bfloat16",
    )
    if spec["profile"]:
        cfg.profiler.enable_profiling = True
        cfg.profiler.save_traces_folder = "traces"
        cfg.profiler.profiler_warmup = 1
        ext = cfg.profiler.extension
        ext.profiler_start, ext.profiler_end = spec["profile"]
        ext.profile_ranks = spec["profile_ranks"]
        ext.enable_online_parse = True
        ext.profile_with_stack = False
        ext.profile_with_memory = False
    # Fresh parameter groups matter. Switching only the optimizer name leaves
    # the original recipe's materialized Muon/HostSparse groups in place.
    adam = derive(default_adamw(lr=spec["lr"], eps=1e-6), OptimizerConfig,
                  name="AdamW", lr=spec["lr"], eps=1e-6)
    return derive(cfg, TraceTrainer.Config, optimizer=adam, engram_enabled=False)
