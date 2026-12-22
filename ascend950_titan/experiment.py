"""Common workload contract for the TorchTitan recipe and the simulator."""
from dataclasses import dataclass
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LAYERS = (1, 2, 3, 4)
EXPERTS = 384
HIDDEN = 5120
VOCAB = 129280
TOP_K = 6
INTERMEDIATE = 2304
RATIOS = (0, 0, 2, 2)


@dataclass(frozen=True)
class Workload:
    layers: int = 1
    cards: int = 8
    seq_len: int = 2048

    def __post_init__(self):
        if self.layers not in LAYERS or self.cards not in (4, 8):
            raise ValueError("Choose 1–4 layers and 4 or 8 NPUs")
        if not 512 <= self.seq_len <= 4096 or self.seq_len % 512:
            raise ValueError("seq-len must be a multiple of 512 in [512,4096]")

    @property
    def tokens(self):
        return self.cards * self.seq_len

    def crop(self, model):
        # Build the original graph first. A prefix never needs a KV/index
        # source from a later layer. Moving source 20 to layer 2 would change
        # how layer 2 computes its candidate pool.
        if (model.n_layers != 40 or model.dim != HIDDEN
                or tuple(model.compress_ratios[:4]) != RATIOS):
            raise ValueError("Expected the pinned DeepSeek-V4.1-Flash text configuration")
        model.layers = model.layers[:self.layers]
        model.n_layers = self.layers
        model.compress_ratios = RATIOS[:self.layers]
        model.kv_source_layers = tuple(i for i in model.kv_source_layers if i < self.layers)
        model.index_source_layers = tuple(i for i in model.index_source_layers if i < self.layers)
        model.candidate_source_layer = -1
        for layer in model.layers:
            layer.engram = None
            if layer.moe.num_experts != EXPERTS:
                raise ValueError("An expert crop cannot load this checkpoint")

    def check_weights(self, path):
        """Fail before spawning workers on a mismatched or incomplete crop."""
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json",
                     "model.safetensors.index.json"):
            if not (path / name).is_file():
                raise ValueError(f"Missing {path / name}. Run prepare first.")
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        text = config["text_config"]
        expected = dict(num_hidden_layers=self.layers, n_routed_experts=EXPERTS,
                        num_experts_per_tok=TOP_K, hidden_size=HIDDEN, vocab_size=VOCAB,
                        moe_intermediate_size=INTERMEDIATE, num_attention_heads=64, head_dim=512)
        if (config.get("model_type") != "deepseek_v41" or config.get("quantization_config")
                or any(text.get(k) != v for k, v in expected.items())
                or tuple(text["compress_ratios"][:self.layers]) != RATIOS[:self.layers]):
            raise ValueError(f"Expected a BF16 V4.1-Flash prefix of {self.layers} layer(s) in {path}")
        index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))
        tensors = index["weight_map"]
        required = {"embed.weight", "head.weight", "norm.weight"}
        for i in range(self.layers):
            required.update(f"layers.{i}.{key}" for key in (
                "hc_attn_fn", "hc_ffn_fn", "attn.wq_a.weight", "attn.wkv.weight",
                "ffn.gate.weight", "ffn.shared_experts.w1.weight"))
            required.update(f"layers.{i}.ffn.experts.{e}.w{projection}.weight"
                            for e in range(EXPERTS) for projection in (1, 2, 3))
        missing = required - tensors.keys()
        if missing:
            raise ValueError(f"Checkpoint lacks {len(missing)} required tensors, e.g. {min(missing)}")
        for shard in set(tensors.values()):
            if (Path(shard).name != shard or not shard.endswith(".safetensors")
                    or not (path / shard).is_file() or (path / shard).stat().st_size < 8):
                raise ValueError(f"Invalid or missing checkpoint shard {shard}")


def token_window(ids, start, length):
    """One causal row of length + 1. Repeat the small local corpus if needed."""
    if not ids:
        raise ValueError("Empty training corpus")
    start %= len(ids)
    total = start + length + 1
    if total <= len(ids):
        return ids[start:total]
    return (ids * ((total + len(ids) - 1) // len(ids)))[start:total]
