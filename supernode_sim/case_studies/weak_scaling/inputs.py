"""Study hypotheses and the token and parameter ledgers shared by every case."""
from __future__ import annotations

from math import gcd, lcm
from typing import Annotated, Literal

from pydantic import Field, StrictInt, model_validator

from ...components import parameter_inventory
from ...config import Source, Spec
from ...training_attention import causal_pairs


Count = Annotated[StrictInt, Field(gt=0)]
Rate = Annotated[float, Field(gt=0)]
Fraction = Annotated[float, Field(gt=0, le=1)]


class Bucket(Spec):
    name: str = Field(min_length=1)
    sequence_length: Count
    # Population of this physical row pattern in the dataset.
    count: Count = 1
    batching: Literal['padded', 'packed'] = 'padded'
    document_lengths: list[Count] | None = Field(default=None, min_length=1)

    @model_validator(mode='after')
    def check_documents(self):
        docs = self.documents()
        if sum(docs) > self.sequence_length or (self.batching == 'padded' and len(docs) != 1):
            raise ValueError('Documents must fit the row. Multiple documents require packed batching.')
        return self

    def documents(self):
        return self.document_lengths or [self.sequence_length]

    def workload(self, local, cards, batch_limit=None):
        cp, remainder = divmod(self.sequence_length, local)
        if remainder or not cp:
            raise ValueError('Physical sequence_length must be a positive integral multiple of local_sequence_length')
        batch, remainder = divmod(cards, cp)
        if remainder or not batch:
            raise ValueError('Active cards must form complete CP groups')
        docs = self.documents()
        valid = sum(docs)
        valid_pairs = sum(causal_pairs(n) for n in docs)
        samples = batch * len(docs)
        return dict(sequence_length=self.sequence_length, local_sequence_length=local, cp=cp,
                    global_batch_size=batch, documents_per_step=samples, reserved_tokens=batch*self.sequence_length,
                    effective_tokens=batch*valid, processed_tokens=batch*(self.sequence_length if self.batching == 'padded' else valid),
                    useful_pairs=batch*valid_pairs, processed_pairs=batch*(causal_pairs(self.sequence_length)
                    if self.batching == 'padded' else valid_pairs), gradient_accumulation=1,
                    convergence=('unknown' if batch_limit is None else
                                 'exceeds_limit' if samples > batch_limit else 'within_supplied_limit'))


class Dataset(Spec):
    name: str = Field(min_length=1)
    source: Source
    buckets: list[Bucket] = Field(min_length=1)
    max_documents_per_step: Count | None = None

    @model_validator(mode='after')
    def distinct_buckets(self):
        if len({b.name for b in self.buckets}) != len(self.buckets):
            raise ValueError('Dataset bucket names must be unique')
        return self


class Model(Spec):
    layers: Count
    hidden: Count
    experts: Count
    shared: Count
    top_k: Count
    intermediate: Count
    reported_total: Rate
    reported_active: Rate
    vocab: Count
    head_dim: Count
    kv_heads: Count | None = None

    def inventory(self, *, include_operator_weights=False):
        """Count a homogeneous MoE stack using at most three layer templates.

        Keep the canonical tensor definitions for both boundary layers (input
        embeddings and final norm/output) and repeat only an interior layer.
        A one-layer model owns both boundaries on the same rank-local layer.
        """
        heads, remainder = divmod(self.hidden, self.head_dim)
        kv = self.kv_heads or heads
        if remainder or not heads or heads % kv or self.top_k > self.experts or self.reported_active > self.reported_total:
            raise ValueError('Invalid attention, expert or parameter dimensions')
        templates = min(self.layers, 3)
        shape = {'hidden_dim': self.hidden, 'layers': templates, 'num_heads': heads, 'kv_heads': kv,
                 'head_dim': self.head_dim, 'architecture': {'vocab_size': self.vocab,
                 'attention_by_layer': ['MHA' if heads == kv else 'GQA'] * templates,
                 'ffn_by_layer': ['MoE'] * templates, 'moe': {'num_experts': self.experts,
                 'top_k': self.top_k, 'num_shared_experts': self.shared, 'intermediate_dim': self.intermediate}}}
        total = active = routed = 0
        layers = [0.] * templates
        weights = {'dense_and_shared': {}, 'routed_experts': {}}
        for t in parameter_inventory(shape):
            copies = self.layers - 2 if templates == 3 and t.layer == 1 else 1
            total += t.accounted_elements * copies
            active += t.active_elements * copies
            if include_operator_weights:
                # All interior layers share the same tensor names after
                # removing the layer number. Never visit individual layers.
                name = t.name.split('.', 2)[2] if t.name.startswith('layers.') else t.name
                name = name.removesuffix('.weight')
                group = weights['routed_experts' if t.ep_shard else 'dense_and_shared']
                group[name] = group.get(name, 0.) + t.active_elements * copies
            if t.ep_shard:
                routed += t.accounted_elements * copies
            else:
                layers[t.layer] += t.accounted_elements
        return dict(**({'active_params_by_operator': weights} if include_operator_weights else {}),
                    total_params=total, active_params=active, active_fraction=active/total, routed_params=routed,
                    max_dense_layer_params=max(layers), kv_width=kv*self.head_dim,
                    reported_total=self.reported_total, reported_active=self.reported_active,
                    reported_active_fraction=self.reported_active/self.reported_total,
                    total_delta_pct=100*(total/self.reported_total-1), active_delta_pct=100*(active/self.reported_active-1))


class Hardware(Spec):
    fp8_flops: Rate
    su_Bps: Rate
    so_Bps: Rate
    hbm_bytes: Rate
    hbm_Bps: Rate
    su_rtt_us: dict[Annotated[int, Field(gt=0)], Rate]
    # Optional rates fitted to matching compute / link profiles for this hardware environment.
    calibrated_efficiencies: dict[Literal['compute_efficiency', 'hbm_efficiency', 'su_efficiency', 'so_efficiency'], Fraction] = Field(default_factory=dict)
    calibration_source: Source | None = None

    @model_validator(mode='after')
    def calibration_evidence(self):
        if self.calibrated_efficiencies and self.calibration_source is None:
            raise ValueError('Calibrated efficiencies need a source and measurement scope')
        return self


class Schedule(Spec):
    prefetch_layers: StrictInt = Field(ge=0)
    attention_tiles: Count
    moe_chunks: Count
    # Fraction of the possible overlap retained under shared-fabric QoS.
    overlap_efficiency: float = Field(ge=0, le=1)


class Assumptions(Spec):
    compute_efficiency: Fraction
    hbm_efficiency: Fraction
    su_efficiency: Fraction
    so_efficiency: Fraction
    so_rtt_us: Rate
    hbm_limit: float = Field(ge=.85, le=.90)
    runtime_bytes: float = Field(ge=0)
    ddr_bytes_per_card: Rate
    ddr_Bps_per_card: Rate
    fp32_to_fp8_peak: Fraction
    source: Source


class FaultTiming(Spec):
    detect_s: float = Field(ge=0)
    repair_s: float = Field(ge=0)


class FaultTimings(Spec):
    device: FaultTiming = Field(default_factory=lambda: FaultTiming(detect_s=15, repair_s=600))
    process: FaultTiming = Field(default_factory=lambda: FaultTiming(detect_s=5, repair_s=30))
    supernode: FaultTiming = Field(default_factory=lambda: FaultTiming(detect_s=30, repair_s=600))
    network: FaultTiming = Field(default_factory=lambda: FaultTiming(detect_s=0, repair_s=60))


class RecoveryInputs(Spec):
    horizon_s: Rate
    trials: Count
    seed: StrictInt
    card_mtbf_hours: Rate
    process_mtbf_hours: Rate
    su_mtbf_hours: Rate
    network_group_mtbf_hours: Rate
    network_bandwidth_fraction: float = Field(gt=0, lt=1)
    fault_timings: FaultTimings = Field(default_factory=FaultTimings)
    checkpoint_steps: Count
    checkpoint_write_s: float = Field(ge=0)
    mttr_s: list[Count] = Field(min_length=1)
    spares_per_su: list[Count] = Field(min_length=1)
    source: Source


class Study(Spec):
    hardware: dict[str, Hardware]
    models: dict[str, Model]
    local_sequence_lengths: list[Count] = Field(min_length=1)
    fsdp_sizes: list[Count] = Field(min_length=1)
    ep_sizes: list[Count] = Field(min_length=1)
    schedules: dict[str, Schedule] = Field(min_length=1)
    rounding: Literal['nearest', 'at_most'] = 'nearest'
    hypothetical_950_su_rtt_us: dict[Annotated[int, Field(gt=0)], Rate] = Field(default_factory=dict)
    trend_activation_fractions: dict[Literal['50T', '100T'], list[Fraction]] = Field(default_factory=dict)
    assumptions: Assumptions
    recovery: RecoveryInputs
    sources: dict[str, Source] = Field(min_length=1)

    @model_validator(mode='after')
    def design(self):
        if set(self.models) != {'2T', '10T', '20T'} or set(self.hardware) != {'950DT', '960DT', '970DT'}:
            raise ValueError('The detailed study uses 2T/10T/20T and 950DT/960DT/970DT')
        if any(1024 not in h.su_rtt_us for h in self.hardware.values()):
            raise ValueError('Each hardware profile needs the SU1024 comparison point')
        if self.hypothetical_950_su_rtt_us.keys() & self.hardware['950DT'].su_rtt_us.keys():
            raise ValueError('Hypothetical SU sizes must be separate from the 950DT profile')
        return self


def installation(target, su, cp, fsdp, rounding):
    """Closest whole installation. A tie prefers fewer cards. A hard budget rounds down."""
    quantum = lcm(su, cp, fsdp)
    below = target // quantum * quantum
    if rounding == 'at_most':
        return below
    return below if below and target-below <= below+quantum-target else below+quantum


def recovery_width(cp, fsdp):
    # A recoverable unit contains complete CP and sharded state groups.
    return cp * fsdp // gcd(cp, fsdp)
