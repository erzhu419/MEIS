"""Locked Week-1 Regime S configuration & 12-slot matrix for MEIS v5."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any


# Fixed special tokens at IDs 0..7 so byte-level BPE (size=16384) shares one stable map.
SPECIAL_TOKENS: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<doc_sep>",
    "<query_sep>",
    "<rec_hdr>",
    "<rec_val>",
    "<ans>",
)
SPECIAL_TOKEN_IDS: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}

PAD_ID: int = SPECIAL_TOKEN_IDS["<pad>"]
BOS_ID: int = SPECIAL_TOKEN_IDS["<bos>"]
EOS_ID: int = SPECIAL_TOKEN_IDS["<eos>"]
DOC_SEP_ID: int = SPECIAL_TOKEN_IDS["<doc_sep>"]
QUERY_SEP_ID: int = SPECIAL_TOKEN_IDS["<query_sep>"]
REC_HDR_ID: int = SPECIAL_TOKEN_IDS["<rec_hdr>"]
REC_VAL_ID: int = SPECIAL_TOKEN_IDS["<rec_val>"]
ANS_ID: int = SPECIAL_TOKEN_IDS["<ans>"]

ALL_ARMS: tuple[str, ...] = (
    "full_causal",
    "swa_256",
    "local4_swa12",
    "c3_loglinear",
    "c1_sparse",
    "c1_diff",
    "c2_fixed",
    "direct_ptr",
    "c4_rtr",
)


@dataclass(frozen=True)
class ModelConfig:
    """Shared ~60M decoder-only backbone matching Turn-1 C4 Resolve-Then-Read spec."""

    vocab_size: int = 16384
    tied_embeddings: bool = True
    d_model: int = 512
    n_layers: int = 16
    n_heads: int = 8
    n_kv_heads: int = 8
    head_dim: int = 64
    d_ff: int = 1408
    norm_eps: float = 1e-5
    bias: bool = False
    dropout: float = 0.0
    rope_theta: float = 10000.0

    # Hierarchy & memory interface parameters
    encoder_layers: int = 4
    upper_layers: int = 12
    chunk_size: int = 64
    causal_left_halo: int = 0
    upper_sliding_window: int = 256
    branching_factor: int = 4
    address_dim: int = 128
    cross_attention_after_layer: int = 12
    binding_header_budget: int = 8
    terminal_header_budget: int = 8
    terminal_payload_budget: int = 1
    maximum_payload_budget: int = 2
    max_payload_tokens_per_record: int = 64
    max_seq_len: int = 32768

    # Differential attention / C3-S defaults
    diff_lambda_init: float = 0.2
    c3_state_dim: int = 32
    c3_num_levels: int = 8

    # Runtime memory knob (enabled only if hot canary approaches 10.8 GiB)
    grad_checkpoint_upper: bool = False

    # Week-1b-v2 structured reader. Older checkpoints use the original modules.
    page_directory_mode: str = "legacy"
    header_encoder_mode: str = "conv"
    gate_genuine_bindings: bool = False
    page_directory_tau_init: float = 16.0
    page_directory_tau_min: float = 1.0
    page_directory_tau_max: float = 64.0
    page_directory_train_layout: str = "sorted"
    page_directory_supervision: str = "single"
    role_specific_matching: bool = False
    page_directory_num_prototypes: int = 1
    page_directory_singleton_ce_weight: float = 0.0
    page_directory_singleton_ce_scale: float = 16.0
    page_directory_dim: int | None = None

    def __post_init__(self) -> None:
        if self.encoder_layers + self.upper_layers != self.n_layers:
            raise ValueError("encoder_layers + upper_layers must equal n_layers")
        if self.n_heads * self.head_dim != self.d_model:
            raise ValueError("n_heads * head_dim must equal d_model")
        if self.page_directory_mode not in ("legacy", "norm_additive"):
            raise ValueError("page_directory_mode must be legacy or norm_additive")
        if self.page_directory_dim is not None:
            if self.page_directory_dim < 1:
                raise ValueError("page_directory_dim must be positive")
            if self.page_directory_mode != "norm_additive":
                raise ValueError("page_directory_dim requires a norm_additive directory")
        if self.page_directory_num_prototypes < 1:
            raise ValueError("page_directory_num_prototypes must be positive")
        if self.page_directory_num_prototypes > 1:
            if self.page_directory_mode != "norm_additive":
                raise ValueError("Multiple prototypes require a norm_additive directory")
            if self.terminal_header_budget % self.page_directory_num_prototypes:
                raise ValueError("page_directory_num_prototypes must divide terminal_header_budget")
        if self.header_encoder_mode not in ("conv", "attn", "rel_attn"):
            raise ValueError("header_encoder_mode must be conv, attn or rel_attn")
        if self.page_directory_train_layout not in ("sorted", "random_balanced"):
            raise ValueError("page_directory_train_layout must be sorted or random_balanced")
        if self.page_directory_supervision not in ("single", "exhaustive_balanced"):
            raise ValueError("page_directory_supervision must be single or exhaustive_balanced")
        if self.page_directory_singleton_ce_weight < 0.0:
            raise ValueError("page_directory_singleton_ce_weight must be nonnegative")
        if self.page_directory_singleton_ce_scale <= 0.0:
            raise ValueError("page_directory_singleton_ce_scale must be positive")
        if self.page_directory_singleton_ce_weight > 0.0:
            if (self.page_directory_mode != "norm_additive"
                    or self.page_directory_supervision != "exhaustive_balanced"):
                raise ValueError("Singleton CE requires norm_additive mode and exhaustive_balanced supervision")
        if not 0 < self.page_directory_tau_min <= self.page_directory_tau_init <= self.page_directory_tau_max:
            raise ValueError("page directory requires 0 < tau_min <= tau_init <= tau_max")

    def to_dict(self) -> dict[str, Any]:
        # Resume compares the entire saved dict. V2 saves its own reader fields.
        config = asdict(self)
        v2_fields = (
            "page_directory_mode", "header_encoder_mode", "gate_genuine_bindings",
            "page_directory_tau_init", "page_directory_tau_min", "page_directory_tau_max",
        )
        v3_fields = ("page_directory_train_layout", "page_directory_supervision", "role_specific_matching")
        v4_fields = ("page_directory_num_prototypes",)
        v5_fields = ("page_directory_singleton_ce_weight", "page_directory_singleton_ce_scale")
        v6_fields = ("page_directory_dim",)
        for fields in (v2_fields, v3_fields, v4_fields, v5_fields, v6_fields):
            if all(config[k] == getattr(ModelConfig, k) for k in fields):
                for k in fields:
                    del config[k]
        return config

    @classmethod
    def tiny(cls) -> "ModelConfig":
        """Tiny CPU/GPU smoke-test config sharing all structural invariants."""
        return cls(
            vocab_size=512,
            d_model=64,
            n_layers=4,
            n_heads=4,
            n_kv_heads=4,
            head_dim=16,
            d_ff=192,
            encoder_layers=2,
            upper_layers=2,
            chunk_size=16,
            upper_sliding_window=32,
            address_dim=32,
            cross_attention_after_layer=3,
            binding_header_budget=4,
            terminal_header_budget=4,
            max_payload_tokens_per_record=16,
            max_seq_len=1024,
            c3_state_dim=8,
            c3_num_levels=5,
        )


def count_backbone_params(cfg: ModelConfig) -> int:
    """Exact analytic parameter count for the shared decoder backbone."""
    emb = cfg.vocab_size * cfg.d_model
    if not cfg.tied_embeddings:
        emb *= 2
    per_layer = (
        4 * cfg.d_model * cfg.d_model  # q, k, v, o
        + 3 * cfg.d_model * cfg.d_ff   # SwiGLU gate, up, down
        + 2 * cfg.d_model              # pre-attn + pre-mlp RMSNorm
    )
    final_norm = cfg.d_model
    return emb + cfg.n_layers * per_layer + final_norm


@dataclass(frozen=True)
class TrainConfig:
    """Locked Week-1 Regime S training hyperparameters."""

    precision: str = "bf16"
    lr: float = 6.0e-4
    min_lr: float = 6.0e-5
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1.0e-8
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_updates: int = 32
    global_tokens_per_update: int = 32768
    microbatch_sequences: int = 1
    updates: int = 512
    stage1_end_update: int = 128
    stage1_seq_len: int = 2048
    stage2_seq_len: int = 4096
    routing_warmup_updates: int = 64
    forced_expansion_during_warmup: bool = True
    adaptive_sufficiency_in_primary: bool = False

    # Data mixture weights
    mix_text: float = 0.50
    mix_f1: float = 0.25
    mix_f2: float = 0.125
    mix_f3: float = 0.125

    # Loss weights
    w_text: float = 0.50
    w_synth_ntp: float = 0.25
    w_answer: float = 0.25
    w_route: float = 0.10
    w_valid: float = 0.05
    w_counterfactual: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SlotSpec:
    slot_id: str
    arm: str
    seed: int
    purpose: str


SLOTS_12: tuple[SlotSpec, ...] = (
    SlotSpec("slot_01", "full_causal", 501, "LM and unrestricted attention reference"),
    SlotSpec("slot_02", "swa_256", 501, "Isolate sliding-window locality cost"),
    SlotSpec("slot_03", "local4_swa12", 501, "Isolate chunk-local encoder boundary cost"),
    SlotSpec("slot_04", "c3_loglinear", 501, "Ordered chunk-level log-linear affine state"),
    SlotSpec("slot_05", "c1_sparse", 501, "Standard positive scoped sparse reader"),
    SlotSpec("slot_06", "c1_diff", 501, "Incremental value of dual-masked differential reader"),
    SlotSpec("slot_07", "c2_fixed", 501, "Fixed-shortlist 2-pass reranker (S1 <= S0)"),
    SlotSpec("slot_08", "c4_rtr", 501, "Flagship adaptive resolve-then-read"),
    SlotSpec("slot_09", "direct_ptr", 501, "Equal-budget direct 1-pass hard pointer"),
    SlotSpec("slot_10", "direct_ptr", 502, "Paired replication of direct pointer"),
    SlotSpec("slot_11", "c2_fixed", 502, "Paired replication of fixed-shortlist C2-S"),
    SlotSpec("slot_12", "c4_rtr", 502, "Paired replication of flagship C4"),
)


def get_slot(slot_id: str) -> SlotSpec:
    for s in SLOTS_12:
        if s.slot_id == slot_id:
            return s
    raise KeyError(f"Unknown slot_id: {slot_id!r}")


@dataclass(frozen=True)
class Week1cConfigSpec:
    config_id: str
    name: str
    arm: str
    role: str


@dataclass(frozen=True)
class Week1cSlotSpec:
    slot_id: str
    config_id: str
    name: str
    arm: str
    seed: int
    role: str


WEEK1C_CONFIGS: tuple[Week1cConfigSpec, ...] = (
    Week1cConfigSpec("A0", "full_causal", "full_causal", "Matched dense reference"),
    Week1cConfigSpec("A1", "swa_256", "swa_256", "Sliding-window reference"),
    Week1cConfigSpec("A2", "local4_swa12", "local4_swa12", "Backbone continuity"),
    Week1cConfigSpec("A3", "c3_loglinear", "c3_loglinear", "Recurrent compression"),
    Week1cConfigSpec("A4", "c1_sparse", "c1_sparse", "Ordinary competing-value attention"),
    Week1cConfigSpec("A5", "c1_diff", "c1_diff", "Differential cancellation"),
    Week1cConfigSpec("A6", "direct_ptr", "direct_ptr", "Simultaneous single-payload access"),
    Week1cConfigSpec("A7", "c2_fixed", "c2_fixed", "Fixed-shortlist two-pass retrieval"),
    Week1cConfigSpec("A8", "c4_rtr_K1_D128", "c4_rtr", "Low-byte directory"),
    Week1cConfigSpec("A9", "c4_rtr_K4_D128", "c4_rtr", "Additive compression"),
    Week1cConfigSpec("A10", "c4_rtr_K8_D64", "c4_rtr", "Flagship dimension compression"),
)
WEEK1C_SEEDS: tuple[int, ...] = (511, 512, 513)
WEEK1C_SLOTS_33: tuple[Week1cSlotSpec, ...] = tuple(
    Week1cSlotSpec(f"{c.config_id}_{c.name}_s{s}", c.config_id, c.name, c.arm, s, c.role)
    for c in WEEK1C_CONFIGS for s in WEEK1C_SEEDS
)
assert len(WEEK1C_SLOTS_33) == len({s.slot_id for s in WEEK1C_SLOTS_33}) == 33

WEEK1C_CONFIRM_TEXT_OFFSETS: dict[str, int] = {"fineweb_val": 131_072, "wikitext103_val": 131_072}
WEEK1C_LONG_PROBE_OFFSETS: dict[int, int] = {16384: 262_144, 32768: 327_680}
WEEK1C_EVAL_SEED: int = 202705
WEEK1C_TIMING_SEED: int = 202799


def get_week1c_config(config_id: str) -> Week1cConfigSpec:
    for spec in WEEK1C_CONFIGS:
        if spec.config_id == config_id:
            return spec
    raise KeyError(f"Unknown Week-1c config_id: {config_id!r}")


def build_week1c_cfg(config_id: str, tiny: bool = False) -> ModelConfig:
    spec = get_week1c_config(config_id)
    base = ModelConfig.tiny() if tiny else ModelConfig()
    if config_id in ("A0", "A1", "A2", "A3"):
        return base
    reader = replace(base, header_encoder_mode="rel_attn", role_specific_matching=True,
                     gate_genuine_bindings=True)
    if spec.arm != "c4_rtr":
        return reader
    prototypes = {"A8": 1, "A9": 2 if tiny else 4, "A10": 4 if tiny else 8}
    return replace(
        reader, page_directory_mode="norm_additive", page_directory_train_layout="random_balanced",
        page_directory_supervision="exhaustive_balanced", page_directory_tau_init=16.0,
        page_directory_tau_min=1.0, page_directory_tau_max=64.0,
        page_directory_num_prototypes=prototypes[config_id],
        page_directory_dim=(16 if tiny else 64) if config_id == "A10" else None,
        page_directory_singleton_ce_weight=math.sqrt(2.0) / 15.0,
        page_directory_singleton_ce_scale=16.0,
    )
