"""Configuration for the decoupled-RoPE persistent-KV Recurrent Transformer.

The backbone mirrors the nanochat GPT (RoPE, QK-norm, parameter-free RMSNorm,
bias-free Linear, squared-ReLU MLP, logit soft-capping, untied embeddings).
Production nanochat extras (value embeddings, smear, backout, x0-blend,
sliding-window attention, GQA, FlashAttention-3) are intentionally omitted in
this scaffold so the recurrent KV channel is the only moving part; they can be
ported back without touching the recurrent logic.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple


# The four attention variants this scaffold compares.
#   baseline        : vanilla RoPE transformer, recurrent channel OFF (reference).
#   rt_rope         : RT-style persistent KV re-projected from the layer OUTPUT and
#                     RoPE-rotated by absolute position -> the broken control that
#                     stamps a position-mixture with a single phase.
#   nope_recurrent  : decoupled fix -> recurrent (persistent) key/query live in a
#                     NoPE sub-block (never rotated); local path keeps full RoPE.
#   lrt_gated       : nope_recurrent + LRT-style input-dependent per-head sigmoid
#                     gate on the recurrent contribution (neutral at init).
VARIANTS = ("baseline", "rt_rope", "nope_recurrent", "lrt_gated")


@dataclass
class GPTConfig:
    vocab_size: int = 256          # byte-level by default
    sequence_len: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    rope_base: float = 10000.0
    softcap: float = 15.0
    # RoPE cache length. Must exceed the longest eval sequence (length-gen eval
    # runs at lengths > sequence_len). None -> 16x sequence_len.
    rotary_seq_len: Optional[int] = None

    # --- recurrent / variant knobs ---
    variant: str = "nope_recurrent"
    # recurrent sub-block dim PER HEAD. None -> use full head_dim. The decoupled
    # thesis suggests a fraction of head_dim is enough for the NoPE channel.
    rec_head_dim: Optional[int] = None
    # which layers carry the recurrent channel (None -> all layers).
    recurrent_layers: Optional[Tuple[int, ...]] = None
    # number of interleaved refinement subsets S (LRT default 2, strided).
    n_subsets: int = 2
    # number of full refinement ROUNDS R. Each round refines all positions
    # (via the S strided subsets) reading the previous round's buffer, so after
    # R rounds a position's persistent-KV state reflects ~R recurrence hops.
    # R=1 == the original single-pass LRT scheme.
    n_rounds: int = 1
    # bounded-BPTT window W: gradient flows through the buffer write-backs of the
    # last W rounds (cross-round backprop = true iterate-to-depth gradient).
    # W=0 == buffer is a pure detached read signal every round (original behavior,
    # 1-step gradient through each round's own forward only). 0 <= W <= R.
    bptt_window: int = 0
    # loss weight on the FINAL round's subset losses relative to init + earlier
    # rounds (all weight 1.0). >1 emphasizes the deep read so its gradient is not
    # diluted by the many shallow intermediate-buffer terms (uniform deep
    # supervision = 1.0). Only affects R>1.
    final_loss_weight: float = 1.0

    def __post_init__(self):
        assert self.variant in VARIANTS, f"variant must be one of {VARIANTS}"
        assert self.n_embd % self.n_head == 0, "n_embd must divide n_head"
        assert self.n_rounds >= 1, "n_rounds must be >= 1"
        assert 0 <= self.bptt_window <= self.n_rounds, "require 0 <= bptt_window <= n_rounds"
        if self.rec_head_dim is None:
            self.rec_head_dim = self.head_dim
        if self.rotary_seq_len is None:
            self.rotary_seq_len = self.sequence_len * 16
        if self.variant == "rt_rope":
            assert self.rec_head_dim % 2 == 0, "rt_rope rotates the rec block -> even dim"

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def recurrent_on(self) -> bool:
        return self.variant != "baseline"

    def layer_has_recurrence(self, layer_idx: int) -> bool:
        if not self.recurrent_on:
            return False
        if self.recurrent_layers is None:
            return True
        return layer_idx in self.recurrent_layers
