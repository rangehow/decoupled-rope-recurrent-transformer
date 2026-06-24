"""Decoupled-RoPE persistent-KV Recurrent Transformer on a nanochat-style backbone.

Core idea (see JOURNAL.md for the full rationale)
--------------------------------------------------
RoPE rotates Q and K (not V). RT's "persistent" key at position j is projected
from the layer OUTPUT o_j, which is a content-mixture of source positions k<=j.
Applying a single rotation R(j) to that mixture stamps content from many source
positions with one phase, so a future query reads it at the wrong relative angle
-> the RoPE conflict. The fix: keep the recurrent (persistent) key/query in a
NoPE sub-block that is never rotated, while a parallel local path keeps full RoPE
and exact relative position. Values are re-projected freely (never rotated).

Two attention streams, summed:
  * local stream  : standard causal self-attention over the CURRENT layer input
                    (full RoPE). This alone == a vanilla transformer layer.
  * recurrent stream (when enabled): query attends to PERSISTENT keys/values
                    derived from a buffer of layer OUTPUTS o_j (j < i, causal).
                    Variant decides how the persistent key is positionally coded.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GPTConfig


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


class Linear(nn.Linear):
    """Bias-free Linear that casts weight to the activation dtype (nanochat style)."""

    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=False)

    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


def apply_rotary_emb(x, cos, sin):
    # x: (B, T, H, D); cos/sin: (1, T, 1, D/2)
    assert x.ndim == 4
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = -x1 * sin + x2 * cos
    return torch.cat([y1, y2], dim=-1)


def _sdpa(q, k, v, causal_offset):
    """Scaled-dot-product attention with a causal mask, dispatched to PyTorch's
    fused SDPA (FlashAttention / mem-efficient backends) instead of an unfused
    matmul+softmax. Numerically equivalent to the previous manual path.

    q: (B, H, Tq, D), k/v: (B, H, Tk, Dv). Query position i (0..Tq-1) may attend
    key position j (0..Tk-1) iff j <= i - causal_offset.
      causal_offset=0 -> standard causal (i attends j<=i), the local stream. When
                         Tq==Tk this uses SDPA's fast is_causal path (no mask
                         materialized).
      causal_offset=1 -> strictly-prior (i attends j<i), the recurrent stream.
                         Built as an additive mask; the fully-masked first row
                         (position 0 has no prior) would make SDPA emit NaN, so
                         that row is given a dummy key and its output zeroed,
                         matching the old "zero rows with no allowed keys".
    """
    Tq = q.shape[2]
    Tk = k.shape[2]
    if causal_offset == 0 and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    qi = torch.arange(Tq, device=q.device).view(Tq, 1)
    kj = torch.arange(Tk, device=q.device).view(1, Tk)
    allowed = kj <= (qi - causal_offset)          # (Tq, Tk) bool
    empty_rows = ~allowed.any(dim=-1)             # (Tq,) rows with no valid key
    if empty_rows.any():
        # give each empty row a dummy attendable key so SDPA's softmax is finite;
        # its output is zeroed below, reproducing the old all-zero row.
        allowed = allowed.clone()
        allowed[empty_rows, 0] = True
    attn_mask = torch.zeros(Tq, Tk, dtype=q.dtype, device=q.device)
    attn_mask.masked_fill_(~allowed, float("-inf"))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    if empty_rows.any():
        out = out.masked_fill(empty_rows.view(1, 1, Tq, 1), 0.0)
    return out


class RecurrentAttention(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        self.cfg = config
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.hd = config.head_dim
        self.recurrent = config.layer_has_recurrence(layer_idx)
        self.variant = config.variant

        # --- local (always-on) projections ---
        self.c_q = Linear(config.n_embd, config.n_embd)
        self.c_k = Linear(config.n_embd, config.n_embd)
        self.c_v = Linear(config.n_embd, config.n_embd)
        self.c_proj = Linear(config.n_embd, config.n_embd)

        if self.recurrent:
            self.rhd = config.rec_head_dim
            rec_dim = self.n_head * self.rhd
            if self.variant == "rt_rope":
                # RT reuses the SAME projections; persistent KV is the local
                # projection applied to the layer OUTPUT and rotated by abs pos.
                # No new params (rhd forced == hd in config for this variant).
                assert self.rhd == self.hd
            else:
                # decoupled: dedicated recurrent projections into a NoPE sub-block.
                self.r_q = Linear(config.n_embd, rec_dim)
                self.r_k = Linear(config.n_embd, rec_dim)
                self.r_v = Linear(config.n_embd, rec_dim)
                self.r_proj = Linear(rec_dim, config.n_embd)
            if self.variant == "lrt_gated":
                # LRT-style input-dependent per-head gate. Weight zero-init + a
                # negative bias so sigmoid(.)~=0 at init (recurrent channel starts
                # closed -> model == baseline) yet stays fully trainable (nonzero
                # gradient), unlike a hard clamp.
                self.gate = nn.Linear(config.n_embd, self.n_head, bias=True)
                nn.init.zeros_(self.gate.weight)
                nn.init.constant_(self.gate.bias, -4.0)  # sigmoid(-4) ~= 0.018

    def forward(self, x, cos_sin, rec_source):
        """x: (B,T,C) current layer input. rec_source: (B,T,C) buffered layer
        OUTPUT from the previous pass (persistent-KV source), or None."""
        B, T, C = x.shape
        cos, sin = cos_sin

        # ---- local stream: standard causal self-attention with full RoPE ----
        q = self.c_q(x).view(B, T, self.n_head, self.hd)
        k = self.c_k(x).view(B, T, self.n_head, self.hd)
        v = self.c_v(x).view(B, T, self.n_head, self.hd)
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k)
        q, k = q * 1.2, k * 1.2
        # to (B,H,T,D)
        y = _sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal_offset=0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        out = self.c_proj(y)

        # ---- recurrent stream: attend to persistent KV from the buffer ----
        if self.recurrent and rec_source is not None:
            out = out + self._recurrent_stream(x, rec_source, cos_sin)
        return out

    def _recurrent_stream(self, x, o, cos_sin):
        B, T, C = x.shape
        cos, sin = cos_sin

        if self.variant == "rt_rope":
            # CONTROL (broken): persistent K/V from layer output o, rotated by
            # absolute position -> single-phase stamp on a position-mixture.
            qr = self.c_q(x).view(B, T, self.n_head, self.hd)
            kr = self.c_k(o).view(B, T, self.n_head, self.hd)
            vr = self.c_v(o).view(B, T, self.n_head, self.hd)
            qr, kr = apply_rotary_emb(qr, cos, sin), apply_rotary_emb(kr, cos, sin)
            qr, kr = norm(qr), norm(kr)
            qr, kr = qr * 1.2, kr * 1.2
            yr = _sdpa(qr.transpose(1, 2), kr.transpose(1, 2), vr.transpose(1, 2), causal_offset=1)
            yr = yr.transpose(1, 2).contiguous().view(B, T, C)
            return self.c_proj(yr)

        # decoupled NoPE recurrent channel (nope_recurrent / lrt_gated)
        qr = self.r_q(x).view(B, T, self.n_head, self.rhd)
        kr = self.r_k(o).view(B, T, self.n_head, self.rhd)   # persistent key, NOT rotated
        vr = self.r_v(o).view(B, T, self.n_head, self.rhd)   # value, never rotated anyway
        qr, kr = norm(qr), norm(kr)
        yr = _sdpa(qr.transpose(1, 2), kr.transpose(1, 2), vr.transpose(1, 2), causal_offset=1)
        yr = yr.transpose(1, 2).contiguous()  # (B,T,H,rhd)

        if self.variant == "lrt_gated":
            # Bias-shifted sigmoid: ~0 at init (channel closed, == baseline) but
            # smoothly trainable. gate weight cast handled by nn.Linear in fp32.
            g = torch.sigmoid(self.gate(x.float())).to(yr.dtype).view(B, T, self.n_head, 1)
            yr = g * yr
        yr = yr.view(B, T, self.n_head * self.rhd)
        return self.r_proj(yr)


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd)
        self.c_proj = Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)).square())


class Block(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        self.attn = RecurrentAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, cos_sin, rec_source):
        x = x + self.attn(norm(x), cos_sin, rec_source)
        x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.h = nn.ModuleList([Block(config, i) for i in range(config.n_layer)])
        self.lm_head = Linear(config.n_embd, config.vocab_size)
        cos, sin = self._precompute_rotary(config.rotary_seq_len, config.head_dim, config.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        nn.init.normal_(self.wte.weight, std=0.02)
        nn.init.zeros_(self.lm_head.weight)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)

    def _precompute_rotary(self, seq_len, head_dim, base):
        ch = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (base ** (ch / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        return cos[None, :, None, :], sin[None, :, None, :]

    def _cos_sin(self, T):
        assert T <= self.cos.size(1), (
            f"sequence length {T} exceeds rotary cache {self.cos.size(1)}; "
            f"raise GPTConfig.rotary_seq_len")
        return self.cos[:, :T], self.sin[:, :T]

    def forward(self, idx, targets=None, rec_buffer=None, return_states=False,
                loss_positions=None):
        """
        rec_buffer: optional list (len n_layer) of (B,T,C) persistent-KV source
            states from a previous pass. None -> recurrent streams see no memory
            (init pass / baseline).
        return_states: also return the freshly computed per-layer output states
            (to write back into the buffer for the next refinement subset).
        loss_positions: optional bool/index mask (B,T) selecting positions that
            contribute to the loss (interleaved refinement). None -> all positions.
        """
        B, T = idx.shape
        cos_sin = self._cos_sin(T)
        x = norm(self.wte(idx))
        states = []
        for i, block in enumerate(self.h):
            rec_source = rec_buffer[i] if (rec_buffer is not None) else None
            x = block(x, cos_sin, rec_source)
            states.append(x)
        x = norm(x)
        logits = self.lm_head(x).float()
        sc = self.config.softcap
        logits = sc * torch.tanh(logits / sc)

        loss = None
        if targets is not None:
            if loss_positions is not None:
                mask = loss_positions.reshape(-1)
                lg = logits.view(-1, logits.size(-1))[mask]
                tg = targets.reshape(-1)[mask]
                loss = F.cross_entropy(lg, tg, ignore_index=-1)
            else:
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                       targets.reshape(-1), ignore_index=-1)
        if return_states:
            return logits, loss, states
        return logits, loss
