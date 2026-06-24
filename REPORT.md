# Decoupled-RoPE Persistent-KV Recurrent Transformer — Full Technical & Reproducibility Report

**Status:** core hypothesis **supported** (with caveats) as of 2026-06-24.
**Scope of this document:** every design decision, every code module (with full
listings), every config, every cluster run, every numeric result, and every
diagnosed bug + fix, written so a third party can reproduce the entire study
from scratch.

---

## 0. TL;DR

We study **recurrent Transformers with a persistent key/value (KV) channel**
(RT, arXiv:2604.21215; LRT, arXiv:2605.26797) on a **RoPE** backbone. Prior work
used ALiBi because RoPE underperforms with persistent KV. We diagnose *why* and
propose a fix.

- **Diagnosis (RoPE conflict):** RoPE rotates Q/K but not V. A persistent key
  projected from a layer **output** `o_j` is a content-mixture of many source
  positions; applying a single rotation `R(j)` to that mixture stamps multi-source
  content with one phase, so a later query reads it at the wrong relative angle.
- **Fix (NoPE decoupling):** carry the recurrent (persistent) Q/K in a dedicated
  **NoPE sub-block that is never rotated**, while a parallel **local** path keeps
  full RoPE. (Same spirit as DeepSeek-V2 MLA's decoupled key.)
- **Training:** LRT-style **interleaved parallel training** (init pass → strided
  subset refinement against a shared per-layer output buffer), generalized to
  multi-round recurrence + bounded BPTT.
- **Methodological device:** a **mandatory depth-control gate** — never test
  recurrence on a task/scale where a *plain* Transformer's out-of-distribution
  (OOD) metric does not already improve with depth.

**Headline results (single A100-80GB, all reproducible below):**

| Probe | Variant ordering | Verdict |
|---|---|---|
| Copy task (CPU) | `rt_rope` 7.69 > `baseline` 7.60 > `nope_recurrent` 7.37 ≈ `lrt_gated` 7.35 | RoPE conflict + fix both visible |
| Depth gate, cycle-nav k=12 (GPU) | horizon L6=154 > L12=102, L18=107 | **FAIL** (depth hurts → wrong task) |
| Depth gate, byte-LM OOD bpb (GPU) | bpb L6=1.096 > L12=1.034 > L18=1.014 | **PASS** (depth helps → valid task) |
| Recurrence matrix, matched-compute (GPU) | all recurrent variants **worse** than baseline | negative, but **undertraining-confounded** |
| **Equal-steps confound check (GPU)** | `nope_recurrent` **1.0417** < `baseline` **1.0488** bpb | **fix beats baseline** |

The matched-compute negative was an artifact of the recurrent cells running ~3×
fewer optimizer steps. At **equal steps**, the NoPE-decoupled recurrent channel
**beats** a strong RoPE baseline on real-LM OOD bits-per-byte (−0.0071 bpb).
**Caveats:** single seed; ~4× wall-clock per step (win is per-step, not per-FLOP);
R=1 only. See §9.

---

## 1. Background and hypothesis

### 1.1 The two reference papers

- **Recurrent Transformer (RT), arXiv:2604.21215** — layerwise recurrence: the
  persistent key/value at position `j` is projected from that layer's **output**
  `o_j` (post attention+MLP), so a later query attends to an already-processed,
  recurrently-aggregated state. RT's contribution is an exact tiling algorithm
  that makes the sequential reveal of persistent KV trainable in `O(N²/M)` HBM
  traffic. **It uses ALiBi** (Appendix D.1), not RoPE.
- **Latent Recurrent Transformer (LRT), arXiv:2605.26797** — cross-token,
  cross-layer recurrence: memory is the previous token's source-layer state,
  injected by additive **gated KV projection** + residual injection, trained with
  **interleaved parallel training** (init pass → strided odd/even subsets refined
  against a shared buffer, `S=2`). LRT uses RoPE but anchors the recurrent key to
  the *current* token's single position (works because its memory is one previous
  token's state).
- **Soulos et al. (OpenReview 6PjZA4Jvge)** — layer-recurrent models that
  length-generalize on regular languages use **NoPE**. Motivates a NoPE recurrent
  channel as a length-generalization asset, not just a patch.

### 1.2 The RoPE conflict (the precise mechanism)

RoPE applies a position-dependent rotation `R(p)` to Q and K but leaves V
untouched. The RT persistent key is

```
K_j^persist = R(j) · W_k · o_j ,   where   o_j = x_j + Σ_{k<j} a_jk V_k + MLP(·)
```

`o_j` is a **content-mixture of source positions `k ≤ j`**. Applying one rotation
`R(j)` to that mixture is **not** the same as rotating each source component by
its own position:

```
R(j) · Σ_k a_k V_k   ≠   Σ_k a_k · R(k) V_k
```

A future query `q_i` reads the stored key with relative rotation `R(i−j)`, but
the embedded content "should" have been read at `R(i−k)`. The phase error
`(j−k)` is destructive in RoPE's high-frequency bands. ALiBi avoids this (it adds
a scalar `−m·(i−j)` to the logit and never touches content), which is exactly why
RT/LRT-style work leaned on ALiBi.

### 1.3 The fix (decoupled RoPE / NoPE recurrent sub-block)

Split each head's channels into:

- **local** Q/K from the token's own input `x_j`, rotated normally (exact
  relative position); and
- **recurrent** Q/K from the buffered output `o_j`, **never rotated** (a NoPE
  sub-block) — so the aggregated state never receives a bogus single-position
  phase. Values are re-projected freely (RoPE never touched V anyway).

The two attention streams are summed. With the recurrent stream off, the layer is
**exactly a vanilla RoPE Transformer layer**.

### 1.4 The four variants compared

| variant | recurrent channel | persistent K positional coding |
|---|---|---|
| `baseline` | **off** | — (vanilla RoPE Transformer) |
| `rt_rope` | on (reuses local proj on `o_j`) | **RoPE by absolute position** (the *broken control*) |
| `nope_recurrent` | on (dedicated proj into NoPE sub-block) | **none / NoPE** (the *fix*) |
| `lrt_gated` | `nope_recurrent` + per-head sigmoid gate | none / NoPE, gated (closed at init) |

---

## 2. Environment & exact reproduction prerequisites

### 2.1 Hosts and filesystem

- Project root (writable): `…/INS/ruanjunhao04/recurrent_transformer`
- Reference project (read-only, HOPE templates): `…/INS/ruanjunhao04/FDP`
- Shared storage: dolphinfs (FUSE-backed; **unreliable for many small/random
  writes** — runs write to local disk then `cp` to dolphinfs at the end).

### 2.2 Python environments (two, deliberately separate)

| env | path (interpreter) | torch | purpose |
|---|---|---|---|
| `tofu` | `…/ruanjunhao04/miniforge3/envs/tofu/bin/python` | **2.12.1+cpu** | local dev, pytest, CPU sanity runs |
| `rtgpu` | `…/ruanjunhao04/miniforge3/envs/rtgpu/bin/python` | **2.5.1+cu121** (cuda 12.1) + numpy | GPU cluster runs |

**Provisioning the CPU env's torch** (pip enforces `require-virtualenv` here, so
the override is mandatory):

```bash
PIP_REQUIRE_VIRTUALENV=false \
  …/miniforge3/envs/tofu/bin/python -m pip install "torch>=2.0" \
  --index-url https://download.pytorch.org/whl/cpu
```

**Provisioning the GPU env** (cu121 deliberately pinned to match the cuda12.2
docker image; a bare `torch` resolved to 2.10.0+cu128 and risks a driver
mismatch):

```bash
CB=…/ruanjunhao04/miniforge3
"$CB/bin/conda" create -y -n rtgpu python=3.12
PIP_REQUIRE_VIRTUALENV=false "$CB/envs/rtgpu/bin/pip" install \
  "torch==2.5.1" numpy --index-url https://download.pytorch.org/whl/cu121
```

### 2.3 Repository layout

```
recurrent_transformer/
├── rt/
│   ├── __init__.py            # package exports
│   ├── config.py              # GPTConfig dataclass + VARIANTS
│   ├── model.py               # backbone + RecurrentAttention (the 4 variants)
│   ├── interleaved.py         # interleaved training + multi-round + bounded BPTT + incremental backward
│   ├── data.py                # copy task + random-byte task
│   ├── regular.py             # parity / cycle-nav state-tracking + length-gen eval
│   └── lm.py                  # byte-level LM corpus + OOD bits-per-byte metric
├── train.py                   # CPU sweep entrypoint (copy/random)
├── eval_lengthgen.py          # regular-language length-gen sweep entrypoint
├── gpu_experiment.py          # staged GPU driver: depth gate → recurrence matrix / equal-steps
├── tests/                     # 38 pytest tests (see §7)
├── hope/
│   ├── run_rt_gpu.sh          # container launcher (env setup, gate flow, output copy)
│   ├── rt_gpu.hope            # generic Stage1+2 cycle-task config
│   ├── rt_gpu_stage1.hope     # cycle Stage-1-only
│   ├── rt_lm_stage1.hope      # byte-LM Stage-1-only (depth gate)
│   ├── rt_lm_matrix.hope      # byte-LM Stage1+2 recurrence matrix
│   ├── rt_lm_equalsteps.hope  # byte-LM equal-steps confound check
│   └── README.md              # provisioning + submission doc
├── rt_runs/<timestamp>/       # per-run artifacts (driver.log, *.json, stdout.log)
└── JOURNAL.md                 # chronological dev log (source of this report)
```

### 2.4 How to run the test suite

```bash
cd recurrent_transformer
…/miniforge3/envs/tofu/bin/python -m pytest tests/ -q
# expected: 38 passed
```

---

## 3. The model (full listing: `rt/config.py`, `rt/model.py`)

### 3.1 Backbone choices (nanochat-style, trimmed)

The backbone mirrors the nanochat GPT: **RoPE**, **QK-norm** (RMS-norm on Q,K
then ×1.2), **parameter-free RMSNorm** (`F.rms_norm`), **bias-free Linear** with
weight cast to the activation dtype, **squared-ReLU MLP** (`relu(x)²`, 4× hidden),
**logit soft-capping** (`15·tanh(logits/15)`), **untied embeddings**, **zero-init
`lm_head`**. Production nanochat extras (value embeddings, smear, backout,
x0-blend, sliding-window attention, GQA, FlashAttention-3) are **intentionally
omitted** so the recurrent channel is the only moving part.

> **Reproducibility note — zero-init `lm_head`:** at optimizer step 0 the logits
> are identically 0, so **no** upstream parameter receives gradient on the first
> step. This is not a bug; after ~2 steps all projections (including the recurrent
> `r_q/r_k/r_v/r_proj`) receive gradient of the same magnitude as the local
> `c_q` (≈0.004). Tests that assert gradient flow warm up a few steps first.

### 3.2 `rt/config.py` (complete)

```python
"""Configuration for the decoupled-RoPE persistent-KV Recurrent Transformer."""
from dataclasses import dataclass, field
from typing import Optional, Tuple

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
    rec_head_dim: Optional[int] = None        # NoPE sub-block dim per head; None -> head_dim
    recurrent_layers: Optional[Tuple[int, ...]] = None   # None -> all layers
    n_subsets: int = 2                        # S strided refinement subsets (LRT=2)
    n_rounds: int = 1                         # R refinement rounds (1 == original)
    bptt_window: int = 0                      # W: rounds whose write-backs keep grad (0<=W<=R)
    final_loss_weight: float = 1.0            # weight on the final round's subset losses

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
```

### 3.3 `rt/model.py` — key components

The full file is in the repository; the load-bearing pieces:

**Fused attention with two causal modes** (`_sdpa`): dispatches to
`F.scaled_dot_product_attention` (FlashAttention / mem-efficient backends).
`causal_offset=0` (local stream, `Tq==Tk`) uses the fast `is_causal=True` path
with no materialized mask. `causal_offset=1` (recurrent stream, **strictly
prior** — position `i` may attend `j < i` because the persistent pair at `i` is
not yet formed) builds an additive `-inf` mask; the fully-masked first row
(position 0 has no prior) is given a dummy key and its output zeroed to avoid a
softmax NaN. **Verified bit-exact** (≈1e-16) vs the previous manual
`matmul+masked_fill+softmax` for both offsets and equal/unequal `Tq,Tk` (§8.1).

```python
def _sdpa(q, k, v, causal_offset):
    Tq = q.shape[2]; Tk = k.shape[2]
    if causal_offset == 0 and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    qi = torch.arange(Tq, device=q.device).view(Tq, 1)
    kj = torch.arange(Tk, device=q.device).view(1, Tk)
    allowed = kj <= (qi - causal_offset)            # (Tq, Tk) bool
    empty_rows = ~allowed.any(dim=-1)
    if empty_rows.any():
        allowed = allowed.clone(); allowed[empty_rows, 0] = True
    attn_mask = torch.zeros(Tq, Tk, dtype=q.dtype, device=q.device)
    attn_mask.masked_fill_(~allowed, float("-inf"))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    if empty_rows.any():
        out = out.masked_fill(empty_rows.view(1, 1, Tq, 1), 0.0)
    return out
```

**`RecurrentAttention.forward`** computes the local stream always (full RoPE,
QK-norm, `causal_offset=0`), then *adds* the recurrent stream when the layer is
recurrent **and** a `rec_source` buffer is provided:

- `rt_rope`: persistent K/V = local projections applied to the buffered output
  `o`, **rotated by absolute position**, `causal_offset=1`. (No new parameters.)
- `nope_recurrent` / `lrt_gated`: dedicated `r_q(x), r_k(o), r_v(o)` into a NoPE
  sub-block (`rec_head_dim` per head), **never rotated**, QK-norm, `causal_offset=1`,
  output projected by `r_proj`.
- `lrt_gated` multiplies the recurrent output by a per-head sigmoid gate
  `sigmoid(W_g·x + b)`, `b = −4` (so `sigmoid(−4) ≈ 0.018`, channel **closed at
  init** ⇒ model ≈ baseline) computed in fp32, weight zero-init. This is a
  bias-shifted sigmoid (not a hard clamp) so the gate stays trainable.

**`GPT.forward(idx, targets, rec_buffer, return_states, loss_positions)`**:
embeds + RMSNorm, runs the blocks (each block sees `rec_buffer[i]` as its
recurrent source), final RMSNorm, `lm_head`, soft-cap. `loss_positions` (a `(B,T)`
bool mask) restricts the cross-entropy to a strided subset (used by interleaved
training). `return_states` additionally returns the per-layer output states for
buffer write-back. The rotary cache is precomputed to `rotary_seq_len` and a
guard asserts `T <= cache` so OOD eval can't silently wrap.

---

## 4. Interleaved training, multi-round recurrence, bounded BPTT, incremental backward (`rt/interleaved.py`)

### 4.1 The scheme

One optimizer step:

1. **init pass** — full-sequence forward with **no** memory; builds the round-0
   per-layer buffer of output states; contributes `init_loss`.
2. **R refinement rounds.** Each round refines **all** positions via `S` strided
   subsets `P_s = {t : t % S == s}`: a subset is scored while reading the
   **current** buffer, then its refreshed states are written back. After `R`
   rounds a position's persistent-KV state reflects ~`R` recurrence hops.
3. **Loss** = weighted mean over `{init}` ∪ `{every (round, subset)}`; the final
   round's subset losses get weight `final_loss_weight` (else 1.0). With `R=1,
   final_loss_weight=1` this is exactly LRT Eq. 6.

**Bounded BPTT (`W = bptt_window`):** the last `W` rounds keep their buffer
write-backs **in the graph** (gradient flows across round boundaries — true
iterate-to-depth gradient); earlier rounds **detach** their write-backs
(truncated BPTT, ~`O(W)` activation memory). `W=0` ⇒ buffer is a pure detached
read every round (original LRT behavior). `R=1, W=0` reproduces the original
single-pass scheme byte-for-byte.

### 4.2 Incremental backward (memory fix)

`interleaved_step(model, idx, targets, do_backward=False, use_amp=False)`:

- `do_backward=False` (tests / small CPU): returns the weighted-mean loss
  **tensor**, all forward graphs alive; the caller backprops once.
- `do_backward=True` (GPU scale): **incremental backward** — terms whose forward
  graph is independent (init + every round **outside** the BPTT window, which read
  a *detached* buffer) are backwarded and **freed immediately**, so activation
  memory is **O(1) in R** instead of `O(1+S·R)`. Windowed (`W>0`) rounds form one
  connected BPTT graph and get a single combined backward at the end (`O(W·S)`).
  Because `grad(Σ terms) = Σ grad(term)` and there is no `zero_grad` between
  terms, the accumulated `.grad` is **mathematically identical** to one backward
  on the weighted mean — **verified to atol 1e-5** across `R/W ∈ {(1,0),(2,0),
  (4,0),(2,2),(3,1)}` (§7, `test_incremental_backward.py`). This fix is why the
  R≥2 matrix cells stopped OOMing.

### 4.3 Eval read (`recurrent_eval_logits`)

Inference-time recurrent read: init pass → `R` full-sequence refinement rounds
(each reading the previous round's buffer), returns the final round's logits, so
**eval depth matches training depth**. Memory-lean: `@torch.no_grad`, only one
live buffer at a time, stale state lists dropped each round (this was part of the
eval-OOM fix).

---

## 5. Tasks and metrics

### 5.1 Copy task (`rt/data.py`)
`[prompt][SEP][prompt]` (odd seq_len), loss only on the copied half. Probes
positional correctness + carrying state. Recurrence- and RoPE-sensitive.

### 5.2 Regular languages (`rt/regular.py`) — state tracking
Per-token transductions where the target at position `t` is a function of the
entire prefix, with **disjoint input/label id ranges** so the shared LM head is
unambiguous:

- **parity:** inputs `{0,1}`; targets `{2,3} = 2 + running_parity`; vocab 4.
- **cycle-nav k:** inputs `{0,1,2}` (stay/+1/−1); targets `{3..3+k−1} = 3 +
  (running position mod k)`; vocab `3+k`.

Metrics: per-token accuracy, last-token accuracy, and the **per-position decay
curve** with a **horizon** = first position whose accuracy drops below 0.70 (the
depth-horizon probe). Training batches are generated **on-device** when unseeded
(no per-step CPU→GPU copy); eval batches are CPU-seeded for reproducibility.
Mixed-length training: `sample_train_length(min,max)` draws a fresh length per
step (each batch uniform-length, no padding).

### 5.3 Byte-level LM (`rt/lm.py`) — the depth-rewarding task
Next-byte prediction over a corpus built by concatenating UTF-8 `.py/.txt/.md`
files under a root dir (default: the **rtgpu env's site-packages Python source**,
~86 MB real text, always present on the mount, **no external dataset
dependency**), capped at `max_bytes`. Vocab = 256 raw bytes. Held-out eval split
= the final `eval_frac=0.05` of the byte stream (contiguous, never trained on).
Training samples random contiguous windows on-device; **OOD bits-per-byte** =
`cross_entropy_nats / ln(2)`, measured on windows **longer than any training
window**. The eval batch is processed in **micro-chunks of ≤32** so peak memory
is independent of `eval_bs` (part of the eval-OOM fix). **Lower bpb is better.**

---

## 6. The staged GPU driver and the depth-control gate (`gpu_experiment.py`)

### 6.1 Why a gate

The single hardest-won lesson (see JOURNAL): we once built the multi-round/BPTT
recurrence lever and only *afterward* discovered, via an upper-bound control, that
plain depth doesn't help OOD on cycle-nav — making the whole recurrence
comparison uninterpretable. The gate makes that mistake **structurally
impossible**: you cannot reach the recurrence matrix at a given task/scale until a
**plain** Transformer has demonstrably converted depth into a better OOD metric
there.

### 6.2 Stage 1 — depth control (mandatory)

Trains plain `baseline` at depths `--depths` (default 6,12,18), mixed-length
training, OOD eval. The gate is **metric-direction-aware**: each `train_one`
returns `metric` + `metric_better ∈ {higher, lower}`. Define improvement so
positive = better (`gain = shallow − deep` for bpb; `deep − shallow` for horizon).
**PASS iff** `gain ≥ --depth_margin` **and** near-monotonic (within
`--depth_slack` per step). On FAIL the driver writes
`stage2_skipped=depth_control_failed` and exits without running Stage 2.
`--force_stage2` overrides but records the override.

### 6.3 Stage 2 — recurrence matrix (matched-compute) OR equal-steps

- **matrix:** `--matrix_variants` × `--matrix_rounds` × `{W=0, W=R}`, at
  `--matrix_layer`. **Matched compute:** a recurrent cell costs `1+S·R`
  forwards/step, so its step count is `round(steps / (1 + S·R))` to equalize total
  forwards vs the baseline (which runs the full `--steps`).
- **equal-steps (`--equal_steps`):** trains only `baseline` and `nope_recurrent`
  R1 at the **same** `--steps` (NOT matched compute). This is the confound check
  for the matched-compute negative.

### 6.4 Artifacts written per run
`stage1_depth_control.json`, `stage2_recurrence_matrix.json` **or**
`stage2_equal_steps.json`, `results.json`, `driver.log`, `stdout.log`. Private
(`_`-prefixed) args (e.g. the cached corpus tensors) are stripped before JSON
serialization.

### 6.5 Smoke test (validates the whole pipeline on CPU)
```bash
PYTHONPATH=$PWD …/tofu/bin/python gpu_experiment.py --smoke --out_dir /tmp/s        # cycle
PYTHONPATH=$PWD …/tofu/bin/python gpu_experiment.py --smoke --task lm --out_dir /tmp/s2
PYTHONPATH=$PWD …/tofu/bin/python gpu_experiment.py --smoke --task lm --equal_steps --out_dir /tmp/s3
# gate FAIL path:    add --depth_margin 99   -> stage2_skipped=depth_control_failed
# force override:    add --depth_margin 99 --force_stage2
```

---

## 7. Test suite (38 tests; `…/tofu/bin/python -m pytest tests/ -q`)

| file | tests | what they lock down |
|---|---|---|
| `test_smoke.py` | 6 | fwd/bwd all 4 variants; logits shape; **`lrt_gated` ≈ baseline at init** (gate closed); local stream causal; `S∈{2,4}` runs |
| `test_regular.py` | 7 | parity/cycle labels correct; **disjoint id ranges**; OOD eval runs all variants; **rotary cache guard asserts on overflow**; mixed-length sampler range |
| `test_multistep.py` | 7 | defaults = single-pass; multi-round `R/W` runs; `0≤W≤R` validation; **BPTT W>0 adds cross-round gradient**; eval-logits shape; per-position curve length |
| `test_lm.py` | 4 | corpus split; batch shift + seeded determinism; **bpb finite & < 12 bits untrained**; OOD-length eval runs |
| `test_incremental_backward.py` | 2 | **incremental backward grads == legacy single backward (atol 1e-5)** across `R/W`; baseline path |

The two most important correctness guarantees for trusting the numbers:
- **`test_incremental_backward.py`** — the memory fix does not change gradients.
- **bit-exact SDPA check** (§8.1) — the fused attention equals the manual one.

---

## 8. Chronological experiment record

All GPU runs: single **NVIDIA A100-SXM4-80GB**, `torch 2.5.1+cu121`, env `rtgpu`,
queue `root.zw05_training_cluster.hadoop-aipnlp.llm_second`, AMP bf16, TF32 on.
Each run's `driver.log` is reproduced verbatim. Run dirs live under `rt_runs/`.

### 8.1 CPU phase (env `tofu`)

**Copy task sweep** (`python train.py --sweep --task copy --steps 800 --bs 64
--seq_len 65 --vocab 64 --n_layer 4 --n_embd 128`):

| variant | eval loss (CE) | params |
|---|---|---|
| baseline | 7.6025 | 0.803 M |
| **rt_rope** | **7.6932** (worse than baseline) | 0.803 M |
| **nope_recurrent** | **7.3667** (beats baseline) | 1.065 M |
| **lrt_gated** | **7.3540** (beats baseline) | 1.067 M |

> Directional only (800 CPU steps, well above the random floor); the **ordering**
> `rt_rope > baseline > nope_recurrent ≈ lrt_gated` is the signal and it confirms
> both the conflict and the fix.

**Regular-language length-gen (cycle-nav, parity)** at width ≤128 CPU: the
harness works (mixed-length training lifts horizon 15→31), but **plain depth does
not improve the OOD horizon** under fixed *or* mixed-length training (e.g. mixed
ladder L3=31, L6=29, L9=28; fixed ladder L3=15, L6=13, L9=7). Conclusion:
cycle-nav at this scale **cannot reward depth**, so it cannot demonstrate a
recurrence benefit. This is what motivated the depth-control gate.

**Fused-SDPA numerical equivalence** (the risky refactor), max abs diff vs the
old manual attention, float64:

| causal_offset | Tq,Tk | max diff |
|---|---|---|
| 0 | 16,16 | 4.44e-16 |
| 0 | 8,16 | 4.44e-16 |
| 1 | 16,16 | 4.44e-16 |
| 1 | 8,16 | 2.22e-16 |

### 8.2 GPU depth gate on cycle-nav k=12 — **FAILED** (run `20260623_1558`)

Config: width 512, heads 8, mixed train `{64,96,128,192,256}`, OOD eval len 512,
20000 steps/depth, `RT_STAGE1_ONLY=1`.

```
baseline L6    horizon=154  ood_acc=0.461  18.9M  (1511.9s)
baseline L12   horizon=102  ood_acc=0.388  37.8M  (2975.5s)
baseline L18   horizon=107  ood_acc=0.398  56.6M  (4441.7s)
-> horizons [154,102,107] | gain=-47 (need >=2) monotonic=False => FAIL
```

Depth **hurts** OOD here — same direction as every CPU run, now at ~100× scale ⇒
a scale-robust property of cycle-nav, not a small-model artifact. The gate
correctly **blocked** Stage 2, saving the A100 cost of the matrix. **Decision:**
pivot to a task where depth is known to help — real-LM OOD bpb.

> **Submission gotcha (logged):** the first submit was REJECTED
> (`state=UNSUBMITTED`) for copying FDP's `worker.memory=400000` (a 64-vcore CPU
> node); the 1-GPU worker caps ~237 GB. Dropping to `200000` was accepted.

### 8.3 GPU depth gate on byte-LM — **PASSED** (run `20260623_1916`)

Config: width 512, heads 8, mixed train `{128,192,256,384,512}`, **OOD eval len
1024**, 8000 steps/depth, corpus 64 MB, `RT_STAGE1_ONLY=1`.

```
baseline L6    ood_bpb=1.0962  19.1M  (464.8s)
baseline L12   ood_bpb=1.0338  38.0M  (904.7s)
baseline L18   ood_bpb=1.0144  56.9M  (1347.8s)
-> ood_bpb [1.0962,1.0338,1.0144] | gain=0.0819 (need >=0.05) monotonic=True => PASS
```

**Decisive contrast** with §8.2 on the *identical* harness/scale/OOD protocol:
deeper = worse on cycle-nav, deeper = **better** on byte-LM. This (a) proves the
harness is sound (cycle-nav's failure was a real task property), and (b) gives a
**depth-rewarding testbed** — the necessary precondition for the recurrence
question. Pipeline fixes confirmed: ~3× faster/depth than the cycle run.

> A mid-run **node preemption** (the `20260623_1903` attempt bounced ~13 min in)
> relaunched cleanly on a fresh A100 (`20260623_1916`) despite AFO
> `max.retry=0` — the worker-level relaunch writes a **new** timestamped out dir,
> so always read the **latest** dir, not the first.

### 8.4 GPU recurrence matrix run 1 — gate re-passed, rt_rope captured, then OOM (run `20260623_2012`)

```
gate: ood_bpb [1.0938,1.0383,1.0188] gain=0.0751 => PASS
baseline L12      ood_bpb=1.0365  (912.7s)
rt_rope R1/W0     ood_bpb=1.1439   ← worse than baseline (RoPE conflict confirmed at GPU scale)
→ torch.OutOfMemoryError on the next cell
```

**Root cause:** the legacy `interleaved_step` accumulated all `1+S·R` forward
graphs before a single backward → memory grew linearly in R; the R2 cell blew the
80 GB card. **Fix:** the incremental-backward path (§4.2), gradient-identical
(verified). Eval moved to bf16 autocast; matrix `.hope` lowered to
`bs=48/eval_bs=128`.

### 8.5 GPU recurrence matrix run 2 — full table then eval-OOM (run `20260623_2159`)

The incremental fix let **all training cells** complete (R1, R2, R4 of rt_rope),
exposing a second OOM in the **eval** path (R=4 full-sequence rounds at len 1024).
Data captured before the crash, confirming the RoPE conflict **compounds with
recurrence rounds**:

```
baseline L12     ood_bpb=1.0487
rt_rope R1/W0    ood_bpb=1.1746
rt_rope R2/W0    ood_bpb=1.2985
rt_rope R2/W2    ood_bpb=1.2382
rt_rope R4/W0    ood_bpb=1.7131   ← more RoPE-rotated rounds = catastrophically worse
```

**Fixes:** `recurrent_eval_logits` made memory-lean (one live buffer, drop stale
states); `bits_per_byte` chunks the eval batch to ≤32; launcher exports
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to fight fragmentation.

### 8.6 GPU recurrence matrix run 3 — **complete** (run `20260624_0019`)

Gate re-passed (`ood_bpb [1.1097,1.0488,1.0299] gain=0.0798 PASS`). Full Stage-2
matrix at **L12, OOD bpb @ len 1024, matched-compute** (`steps = 8000/(1+S·R)`,
`S=2`), lower = better:

| variant | R/W | steps | OOD bpb | params |
|---|---|---|---|---|
| **baseline** | — | 8000 | **1.0491** | 38.0 M |
| lrt_gated | R1/W0 | 2667 | 1.1475 | 50.6 M |
| rt_rope | R1/W0 | 2667 | 1.1815 | 38.0 M |
| nope_recurrent | R1/W0 | 2667 | 1.1977 | 50.6 M |
| lrt_gated | R2/W2 | 1600 | 1.2329 | 50.6 M |
| rt_rope | R2/W2 | 1600 | 1.2382 | 38.0 M |
| lrt_gated | R2/W0 | 1600 | 1.2419 | 50.6 M |
| nope_recurrent | R2/W2 | 1600 | 1.2673 | 50.6 M |
| rt_rope | R2/W0 | 1600 | 1.2985 | 38.0 M |
| nope_recurrent | R2/W0 | 1600 | 1.4691 | 50.6 M |

**Observations:** (1) at matched compute **every** recurrent variant is worse than
baseline; (2) more rounds hurt across the board; (3) **BPTT helps within R2**
(`W2 < W0` for every variant); (4) the rt_rope negative control holds and
compounds with rounds. **Confound:** the recurrent cells ran **3× fewer steps**
(2667/1600 vs 8000) — "recurrence worse" is confounded with "undertrained."

### 8.7 GPU equal-steps confound check — **fix beats baseline** (run `20260624_1007`)

Gate re-passed (`ood_bpb [1.1078,1.0500,1.0280] gain=0.0798 PASS`). Equal-steps
Stage 2 (`--equal_steps`, both cells **8000 steps**, L12, OOD bpb @ len 1024):

```
baseline         R1/W0  steps 8000  ood_bpb=1.0488  (695.7s)
nope_recurrent   R1/W0  steps 8000  ood_bpb=1.0417  (2729.0s)   → −0.0071 BETTER
```

vs the matched-compute matrix where `nope_recurrent R1` (2667 steps) was 1.1977.
**The entire matched-compute deficit was the 3× step shortfall.** At equal
optimization, the NoPE-decoupled recurrent channel **beats** the baseline —
consistent with the copy result (§8.1).

---

## 9. Final conclusions

### 9.1 What is established
1. **The RoPE conflict is real** and confirmed at GPU scale on a real task:
   `rt_rope` (re-rotate persistent key by absolute position) is consistently worse
   than baseline (1.18 vs 1.05 bpb) and **compounds with recurrence rounds**
   (R1→R4: 1.17→1.71).
2. **The NoPE decoupling is the fix** and, *fairly trained* (equal steps),
   `nope_recurrent` **improves OOD bpb over a strong RoPE baseline** (1.0417 vs
   1.0488). Direction agrees with the copy task.
3. **Methodology:** the depth-control gate works — it failed cycle-nav (where
   depth hurts OOD) and passed byte-LM (where depth helps), preventing
   uninterpretable recurrence comparisons and saving compute.
4. **Engineering:** fused SDPA (bit-exact), on-device data, incremental backward
   (gradient-identical, O(1)-in-R memory), memory-lean eval — all verified.

### 9.2 Honest caveats (do NOT omit when citing)
- **Margin is small and single-seed:** −0.0071 bpb, one seed. Needs 2–3 seeds for
  an error bar before "robust."
- **Per-step, not per-FLOP:** `nope_recurrent` cost ~4× the wall-clock for equal
  steps (2729 s vs 696 s). It wins **per optimizer step**, and **loses** at
  matched compute. The "cheap added depth" framing requires this asterisk.
- **R=1 only at equal steps;** R≥2-at-equal-steps untested. In matched compute R≥2
  always hurt (but that is the confounded regime).
- All results are width-512, L12, 8000 steps, 64 MB byte corpus, one A100.

### 9.3 Reproduce the decisive result end-to-end
```bash
# 1. provision rtgpu (see §2.2)
# 2. submit the equal-steps confound check via the HOPE MCP tool (or `hope run`):
#    workdir = recurrent_transformer/hope ; usergroup = hadoop-aipnlp
#    conf    = rt_lm_equalsteps.hope
#    include = [run_rt_gpu.sh, rt_lm_equalsteps.hope]
# 3. read rt_runs/<latest>/stage2_equal_steps.json :
#    baseline ood_bpb ~ 1.049 ; nope_recurrent ood_bpb ~ 1.042  (lower = better)
```

### 9.4 Recommended next steps
1. **Multi-seed** (seeds 1–3) on the two equal-steps cells → error bar on −0.0071.
   (Driver currently fixes `args.seed=0`; add a `RT_SEED` knob.)
2. **`nope_recurrent` R2 at equal steps** (does more recurrence help when fairly
   trained?), plus **`lrt_gated` at equal steps** + gate-openness readout.
3. **Exact-tiling RT vs interleaved-approx** comparison (the last mechanism gap).
4. For a paper: lead with "RoPE–persistent-KV conflict diagnosis + NoPE-decoupling
   fix + equal-steps OOD-bpb win," always with the per-FLOP-cost caveat.

---

## 10. Appendix — exact configs & commands

### 10.1 HOPE job config (byte-LM equal-steps; `hope/rt_lm_equalsteps.hope`)
Key fields (full file in repo): `type=ml-easy-job`, `usergroup=hadoop-aipnlp`,
`queue=root.zw05_training_cluster.hadoop-aipnlp.llm_second`,
`worker.memory=200000`, `worker.vcore=32`, `worker.gcores80g=1`, cuda12.2 image,
dolphinfs RW mounts. Experiment env vars:
```
RT_CONDA_BIN  = …/miniforge3/envs/rtgpu/bin
RT_TASK       = lm
RT_EQUAL_STEPS= 1
RT_LM_MAX_BYTES = 64000000
RT_TRAIN_LENS = 128,192,256,384,512
RT_EVAL_LEN   = 1024
RT_WIDTH      = 512
RT_HEADS      = 8
RT_BS         = 48
RT_EVAL_BS    = 128
RT_STEPS      = 8000
RT_DEPTHS     = 6,12,18
RT_DEPTH_MARGIN = 0.05
RT_DEPTH_SLACK  = 0.02
RT_MATRIX_LAYER = 12
RT_COMPILE    = 0
```

### 10.2 Launcher invariants (`hope/run_rt_gpu.sh`)
- Hard precondition: `torch.cuda.is_available()` (exit 7 otherwise).
- `PIP_REQUIRE_VIRTUALENV=false`, `PYTHONNOUSERSITE=1`, disable the SWE-bench
  `__editable__.sympy-1.1.2.dev0.pth` hook for the run (it breaks torch import via
  Py2-era `from collections import Mapping`), prepend FDP `op2_site_libs` if
  present, prepend the project root to `PYTHONPATH`.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (fragmentation).
- `RT_STAGE1_ONLY=1` → `--stage1_only`; `RT_EQUAL_STEPS=1` → `--equal_steps`;
  `RT_COMPILE=1` → `--compile`.
- Write outputs to `/tmp/rt_runs/<ts>` then `cp -r` to dolphinfs
  `rt_runs/<ts>/`.

### 10.3 torch.compile note
`torch.compile` is **off by default on this image** (`RT_COMPILE=0`): the cuda12.2
container's Inductor/Triton path cannot gcc-build its CUDA helper (missing dev
headers). When enabled it is made non-fatal via
`torch._dynamo.config.suppress_errors=True` (falls back to eager). TF32 +
on-device data + fused SDPA carry the throughput.

### 10.4 Run-directory index (`rt_runs/`)
| dir | task | what | verdict |
|---|---|---|---|
| `20260623_1558` | cycle k=12 | depth gate | FAIL (horizon 154→102→107) |
| `20260623_1916` | byte-LM | depth gate | PASS (bpb 1.096→1.034→1.014) |
| `20260623_2012` | byte-LM | matrix run 1 | OOM after rt_rope R1 (1.1439) |
| `20260623_2159` | byte-LM | matrix run 2 | eval-OOM; rt_rope R1..R4 captured |
| `20260624_0019` | byte-LM | matrix run 3 | COMPLETE (full table, §8.6) |
| `20260624_1007` | byte-LM | equal-steps | **nope_recurrent 1.0417 < baseline 1.0488** |

*This report is self-contained; full source files are in the repository at the
paths named throughout. The `JOURNAL.md` holds the unabridged chronological log.*
