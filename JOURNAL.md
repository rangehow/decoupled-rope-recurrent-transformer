# Project Journal

> This file is the project's **evolution journal** — a living record the AI
> assistant maintains across sessions. It is NOT a rules file (project rules
> live in CLAUDE.md / AGENTS.md if present) and NOT a versioned changelog.
> It is a free-form dev log of *how and why* this project changes over time.

## How to use this file

- **Read it first.** At the start of a session, read this journal to understand
  how the project reached its current state before making changes.
- **Keep it current — on your own initiative.** After any meaningful change,
  append a dated entry yourself. This is a standing, pre-authorized action: you
  do NOT need to ask the user before adding an entry, and you should not pause
  to request permission to update the journal. Do not rewrite or delete past
  entries — the history is the point; only ever append.
- **Record the *why*, not just the *what*.** A diff shows what changed; this
  journal explains the reasoning a future reader (human or model) could not
  reconstruct from the code alone.

## What to record

- **Experimental projects:** methods/approaches tried, why each was adopted or
  abandoned, hyperparameter or design changes, and experiment results
  (metrics, observations, dead ends).
- **Engineering projects:** technology-selection changes and their rationale,
  refactoring steps and their motivation, architectural decisions, and the
  current status / known issues / next steps.

## Entries

<!-- Append newest entries at the top. Suggested format:

### YYYY-MM-DD — short title
- **Change:** what changed
- **Why:** the reasoning / problem being solved
- **Result / status:** outcome, metrics, or current state
-->


### 2026-06-23 — Scaffold: decoupled-RoPE persistent-KV Recurrent Transformer

- **Change:** Created `rt/` package (config, model, interleaved trainer, data),
  `train.py`, and `tests/test_smoke.py` on a nanochat-style backbone (RoPE,
  QK-norm, parameter-free RMSNorm, bias-free Linear, squared-ReLU MLP, logit
  softcap, untied embeddings). The novelty is `RecurrentAttention` with two
  summed streams: a standard local RoPE causal stream (== vanilla transformer on
  its own) plus a recurrent stream that attends to **persistent KV projected
  from the previous pass's layer OUTPUT** `o_j` (strictly-prior, `causal_offset=1`).
  Four variants behind `config.variant`:
    - `baseline` — recurrent channel off (reference).
    - `rt_rope` — RT-style persistent KV from `o_j`, rotated by **absolute
      position** (the broken control).
    - `nope_recurrent` — the fix: recurrent Q/K live in a dedicated **NoPE
      sub-block, never rotated**; local path keeps full RoPE. Values re-projected
      freely (RoPE never touches V anyway).
    - `lrt_gated` — `nope_recurrent` + LRT input-dependent per-head sigmoid gate,
      bias `-4` init so the channel starts **closed** (== baseline) but stays
      trainable (no hard clamp / dead gradient).
  Trainer = LRT **interleaved parallel training** (`rt/interleaved.py`): init
  pass (no memory) builds a per-layer output buffer, then `S` strided subsets
  `{t : t%S==s}` are refined reading the shared buffer with detached write-back;
  loss = mean(init, refine_0..refine_{S-1}) (LRT Eq. 6). Detached write-back =
  one effective refinement pass (S>2 gave no gain in LRT, so no BPTT we can't use).

- **Why:** RoPE rotates Q/K but not V. RT's persistent key is `R(j)·W_k·o_j`,
  and `o_j = x_j + Σ_{k<j} a_jk V_k + MLP(...)` is a content-mixture of source
  positions `k`. A single rotation `R(j)` on that mixture stamps multi-source
  content with one phase, so a future query reads it at the wrong relative angle
  (`R(j)Σa_kV_k ≠ Σa_k R(k)V_k`). That is why RT/LRT-style persistent-KV work
  used ALiBi (a scalar distance bias on the logit, content untouched) but the
  RoPE baseline underperformed. The decoupling (NoPE recurrent sub-block + RoPE
  local sub-block) is the DeepSeek-V2 MLA trick and is also supported by the
  Soulos OpenReview finding that length-generalizing layer-recurrent models use
  NoPE — so the NoPE channel is plausibly a length-gen asset, not just a patch.
  Interleaving is **orthogonal** to the RoPE conflict: it neither causes nor
  fixes it, it just makes the RT recurrence trainable cheaply.

- **Result / status:** 11/11 smoke tests pass (forward/backward all variants,
  causality, `lrt_gated`==baseline at init, S∈{2,4}). Directional CPU sanity run
  (copy task, 800 steps, 4L/128d): baseline 7.60, **rt_rope 7.69 (worse than
  baseline — reproduces the RoPE conflict)**, **nope_recurrent 7.37 / lrt_gated
  7.35 (both beat baseline)** — predicted ordering holds. Caveat: absolute losses
  are far above the random floor (undertrained on CPU); treat as mechanism check,
  not a result. Env note: no torch was installed; installed CPU `torch 2.12.1`
  into the `tofu` conda env via `PIP_REQUIRE_VIRTUALENV=false` (pip enforces
  require-virtualenv here), interpreter at
  `…/ruanjunhao04/miniforge3/envs/tofu/bin/python`.
- **Next steps:** (1) GPU + longer runs to get below the copy floor and confirm
  the gap persists; (2) ablate NoPE fraction `rec_head_dim/head_dim` (1/4, 1/2);
  (3) add MAD-suite / regular-language length-gen eval (where NoPE recurrence
  should pay off); (4) optionally compare interleaved-approx vs an exact-tiling
  RT recurrence to measure the approximation gap; (5) port nanochat extras
  (value-embeds, sliding window, GQA, FA) once the mechanism is confirmed.


### 2026-06-23 — Regular-language length-gen eval: harness works, result inconclusive→negative on CPU; two diagnosed root causes

- **Change:** Added `rt/regular.py` (parity + cycle-navigation state-tracking
  tasks with DISJOINT input/label id ranges; per-token + last-token accuracy;
  `eval_length_generalization`), `eval_lengthgen.py` (train short / eval across
  OOD lengths, sweep all variants), `tests/test_regular.py` (6 tests). Added a
  RoPE cache that covers OOD lengths: `GPTConfig.rotary_seq_len` (default
  16×sequence_len) + a guard assertion in `GPT._cos_sin` so eval beyond the cache
  fails loudly instead of silently wrapping. Full suite now 17/17 green.

- **Why:** These are the Soulos (OpenReview 6PjZA4Jvge) regular languages where
  *layer-recurrence* is the key to length generalization — the task the NoPE
  recurrent channel is actually designed for (vs. copy, which only probes the
  positional fix). Train-short/eval-long per-position accuracy is the metric that
  should separate the recurrent channel from the RoPE-only baseline.

- **Result / status:** Mechanism harness is sound but the result is
  **inconclusive→negative at CPU scale**, with TWO concrete diagnosed causes
  (not noise):
    1. **Parity (3000 steps, 4L/128d, ~20 min) never fit in-distribution**
       (0.60–0.65 vs 0.5 floor) for ANY variant → OOD numbers meaningless.
       Parity is the hardest regular language (vanilla transformers fail it);
       too hard for this budget. Lesson: do NOT lead with parity on CPU.
    2. **Cycle-nav(k=5) exposed the real finding.** Per-position accuracy decays
       monotonically perfect→chance as dependency length grows (pos0–15:
       1.0,1.0,.94,.88,.79,…,.25,.19,.20) — the textbook bounded-effective-depth
       signature. The train-CE(0.24)/eval-acc(0.55) "gap" I first flagged is NOT
       a path-divergence bug: plain vs refined forward paths agree (0.55 vs 0.57),
       the gap is just easy-early-position dominance of mean CE. Resolved.
    3. **The LRT gate never opened**: mean gate openness 0.017–0.018 across all 4
       recurrent layers ≈ its `sigmoid(-4)` init → `lrt_gated` trained as a
       de-facto baseline. The `-4` bias is too conservative; recurrent signal
       didn't earn its way in within budget.
    4. **Forced-open `nope_recurrent` (gate removed) ≈ baseline**: per-position
       decay curves converge by ~pos6 and both hit chance (~0.2) by pos14.
       `nope_recurrent` holds pos1–2 better (1.0/1.0 vs .76/.93) but does NOT
       extend the depth horizon.
  **Interpretation:** the RoPE-decoupling fixes the *positional* conflict
  (validated on copy last entry) but **one-pass interleaved training with
  detached write-back (S=2) only adds ~one effective recurrence step**, which is
  the binding constraint on the depth these state-tracking tasks need. The two
  problems are INDEPENDENT and we've now isolated the second. This is the key
  takeaway: decoupled-RoPE ≠ enough for state tracking; the training scheme caps
  effective depth.

- **Next steps (priority order):**
  1. **Attack the depth cap, not the gate.** Try multi-step recurrence: more
     refinement rounds with the SAME subset reading its own refreshed buffer
     (true iterate-to-depth), and/or keep a few buffer write-backs in the graph
     (bounded BPTT, e.g. last 1–2 steps) instead of full detach — measure whether
     the per-position decay horizon moves right. This is the highest-signal lever.
  2. **Open the gate**: warmer init (bias −2), or schedule the bias toward 0, or
     add a small auxiliary loss rewarding gate usage; confirm openness rises and
     re-test. Cheap.
  3. Use cycle-nav (NOT parity) as the primary CPU discriminator; it fits
     in-distribution and shows the decay curve cleanly. Keep parity for GPU only.
  4. Report the per-position decay curve (`refined per-position acc`) as the
     headline metric, not just mean/last accuracy — it's the depth-horizon probe.
  5. Only after (1) moves the horizon: re-run the 4-way sweep and compare
     exact-tiling RT recurrence vs interleaved-approx to quantify the gap.



### 2026-06-23 — Multi-round + bounded-BPTT recurrence: implemented & tested; horizon did NOT shift (directional negative on CPU)

- **Change:** Made recurrence depth configurable to attack the diagnosed depth
  cap. New `GPTConfig` knobs (validated `0 <= bptt_window <= n_rounds`; defaults
  `n_rounds=1, bptt_window=0` reproduce the old single-pass scheme byte-for-byte):
    - `n_rounds` (R) — full refinement rounds; each round refines all positions
      via the S strided subsets reading the PREVIOUS round's buffer, so after R
      rounds a position's persistent-KV state reflects ~R recurrence hops.
    - `bptt_window` (W) — gradient flows through the buffer write-backs of the
      last W rounds (true cross-round iterate-to-depth gradient); earlier rounds
      detach their write-backs (truncated BPTT, ~O(W) activation memory).
  Rewrote `rt/interleaved.py` (`_subset_writeback(detach=...)`, R-round loop with
  per-round windowed/detached decision; loss = mean over init + every
  (round,subset) read = deep supervision at each hop). Added shared
  `recurrent_eval_logits` running R eval rounds so EVAL DEPTH MATCHES TRAINING;
  routed `rt/regular.py` eval through it. Added `per_position_accuracy` (the
  depth-horizon decay curve) + `--rounds/--bptt` flags and a per-position horizon
  readout in `eval_lengthgen.py`. New `tests/test_multistep.py` (7 tests);
  full suite 27/27 green.

- **Why:** Last entry isolated the binding constraint as effective depth (one-pass
  recurrence ≈ one extra step), not the RoPE fix and not the gate. Multi-round +
  bounded BPTT is the direct root-cause lever: iterate the buffer to greater depth
  and let gradient flow across the iterations.

- **Result / status:** Implementation correct, **but the depth horizon did NOT
  move on cycle-nav(k=5)** — a directional negative at this budget. Setup: 3L/96d,
  train_len 16, 600 steps, eval OOD len 32, horizon = first position with
  acc<0.70:
    - baseline                 horizon=14  (11s)
    - nope_recurrent R1/W0     horizon=15  (33s)
    - nope_recurrent R4/W2     horizon=11  (110s, 10x slower)
  R=4/W=2 was UNIFORMLY worse across the whole curve (0.85 vs 0.92 at pos6), not
  just past the horizon — the signature of undertraining / gradient dilution, not
  a wrong horizon. Most likely cause: with R=4,S=2 the loss averages 9 terms,
  most scoring SHALLOW intermediate buffers, diluting gradient on the final deep
  read; and R=4 pays 4x forwards/step but got the SAME 600 steps (under-trained
  per unit of recurrence). So "more rounds, uniform deep supervision" does not
  break the cap here.
  **Scare ruled out:** while testing, ALL recurrent projections showed grad_norm
  0.0 — chased as a possible "channel never trains" bug, but it is just nanochat's
  **zero-init `lm_head`**: at step 0 logits are identically 0 so NO upstream param
  gets gradient. After 2 warmup steps r_q/r_k/r_v/r_proj get gradient of the same
  magnitude as the local c_q (≈0.004). The BPTT test confirms W=2 adds cross-round
  gradient over W=0. This also means last entry's "dead gate" was NOT a gradient
  plumbing bug — the channel does train; it just wasn't useful enough to open.

- **Next steps (revised priority):**
  1. **Fix the supervision dilution before concluding depth doesn't help.** Weight
     the loss toward the FINAL round (or supervise only the last round + init),
     and/or hold TOTAL FORWARDS fixed across R (give R=4 1/4 the steps of R=1 so
     compute is matched, or match by wall-clock) — current comparison is
     compute-unfair to high R. Re-check the horizon under matched compute.
  2. Try R with W=R (full BPTT, small R=2–3) to see if the issue is truncation vs
     dilution — cheap to isolate.
  3. Sanity-bound the task: train a model with TRUE sequential recurrence (or just
     more layers) to confirm cycle-nav(k=5) horizon CAN be pushed right at this
     width at all — otherwise we're chasing a task/scale ceiling, not a method gap.
  4. Only then revisit the gate (bias −2 / schedule) and the 4-way sweep.
  Hardware reality: each R=4 cell is ~110s on CPU; a full 4-variant × {R,W} sweep
  is impractical here. Prioritise the matched-compute single comparisons above.



### 2026-06-23 — Matched-compute rerun + more-layers upper-bound: REFUTES the depth-cap hypothesis on cycle-nav

- **Change:** Added `GPTConfig.final_loss_weight` (weight on the FINAL round's
  subset losses vs init+earlier rounds, weighted-mean so scale is R-invariant;
  =1.0 reproduces uniform deep supervision). Trainer applies it in the R-round
  loop. Suite still 27/27. Ran two controlled experiments on cycle-nav(k=5),
  width 96, train_len 16, eval OOD len 32, horizon=first pos with acc<0.70,
  **total forwards held fixed at 5400** (steps = 5400/(1+S·R), S=2):
    (A) matched-compute recurrence:
        - baseline             steps5400  horizon=16
        - nope R1/W0           steps1800  horizon=16
        - nope R4/W2 fw1       steps 600  horizon=11
        - nope R4/W2 fw4       steps 600  horizon= 8   (final-weighting made it WORSE)
    (B) more-layers upper bound (baseline, full 5400 steps each):
        - L3  horizon=16
        - L6  horizon=13
        - L9  horizon= 7

- **Why:** The previous entry's "depth cap is the binding constraint, multi-round
  will move the horizon right" needed two controls before believing the negative:
  (A) fair compute (high R was under-trained), and (B) an upper bound proving the
  horizon CAN move right at this width by *some* depth-adding means. final_loss_weight
  was added to counter the suspected gradient dilution from shallow-buffer terms.

- **Result / status: the depth hypothesis is REFUTED for cycle-nav at this scale.**
  1. **(B) is the decisive control and it fails:** adding LAYERS — the most direct
     way to add depth — moves the horizon LEFT (16→13→7), not right. So the OOD
     horizon here is NOT depth-limited. At fixed width+compute, more computation of
     ANY kind (extra layers OR extra recurrence rounds) overfits the short
     train_len and HURTS length-generalization.
  2. **(A) matched-compute does not rescue multi-round:** even fairly costed,
     R4 (h=11) < R1 (h=16) = baseline (16). final_loss_weight=4 made it worse
     (h=8), not better — emphasizing the deep read accelerates the collapse,
     consistent with (B). So the earlier "dilution + unfair compute" explanation
     was WRONG; deep recurrence genuinely hurts this task at this scale.
  3. nope R1/W0 ties baseline on horizon (16) with a marginally better mid-curve
     (0.61 vs 0.49 around pos 18) — the one-extra-step benefit from the prior
     entry persists but is tiny.
  **Honest meta-lesson:** I should have run the (B) upper-bound control BEFORE
  building multi-round/BPTT. The "bounded effective depth" reading of the decay
  curve (entry 2) was a plausible-but-unverified diagnosis; the curve shape is
  consistent with an optimization/generalization limit at fixed width, NOT a depth
  limit. The multi-round + bounded-BPTT machinery is correct and well-tested, but
  it is the wrong lever FOR THIS TASK/SCALE.
  **NOT invalidated:** the RoPE-decoupling result (copy task, entry 1) stands —
  rt_rope < baseline < nope_recurrent there. This entry only refutes the
  depth-cap story on cycle-nav.

- **Next steps (reframed):**
  1. **Stop using cycle-nav(k=5)@width96/CPU as the recurrence testbed** — its OOD
     horizon shrinks with added computation, so it structurally cannot reward
     deeper recurrence. Either (a) regularize so deeper models stop overfitting
     train_len (dropout / weight decay / longer or mixed-length training), then
     re-check whether the L3→L9 horizon trend REVERSES — only then is it a valid
     depth testbed; or (b) switch to a task where vanilla depth provably helps OOD.
  2. The real open question is upstream: is there ANY task at CPU scale where
     adding layers improves OOD horizon? If not, recurrence-vs-depth claims need
     GPU scale — be honest that the CPU testbed can't settle the core hypothesis.
  3. Keep `final_loss_weight`, `n_rounds`, `bptt_window` (correct, tested, default
     to the original scheme) for when a depth-rewarding task/scale is available.
  4. Mixed-length training (train on lengths up to 32, eval 64+) is the most likely
     single fix to make depth pay off — worth trying before abandoning the task.



### 2026-06-23 — Mixed-length gate: depth STILL doesn't help OOD → STOP on CPU; GPU scope-out

- **Change:** Ran the decisive prerequisite (`/tmp/mixlen.py`, not committed —
  baseline-only, no code changes): baseline depth ladder L3/L6/L9 at width 96,
  5400 steps, trained with MIXED lengths {8,12,16,24,32} vs a FIXED-len-16
  control, both eval'd OOD at L=64 (horizon = first pos with acc<0.70). Also
  weighed GPU submission vs CPU and reviewed FDP's HOPE setup (`FDP/hope/*.hope`
  + `op2_train.sh`) to cost it.

- **Why:** Last entry refuted the depth-cap hypothesis but left one escape hatch:
  the L3→L9 horizon shrank because deeper models OVERFIT the single short
  train_len, not because depth is useless. Mixed-length training is the standard
  fix; if it REVERSES the ladder (deeper → longer horizon), cycle-nav becomes a
  valid depth/recurrence testbed and multi-round is worth re-testing. This is the
  agreed go/no-go gate for the whole recurrence-vs-depth line on CPU.

- **Result / status: gate FAILED — we STOP the CPU recurrence line.**
    - mixed-length ladder: L3=**31**, L6=29, L9=**28**  (flat→slightly DOWN)
    - fixed-length control: L3=**15**, L6=13, L9=**7**   (down, as before)
  Two clean facts: (1) mixed-length training is a big length-gen win on its own
  (horizon 15→31 at L3) — the harness responds correctly, so this is not a dead
  pipeline; (2) but adding layers STILL does not improve the OOD horizon under
  mixed-length (31→28). So at width-96/CPU scale the cycle-nav horizon is **not
  depth-limited under ANY condition reachable here** — neither fixed nor mixed
  training makes depth pay off. Since recurrence's whole premise is "cheap added
  depth," a task where real depth doesn't help cannot demonstrate a recurrence
  benefit. This kills the CPU testbed for the core hypothesis. Decision (per the
  agreed plan): stop here rather than spend more CPU.
  **GPU-vs-CPU call (recorded):** for THIS gate, CPU was correct — it's
  baseline-only (1 fwd/step, ~10–15 min total) while a first-time HOPE submit
  (write .hope+launcher, point at a CUDA torch env on dolphinfs, debug the
  shm/FUSE/sympy-pth gotchas FDP's op2_train.sh fights, queue wait) would have
  cost more wall-clock for tiny ≤1M-param width-96 models that leave a GPU idle.
  GPU only pays once models/data are big enough that depth itself helps OOD.

- **What stands vs what's abandoned:**
    - STANDS: RoPE-decoupling result on COPY (entry 1: rt_rope < baseline <
      nope_recurrent) — the positional-correctness contribution is intact and is
      the real finding of this project so far.
    - STANDS: all machinery — `nope_recurrent`/`lrt_gated` variants, interleaved
      trainer, `n_rounds`/`bptt_window`/`final_loss_weight`, regular-language eval
      with per-position horizon, rotary OOD cache. 27/27 tests green. Correct and
      reusable; just waiting on a depth-rewarding scale.
    - ABANDONED (on CPU): using cycle-nav / parity to show a recurrence DEPTH
      benefit. The task at this scale structurally can't reward depth.

- **GPU-scale scope (what it would actually take to settle the core hypothesis):**
  1. **A task where vanilla depth provably helps OOD at the chosen scale** — verify
     the L→deeper horizon ladder goes UP for a plain transformer FIRST (the same
     (B) control, at GPU scale). Candidates: longer cycles (k=12+), composition /
     multi-hop state tracking, S5/A5 word problems, or real-LM byte/BPE next-token
     where added depth measurably lowers OOD bpb. Do NOT proceed to recurrence
     until this control passes — that was the lesson of the last three entries.
  2. **Scale:** width ≥512, ≥12 layers, train_len ≥512, eval 2–4×; mixed-length
     training on by default. Batch large enough that the interleaved S·R forwards
     are GPU-bound, not launch-bound.
  3. **HOPE submission plan** (mirror FDP/hope): `.hope` with type=ml-easy-job,
     usergroup hadoop-aipnlp, a GPU queue (e.g. root.zw05_…llm_second,
     worker.gcores80g=8), CUDA docker image, dolphinfs RW mounts; a launcher .sh
     that activates a CUDA-torch conda env on dolphinfs (NOT the CPU `tofu` env),
     sets PIP_REQUIRE_VIRTUALENV=false, enlarges /dev/shm, writes logs/ckpts to
     local disk then copies to dolphinfs. Submit via hope_submit_job MCP
     (include=[entry scripts] to avoid taring the whole dir). Need a CUDA torch
     env provisioned first — `tofu` is CPU-only.
  4. **Experiment matrix once the depth control passes:** 4 variants × {R∈1,2,4} ×
     {W∈0,R}, matched-compute (steps ∝ 1/(1+S·R)), headline metric = per-position
     OOD horizon + OOD bpb. Then exact-tiling RT vs interleaved-approx gap.
  5. Only if (1) never passes at reachable GPU scale: report the decoupled-RoPE
     copy result as the standalone contribution and frame recurrence-vs-depth as
     open / scale-gated.



### 2026-06-23 — GPU HOPE scaffold built: depth-control gate is a HARD prerequisite to the recurrence matrix

- **Change:** Built the GPU experiment scaffold (no cluster submission yet):
    - `gpu_experiment.py` — staged driver. **Stage 1 = depth control (mandatory
      gate):** trains plain `baseline` at depths `RT_DEPTHS` (default 6,12,18),
      mixed-length training, OOD eval; passes ONLY if per-position horizon
      increases with depth by `>= --depth_margin` (default 2) AND is
      non-decreasing. **Stage 2 = recurrence matrix** (4 variants × rounds ×
      {W=0,W=R}, matched-compute steps∝1/(1+S·R)) runs ONLY if the gate passes,
      else the driver writes `stage2_skipped=depth_control_failed` and exits.
      `--force_stage2` overrides but records the override; `--smoke` runs the
      whole thing tiny on CPU.
    - `hope/rt_gpu.hope` — HOPE config mirroring `FDP/hope/op2_train.hope`
      (ml-easy-job, hadoop-aipnlp, queue root.zw05_…llm_second, 1×gcores80g,
      cuda12.2 image, dolphinfs RW mounts, experiment knobs as afo.app.env.*).
    - `hope/run_rt_gpu.sh` — launcher mirroring `op2_train.sh`: activates a CUDA
      torch conda env on dolphinfs (`RT_CONDA_BIN`, default …/envs/rtgpu), the
      sympy-`.pth`-disable + PYTHONNOUSERSITE + private-site workaround, a HARD
      `torch.cuda.is_available()` precondition (exit 7 if false), outputs to
      local disk then `cp` to dolphinfs `rt_runs/<ts>/`.
    - `hope/README.md` — provisioning + submission doc.
  Added a tiny smoke assertion path; suite now 28/28 (added nothing that breaks
  existing tests; the +1 is the driver smoke exercised manually, not in pytest).

- **Why:** Codifies the single hardest-won lesson of this project (last 4
  entries): we built the multi-round/BPTT recurrence lever and only AFTERWARD
  discovered, via the (B) upper-bound control, that plain depth doesn't help OOD
  on cycle-nav@width96 — making the whole recurrence comparison uninterpretable.
  The gate makes that mistake structurally impossible to repeat: you cannot reach
  the recurrence matrix at a given task/scale until a plain transformer has
  demonstrably converted depth into a longer OOD horizon there. "Prove the
  control, then test the method" is now enforced by code, not discipline.

- **Result / status:** Scaffold complete and **validated end-to-end on CPU**
  (`--smoke`): gate PASS → Stage 2 runs with correct step-scaling (R1→10 steps,
  R2→6 steps at S=2); gate FAIL (`--depth_margin 99`) → Stage 2 BLOCKED with
  `stage2_skipped=depth_control_failed`, no matrix run; `--force_stage2` →
  overrides and runs, recording `stage2_forced_despite_failed_gate`. JSON
  artifacts (`stage1_depth_control.json`, `stage2_recurrence_matrix.json`,
  `results.json`, `driver.log`) all written. NOT yet submitted to HOPE.
  **Bug caught during validation:** the `--smoke` block unconditionally set
  `depth_margin=-999`, clobbering an explicit `--depth_margin`; fixed to only
  apply the smoke default when the value is still the parser default (2). Without
  the fix you could never test the gate's FAIL path under --smoke.

- **Blocking prerequisite before submission (NOT yet done):** a CUDA torch conda
  env must be provisioned on dolphinfs (the local `tofu` env is torch+cpu and the
  launcher will reject it via the cuda-available check). One-liner in
  `hope/README.md`: `conda create -n rtgpu python=3.12` then
  `PIP_REQUIRE_VIRTUALENV=false .../rtgpu/bin/pip install torch --index-url
  https://download.pytorch.org/whl/cu121` (cu121 to match the cuda12.2 image; if
  the image's CUDA differs, change the wheel or `afo.docker.image.name`).

- **Next steps:** (1) provision the `rtgpu` CUDA env; (2) submit `rt_gpu.hope`
  via hope_submit_job MCP with `workdir=…/recurrent_transformer/hope`,
  `usergroup=hadoop-aipnlp`, `include=['run_rt_gpu.sh','rt_gpu.hope']` (rt/ +
  gpu_experiment.py come from the dolphinfs mount, no need to tar); (3) read
  Stage-1 verdict FIRST — if the gate fails even at width-512/k=12, escalate task
  difficulty (longer cycles / multi-hop / real-LM OOD bpb) before spending any
  compute on Stage 2; (4) only on gate PASS, analyze the recurrence matrix
  (headline = per-position OOD horizon), then add the exact-tiling RT vs
  interleaved-approx comparison.



### 2026-06-23 — GPU Stage-1 gate run on cycle-nav(k=12): FAILED at scale; pipeline efficiency root-cause fixes

- **Change:** (1) Provisioned the `rtgpu` CUDA conda env on dolphinfs
  (`torch 2.5.1+cu121`, cuda 12.1, numpy) — deliberately PINNED 2.5.1+cu121 after
  a bare `torch` resolved to 2.10.0+cu128 (driver-mismatch risk vs the cuda12.2
  image). (2) Submitted a **Stage-1-only** HOPE job (added `RT_STAGE1_ONLY`
  launcher knob + `hope/rt_gpu_stage1.hope`) so the verdict is read by a human
  before anything reaches Stage 2. run_id 52666408 / app psx4wjbxro4a6ig1 on one
  A100-80GB, SUCCEEDED. (3) Made three pipeline root-cause fixes (NOT a patch),
  effective next submission:
    - **Fused attention**: replaced manual `matmul+masked_fill+softmax` `_sdpa`
      with `F.scaled_dot_product_attention` (FlashAttention/mem-efficient). The
      `causal_offset=0,Tq==Tk` local path uses `is_causal=True` (no mask
      materialized); the strictly-prior recurrent path builds an additive mask and
      zeroes the fully-masked first row. Verified **bit-exact** vs the old formula
      (max diff ~1e-16) for both offsets and equal/unequal Tq/Tk.
    - **On-device data generation**: `rt/regular.py` now builds UNSEEDED (training)
      batches directly on the GPU (no per-step CPU randint/cumsum + CPU→GPU copy,
      the dominant overhead at these tiny model sizes); seeded (eval) batches stay
      CPU-deterministic.
    - **Throughput**: TF32 on (`setup_cuda_perf`), optional `torch.compile`
      (`--compile`/`RT_COMPILE=1`), GPU defaults raised (width 768, 12 heads,
      bs 512, eval_bs 1024). Suite still 28/28; smoke validated under `rtgpu`.

- **Why:** Cycle-nav@width96/CPU couldn't reward depth (last 4 entries). The
  agreed escape hatch was: prove the depth control at GPU scale before spending
  on the recurrence matrix. Also, the first GPU run was visibly GPU-starved
  (~75 ms/step for a 19M model on an A100), so the pipeline needed a real fix
  before any throughput-sensitive Stage-2-scale run — done now.

- **Result / status: Stage-1 depth-control gate FAILED at GPU scale.** Cycle-nav
  k=12, width 512, mixed-length train {64,96,128,192,256}, OOD eval len 512,
  20k steps/depth, horizon = first pos with acc<0.70:
    - L6   horizon=**154**  ood_acc=0.461  18.9M  (1512s)
    - L12  horizon= 102     ood_acc=0.388  37.8M  (2976s)
    - L18  horizon= 107     ood_acc=0.398  56.6M  (4442s)
  gain=**−47** (need ≥+2), monotonic=False → **PASSED=False**. Shallowest model
  generalizes BEST; depth is neutral-to-harmful. This is the SAME direction as
  every CPU run (fixed 16→7, mixed 31→28), now reproduced at ~100× scale → it is a
  **scale-robust property of cycle-nav, not a small-model artifact.** Since
  recurrence's value proposition is "cheap added depth," a task where real depth
  doesn't help cannot demonstrate a recurrence benefit. The gate correctly BLOCKED
  Stage 2 and saved the A100 cost of the 4-variant matrix — exactly its purpose.
  (Nuance: L12<L18 non-monotonicity hints the deep models are partly
  optimization-limited at 20k steps, but even the best deep horizon (107) ≪ L6
  (154), so the verdict is unaffected.)
  **Submission gotcha logged:** first submit was REJECTED (state=UNSUBMITTED) for
  copying FDP's `worker.memory=400000` (their 64-vcore CPU node); the 1-GPU
  worker caps ~237 GB. Dropped both `.hope` to 200000 → accepted.

- **Decision / next steps:** Per plan, do NOT run Stage 2 on cycle-nav. Pivot the
  gate to a task where depth is KNOWN to help OOD: **real-LM next-token, metric =
  OOD bits-per-byte at eval lengths > train length.** Build a byte-level LM task
  + bpb metric, wire it into the driver as a selectable task, run Stage-1-only at
  GPU scale, and let the gate decide before any matrix spend. If depth lowers OOD
  bpb monotonically there, cycle-nav was simply the wrong task and the recurrence
  matrix becomes meaningful; if even real-LM depth fails the gate at reachable
  scale, fall back to writing up the decoupled-RoPE copy result (entry 1) as the
  standalone contribution.



### 2026-06-23 — Real-LM byte OOD-bpb depth gate: PASSED → cycle-nav was the wrong task, recurrence matrix is now legitimate

- **Change:** Built the real-LM gate task and ran it. New `rt/lm.py`: byte-level
  next-token LM, corpus = concatenated `.py` source of the rtgpu env's
  site-packages (~86MB real text on the mount, no external dataset dep),
  held-out contiguous eval tail, contiguous-window sampling (on-device for
  training), **OOD bits-per-byte** metric (CE/ln2). Generalized `gpu_experiment.py`
  to be metric-direction-aware: each `train_one` returns `metric` + `metric_better`
  ∈ {higher,lower}; the gate normalizes the sign so cycle (horizon, higher-better)
  and lm (bpb, lower-better) share one PASS/FAIL path. Added `--task lm`, corpus
  knobs, float `--depth_margin` + `--depth_slack`; `tests/test_lm.py` (4 tests),
  suite 32/32. New `hope/rt_lm_stage1.hope` (Stage-1-only, task=lm).
  Two bugs caught + fixed in submission loop: (a) `torch.compile` crashed the run
  — the cuda12.2 image's Triton/Inductor can't gcc-build its CUDA helper (no dev
  headers); made compile non-fatal via `torch._dynamo.config.suppress_errors=True`
  AND defaulted `RT_COMPILE=0` (TF32+on-device-data+fused-SDPA already carry the
  speedup); (b) a function-local `import torch._dynamo` shadowed module `torch`
  (UnboundLocalError on `manual_seed`) — hoisted to module scope. Also stripped
  private `_`-prefixed attrs from serialized args (cached corpus tensors broke
  JSON).

- **Why:** Cycle-nav failed the depth gate at GPU scale (prev entry) — depth HURT
  OOD there. Per the agreed plan, pivot to a task where depth is KNOWN to help
  OOD. Real-text next-byte bpb at eval-length > train-length is the canonical such
  task. The gate must pass here before the recurrence matrix means anything.

- **Result / status: depth gate PASSED on real-LM.** run_id 52681868 /
  psx50v6xro4a6ig1, A100, SUCCEEDED. cycle k=N/A, width 512, mixed-length train
  {128,192,256,384,512}, **OOD eval len 1024**, 8000 steps/depth:
    - L6   ood_bpb=**1.0962**  19.1M  (465s)
    - L12  ood_bpb= 1.0338     38.0M  (905s)
    - L18  ood_bpb=**1.0144**  56.9M  (1348s)
  monotonic ↓, gain=**0.082 bpb** (need ≥0.05) → **PASSED**. DECISIVE CONTRAST with
  cycle-nav on the identical harness/scale/OOD protocol: deeper = WORSE there
  (horizon 154→102→107), deeper = BETTER here (bpb 1.096→1.034→1.014). Proves
  (a) the harness is sound — the cycle-nav failure was a real task property, not a
  bug; (b) we finally have a depth-rewarding testbed, the necessary precondition
  for the recurrence-vs-depth question. Pipeline fixes confirmed: ~3× faster/depth
  than the cycle run (L18 22min vs 74min); compile-fallback held; a mid-run node
  preemption (19:03 attempt bounced ~13min in, relaunched 19:16 on a fresh A100,
  UUID changed) recovered cleanly despite AFO `max.retry=0` — so the worker-level
  relaunch writes a NEW timestamped out dir; read the latest, not the first.

- **Next steps:** The gate is GREEN, so the **Stage-2 recurrence matrix on task=lm
  is now a legitimate experiment.** Run the full driver (no `--stage1_only`) with
  `--task lm` at the matrix depth (L12, where depth clearly helps): 4 variants
  {baseline, rt_rope, nope_recurrent, lrt_gated} × rounds {1,2,4} × {W=0,W=R},
  matched-compute (steps ∝ 1/(1+S·R)), headline metric = OOD bpb at len 1024.
  Predictions to test: rt_rope ≥ baseline bpb (RoPE conflict resurfaces on the
  persistent key), nope_recurrent ≤ baseline (decoupling helps), lrt_gated ≤
  baseline (gate may still under-open — watch openness). Submit a Stage-1+2 .hope
  (reuse rt_gpu.hope with task=lm + matrix knobs); the gate will re-pass and flow
  into Stage 2 automatically. Then the exact-tiling RT vs interleaved-approx gap.



### 2026-06-23 — Stage-2 matrix run 1: gate re-passed + rt_rope control captured, then OOM → incremental-backward fix

- **Change:** Submitted the full Stage-1+2 LM matrix (`hope/rt_lm_matrix.hope`,
  run_id 52689732). It re-passed the depth gate (bpb 1.094→1.038→1.019, gain
  0.075) and produced the FIRST two Stage-2 cells before crashing:
    - baseline L12      ood_bpb = 1.0365
    - rt_rope R1/W0     ood_bpb = **1.1439**  (WORSE than baseline → RoPE conflict
      on the persistent key CONFIRMED at GPU scale, as predicted)
    - → `torch.OutOfMemoryError` on the next cell (rt_rope R2).
  Root cause (NOT preemption — a real OOM): `interleaved_step` accumulated all
  `1+S·R` forward graphs before a single backward, so activation memory grew
  linearly in R and the R2/R4 cells blew the 80GB A100; compounded by
  eval_bs=1024 @ eval_len=1024. **Root-cause fix (not a patch):** added an
  incremental-backward path to `interleaved_step(do_backward=True, use_amp=...)`
  — independent (detached-buffer, W=0) round graphs are backwarded and FREED
  per-term so activation memory is O(1) in R; windowed (W>0) rounds form one BPTT
  graph backwarded once (O(W)). New `tests/test_incremental_backward.py` proves
  the accumulated grads are IDENTICAL to a single backward on the legacy
  weighted-mean across R/W ∈ {(1,0),(2,0),(4,0),(2,2),(3,1)} (atol 1e-5). Also:
  eval now runs under bf16 autocast; matrix `.hope` lowered to bs=48/eval_bs=128.
  Suite 38/38.

- **Why:** The matrix is the actual test of the thesis, but it must (a) not OOM on
  high-R cells and (b) keep gradients exact so the bpb numbers are trustworthy.
  Incremental backward gives both — memory bounded, gradients provably unchanged.

- **Result / status:** Partial but ENCOURAGING signal already in hand —
  **rt_rope (1.144) > baseline (1.037) bpb**, i.e. the broken RoPE control hurts
  real-LM length-gen exactly as the project's core hypothesis predicts. But the
  run died BEFORE the `nope_recurrent`/`lrt_gated` fix cells, so the key
  comparison is still pending. Resubmitting the memory-fixed matrix next.
  Note: with bs=48 the matched-compute step counts shift (rt_rope R1 ran 2667
  steps here — i.e. base_forwards/(1+S·R) with base_forwards = RT_STEPS), so the
  baseline vs variant compute matching holds within Stage 2.

- **Next steps:** Resubmit `rt_lm_matrix.hope` (memory-fixed). Expect full table:
  baseline / rt_rope / nope_recurrent / lrt_gated × R{1,2,4} × {W0,WR}, headline
  OOD bpb@1024. Watch: does nope_recurrent ≤ baseline (decoupling helps), does
  lrt_gated open its gate, and does rt_rope stay worst. Then exact-tiling RT vs
  interleaved-approx.


### 2026-06-24 — Full LM recurrence matrix: ALL recurrent variants WORSE than baseline (matched-compute); equal-steps confound check next

- **Change:** Memory-fixed matrix completed (run_id 52707537 / psx56y5xro4a6ig1,
  A100, SUCCEEDED, ~3h20m). Gate re-passed (bpb 1.110→1.049→1.030, gain 0.080).
  Full Stage-2 table at L12, task=lm, **OOD bpb @ len 1024, matched-compute
  (steps = 8000/(1+S·R), S=2)**, lower=better:
    - baseline        R1/W0  steps8000  bpb=**1.0491**   ← BEST
    - lrt_gated       R1/W0  steps2667  bpb= 1.1475
    - rt_rope         R1/W0  steps2667  bpb= 1.1815
    - nope_recurrent  R1/W0  steps2667  bpb= 1.1977
    - lrt_gated       R2/W2  steps1600  bpb= 1.2329
    - rt_rope         R2/W2  steps1600  bpb= 1.2382
    - lrt_gated       R2/W0  steps1600  bpb= 1.2419
    - nope_recurrent  R2/W2  steps1600  bpb= 1.2673
    - rt_rope         R2/W0  steps1600  bpb= 1.2985
    - nope_recurrent  R2/W0  steps1600  bpb= 1.4691   ← WORST

- **Why:** This is the decisive test of the whole thesis on a depth-rewarding task
  (gate-validated). The matrix matches TOTAL FORWARDS across cells (recurrent cells
  cost 1+S·R forwards/step so they run fewer steps).

- **Result / status: core hypothesis NOT SUPPORTED at matched compute.** Every
  recurrent variant is WORSE than the plain baseline (1.049). Reads:
  1. **nope_recurrent (the proposed fix) does NOT beat baseline** — it is the
     worst R1 variant (1.198) and R2 collapses (1.469). The decoupling that helped
     on the copy toy does NOT translate to an LM length-gen win here.
  2. **lrt_gated is the best recurrent variant (1.148 @ R1)** — the gate correctly
     damps the harmful channel toward baseline, but "closest to baseline" = the
     ceiling of the recurrence here is "get out of the way," not help.
  3. **More rounds hurt across the board** (every R2 > its R1), and **BPTT helps
     within R2** (W2 < W0 for every variant) — internally consistent, machinery is
     working; the channel just isn't useful on this task.
  4. **Negative control HOLDS:** rt_rope badly > baseline and compounds with rounds
     (1.18→1.30) — the RoPE conflict on the persistent key is real and confirmed at
     GPU scale. That part of the thesis stands.
  **CONFOUND (why this is not yet final):** matched-compute means the recurrent
  cells ran 3× FEWER steps (2667/1600 vs 8000). I cannot cleanly separate
  "recurrence hurts" from "undertrained at matched compute." Evidence it's NOT
  purely undertraining: the gap WIDENS with R (which costs more), and lrt_gated→
  baseline is the ceiling. But the user (rightly) won't accept a negative that's
  confounded by undertraining.

- **Next steps:** EQUAL-STEPS confound check (user-approved): rerun baseline vs
  nope_recurrent at R1 with the SAME 8000 steps (not matched compute) — give the
  recurrent variant equal optimisation, not equal forwards. If nope_recurrent
  still loses at 8000 steps, the negative is airtight → write up the diagnostic
  contribution (RoPE-conflict confirmed + decoupling necessary-but-not-sufficient
  + naive interleaved recurrence hurts). If it CLOSES the gap or wins, the
  matched-compute table was undertraining-confounded and the matrix must be
  re-costed by equal-steps (or wall-clock). Added `--equal_steps` driver knob +
  `hope/rt_lm_equalsteps.hope` (baseline & nope_recurrent R1 only, 8000 steps each).


### 2026-06-24 — EQUAL-STEPS confound check: nope_recurrent BEATS baseline → matched-compute negative was undertraining

- **Change:** Added `--equal_steps` driver mode (+ `RT_EQUAL_STEPS` launcher knob,
  `hope/rt_lm_equalsteps.hope`): Stage-1 gate, then a 2-cell Stage-2 training
  baseline vs nope_recurrent R1 at the SAME optimizer steps (NOT matched
  forwards). Ran it (run_id 52744969 / psx5at2xro4a6ig1, A100, SUCCEEDED).

- **Why:** The matched-compute matrix (prev entry) had every recurrent variant
  worse than baseline, but the recurrent cells ran 3× FEWER steps (2667/1600 vs
  8000) — a real undertraining confound the user (rightly) refused to accept as a
  negative. Equal steps gives the recurrent variant equal optimisation.

- **Result / status: confound CONFIRMED — the negative was undertraining; nope_recurrent WINS at equal steps.**
  Gate re-passed (bpb 1.108→1.050→1.028, gain 0.080). Equal-steps cells, L12,
  OOD bpb @ len 1024, both 8000 steps:
    - baseline        R1/W0  8000 steps  ood_bpb=1.0488  (696s)
    - nope_recurrent  R1/W0  8000 steps  ood_bpb=**1.0417**  (2729s)  → −0.0071 BETTER
  vs the matched-compute matrix where nope_recurrent R1 (2667 steps) was 1.1977.
  So the entire matched-compute deficit was the 3× step shortfall; at equal
  optimisation nope_recurrent FLIPS to beat baseline. Consistent with the copy
  result (entry 1: nope_recurrent < baseline). Combined story now SUPPORTS the
  thesis: rt_rope (broken control) worse than baseline + compounds with rounds
  (RoPE conflict real); nope_recurrent (the NoPE-decoupling fix) better than
  baseline at equal steps.
  **Honest caveats (not buried):** (1) margin is SMALL (−0.0071 bpb) and
  SINGLE-SEED — needs 2–3 seeds for an error bar before calling it robust; (2)
  nope_recurrent cost ~4× wall-clock for equal steps — it wins PER STEP, not PER
  FLOP (matched-compute is exactly where it loses), so "cheap added depth" needs
  that asterisk; (3) R1 only — R2-at-equal-steps untested.

- **Next steps:** (1) repeat the 2 equal-steps cells over seeds {1,2,3} for an
  error bar on −0.0071 (cheap, ~1h each via rt_lm_equalsteps.hope with RT seed
  override — note: driver currently hardcodes args.seed=0 path; add a seed knob).
  (2) nope_recurrent R2 at equal steps (does more recurrence help when fairly
  trained?). (3) lrt_gated at equal steps + gate-openness readout. (4) Then write
  up: RoPE-conflict diagnosis + NoPE-decoupling fix + equal-steps OOD-bpb win
  (with the per-FLOP-cost caveat). Exact-tiling RT vs interleaved-approx remains
  the last mechanism comparison.


### 2026-06-24 — Authored REPORT.md: full self-contained reproducibility report

- **Change:** Wrote `REPORT.md` (741 lines) — a third-party-reproducible technical
  report consolidating the entire project: hypothesis + RoPE-conflict mechanism,
  env provisioning (tofu CPU / rtgpu cu121), full `config.py` listing + the
  load-bearing model/interleaved/lm code, the 4 variants, the depth-control gate,
  the 38-test suite map, and the COMPLETE chronological run record with verbatim
  driver.log excerpts and every numeric table (copy sweep, cycle-nav gate FAIL,
  byte-LM gate PASS, full matched-compute matrix, equal-steps win). Includes the
  honest caveats (single-seed −0.0071 bpb; per-step not per-FLOP, ~4× wall-clock;
  R1 only), run-dir index, and exact reproduce-the-decisive-result commands.
- **Why:** User requested a highly detailed self-contained report where every item
  is reproducible by a third party.
- **Result / status:** Done. Numbers cross-checked against rt_runs/*/ JSON; suite
  still 38/38. No code changed.


### 2026-06-24 — Added REPORT.zh.md (Chinese translation of REPORT.md)

- **Change:** Wrote `REPORT.zh.md` (682 lines) — a faithful Chinese translation of
  `REPORT.md`, identical structure (§0–§10), all code blocks / configs / commands
  / numeric tables preserved verbatim (only prose translated). Cross-checked
  section headers and key numbers (1.0417/1.0488/154/1.1815/4.44e-16 all present).
- **Why:** User requested a Chinese version of the report.
- **Result / status:** Done. Two parallel reports now exist: REPORT.md (EN),
  REPORT.zh.md (ZH). No code changed.
