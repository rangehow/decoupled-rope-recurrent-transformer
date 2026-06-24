# Decoupled-RoPE Persistent-KV Recurrent Transformer

Diagnosing the **RoPE–persistent-KV conflict** in recurrent Transformers
(RT / LRT) and fixing it with a **NoPE-decoupled recurrent channel**, trained
with LRT-style interleaved parallel training and validated by a **depth-control
gate** on real-LM out-of-distribution (OOD) bits-per-byte.

## The idea in one paragraph

RoPE rotates Q/K but not V. A *persistent* key projected from a layer **output**
`o_j` is a content-mixture of many source positions; applying a single rotation
`R(j)` to that mixture stamps multi-source content with one phase, so a future
query reads it at the wrong relative angle — `R(j)·Σ aₖVₖ ≠ Σ aₖ·R(k)Vₖ`. This
is why prior persistent-KV work (RT, LRT) leaned on ALiBi and RoPE underperformed.
**Fix:** carry the recurrent (persistent) Q/K in a dedicated **NoPE sub-block that
is never rotated**, while a parallel **local** path keeps full RoPE (cf.
DeepSeek-V2 MLA's decoupled key).

## Four variants (`rt/config.py` → `VARIANTS`)

| variant | recurrent channel | persistent-key positional coding |
|---|---|---|
| `baseline` | off | — (vanilla RoPE Transformer) |
| `rt_rope` | on | **RoPE by absolute position** (the broken control) |
| `nope_recurrent` | on | **NoPE / never rotated** (the fix) |
| `lrt_gated` | on + per-head sigmoid gate | NoPE, gated (closed at init) |

## Headline result (single A100-80GB, byte-LM, OOD bpb @ len 1024, lower=better)

- **RoPE conflict confirmed:** `rt_rope` 1.18 bpb ≫ `baseline` 1.05, and it
  *compounds* with recurrence rounds (R1→R4: 1.17→1.71).
- **The fix works, at equal steps:** `nope_recurrent` **1.0417** < `baseline`
  **1.0488** bpb.
- **Caveats (honest):** single seed; the win is **per optimizer step, not per
  FLOP** (~4× wall-clock); R=1 only. At *matched compute* (recurrent cells run
  ~3× fewer steps) every recurrent variant loses — that negative was an
  undertraining artifact, which the equal-steps run settles.

## Methodology: the depth-control gate

Never test recurrence on a task/scale where a **plain** Transformer's OOD metric
doesn't already improve with depth. `gpu_experiment.py` Stage 1 trains plain
baselines at depths {6,12,18} and only proceeds to the recurrence matrix if the
deepest beats the shallowest by a margin. Cycle-navigation **failed** the gate
(depth hurts OOD there); byte-LM **passed** (depth helps) — so the recurrence
comparison is only run where it is meaningful.

## Layout

```
rt/            model, config, interleaved trainer, tasks (copy / regular / byte-LM)
gpu_experiment.py   staged driver: depth gate -> recurrence matrix / equal-steps
train.py / eval_lengthgen.py   CPU entrypoints
tests/         38 pytest tests (incl. bit-exact SDPA & gradient-identical incremental backward)
hope/          HOPE cluster configs + launcher
rt_runs/       per-run artifacts (driver.log + JSON verdicts) backing every number in the report
REPORT.md / REPORT.zh.md   full self-contained reproducibility report (EN / 中文)
JOURNAL.md     chronological dev log
```

## Reproduce

```bash
# CPU dev env (tests + sanity runs)
python -m pytest tests/ -q          # 38 passed

# the decisive GPU result: see REPORT.md §9.3 (HOPE: hope/rt_lm_equalsteps.hope)
```

See **`REPORT.md`** (or **`REPORT.zh.md`**) for the complete method, every config,
every run, and all numbers — written to be reproducible by a third party.

> Research scaffold; results are at small scale (width 512, 12 layers, 64 MB byte
> corpus, one A100). Not a production library.
