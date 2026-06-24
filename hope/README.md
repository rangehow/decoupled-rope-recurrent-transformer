# GPU experiment scaffold (HOPE)

Runs the decoupled-RoPE persistent-KV Recurrent Transformer at GPU scale. The
driver `../gpu_experiment.py` enforces a **two-stage** protocol:

1. **Stage 1 — depth control (MANDATORY GATE).** Train plain `baseline`
   transformers at increasing depth (`RT_DEPTHS`, default `6,12,18`) with
   mixed-length training and OOD eval; measure each one's per-position depth
   horizon. The gate **passes only if the horizon increases with depth** by
   `>= RT_DEPTH_MARGIN` positions (and is non-decreasing). If it fails, the
   driver writes the verdict and **refuses to run Stage 2**.

   This exists because of a concrete mistake (see `../JOURNAL.md`, 2026-06-23):
   we built the multi-round/BPTT recurrence lever and tested it on cycle-nav at
   width-96/CPU *before* checking that plain depth helps there — and it did not
   (horizon shrank with layers under both fixed and mixed-length training), so
   the recurrence comparison was uninterpretable. **Never test recurrence on a
   task/scale where depth itself doesn't help OOD.** The gate makes that
   impossible to skip by accident.

2. **Stage 2 — recurrence matrix.** Only runs if Stage 1 passes (or
   `--force_stage2`, which records the override). 4 variants × `RT_MATRIX_ROUNDS`
   × {W=0, W=R}, matched-compute (steps ∝ 1/(1+S·R)). Headline metric =
   per-position OOD horizon.

## Files
- `rt_gpu.hope` — HOPE job config (mirrors `FDP/hope/op2_train.hope`).
- `run_rt_gpu.sh` — container launcher (mirrors `FDP/hope/op2_train.sh`).
- `../gpu_experiment.py` — the staged driver.

## Prerequisite: a CUDA torch env on dolphinfs
The local dev env (`miniforge3/envs/tofu`) is **CPU-only torch** and will be
rejected by the launcher's `torch.cuda.is_available()` check. Provision a CUDA
env once and point `RT_CONDA_BIN` at it:

```bash
CB=/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/miniforge3
"$CB/bin/conda" create -y -n rtgpu python=3.12
PIP_REQUIRE_VIRTUALENV=false "$CB/envs/rtgpu/bin/pip" install \
    torch --index-url https://download.pytorch.org/whl/cu121
# (cu121 matches the cuda12.2 docker image in rt_gpu.hope)
```
The image's bundled CUDA must match the torch wheel's CUDA major (12.x). If the
chosen image differs, change `afo.docker.image.name` in `rt_gpu.hope`.

## Submit
Two ways:

- **MCP `hope_submit_job`** (preferred; no CLI):
  - `workdir = .../recurrent_transformer/hope`, `usergroup = hadoop-aipnlp`,
    `conf_name = rt_gpu.hope`.
  - Pass `include=['run_rt_gpu.sh', 'rt_gpu.hope']` — the `rt/` package and
    `gpu_experiment.py` are read from the dolphinfs mount inside the container
    (shared storage), so they do NOT need to be in the tarball.
- **`hope run`** from this dir against `rt_gpu.hope`.

## Smoke test the pipeline locally first (CPU, no GPU)
```bash
PYTHONPATH=.. python ../gpu_experiment.py --smoke --out_dir /tmp/rt_smoke
```
Validates Stage 1 → gate → Stage 2 → JSON artifacts end-to-end in ~10s. To see
the gate BLOCK Stage 2: add `--depth_margin 99`. To override a failed gate:
add `--force_stage2`.

## Tuning knobs (env vars in `rt_gpu.hope`, read by `run_rt_gpu.sh`)
| var | default | meaning |
|---|---|---|
| `RT_CONDA_BIN` | …/envs/rtgpu/bin | CUDA torch env (MUST set up first) |
| `RT_CYCLE_K` | 12 | cycle length (harder task than CPU's k=5) |
| `RT_TRAIN_LENS` | 64,96,128,192,256 | mixed training lengths |
| `RT_EVAL_LEN` | 512 | OOD eval length |
| `RT_WIDTH` / `RT_HEADS` | 512 / 8 | model width |
| `RT_STEPS` | 20000 | baseline steps (recurrent scaled by 1/(1+S·R)) |
| `RT_DEPTHS` | 6,12,18 | Stage-1 depth ladder |
| `RT_DEPTH_MARGIN` | 2 | min horizon gain to pass the gate |
| `RT_MATRIX_LAYER` | 12 | depth for the Stage-2 matrix |
| `RT_MATRIX_ROUNDS` | 1,2,4 | recurrence rounds R to sweep |

## Outputs
Written to local container disk first, copied to
`rt_runs/<timestamp>/` on dolphinfs at the end (FUSE is unreliable for many
small writes — same lesson as FDP/v8). Key files: `stage1_depth_control.json`,
`stage2_recurrence_matrix.json`, `results.json`, `driver.log`.
