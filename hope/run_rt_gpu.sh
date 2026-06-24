#!/usr/bin/env bash
# Container entry point for the decoupled-RoPE persistent-KV Recurrent
# Transformer GPU experiment.
#
# Runs gpu_experiment.py, which enforces the Stage-1 DEPTH-CONTROL GATE before
# the Stage-2 recurrence matrix (see gpu_experiment.py + JOURNAL.md). The gate
# is the whole reason this job exists: never test recurrence on a task/scale
# where plain depth does not already help OOD.
#
# Mirrors FDP/hope/op2_train.sh: conda env on dolphinfs, sympy-.pth workaround,
# local-disk outputs copied to dolphinfs at the end.
set -uo pipefail

RT_ROOT="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/recurrent_transformer"
DBG="$RT_ROOT/hope/run_rt_gpu.log"
DBG_DIR="$(dirname "$DBG")"

log() {
    local msg="[$(date '+%H:%M:%S')] $*"
    echo "$msg"
    if [ -d "$DBG_DIR" ]; then echo "$msg" >> "$DBG" 2>/dev/null || true; fi
}

log "=========================================="
log "Recurrent Transformer — GPU experiment"
log "  date : $(date)"
log "  host : $(hostname)"
log "  gpus : $(nvidia-smi -L 2>/dev/null | wc -l)"
log "=========================================="
nvidia-smi -L 2>/dev/null | while IFS= read -r l; do log "    $l"; done

# ── Conda env on dolphinfs ───────────────────────────────────────────
# MUST be a CUDA-enabled torch env. The CPU `tofu` env used for local dev is
# NOT acceptable here (torch+cpu has no CUDA). Provision a CUDA torch env on
# dolphinfs and point RT_CONDA_BIN at it (env var override below). Default
# guesses an `rtgpu` env next to `tofu`; fail loudly if it has no CUDA torch.
RT_CONDA_BIN="${RT_CONDA_BIN:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/miniforge3/envs/rtgpu/bin}"
if [ ! -x "$RT_CONDA_BIN/python3" ]; then
    log "FATAL: conda env not found at $RT_CONDA_BIN"
    log "       Provision a CUDA torch env and set RT_CONDA_BIN, e.g.:"
    log "       conda create -n rtgpu python=3.12 && \\"
    log "       PIP_REQUIRE_VIRTUALENV=false .../rtgpu/bin/pip install torch --index-url https://download.pytorch.org/whl/cu121"
    exit 5
fi
export PATH="$RT_CONDA_BIN:$PATH"
export PIP_REQUIRE_VIRTUALENV=false
# Long multi-cell run fragments the allocator; expandable_segments lets PyTorch
# return fragmented blocks instead of OOMing with GBs "reserved but unallocated".
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Dev conda env has SWE-bench editable .pth hooks (Py2-era sympy) that break
# torch import (`from collections import Mapping`). Same workaround as FDP:
# skip user-site, prepend a clean private site-libs if present, and disable the
# bad .pth for the duration of the run.
unset PYTHONPATH
export PYTHONNOUSERSITE=1
PRIVATE_SITE="${RT_PRIVATE_SITE:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/FDP/op2_site_libs}"
if [ -d "$PRIVATE_SITE" ]; then
    export PYTHONPATH="$PRIVATE_SITE"
    log "  PYTHONPATH (private) : $PRIVATE_SITE"
fi
SYMPY_PTH="$RT_CONDA_BIN/../lib/python3.12/site-packages/__editable__.sympy-1.1.2.dev0.pth"
SYMPY_PTH_DISABLED="${SYMPY_PTH}.opdisabled"
if [ -f "$SYMPY_PTH" ]; then
    mv "$SYMPY_PTH" "$SYMPY_PTH_DISABLED" || log "WARN: could not disable sympy hook"
    trap 'if [ -f "$SYMPY_PTH_DISABLED" ]; then mv "$SYMPY_PTH_DISABLED" "$SYMPY_PTH"; fi' EXIT
fi

# The project itself must be importable (rt/ package).
export PYTHONPATH="$RT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

log "  python : $(which python3)  ($(python3 --version 2>&1))"
python3 - <<'PY' 2>&1 | while IFS= read -r l; do log "    $l"; done
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("cuda available:", torch.cuda.is_available(), "device_count:", torch.cuda.device_count())
PY

# Hard requirement: CUDA must be visible, else this GPU job is pointless.
if ! python3 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    log "FATAL: torch.cuda.is_available() is False. This env/image lacks a usable"
    log "       GPU torch. Fix RT_CONDA_BIN / docker image before resubmitting."
    exit 7
fi

cd "$RT_ROOT"

# ── Outputs: write to LOCAL disk, copy to dolphinfs at the end ───────
# (FUSE-backed dolphinfs is unreliable for many small/random writes.)
TS="$(date '+%Y%m%d_%H%M')"
LOCAL_OUT="${RT_OUT_LOCAL:-/tmp/rt_runs/$TS}"
DURABLE_OUT="${RT_OUT_DURABLE:-$RT_ROOT/rt_runs/$TS}"
mkdir -p "$LOCAL_OUT" "$DURABLE_OUT"
log "  local out   : $LOCAL_OUT"
log "  durable out : $DURABLE_OUT"

# ── Experiment knobs (env-overridable; sensible GPU-scale defaults) ──
RT_CYCLE_K=${RT_CYCLE_K:-12}
RT_TRAIN_LENS=${RT_TRAIN_LENS:-64,96,128,192,256}
RT_EVAL_LEN=${RT_EVAL_LEN:-512}
RT_WIDTH=${RT_WIDTH:-768}
RT_HEADS=${RT_HEADS:-12}
RT_BS=${RT_BS:-512}
RT_STEPS=${RT_STEPS:-20000}
RT_COMPILE=${RT_COMPILE:-1}
RT_DEPTHS=${RT_DEPTHS:-6,12,18}
RT_DEPTH_MARGIN=${RT_DEPTH_MARGIN:-2}
RT_DEPTH_SLACK=${RT_DEPTH_SLACK:-1}
RT_TASK=${RT_TASK:-cycle}
RT_LM_CORPUS_ROOT=${RT_LM_CORPUS_ROOT:-$RT_CONDA_BIN/../lib/python3.12/site-packages}
RT_LM_MAX_BYTES=${RT_LM_MAX_BYTES:-64000000}
RT_MATRIX_LAYER=${RT_MATRIX_LAYER:-12}
RT_MATRIX_ROUNDS=${RT_MATRIX_ROUNDS:-1,2,4}
RT_EXTRA_ARGS=${RT_EXTRA_ARGS:-}
# RT_STAGE1_ONLY=1 runs ONLY the depth-control gate and stops (the verdict must
# be read by a human before a full run is allowed to reach Stage 2).
if [ "${RT_STAGE1_ONLY:-0}" = "1" ]; then
    RT_EXTRA_ARGS="$RT_EXTRA_ARGS --stage1_only"
    log "  RT_STAGE1_ONLY=1 -> depth-control gate only, Stage 2 will NOT run"
fi
if [ "${RT_COMPILE:-0}" = "1" ]; then
    RT_EXTRA_ARGS="$RT_EXTRA_ARGS --compile"
    log "  RT_COMPILE=1 -> torch.compile enabled"
fi
if [ "${RT_EQUAL_STEPS:-0}" = "1" ]; then
    RT_EXTRA_ARGS="$RT_EXTRA_ARGS --equal_steps"
    log "  RT_EQUAL_STEPS=1 -> Stage 2 = equal-steps confound (baseline vs nope_recurrent R1)"
fi

log "── launching gpu_experiment.py (Stage-1 gate enforced) ──"
python3 gpu_experiment.py \
    --task "$RT_TASK" \
    --cycle_k "$RT_CYCLE_K" \
    --lm_corpus_root "$RT_LM_CORPUS_ROOT" \
    --lm_max_bytes "$RT_LM_MAX_BYTES" \
    --depth_slack "$RT_DEPTH_SLACK" \
    --train_lens "$RT_TRAIN_LENS" \
    --eval_len "$RT_EVAL_LEN" \
    --n_embd "$RT_WIDTH" \
    --n_head "$RT_HEADS" \
    --bs "$RT_BS" \
    --eval_bs "${RT_EVAL_BS:-1024}" \
    --steps "$RT_STEPS" \
    --depths "$RT_DEPTHS" \
    --depth_margin "$RT_DEPTH_MARGIN" \
    --matrix_layer "$RT_MATRIX_LAYER" \
    --matrix_rounds "$RT_MATRIX_ROUNDS" \
    --amp \
    --out_dir "$LOCAL_OUT" \
    $RT_EXTRA_ARGS 2>&1 | tee -a "$LOCAL_OUT/stdout.log"
RC=${PIPESTATUS[0]}
log "── gpu_experiment.py rc=$RC ──"

# ── Copy results to dolphinfs (sequential cp over FUSE is reliable) ──
log "── copying outputs to dolphinfs ──"
cp -r "$LOCAL_OUT"/. "$DURABLE_OUT"/ 2>&1 | while IFS= read -r l; do log "    $l"; done || \
    log "WARN: copy to durable out failed"
log "  durable results: $DURABLE_OUT"

log "── done. overall rc=$RC ──"
exit $RC
