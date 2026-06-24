"""GPU experiment driver for the decoupled-RoPE persistent-KV Recurrent Transformer.

Two stages, run in order. STAGE 1 IS A HARD GATE.

  Stage 1 — DEPTH CONTROL (mandatory).
    Train PLAIN baseline transformers at increasing depth on the chosen task
    (mixed-length training, OOD eval) and measure the per-position depth horizon
    of each. The recurrence hypothesis ("cheap added depth helps length-gen")
    is only testable on a task where REAL depth helps length-gen. So we require
    the horizon to INCREASE with depth by >= --depth_margin positions. If it does
    not, the driver writes the verdict and EXITS WITHOUT running Stage 2.

    This codifies the lesson from the CPU runs (JOURNAL 2026-06-23): we built the
    multi-round/BPTT recurrence lever before proving depth helps, and depth did
    NOT help cycle-nav at width-96/CPU under fixed OR mixed-length training, so
    the recurrence result was uninterpretable. Never again: prove the control,
    then test the method.

  Stage 2 — RECURRENCE MATRIX (only if Stage 1 passes, or --force_stage2).
    4 variants x {n_rounds} x {bptt_window}, matched-compute (steps scaled by
    1/(1+S*R) so total forwards are equal). Headline metric = per-position OOD
    horizon; also report OOD mean accuracy.

Self-contained on the cycle-navigation state-tracking task (configurable cycle k
and scale). Swap in a real-LM OOD-bpb task later by adding a sampler + metric;
the staging/gate logic is task-agnostic.

Run via hope/run_rt_gpu.sh inside a CUDA-torch container. Locally you can smoke
it on CPU with --smoke.
"""

import argparse
import json
import os
import random
import time

import torch
import torch._dynamo

from rt import GPTConfig, GPT, interleaved_step
from rt.interleaved import recurrent_eval_logits
from rt.regular import make_task, per_position_accuracy
from rt.lm import build_byte_corpus, lm_batch, bits_per_byte, VOCAB as LM_VOCAB


def horizon(curve, thresh):
    return next((i for i, a in enumerate(curve) if a < thresh), len(curve))


def device_str():
    return "cuda" if torch.cuda.is_available() else "cpu"


def setup_cuda_perf():
    """Free A100 throughput: allow TF32 for matmul/cuDNN. The tiny synthetic
    models here are launch/compute-bound, so TF32 + on-device data + fused SDPA
    are the levers that actually move utilization."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def _get_lm_corpus(args, device):
    """Load & cache the byte corpus once per process (shared across depths)."""
    if not hasattr(args, "_lm_cache"):
        train, ev = build_byte_corpus(args.lm_corpus_root, device,
                                      max_bytes=args.lm_max_bytes)
        args._lm_cache = (train, ev)
    return args._lm_cache


def _train_batch(args, device, sampler, lm_train, train_lens):
    """One mixed-length training batch for the active task."""
    L = random.choice(train_lens)
    if args.task == "lm":
        return lm_batch(lm_train, args.bs, L, device, seed=None)
    return sampler(args.bs, L, device, seed=None)


def train_one(variant, n_layer, args, device, R=1, W=0, fw=1.0, steps=None):
    """Train one model (mixed-length) and return its OOD metric.

    metric_name/metric give the gate's gated quantity, with `metric_better`
    indicating direction:
      - cycle : metric = per-position horizon (HIGHER is better)
      - lm    : metric = OOD bits-per-byte    (LOWER is better)
    """
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    train_lens = [int(x) for x in args.train_lens.split(",")]
    max_train = max(train_lens)
    rotary = max(args.eval_len, max_train) + 8

    sampler = None
    lm_train = lm_eval = None
    if args.task == "lm":
        vocab = LM_VOCAB
        lm_train, lm_eval = _get_lm_corpus(args, device)
    else:
        sampler, vocab = make_task("cycle", k=args.cycle_k)

    cfg = GPTConfig(
        vocab_size=vocab, sequence_len=max_train, n_layer=n_layer,
        n_head=args.n_head, n_embd=args.n_embd, variant=variant,
        n_rounds=R, bptt_window=W, final_loss_weight=fw, rotary_seq_len=rotary,
    )
    model = GPT(cfg).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    if args.compile and device == "cuda":
        # compile is an OPTIMIZATION, never a correctness requirement. The cuda12.2
        # container's Inductor/Triton path can fail to gcc-build its CUDA helper
        # (missing dev headers / libcuda link path); suppress_errors makes dynamo
        # fall back to eager per-graph instead of crashing the whole run.
        torch._dynamo.config.suppress_errors = True
        model = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=args.weight_decay)

    if steps is None:
        steps = args.steps
    use_amp = (device == "cuda" and args.amp)

    model.train()
    t0 = time.time()
    for step in range(steps):
        idx, tgt = _train_batch(args, device, sampler, lm_train, train_lens)
        opt.zero_grad(set_to_none=True)
        # incremental backward: bounds activation memory to O(1) in n_rounds for
        # the W=0 case (forward graphs are independent and freed per-term), so the
        # R2/R4 matrix cells don't OOM. Returns a detached scalar.
        interleaved_step(model, idx, tgt, do_backward=True, use_amp=use_amp)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    rec_logits = recurrent_eval_logits if cfg.recurrent_on else None
    out = {
        "variant": variant, "n_layer": n_layer, "R": R, "W": W, "fw": fw,
        "steps": steps, "params": nparams, "wall_s": round(time.time() - t0, 1),
    }
    if args.task == "lm":
        bpb = bits_per_byte(model, lm_eval, args.eval_len, device,
                            batch_size=args.eval_bs, n_batches=args.lm_eval_batches,
                            seed=args.seed + 1, recurrent_logits=rec_logits)
        out.update(metric_name="ood_bpb", metric=bpb, metric_better="lower",
                   ood_bpb=bpb)
    else:
        curve = per_position_accuracy(model, sampler, args.eval_len, device,
                                      batch_size=args.eval_bs, seed=args.seed + 1)
        h = horizon(curve, args.horizon_thresh)
        out.update(metric_name="horizon", metric=h, metric_better="higher",
                   horizon=h, ood_mean_acc=sum(curve) / len(curve), curve=curve)
    # free this cell's model/optimizer before the next matrix cell so memory and
    # allocator fragmentation don't accumulate across the 16-cell sweep.
    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


def _fmt_metric(r):
    if r["metric_name"] == "ood_bpb":
        return f"ood_bpb={r['metric']:.4f}"
    return f"horizon={r['metric']:3.0f} ood_acc={r.get('ood_mean_acc', 0):.3f}"


def stage1_depth_control(args, device, logf):
    log(logf, "=== STAGE 1: depth control (mandatory gate) ===")
    depths = [int(x) for x in args.depths.split(",")]
    results = []
    for d in depths:
        r = train_one("baseline", d, args, device)
        results.append(r)
        log(logf, f"  baseline L{d:<3d} {_fmt_metric(r)} "
                  f"params={r['params']/1e6:.1f}M ({r['wall_s']}s)")

    metrics = [r["metric"] for r in results]
    better = results[0]["metric_better"]
    shallow, deep = metrics[0], metrics[-1]
    # "improvement going deeper" with sign normalised so positive = better.
    if better == "lower":      # bpb: improvement = shallow - deep
        gain = shallow - deep
        monotonic = all(metrics[i + 1] <= metrics[i] + args.depth_slack
                        for i in range(len(metrics) - 1))
    else:                      # horizon: improvement = deep - shallow
        gain = deep - shallow
        monotonic = all(metrics[i + 1] >= metrics[i] - args.depth_slack
                        for i in range(len(metrics) - 1))
    passed = (gain >= args.depth_margin) and monotonic
    verdict = {
        "stage": "depth_control", "task": args.task, "depths": depths,
        "metric_name": results[0]["metric_name"], "metric_better": better,
        "metrics": metrics, "shallow_metric": shallow, "deep_metric": deep,
        "gain": gain, "margin_required": args.depth_margin,
        "monotonic": monotonic, "passed": bool(passed),
        "results": results,
    }
    log(logf, f"  -> {results[0]['metric_name']} {[round(m,4) for m in metrics]} | "
              f"gain={gain:.4f} (need >={args.depth_margin}) monotonic={monotonic} "
              f"=> {'PASS' if passed else 'FAIL'}")
    return verdict


def stage2_equal_steps(args, device, logf):
    """Confound check for the matched-compute matrix: train baseline vs
    nope_recurrent R1 at the SAME number of optimizer steps (args.steps), NOT
    matched forwards. The matched-compute matrix gave the recurrent cells ~3x
    fewer steps, so "recurrence worse" could be undertraining. Here both get
    equal optimisation; if nope_recurrent still loses, the negative is airtight."""
    log(logf, "=== STAGE 2 (EQUAL-STEPS confound check): baseline vs "
              f"nope_recurrent R1, both {args.steps} steps ===")
    results = []
    for variant in ("baseline", "nope_recurrent"):
        r = train_one(variant, args.matrix_layer, args, device,
                      R=1, W=0, steps=args.steps)
        results.append(r)
        log(logf, f"  {variant:16s} R1/W0 steps{args.steps:5d} "
                  f"{_fmt_metric(r)} ({r['wall_s']}s)")
    return {"stage": "equal_steps_confound", "results": results}


def stage2_recurrence_matrix(args, device, logf):
    log(logf, "=== STAGE 2: recurrence matrix (matched-compute) ===")
    S = args.subsets
    rounds = [int(x) for x in args.matrix_rounds.split(",")]
    variants = [v.strip() for v in args.matrix_variants.split(",")]
    base_forwards = args.steps  # baseline: 1 forward/step
    results = []

    # baseline reference at the matrix depth
    rb = train_one("baseline", args.matrix_layer, args, device, steps=base_forwards)
    results.append(rb)
    log(logf, f"  baseline L{args.matrix_layer} {_fmt_metric(rb)} ({rb['wall_s']}s)")

    for variant in variants:
        if variant == "baseline":
            continue
        for R in rounds:
            # bptt windows: 0 (truncated) and R (full) when R>1, else just 0
            ws = sorted(set([0, R])) if R > 1 else [0]
            for W in ws:
                steps = max(1, round(base_forwards / (1 + S * R)))
                r = train_one(variant, args.matrix_layer, args, device,
                              R=R, W=W, fw=args.final_loss_weight, steps=steps)
                results.append(r)
                log(logf, f"  {variant:16s} R{R}/W{W} steps{steps:5d} "
                          f"{_fmt_metric(r)} ({r['wall_s']}s)")
    return {"stage": "recurrence_matrix", "subsets": S, "results": results}


def log(logf, msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if logf:
        logf.write(line + "\n")
        logf.flush()


def main():
    p = argparse.ArgumentParser()
    # task / scale
    p.add_argument("--task", default="cycle", choices=["cycle", "lm"],
                   help="cycle = state-tracking (horizon metric); lm = byte-LM (OOD bpb)")
    p.add_argument("--cycle_k", type=int, default=12)
    p.add_argument("--lm_corpus_root",
                   default="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/"
                           "ruanjunhao04/miniforge3/envs/rtgpu/lib/python3.12/site-packages")
    p.add_argument("--lm_max_bytes", type=int, default=64_000_000)
    p.add_argument("--lm_eval_batches", type=int, default=40)
    p.add_argument("--train_lens", default="64,96,128,192,256")
    p.add_argument("--eval_len", type=int, default=512)
    p.add_argument("--n_embd", type=int, default=512)
    p.add_argument("--n_head", type=int, default=8)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--eval_bs", type=int, default=512)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--horizon_thresh", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--amp", action="store_true", help="bf16 autocast on CUDA")
    p.add_argument("--compile", action="store_true", help="torch.compile the model (CUDA)")
    # stage 1
    p.add_argument("--depths", default="6,12,18")
    p.add_argument("--depth_margin", type=float, default=2.0,
                   help="deepest metric must beat shallowest by >= this (units of "
                        "the metric: horizon positions, or bpb) to pass the gate")
    p.add_argument("--depth_slack", type=float, default=1.0,
                   help="per-step monotonicity tolerance (horizon positions or bpb)")
    # stage 2
    p.add_argument("--matrix_layer", type=int, default=12)
    p.add_argument("--matrix_rounds", default="1,2,4")
    p.add_argument("--matrix_variants",
                   default="baseline,rt_rope,nope_recurrent,lrt_gated")
    p.add_argument("--subsets", type=int, default=2)
    p.add_argument("--final_loss_weight", type=float, default=1.0)
    # control flow
    p.add_argument("--force_stage2", action="store_true",
                   help="run Stage 2 even if Stage 1 gate fails (records the override)")
    p.add_argument("--equal_steps", action="store_true",
                   help="Stage 2 = equal-STEPS confound check (baseline vs "
                        "nope_recurrent R1, both at --steps), not the matched-compute matrix")
    p.add_argument("--stage1_only", action="store_true")
    p.add_argument("--smoke", action="store_true",
                   help="tiny/fast config to validate the pipeline end-to-end")
    p.add_argument("--out_dir", default=os.environ.get("RT_OUT", "rt_runs/local"))
    args = p.parse_args()

    if args.smoke:
        args.cycle_k = 5
        args.train_lens = "8,12,16"
        args.eval_len = 32
        args.n_embd = 32
        args.n_head = 2
        args.bs = 16
        args.eval_bs = 64
        args.steps = 30
        args.depths = "1,2"
        if args.depth_margin == 2.0:  # only when left at parser default
            args.depth_margin = -999.0  # never fail the gate in smoke
        args.matrix_layer = 2
        args.matrix_rounds = "1,2"
        args.lm_max_bytes = 2_000_000
        args.lm_eval_batches = 4

    device = device_str()
    setup_cuda_perf()
    os.makedirs(args.out_dir, exist_ok=True)
    logf = open(os.path.join(args.out_dir, "driver.log"), "a")
    log(logf, f"device={device} torch={torch.__version__} "
              f"gpus={torch.cuda.device_count() if device=='cuda' else 0}")
    task_desc = (f"lm(corpus={os.path.basename(args.lm_corpus_root.rstrip('/'))},"
                 f"{args.lm_max_bytes//1_000_000}MB)" if args.task == "lm"
                 else f"cycle(k={args.cycle_k})")
    log(logf, f"task={task_desc} train_lens={args.train_lens} "
              f"eval_len={args.eval_len} width={args.n_embd} steps={args.steps}")

    clean_args = {k: v for k, v in vars(args).items() if not k.startswith("_")}
    out = {"args": clean_args, "device": device}

    s1 = stage1_depth_control(args, device, logf)
    out["stage1"] = s1
    _dump(args.out_dir, "stage1_depth_control.json", s1)

    if args.stage1_only:
        log(logf, "stage1_only set — stopping after depth control.")
        _dump(args.out_dir, "results.json", out)
        return

    if not s1["passed"] and not args.force_stage2:
        log(logf, "GATE FAILED: depth does not help OOD at this scale. "
                  "NOT running the recurrence matrix (this is the whole point of "
                  "the gate). Re-run with a depth-rewarding task/scale, or pass "
                  "--force_stage2 to override (records the override).")
        out["stage2_skipped"] = "depth_control_failed"
        _dump(args.out_dir, "results.json", out)
        return

    if not s1["passed"]:
        log(logf, "WARN: --force_stage2 set; running recurrence matrix despite "
                  "failed depth gate. Results are NOT interpretable as a depth "
                  "benefit — recorded for debugging only.")
        out["stage2_forced_despite_failed_gate"] = True

    if args.equal_steps:
        s2 = stage2_equal_steps(args, device, logf)
        out["stage2"] = s2
        _dump(args.out_dir, "stage2_equal_steps.json", s2)
    else:
        s2 = stage2_recurrence_matrix(args, device, logf)
        out["stage2"] = s2
        _dump(args.out_dir, "stage2_recurrence_matrix.json", s2)
    _dump(args.out_dir, "results.json", out)
    log(logf, "done.")


def _dump(out_dir, name, obj):
    with open(os.path.join(out_dir, name), "w") as f:
        json.dump(obj, f, indent=2)


if __name__ == "__main__":
    main()
