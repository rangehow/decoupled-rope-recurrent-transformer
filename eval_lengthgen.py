"""Length-generalization eval on regular languages (Soulos et al.).

Train every variant on SHORT sequences, then measure per-token next-state
accuracy at increasing (out-of-distribution) lengths. The hypothesis: the NoPE
recurrent channel (nope_recurrent / lrt_gated) length-generalizes better than
the RoPE-only baseline and the rt_rope control, because the persistent-KV state
is carried in a position-decoupled subspace.

Usage:
    python eval_lengthgen.py --task parity --train_len 32 --steps 3000
    python eval_lengthgen.py --task cycle --cycle_k 5 --sweep
"""

import argparse

import torch

from rt import GPTConfig, GPT, interleaved_step, VARIANTS
from rt.regular import (make_task, eval_length_generalization,
                        per_position_accuracy, sample_train_length)


def run(variant, args, device):
    torch.manual_seed(args.seed)
    sampler, vocab = make_task(args.task, k=args.cycle_k)
    eval_lengths = [int(x) for x in args.eval_lengths.split(",")]
    # mixed-length training when max_train_len > train_len; train_len is the min.
    min_len = args.train_len
    max_len = args.max_train_len if args.max_train_len else args.train_len
    assert max_len >= min_len, "--max_train_len must be >= --train_len"
    rotary = max(eval_lengths + [max_len]) + 8

    cfg = GPTConfig(
        vocab_size=vocab, sequence_len=max_len,
        n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
        variant=variant, n_subsets=args.subsets, rec_head_dim=args.rec_head_dim,
        n_rounds=args.rounds, bptt_window=args.bptt, rotary_seq_len=rotary,
    )
    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    lgen = torch.Generator().manual_seed(args.seed)
    model.train()
    for step in range(args.steps):
        L = sample_train_length(min_len, max_len, generator=lgen)
        idx, targets = sampler(args.bs, L, device, seed=None)
        loss = interleaved_step(model, idx, targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if args.verbose and step % max(1, args.steps // 8) == 0:
            print(f"  [{variant}] step {step:5d} train {loss.item():.4f}")

    res = eval_length_generalization(model, sampler, eval_lengths, device,
                                     batch_size=args.eval_bs, seed=args.seed)
    ppos_len = max(eval_lengths)
    ppos = per_position_accuracy(model, sampler, ppos_len, device,
                                 batch_size=args.eval_bs, seed=args.seed)
    return res, eval_lengths, ppos, ppos_len


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="nope_recurrent", choices=VARIANTS)
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--task", default="parity", choices=["parity", "cycle"])
    p.add_argument("--cycle_k", type=int, default=5)
    p.add_argument("--train_len", type=int, default=32,
                   help="training length (the MIN length when --max_train_len is set)")
    p.add_argument("--max_train_len", type=int, default=0,
                   help="if >train_len, sample a length in [train_len, max_train_len] each step (mixed-length)")
    p.add_argument("--eval_lengths", default="32,48,64,96,128")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--eval_bs", type=int, default=256)
    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--n_embd", type=int, default=128)
    p.add_argument("--rec_head_dim", type=int, default=None)
    p.add_argument("--subsets", type=int, default=2)
    p.add_argument("--rounds", type=int, default=1, help="refinement rounds R")
    p.add_argument("--bptt", type=int, default=0, help="bounded-BPTT window W (0<=W<=R)")
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    variants = VARIANTS if args.sweep else [args.variant]
    task_name = f"{args.task}(k={args.cycle_k})" if args.task == "cycle" else args.task
    max_len = args.max_train_len if args.max_train_len else args.train_len
    train_desc = (f"{args.train_len}" if max_len == args.train_len
                  else f"[{args.train_len},{max_len}]")
    print(f"device={device} task={task_name} train_len={train_desc} "
          f"steps={args.steps} rounds={args.rounds} bptt={args.bptt}")

    results = {}
    ppos_curves = {}
    eval_lengths = None
    ppos_len = None
    for v in variants:
        res, eval_lengths, ppos, ppos_len = run(v, args, device)
        results[v] = res
        ppos_curves[v] = ppos

    # table: rows = variants, cols = eval lengths (mean token acc; * marks OOD)
    header = "variant".ljust(16) + "".join(
        f"{('L=' + str(L)) + ('*' if L > max_len else ''):>11}" for L in eval_lengths)
    print("\nmean per-token next-state accuracy  (* = OOD length)")
    print(header)
    for v in variants:
        row = v.ljust(16) + "".join(f"{results[v][L][0]:>11.3f}" for L in eval_lengths)
        print(row)
    print("\nlast-token accuracy (longest dependency)")
    print(header)
    for v in variants:
        row = v.ljust(16) + "".join(f"{results[v][L][1]:>11.3f}" for L in eval_lengths)
        print(row)

    # depth-horizon probe: per-position accuracy at the longest eval length.
    # Report the position where accuracy first drops below `thresh` (how far the
    # model tracks state) — the horizon should shift RIGHT if recurrence deepens.
    thresh = 0.7
    print(f"\nper-position accuracy decay at L={ppos_len} "
          f"(horizon = first pos below {thresh})")
    for v in variants:
        curve = ppos_curves[v]
        horizon = next((i for i, a in enumerate(curve) if a < thresh), len(curve))
        sparse = ", ".join(f"{a:.2f}" for a in curve[::max(1, ppos_len // 16)])
        print(f"  {v:16s} horizon={horizon:3d}  [{sparse}]")


if __name__ == "__main__":
    main()
