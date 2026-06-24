"""Train / compare the four recurrent-KV variants.

Usage:
    python train.py --variant nope_recurrent --task copy --steps 2000
    python train.py --sweep            # run all four variants, print final losses

This is a research scaffold: single-GPU, tiny models, synthetic tasks. The point
is to validate the mechanism (does NoPE-decoupling beat the rt_rope control on a
RoPE backbone?), not to set SOTA.
"""

import argparse

import torch

from rt import GPTConfig, GPT, interleaved_step, eval_loss, VARIANTS
from rt.data import copy_batch, random_batch


def get_batch(task, bs, sl, vocab, device, seed=None):
    if task == "copy":
        return copy_batch(bs, sl, vocab, device, seed)
    return random_batch(bs, sl, vocab, device, seed)


def run(variant, args, device):
    torch.manual_seed(args.seed)
    # copy task needs odd seq_len (half|sep|half)
    seq_len = args.seq_len if (args.task != "copy" or args.seq_len % 2 == 1) else args.seq_len + 1
    cfg = GPTConfig(
        vocab_size=args.vocab, sequence_len=seq_len,
        n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
        variant=variant, n_subsets=args.subsets,
        rec_head_dim=args.rec_head_dim,
    )
    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    nparams = sum(p.numel() for p in model.parameters())

    model.train()
    for step in range(args.steps):
        idx, targets = get_batch(args.task, args.bs, seq_len, args.vocab, device, seed=None)
        loss = interleaved_step(model, idx, targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if args.verbose and (step % max(1, args.steps // 10) == 0):
            print(f"  [{variant}] step {step:5d} train {loss.item():.4f}")

    model.eval()
    idx, targets = get_batch(args.task, args.bs, seq_len, args.vocab, device, seed=1234)
    ev = eval_loss(model, idx, targets).item()
    return ev, nparams


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="nope_recurrent", choices=VARIANTS)
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--task", default="copy", choices=["copy", "random"])
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--seq_len", type=int, default=65)
    p.add_argument("--vocab", type=int, default=64)
    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--n_embd", type=int, default=128)
    p.add_argument("--rec_head_dim", type=int, default=None)
    p.add_argument("--subsets", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    variants = VARIANTS if args.sweep else [args.variant]
    print(f"device={device} task={args.task} steps={args.steps}")
    results = {}
    for v in variants:
        ev, nparams = run(v, args, device)
        results[v] = ev
        print(f"{v:16s} eval_loss={ev:.4f}  params={nparams/1e6:.3f}M")
    if len(results) > 1:
        best = min(results, key=results.get)
        print(f"\nbest: {best} ({results[best]:.4f})")


if __name__ == "__main__":
    main()
