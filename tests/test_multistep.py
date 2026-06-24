import torch
import pytest

from rt import GPTConfig, GPT, interleaved_step
from rt.interleaved import recurrent_eval_logits
from rt.regular import make_task, per_position_accuracy


def make(variant="nope_recurrent", **kw):
    cfg = GPTConfig(vocab_size=8, sequence_len=16, n_layer=2, n_head=2,
                    n_embd=32, variant=variant, rotary_seq_len=80, **kw)
    return GPT(cfg), cfg


def _data(cfg, bs=4):
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, cfg.vocab_size, (bs, cfg.sequence_len), generator=g)
    tgt = torch.randint(0, cfg.vocab_size, (bs, cfg.sequence_len), generator=g)
    return idx, tgt


def test_defaults_single_pass_detached():
    """R=1, W=0 are the defaults and the step runs (the original scheme)."""
    model, cfg = make()
    assert cfg.n_rounds == 1 and cfg.bptt_window == 0
    idx, tgt = _data(cfg)
    loss = interleaved_step(model, idx, tgt)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters())


@pytest.mark.parametrize("R,W", [(1, 0), (3, 0), (3, 1), (3, 3), (4, 2)])
def test_multiround_runs(R, W):
    model, cfg = make(n_rounds=R, bptt_window=W)
    idx, tgt = _data(cfg)
    loss = interleaved_step(model, idx, tgt)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_bptt_window_validation():
    with pytest.raises(AssertionError):
        GPTConfig(variant="nope_recurrent", n_rounds=2, bptt_window=3)
    with pytest.raises(AssertionError):
        GPTConfig(variant="nope_recurrent", n_rounds=0)


def test_bptt_increases_graph_depth():
    """With W>0, gradient must flow through the recurrent projections of EARLIER
    rounds. Proxy: the recurrent-key projection grad norm is strictly larger with
    a BPTT window than with W=0 (extra cross-round gradient paths)."""
    def reck_grad(W):
        torch.manual_seed(0)
        model, cfg = make(n_rounds=3, bptt_window=W)
        idx, tgt = _data(cfg)
        # lm_head is zero-init -> step-0 logits are identically 0 and NO param
        # gets gradient. Warm up a couple of steps so the graph is live before we
        # compare gradient magnitudes.
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        for _ in range(2):
            opt.zero_grad(); interleaved_step(model, idx, tgt).backward(); opt.step()
        opt.zero_grad()
        interleaved_step(model, idx, tgt).backward()
        g = 0.0
        for n, p in model.named_parameters():
            if "r_k" in n and p.grad is not None:
                g += p.grad.norm().item()
        return g
    g0 = reck_grad(0)
    g2 = reck_grad(2)
    assert g2 > g0, f"BPTT window did not add gradient signal: W0={g0} W2={g2}"


def test_eval_logits_match_n_rounds_shape():
    model, cfg = make(n_rounds=3)
    idx, _ = _data(cfg)
    logits = recurrent_eval_logits(model, idx)
    assert logits.shape == (idx.shape[0], cfg.sequence_len, cfg.vocab_size)


def test_per_position_curve_length():
    model, cfg = make(n_rounds=2)
    sampler, vocab = make_task("cycle", k=3)
    m2, c2 = make(variant="nope_recurrent", n_rounds=2)
    # use a model whose vocab matches the task
    cfg2 = GPTConfig(vocab_size=vocab, sequence_len=16, n_layer=2, n_head=2,
                     n_embd=32, variant="nope_recurrent", n_rounds=2, rotary_seq_len=200)
    gm = GPT(cfg2)
    curve = per_position_accuracy(gm, sampler, 24, "cpu", batch_size=8)
    assert len(curve) == 24 and all(0.0 <= a <= 1.0 for a in curve)
