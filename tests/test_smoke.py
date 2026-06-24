import torch
import pytest

from rt import GPTConfig, GPT, interleaved_step, eval_loss, VARIANTS
from rt.data import copy_batch


def make(variant, **kw):
    cfg = GPTConfig(vocab_size=32, sequence_len=17, n_layer=2, n_head=2,
                    n_embd=32, variant=variant, **kw)
    return GPT(cfg), cfg


@pytest.mark.parametrize("variant", VARIANTS)
def test_forward_backward(variant):
    model, cfg = make(variant)
    idx, targets = copy_batch(4, cfg.sequence_len, cfg.vocab_size, "cpu", seed=0)
    loss = interleaved_step(model, idx, targets)
    assert torch.isfinite(loss), f"{variant} loss not finite"
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no grads"
    assert all(torch.isfinite(g).all() for g in grads), f"{variant} non-finite grad"


@pytest.mark.parametrize("variant", VARIANTS)
def test_logits_shape(variant):
    model, cfg = make(variant)
    idx, targets = copy_batch(3, cfg.sequence_len, cfg.vocab_size, "cpu", seed=1)
    logits, loss = model(idx, targets)
    assert logits.shape == (3, idx.shape[1], cfg.vocab_size)


def test_lrt_gate_closed_at_init():
    """At init lrt_gated must ~= baseline (gate closed): eval losses near-equal
    when the local-stream weights are identical."""
    torch.manual_seed(0)
    base, cfg = make("baseline")
    torch.manual_seed(0)
    gated, _ = make("lrt_gated")
    with torch.no_grad():
        for k, v in base.state_dict().items():
            if k in gated.state_dict():
                gated.state_dict()[k].copy_(v)
    idx, targets = copy_batch(8, cfg.sequence_len, cfg.vocab_size, "cpu", seed=2)
    lb = eval_loss(base, idx, targets).item()
    lg = eval_loss(gated, idx, targets).item()
    assert abs(lb - lg) < 0.05, f"gate not closed at init: baseline={lb} gated={lg}"


def test_local_stream_is_causal():
    """A plain forward must be causal: perturbing the token at position t cannot
    change logits at positions < t."""
    model, cfg = make("nope_recurrent")
    model.eval()
    idx, targets = copy_batch(1, cfg.sequence_len, cfg.vocab_size, "cpu", seed=3)
    idx2 = idx.clone()
    t = idx.shape[1] - 1
    idx2[0, t] = (idx2[0, t] + 1) % cfg.vocab_size
    with torch.no_grad():
        la, _ = model(idx, targets)
        lb, _ = model(idx2, targets)
    assert torch.allclose(la[0, :t], lb[0, :t], atol=1e-4), "causality violated"


def test_subsets_runs():
    for S in (2, 4):
        model, cfg = make("nope_recurrent", n_subsets=S)
        idx, targets = copy_batch(4, cfg.sequence_len, cfg.vocab_size, "cpu", seed=S)
        loss = interleaved_step(model, idx, targets)
        assert torch.isfinite(loss)
