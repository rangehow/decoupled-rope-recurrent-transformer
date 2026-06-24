import torch
import pytest

from rt import GPTConfig, GPT
from rt.interleaved import interleaved_step


def _model(R, W, variant="nope_recurrent"):
    cfg = GPTConfig(vocab_size=16, sequence_len=16, n_layer=2, n_head=2,
                    n_embd=32, variant=variant, n_rounds=R, bptt_window=W,
                    rotary_seq_len=64)
    torch.manual_seed(0)
    return GPT(cfg)


def _data():
    g = torch.Generator().manual_seed(1)
    idx = torch.randint(0, 16, (4, 16), generator=g)
    tgt = torch.randint(0, 16, (4, 16), generator=g)
    return idx, tgt


@pytest.mark.parametrize("R,W", [(1, 0), (2, 0), (4, 0), (2, 2), (3, 1)])
def test_incremental_backward_matches_legacy(R, W):
    """do_backward=True must accumulate the SAME .grad as a single backward on
    the legacy weighted-mean loss — otherwise matrix results are invalid."""
    idx, tgt = _data()

    # warm past zero-init lm_head so grads are nonzero
    m_ref = _model(R, W)
    opt = torch.optim.SGD(m_ref.parameters(), lr=0.1)
    for _ in range(3):
        opt.zero_grad(); interleaved_step(m_ref, idx, tgt).backward(); opt.step()
    ref_state = {k: v.clone() for k, v in m_ref.state_dict().items()}

    # legacy path
    m_ref.zero_grad(set_to_none=True)
    loss_legacy = interleaved_step(m_ref, idx, tgt)
    loss_legacy.backward()
    g_legacy = {n: p.grad.clone() for n, p in m_ref.named_parameters()
                if p.grad is not None}

    # incremental path on an identical model
    m_inc = _model(R, W)
    m_inc.load_state_dict(ref_state)
    m_inc.zero_grad(set_to_none=True)
    loss_inc = interleaved_step(m_inc, idx, tgt, do_backward=True)
    g_inc = {n: p.grad.clone() for n, p in m_inc.named_parameters()
             if p.grad is not None}

    # same scalar loss
    assert torch.allclose(torch.as_tensor(float(loss_inc)), loss_legacy.detach(), atol=1e-5)
    # same param set with grads
    assert set(g_inc) == set(g_legacy)
    # same gradients
    for n in g_legacy:
        assert torch.allclose(g_inc[n], g_legacy[n], atol=1e-5), \
            f"grad mismatch on {n}: max diff {(g_inc[n]-g_legacy[n]).abs().max():.2e}"


def test_incremental_backward_baseline():
    idx, tgt = _data()
    m = _model(1, 0, variant="baseline")
    for _ in range(3):
        m.zero_grad(); interleaved_step(m, idx, tgt).backward()
    m.zero_grad(set_to_none=True)
    loss = interleaved_step(m, idx, tgt, do_backward=True)
    assert any(p.grad is not None for p in m.parameters())
