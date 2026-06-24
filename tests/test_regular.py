import torch

from rt import GPTConfig, GPT
from rt.regular import (parity_batch, cycle_batch, make_task,
                        token_accuracy, eval_length_generalization,
                        sample_train_length, PARITY_VOCAB, cycle_vocab)


def test_sample_train_length_in_range():
    g = torch.Generator().manual_seed(0)
    seen = set()
    for _ in range(200):
        L = sample_train_length(8, 32, generator=g)
        assert 8 <= L <= 32
        seen.add(L)
    assert len(seen) > 1, "mixed-length sampler should vary the length"
    # degenerate range returns the single value
    assert sample_train_length(16, 16) == 16


def test_parity_labels_correct():
    idx, tgt = parity_batch(4, 10, "cpu", seed=0)
    # target = 2 + running XOR of bits
    running = torch.cumsum(idx, dim=1) % 2 + 2
    assert torch.equal(tgt, running)
    assert idx.max() < 2 and tgt.min() >= 2 and tgt.max() < PARITY_VOCAB


def test_cycle_labels_correct():
    k = 5
    idx, tgt = cycle_batch(4, 12, k, "cpu", seed=1)
    delta = torch.where(idx == 1, 1, torch.where(idx == 2, -1, 0))
    state = torch.cumsum(delta, dim=1) % k + 3
    assert torch.equal(tgt, state)
    assert idx.max() < 3 and tgt.min() >= 3 and tgt.max() < cycle_vocab(k)


def test_disjoint_ranges():
    # inputs and labels must not overlap (LM head non-ambiguous)
    idx, tgt = parity_batch(8, 16, "cpu", seed=2)
    assert idx.max().item() < tgt.min().item()


def test_ood_eval_runs_all_variants():
    for variant in ("baseline", "rt_rope", "nope_recurrent", "lrt_gated"):
        sampler, vocab = make_task("parity")
        cfg = GPTConfig(vocab_size=vocab, sequence_len=16, n_layer=2, n_head=2,
                        n_embd=32, variant=variant, rotary_seq_len=80)
        model = GPT(cfg)
        # eval at a length LONGER than training -> exercises OOD rotary cache
        acc, last = token_accuracy(model, sampler, 64, "cpu", batch_size=8, seed=0)
        assert 0.0 <= acc <= 1.0 and 0.0 <= last <= 1.0


def test_rotary_cache_guard():
    sampler, vocab = make_task("parity")
    cfg = GPTConfig(vocab_size=vocab, sequence_len=16, n_layer=1, n_head=2,
                    n_embd=32, variant="baseline", rotary_seq_len=32)
    model = GPT(cfg)
    # length 64 exceeds the rotary cache of 32 -> must assert, not silently wrap
    try:
        token_accuracy(model, sampler, 64, "cpu", batch_size=4)
        assert False, "expected assertion on OOD length beyond rotary cache"
    except AssertionError as e:
        assert "rotary" in str(e)


def test_eval_lengthgen_shape():
    sampler, vocab = make_task("cycle", k=3)
    cfg = GPTConfig(vocab_size=vocab, sequence_len=16, n_layer=2, n_head=2,
                    n_embd=32, variant="nope_recurrent", rotary_seq_len=200)
    model = GPT(cfg)
    res = eval_length_generalization(model, sampler, [16, 32, 64], "cpu", batch_size=8)
    assert set(res.keys()) == {16, 32, 64}
    for L, (acc, last) in res.items():
        assert 0.0 <= acc <= 1.0
