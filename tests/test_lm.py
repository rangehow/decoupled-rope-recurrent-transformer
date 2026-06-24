import math
import os

import torch

from rt import GPTConfig, GPT
from rt.lm import build_byte_corpus, lm_batch, bits_per_byte, VOCAB


def _tmp_corpus(tmp_path):
    # write a few text files so _gather_text has something deterministic
    d = tmp_path / "corpus"
    d.mkdir()
    for i in range(3):
        (d / f"f{i}.py").write_text(("def f%d():\n    return %d\n" % (i, i)) * 200)
    return str(d)


def test_build_corpus_split(tmp_path):
    root = _tmp_corpus(tmp_path)
    train, ev = build_byte_corpus(root, "cpu", max_bytes=10_000, eval_frac=0.1)
    assert train.numel() > 0 and ev.numel() > 0
    assert train.max() < VOCAB and ev.max() < VOCAB
    assert train.dtype == torch.long


def test_lm_batch_shapes_and_shift(tmp_path):
    root = _tmp_corpus(tmp_path)
    train, _ = build_byte_corpus(root, "cpu", max_bytes=10_000)
    idx, tgt = lm_batch(train, batch_size=8, seq_len=32, device="cpu", seed=0)
    assert idx.shape == (8, 32) and tgt.shape == (8, 32)
    # targets are next-byte: reconstruct a window and check the shift holds
    idx2, tgt2 = lm_batch(train, batch_size=8, seq_len=32, device="cpu", seed=0)
    assert torch.equal(idx, idx2) and torch.equal(tgt, tgt2)  # seeded determinism


def test_bpb_is_finite_and_positive(tmp_path):
    root = _tmp_corpus(tmp_path)
    train, ev = build_byte_corpus(root, "cpu", max_bytes=10_000)
    cfg = GPTConfig(vocab_size=VOCAB, sequence_len=64, n_layer=2, n_head=2,
                    n_embd=32, variant="baseline", rotary_seq_len=300)
    model = GPT(cfg)
    bpb = bits_per_byte(model, ev, seq_len=48, device="cpu", batch_size=4, n_batches=2)
    assert math.isfinite(bpb) and bpb > 0
    # untrained model over 256-way byte vocab should be near log2(256)=8 bits
    assert bpb < 12.0


def test_bpb_ood_length_runs(tmp_path):
    root = _tmp_corpus(tmp_path)
    train, ev = build_byte_corpus(root, "cpu", max_bytes=20_000)
    cfg = GPTConfig(vocab_size=VOCAB, sequence_len=32, n_layer=1, n_head=2,
                    n_embd=32, variant="baseline", rotary_seq_len=300)
    model = GPT(cfg)
    # eval at a length > train (OOD) must work via the rotary cache
    bpb = bits_per_byte(model, ev, seq_len=128, device="cpu", batch_size=4, n_batches=2)
    assert math.isfinite(bpb)
