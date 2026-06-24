"""Tiny synthetic datasets for diagnosing recurrence.

copy task: sequence is [PROMPT tokens][SEP][same PROMPT tokens]. Predicting the
second half requires carrying state across positions -> sensitive to recurrence
and to positional-encoding correctness (Jelassi et al. 2024). Loss is computed
on the copied half only (callers can mask; here we just return targets).
"""

import torch


def copy_batch(batch_size, seq_len, vocab_size, device, seed=None):
    g = torch.Generator(device="cpu")
    if seed is not None:
        g.manual_seed(seed)
    assert seq_len % 2 == 1, "copy task uses [half][SEP][half] -> odd seq_len"
    half = seq_len // 2
    sep = vocab_size - 1
    content_vocab = vocab_size - 1
    prompt = torch.randint(0, content_vocab, (batch_size, half), generator=g)
    sep_col = torch.full((batch_size, 1), sep)
    x = torch.cat([prompt, sep_col, prompt], dim=1)  # (B, 2*half+1)
    idx = x[:, :-1].contiguous()
    targets = x[:, 1:].clone()
    # only score the copied region (positions after the SEP)
    targets[:, :half] = -1
    return idx.to(device), targets.to(device)


def random_batch(batch_size, seq_len, vocab_size, device, seed=None):
    g = torch.Generator(device="cpu")
    if seed is not None:
        g.manual_seed(seed)
    x = torch.randint(0, vocab_size, (batch_size, seq_len + 1), generator=g)
    return x[:, :-1].contiguous().to(device), x[:, 1:].contiguous().to(device)
