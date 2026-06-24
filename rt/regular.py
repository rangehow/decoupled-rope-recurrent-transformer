"""Regular-language state-tracking tasks + length-generalization evaluation.

These are the tasks from Soulos et al. (OpenReview 6PjZA4Jvge) where
*layer-recurrence* is the key to length generalization. Each is a per-token
transduction: at position t the target is a function of the ENTIRE prefix
x[0..t], so solving it requires effective depth growing with sequence length —
precisely what the persistent-KV recurrent channel is meant to supply.

Token layout uses DISJOINT id ranges for inputs vs. state labels so the shared
LM head is never asked to score an id that means two things:

  parity:  inputs  {0,1}                     (random bits)
           targets {2,3}  = 2 + running_parity        (even=2, odd=3)
           vocab_size = 4

  cycle_k: inputs  {0,1,2}                    (move: stay / +1 / -1)
           targets {3 .. 3+k-1} = 3 + (running position mod k)
           vocab_size = 3 + k

Every position is scored (no masking) — the running state is defined everywhere.
"""

import torch

from .interleaved import recurrent_eval_logits as _recurrent_logits


# ---- vocab sizes (kept in sync with the generators) ----
PARITY_VOCAB = 4


def cycle_vocab(k):
    return 3 + k


def _gen_device(device, seed):
    """Generator + tensor-construction device. Unseeded (training) batches are
    built directly ON the target device so there is no per-step CPU->GPU copy
    (the dominant overhead at small model sizes). Seeded (eval) batches stay on
    CPU for cross-device-reproducible results, then move once."""
    if seed is not None:
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        return g, "cpu"
    # Unseeded: generate on-device. CUDA generators need device-typed Generator.
    dev = torch.device(device)
    if dev.type == "cuda":
        return None, device   # use global CUDA RNG state
    return None, device


def parity_batch(batch_size, seq_len, device, seed=None):
    g, gen_dev = _gen_device(device, seed)
    bits = torch.randint(0, 2, (batch_size, seq_len), generator=g, device=gen_dev)
    running = torch.cumsum(bits, dim=1) % 2          # (B,L) in {0,1}
    idx = bits
    targets = running + 2                            # {2,3}
    return idx.to(device), targets.to(device)


def cycle_batch(batch_size, seq_len, k, device, seed=None):
    g, gen_dev = _gen_device(device, seed)
    moves = torch.randint(0, 3, (batch_size, seq_len), generator=g, device=gen_dev)
    delta = torch.where(moves == 1, 1, torch.where(moves == 2, -1, 0))
    state = torch.cumsum(delta, dim=1) % k           # (B,L) in {0..k-1}
    idx = moves
    targets = state + 3                              # {3..3+k-1}
    return idx.to(device), targets.to(device)


def make_task(name, k=5):
    """Return (sampler(bs, L, device, seed) -> (idx, targets), vocab_size)."""
    if name == "parity":
        return parity_batch, PARITY_VOCAB
    if name.startswith("cycle"):
        return (lambda bs, L, device, seed=None: cycle_batch(bs, L, k, device, seed)), cycle_vocab(k)
    raise ValueError(f"unknown regular task: {name}")


def sample_train_length(min_len, max_len, generator=None):
    """Pick a per-step training length uniformly in [min_len, max_len].

    Mixed-length training: instead of always training at one fixed length, each
    optimizer step draws a fresh length. The model then sees the running-state
    transduction over many horizons, which is the standard remedy for the
    'overfits a single train_len -> OOD horizon shrinks with depth' failure mode
    (see JOURNAL 2026-06-23 matched-compute entry). Each batch stays
    uniform-length so no padding / loss masking is needed."""
    if max_len <= min_len:
        return min_len
    return int(torch.randint(min_len, max_len + 1, (1,), generator=generator).item())


@torch.no_grad()
def token_accuracy(model, sampler, seq_len, device, batch_size=256, seed=0):
    """Per-token next-state accuracy at a fixed sequence length."""
    model.eval()
    idx, targets = sampler(batch_size, seq_len, device, seed=seed)
    logits = _recurrent_logits(model, idx)
    pred = logits.argmax(dim=-1)
    correct = (pred == targets).float().mean().item()
    # also report accuracy on the FINAL position (hardest: longest dependency)
    last = (pred[:, -1] == targets[:, -1]).float().mean().item()
    return correct, last


@torch.no_grad()
def per_position_accuracy(model, sampler, seq_len, device, batch_size=256, seed=0):
    """Accuracy at EACH position 0..seq_len-1 (the depth-horizon decay curve).
    A recurrence that extends effective depth should push the chance-level
    crossover to the right vs. baseline."""
    model.eval()
    idx, targets = sampler(batch_size, seq_len, device, seed=seed)
    logits = _recurrent_logits(model, idx)
    pred = logits.argmax(dim=-1)
    return (pred == targets).float().mean(dim=0).tolist()  # length seq_len


@torch.no_grad()
def eval_length_generalization(model, sampler, lengths, device, batch_size=256, seed=0):
    """Return {length: (mean_token_acc, last_token_acc)} across eval lengths."""
    out = {}
    for L in lengths:
        out[L] = token_accuracy(model, sampler, L, device, batch_size, seed=seed + L)
    return out
