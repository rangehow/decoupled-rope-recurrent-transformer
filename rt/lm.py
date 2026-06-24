"""Byte-level language-modeling task for the depth-control gate.

Unlike the synthetic regular languages (parity / cycle-nav), real-text
next-byte prediction is a task where Transformer DEPTH is *known* to help and to
improve length extrapolation up to a point. We use it as the Stage-1 gate's
depth-rewarding testbed: train on SHORT windows, measure bits-per-byte (bpb) on
LONGER (OOD) windows. The gate passes iff deeper baselines reach LOWER OOD bpb.

Corpus: concatenated UTF-8 text files found under a root dir (default: the
Python source of the active environment's site-packages — always present on the
dolphinfs mount inside the container, ~86 MB, real long-range structure, no
external dataset dependency). Bytes 0..255 -> vocab 256. A held-out tail is the
eval split so OOD bpb is measured on text never trained on.

bpb = cross_entropy_nats / ln(2)  (per byte, since vocab is raw bytes).
"""

import glob
import os

import torch


VOCAB = 256


def _gather_text(root, max_bytes, exts=(".py", ".txt", ".md")):
    """Concatenate files under root (sorted for determinism) up to max_bytes."""
    buf = bytearray()
    paths = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(root, "**", "*" + ext), recursive=True))
    paths.sort()
    for p in paths:
        try:
            with open(p, "rb") as f:
                buf.extend(f.read())
                buf.append(0x0A)  # newline separator
        except (OSError, IOError):
            continue
        if len(buf) >= max_bytes:
            break
    if not buf:
        raise RuntimeError(f"no text gathered under {root} (exts={exts})")
    return bytes(buf[:max_bytes])


def build_byte_corpus(root, device, max_bytes=64_000_000, eval_frac=0.05):
    """Return (train_tokens, eval_tokens) as uint8->long tensors on `device`.

    Deterministic given (root, max_bytes): the held-out eval split is the final
    `eval_frac` of the byte stream, so it is contiguous real text never seen in
    training and is the same across runs/depths."""
    raw = _gather_text(root, max_bytes)
    data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(torch.long)
    n_eval = int(len(data) * eval_frac)
    n_eval = max(n_eval, 1)
    train = data[:-n_eval].to(device)
    ev = data[-n_eval:].to(device)
    return train, ev


def lm_batch(tokens, batch_size, seq_len, device, seed=None):
    """Sample `batch_size` contiguous windows of length seq_len+1 from `tokens`.

    Returns (idx, targets) each (B, seq_len): targets are idx shifted by one
    (next-byte prediction), every position scored. Unseeded -> random offsets on
    the tokens' device (no CPU->GPU copy). Seeded -> reproducible offsets."""
    n = tokens.numel()
    hi = n - (seq_len + 1)
    assert hi > 0, f"corpus too small ({n}) for seq_len {seq_len}"
    if seed is not None:
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        starts = torch.randint(0, hi, (batch_size,), generator=g).to(tokens.device)
    else:
        starts = torch.randint(0, hi, (batch_size,), device=tokens.device)
    ar = torch.arange(seq_len + 1, device=tokens.device)
    win = tokens[starts[:, None] + ar[None, :]]   # (B, seq_len+1)
    idx = win[:, :-1].contiguous()
    targets = win[:, 1:].contiguous()
    return idx, targets


@torch.no_grad()
def bits_per_byte(model, eval_tokens, seq_len, device, batch_size=64, n_batches=20,
                  seed=0, recurrent_logits=None):
    """Mean OOD bits-per-byte over n_batches windows of length seq_len drawn from
    the held-out split. Lower is better. `recurrent_logits` (optional) routes the
    forward through the recurrent eval path; default uses a plain forward."""
    import contextlib
    import torch.nn.functional as F
    model.eval()
    amp = (torch.autocast("cuda", dtype=torch.bfloat16)
           if torch.cuda.is_available() else contextlib.nullcontext())
    # Chunk the eval batch: the recurrent R-round read at long seq_len holds a
    # per-layer buffer, so peak memory scales with the rows processed at once.
    # Capping the micro-batch keeps eval O(chunk) regardless of batch_size, which
    # is what OOM'd the rt_rope R4 eval cell at full eval_bs.
    chunk = min(batch_size, 32)
    total_nats, total_tok = 0.0, 0
    for b in range(n_batches):
        idx, targets = lm_batch(eval_tokens, batch_size, seq_len, device, seed=seed + b)
        for c in range(0, idx.size(0), chunk):
            ci, ct = idx[c:c + chunk], targets[c:c + chunk]
            with amp:
                if recurrent_logits is not None:
                    logits = recurrent_logits(model, ci)
                else:
                    logits, _ = model(ci)
            nats = F.cross_entropy(logits.float().view(-1, logits.size(-1)),
                                   ct.reshape(-1), reduction="sum")
            total_nats += nats.item()
            total_tok += ct.numel()
            del logits
    return (total_nats / total_tok) / 0.6931471805599453  # /ln(2) -> bits
