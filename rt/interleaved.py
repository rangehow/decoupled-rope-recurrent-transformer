"""Interleaved parallel training (LRT, arXiv:2605.26797 §3.1) with multi-round
recurrence and a bounded-BPTT window.

Single optimizer step
---------------------
  (1) init pass: full-sequence forward, NO recurrent memory. Builds the round-0
      per-layer buffer of layer-output states and contributes the init loss.
  (2) R refinement ROUNDS. Each round refines ALL positions via S strided
      subsets P_s = {t : t % S == s}: a subset is scored reading the CURRENT
      buffer, then its refreshed states are written back. After R rounds a
      position's persistent-KV state reflects ~R recurrence hops -> this is the
      lever against the depth cap diagnosed on cycle-nav (one-pass recurrence
      only added ~one effective step).
  Loss = mean over {init_loss} U {refine loss of every (round, subset)}  (deep
  supervision at every hop; reduces to LRT Eq. 6 when R=1).

Bounded BPTT (cfg.bptt_window = W)
----------------------------------
  W = number of most-recent rounds whose buffer write-backs stay in the graph,
  so gradient flows ACROSS that many round boundaries (true iterate-to-depth
  gradient). Rounds outside the window detach their write-backs (truncated
  backprop), keeping activation memory ~O(W) instead of O(R).
    W=0 -> buffer is a pure detached read every round (original behavior:
           gradient only through each round's own forward).
    W=R -> full BPTT through all rounds.
  With R=1, W=0 this is byte-for-byte the previous single-pass scheme.
"""

import torch


def _subset_writeback(buffer, states, col, detach):
    """Return a new buffer with `states` written into columns `col` (1-D bool
    over T). Non-selected columns are carried over unchanged (preserving their
    existing graph history). `detach` controls truncation of the write-back."""
    new_buffer = []
    for base, st in zip(buffer, states):
        b = base.clone()
        upd = st[:, col, :]
        b[:, col, :] = upd.detach() if detach else upd
        new_buffer.append(b)
    return new_buffer


def _autocast(use_amp):
    if use_amp:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    import contextlib
    return contextlib.nullcontext()


def interleaved_step(model, idx, targets, do_backward=False, use_amp=False):
    """One optimizer step's loss for the interleaved scheme.

    do_backward=False (default; used by tests/train.py at small scale): returns
    the weighted-mean loss TENSOR, all forward graphs alive — caller backprops.
    do_backward=True (used at GPU scale): performs INCREMENTAL backward and
    returns a detached float. Terms whose forward graph is independent (init +
    every round outside the BPTT window, which read a DETACHED buffer) are
    backwarded and freed immediately, so activation memory is O(1) in R instead
    of O(1+S*R). Windowed (W>0) rounds form one connected BPTT graph and get a
    single combined backward at the end (memory O(W*S), inherent to BPTT). The
    accumulated gradient is mathematically identical to one backward on the
    weighted mean (grad of a sum = sum of grads, no zero_grad between terms)."""
    cfg = model.config

    # Baseline / recurrence-off: a single ordinary forward, no buffer machinery.
    if not cfg.recurrent_on:
        with _autocast(use_amp):
            _, loss = model(idx, targets)
        if do_backward:
            loss.backward()
            return loss.detach()
        return loss

    S, R, W = cfg.n_subsets, cfg.n_rounds, cfg.bptt_window
    B, T = idx.shape
    device = idx.device
    pos = torch.arange(T, device=device)
    fw = cfg.final_loss_weight
    # total weight normaliser: init(1) + (R-1) non-final rounds * S + final round S*fw
    wtot = 1.0 + S * (R - 1) * 1.0 + S * fw

    if not do_backward:
        # legacy path: accumulate all graphs, return the weighted-mean tensor.
        _, init_loss, states = model(idx, targets, rec_buffer=None, return_states=True)
        buffer = [s.detach() for s in states]
        losses, weights = [init_loss], [1.0]
        for r in range(1, R + 1):
            windowed = r > (R - W)
            w = fw if r == R else 1.0
            for s in range(S):
                col = (pos % S == s)
                subset_mask = col.view(1, T).expand(B, T)
                _, refine_loss, states = model(
                    idx, targets, rec_buffer=buffer, return_states=True,
                    loss_positions=subset_mask)
                losses.append(refine_loss)
                weights.append(w)
                buffer = _subset_writeback(buffer, states, col, detach=not windowed)
        wt = torch.tensor(weights, device=device, dtype=torch.float32)
        return (torch.stack(losses) * wt).sum() / wt.sum()

    # incremental-backward path (memory-bounded).
    running = 0.0
    with _autocast(use_amp):
        _, init_loss, states = model(idx, targets, rec_buffer=None, return_states=True)
    buffer = [s.detach() for s in states]
    (init_loss / wtot).backward()
    running += init_loss.detach()

    windowed_losses = []
    for r in range(1, R + 1):
        windowed = r > (R - W)
        w = fw if r == R else 1.0
        for s in range(S):
            col = (pos % S == s)
            subset_mask = col.view(1, T).expand(B, T)
            with _autocast(use_amp):
                _, refine_loss, states = model(
                    idx, targets, rec_buffer=buffer, return_states=True,
                    loss_positions=subset_mask)
            buffer = _subset_writeback(buffer, states, col, detach=not windowed)
            running += refine_loss.detach() * w
            if windowed:
                # keep in graph; one combined backward after the loop
                windowed_losses.append(refine_loss * (w / wtot))
            else:
                # independent graph -> backward now and free it
                (refine_loss * (w / wtot)).backward()
    if windowed_losses:
        torch.stack(windowed_losses).sum().backward()
    return (running / wtot)


@torch.no_grad()
def recurrent_eval_logits(model, idx):
    """Inference-time recurrent read: init pass, then R full-sequence refinement
    rounds (each reading the previous round's buffer). Returns logits from the
    final round. Matches the recurrence DEPTH used in training (cfg.n_rounds).

    Memory-lean: no graph (no_grad), only ONE live buffer at a time, and stale
    state lists are dropped each round so peak memory is O(1) in n_rounds rather
    than holding every round's 12-layer activations (the eval-OOM root cause)."""
    cfg = model.config
    if not cfg.recurrent_on:
        logits, _ = model(idx)
        return logits
    # init pass builds the round-0 buffer (no separate wasted full forward).
    _, _, states = model(idx, targets=None, rec_buffer=None, return_states=True)
    buffer = [s.detach() for s in states]
    del states
    logits = None
    for _ in range(cfg.n_rounds):
        logits, _, states = model(idx, targets=None, rec_buffer=buffer, return_states=True)
        buffer = [s.detach() for s in states]
        del states
    return logits


@torch.no_grad()
def eval_loss(model, idx, targets):
    """Cross-entropy under the recurrent eval read (R rounds)."""
    import torch.nn.functional as F
    logits = recurrent_eval_logits(model, idx)
    sc = model.config.softcap
    return F.cross_entropy(logits.view(-1, logits.size(-1)),
                           targets.reshape(-1), ignore_index=-1)
