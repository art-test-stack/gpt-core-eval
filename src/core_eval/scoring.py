"""Dedicated output-scoring kernels (model-agnostic; core_eval.scoring).

For questions whose options share a prompt, the prompt is forwarded once and
only the scored predictor positions are projected. Three modes are compared
(benchmarks/step3_scoring_kernel.py):

  - ``full_proj_gather``  : one native full-vocab projection of the whole
    forward, then gather the scored positions (the reference layout).
  - ``selected_proj``     : gather the hidden states of just the predictor
    positions and project only those rows through the native lm_head
    (adapter.forward_selected / project_logits).
  - ``fused_candidate``   : gather hidden states at predictor positions and
    compute ONLY the candidate target columns: cand = sum(H * W[targets]) +
    bias[targets] (+ native trimming/softcap on logits, float32). No (N, V)
    tensor is materialized.

Candidate logits suffice for RANKING when the full-vocab normalizer is shared
across options (single-token options on a shared prompt: same hidden state,
same logsumexp). Exact NLL needs the full-vocab log-sum-exp at the scored
position; ``streaming_lse`` computes it in vocab chunks so only the scored
predictor positions ever see the full vocab, never the whole batch's (B,T,V).

Reductions stay on device; ``batched_readback`` collects all per-question
scores in one host transfer.
"""

import torch
import torch.nn.functional as F


def _head_parts(adapter):
    lm_head = getattr(adapter.model, "lm_head", None)
    if lm_head is None:
        raise AttributeError("fused scoring requires model.lm_head")
    weight = lm_head.weight            # (V, d)
    bias = getattr(lm_head, "bias", None)
    return weight, bias


def _apply_logits_extras(logits, adapter, softcap=None):
    """Preserve native trimming (logits[..., :vocab_size]) and logits softcap."""
    model = adapter.model
    vocab = getattr(model, "vocab_size", None) or getattr(getattr(model, "config", None),
                                                          "vocab_size", None)
    if vocab is not None and logits.size(-1) > vocab:
        logits = logits[..., :vocab]
    sc = softcap if softcap is not None else getattr(model, "logits_softcap", None)
    if sc is not None and sc > 0:
        logits = sc * torch.tanh(logits / sc)
    return logits


def fused_candidate_logits(adapter, hidden, targets, softcap=None):
    """Candidate-target logits only: (N, d) hidden x W[targets] -> (N,).

    Preserves native bias, vocab trimming and logits softcap; float32 math for
    the dot products matches the native float32 loss upcast.
    """
    weight, bias = _head_parts(adapter)
    targets = targets.to(torch.long)
    w = weight[targets].float()                       # (N, d)
    cand = (hidden.float() * w).sum(dim=-1)           # (N,)
    if bias is not None:
        cand = cand + bias[targets].float()
    vocab = getattr(adapter.model, "vocab_size", None) or \
        getattr(getattr(adapter.model, "config", None), "vocab_size", None)
    sc = softcap if softcap is not None else getattr(adapter.model, "logits_softcap", None)
    if sc is not None and sc > 0:
        cand = sc * torch.tanh(cand / sc)
    if vocab is not None:
        # trimming only matters if the head has extra rows; targets are already < vocab
        pass
    return cand


def streaming_lse(adapter, hidden, chunk=4096, softcap=None):
    """Full-vocab log-sum-exp at the scored rows only, streamed in vocab chunks
    (never materializes (N, V)). Returns (N,) float32."""
    weight, bias = _head_parts(adapter)
    N, d = hidden.shape
    V = weight.size(0)
    h = hidden.float()
    m = torch.full((N,), float("-inf"), device=hidden.device, dtype=torch.float32)
    l = torch.zeros(N, device=hidden.device, dtype=torch.float32)
    sc = softcap if softcap is not None else getattr(adapter.model, "logits_softcap", None)
    for v0 in range(0, V, chunk):
        v1 = min(V, v0 + chunk)
        x = h @ weight[v0:v1].float().t()            # (N, C)
        if bias is not None:
            x = x + bias[v0:v1].float()
        if sc is not None and sc > 0:
            x = sc * torch.tanh(x / sc)
        m_chunk = x.max(dim=-1).values
        m_new = torch.maximum(m, m_chunk)
        l = l * torch.exp(m - m_new) + torch.exp(x - m_new.unsqueeze(-1)).sum(dim=-1)
        m = m_new
    return m + torch.log(l)


def exact_nll_from(cand_logits, lse):
    """Exact per-position NLL = logsumexp(full vocab) - candidate logit."""
    return (lse - cand_logits).float()


def near_ties(mean_nlls, tol=1e-6):
    """Options whose mean NLL is within tol of the best (near ties that ranking
    mode could flip). Returns sorted list of (option, margin)."""
    t = torch.as_tensor(mean_nlls, dtype=torch.float32)
    best = t.min()
    return [(i, float(v - best)) for i, v in enumerate(t) if float(v - best) <= tol]


def batched_readback(tensors):
    """One host transfer for a list of device tensors (vs per-item .item())."""
    return [t.item() for t in tensors] if False else torch.stack(
        [t.reshape(-1)[0] if t.numel() else torch.zeros(1, device=t.device) for t in tensors]
    ).tolist() if tensors else []


def score_single_token_question(adapter, prompt_ids, targets, device, pad_token_id,
                                padded_width=None, mode="selected_proj"):
    """Forward one shared prompt once; score all single-token options.

    mode: full_proj_gather (one full-vocab projection of the row + gather),
          selected_proj (project only the last position's hidden row),
          fused_candidate_rank (candidate logits only — ranking),
          fused_candidate_exact (candidate logits + streamed full-vocab LSE).
    Returns dict {mean_nll per option (exact NLL; rank mode uses logit margins),
    winner, mode}.
    """
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    if padded_width is not None and padded_width > ids.size(1):
        ids = F.pad(ids, (0, padded_width - ids.size(1)), value=pad_token_id)
    last = torch.tensor([ids.size(1) - 1], dtype=torch.long, device=device)
    tgts = torch.tensor(targets, dtype=torch.long, device=device)
    if mode == "full_proj_gather":
        allpos = torch.arange(ids.size(1), device=device)
        logits = adapter.project_logits(ids, allpos)  # (T, V): full-vocab projection
        row = logits[-1]                              # (V,) gather the scored position
        cand = row[tgts]
        lse = torch.logsumexp(row.float(), dim=-1)
        nll = (lse - cand.float())
    elif mode == "selected_proj":
        logits = adapter.project_logits(ids, last)  # (1, V)
        row = logits[0]
        cand = row[tgts]
        lse = torch.logsumexp(row.float(), dim=-1)
        nll = lse - cand.float()
    elif mode == "fused_candidate_rank":
        hidden = adapter.hidden_at(ids, last)       # (1, d)
        cand = fused_candidate_logits(adapter, hidden, tgts)  # (C,)
        nll = -cand  # ranking proxy: shared normalizer -> argmin(-logit) == argmin(nll)
    elif mode == "fused_candidate_exact":
        hidden = adapter.hidden_at(ids, last)
        cand = fused_candidate_logits(adapter, hidden, tgts)
        lse = streaming_lse(adapter, hidden)
        nll = exact_nll_from(cand, lse.expand_as(cand))
    else:
        raise ValueError(mode)
    winner = int(torch.argmin(nll).item())
    return {"mean_nll": nll.tolist(), "winner": winner, "mode": mode}
