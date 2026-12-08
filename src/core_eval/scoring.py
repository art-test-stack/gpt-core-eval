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

# Optional forward-only CUDA output-scoring kernel (kernels/output_scoring.cu,
# built via `python -m core_eval.kernels.build_output --install`). When absent
# (CPU/MPS hosts, or not built yet) every mode below uses the PyTorch reference
# composition and records backend_used="torch"; nothing here claims fused-kernel
# performance until the kernel is compiled and benchmarked on GPU.
try:
    import _core_eval_output_scoring as _cuda_out
except ImportError:
    _cuda_out = None


def cuda_output_kernel_available():
    """True when the forward-only CUDA output kernel is built and importable."""
    return _cuda_out is not None


def _resolve_backend(backend):
    """backend: 'auto' | 'torch' | 'cuda'. Returns 'cuda' or 'torch'; strict
    'cuda' raises when the kernel is not available (no silent fallback)."""
    if backend == "cuda" and _cuda_out is None:
        raise RuntimeError(
            "CUDA output-scoring kernel not built; run "
            "`python -m core_eval.kernels.build_output --install` on a host with "
            "nvcc + a CUDA torch build (GPU-side only)")
    if backend == "torch":
        return "torch"
    return "cuda" if _cuda_out is not None else "torch"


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


def _expand_hidden_for_targets(hidden, targets):
    """One shared-prompt hidden row (1, d) with C targets -> (C, d) for the
    (N, D) x (N,) CUDA kernels (the torch path broadcasts instead)."""
    t = targets.numel()
    if hidden.size(0) == 1 and t != 1:
        return hidden.expand(t, -1).contiguous()
    return hidden.contiguous()


def fused_candidate_logits_cuda(adapter, hidden, targets, softcap=None):
    """CUDA kernel: candidate logits only (projection onto candidate weight rows)."""
    weight, bias = _head_parts(adapter)
    sc = softcap if softcap is not None else getattr(adapter.model, "logits_softcap", None)
    return _cuda_out.candidate_logits(
        _expand_hidden_for_targets(hidden, targets), weight,
        targets.to(torch.long).to(hidden.device),
        bias if bias is not None else torch.empty(0, device=hidden.device),
        float(sc or 0.0))


def streaming_lse_cuda(adapter, hidden, softcap=None):
    """CUDA kernel: full-vocab log-sum-exp streamed per row, never (N, V)."""
    weight, bias = _head_parts(adapter)
    sc = softcap if softcap is not None else getattr(adapter.model, "logits_softcap", None)
    return _cuda_out.streaming_lse(
        hidden.contiguous(), weight,
        bias if bias is not None else torch.empty(0, device=hidden.device),
        float(sc or 0.0))


def fused_candidate_nll_cuda(adapter, hidden, targets, softcap=None, exact=True):
    """CUDA kernel: fused candidate scorer; exact=True streams the full-vocab LSE
    in the same kernel and returns lse - cand, exact=False returns -cand (rank)."""
    weight, bias = _head_parts(adapter)
    sc = softcap if softcap is not None else getattr(adapter.model, "logits_softcap", None)
    return _cuda_out.fused_candidate_nll(
        _expand_hidden_for_targets(hidden, targets), weight,
        targets.to(torch.long).to(hidden.device),
        bias if bias is not None else torch.empty(0, device=hidden.device),
        float(sc or 0.0), bool(exact))


def batched_readback(tensors):
    """One host transfer for a list of device tensors (vs per-item .item())."""
    return [t.item() for t in tensors] if False else torch.stack(
        [t.reshape(-1)[0] if t.numel() else torch.zeros(1, device=t.device) for t in tensors]
    ).tolist() if tensors else []


def score_single_token_question(adapter, prompt_ids, targets, device, pad_token_id,
                                padded_width=None, mode="selected_proj", backend="auto"):
    """Forward one shared prompt once; score all single-token options.

    mode: full_proj_gather (one full-vocab projection of the row + gather),
          selected_proj (project only the last position's hidden row),
          fused_candidate_rank (candidate logits only — ranking),
          fused_candidate_exact (candidate logits + streamed full-vocab LSE).
    backend: 'auto' uses the CUDA kernel for the fused modes when built, else
          the PyTorch reference; 'torch' forces the reference; 'cuda' is strict
          (raises when the kernel is not built — no silent fallback).
    Returns dict {mean_nll per option (exact NLL; rank mode uses logit margins),
    winner, mode, backend_used}.
    """
    be = _resolve_backend(backend)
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
        be_used = "torch"
    elif mode == "selected_proj":
        logits = adapter.project_logits(ids, last)  # (1, V)
        row = logits[0]
        cand = row[tgts]
        lse = torch.logsumexp(row.float(), dim=-1)
        nll = lse - cand.float()
        be_used = "torch"
    elif mode == "fused_candidate_rank":
        hidden = adapter.hidden_at(ids, last)       # (1, d)
        if be == "cuda":
            cand = fused_candidate_logits_cuda(adapter, hidden, tgts)  # (C,)
        else:
            cand = fused_candidate_logits(adapter, hidden, tgts)  # (C,)
        nll = -cand  # ranking proxy: shared normalizer -> argmin(-logit) == argmin(nll)
        be_used = be
    elif mode == "fused_candidate_exact":
        hidden = adapter.hidden_at(ids, last)
        if be == "cuda":
            nll = fused_candidate_nll_cuda(adapter, hidden, tgts, exact=True).reshape(-1)
        else:
            cand = fused_candidate_logits(adapter, hidden, tgts)
            lse = streaming_lse(adapter, hidden)
            nll = exact_nll_from(cand, lse.expand_as(cand))
        be_used = be
    else:
        raise ValueError(mode)
    winner = int(torch.argmin(nll).item())
    return {"mean_nll": nll.tolist(), "winner": winner, "mode": mode, "backend_used": be_used}
