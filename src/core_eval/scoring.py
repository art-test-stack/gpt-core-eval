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


SUPPORTED_HEAD_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _head_parts(adapter):
    """The native lm_head weight/bias, validated: a 2-D weight in a supported
    float dtype. Unsupported heads (non-2D, quantized, float64, ...) are
    rejected with a clear error instead of being scored silently wrong."""
    lm_head = getattr(adapter.model, "lm_head", None)
    if lm_head is None:
        raise AttributeError("fused scoring requires model.lm_head")
    weight = getattr(lm_head, "weight", None)
    if weight is None or weight.dim() != 2:
        raise RuntimeError(f"unsupported lm_head: weight must be 2-D (V, d), got "
                           f"{None if weight is None else tuple(weight.shape)}")
    if weight.dtype not in SUPPORTED_HEAD_DTYPES:
        raise RuntimeError(f"unsupported lm_head dtype {weight.dtype}; supported: "
                           f"{[str(d) for d in SUPPORTED_HEAD_DTYPES]}")
    bias = getattr(lm_head, "bias", None)
    if bias is not None and bias.dim() != 1:
        raise RuntimeError("unsupported lm_head bias (must be (V,) or None)")
    return weight, bias


def _model_vocab(adapter):
    model = adapter.model
    return getattr(model, "vocab_size", None) or getattr(getattr(model, "config", None),
                                                         "vocab_size", None)


def _model_softcap(adapter):
    model = adapter.model
    sc = getattr(model, "logits_softcap", None)
    if sc is None:
        sc = getattr(getattr(model, "config", None), "logits_softcap", None)
    return float(sc) if sc else None


def _apply_logits_extras(logits, adapter, softcap=None):
    """Preserve native trimming (logits[..., :vocab_size]) and logits softcap."""
    vocab = _model_vocab(adapter)
    if vocab is not None and logits.size(-1) > vocab:
        logits = logits[..., :vocab]
    sc = softcap if softcap is not None else _model_softcap(adapter)
    if sc is not None and sc > 0:
        logits = sc * torch.tanh(logits / sc)
    return logits


def fused_candidate_logits(adapter, hidden, targets, softcap=None):
    """Candidate-target logits only: (N, d) hidden x W[targets] -> (N,).

    Preserves native bias, vocab trimming and logits softcap; float32 math for
    the dot products matches the native float32 loss upcast (stock upcasts
    logits to float32 before the loss).
    """
    weight, bias = _head_parts(adapter)
    targets = targets.to(torch.long)
    vocab = _model_vocab(adapter)
    if vocab is not None and targets.numel():
        if int(targets.min()) < 0 or int(targets.max()) >= vocab:
            raise ValueError(f"targets out of bounds for vocab {vocab}")
    w = weight[targets].float()                       # (N, d)
    cand = (hidden.float() * w).sum(dim=-1)           # (N,)
    if bias is not None:
        cand = cand + bias[targets].float()
    sc = softcap if softcap is not None else _model_softcap(adapter)
    if sc is not None and sc > 0:
        cand = sc * torch.tanh(cand / sc)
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
    sc = softcap if softcap is not None else _model_softcap(adapter)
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


def _cuda_head_args(adapter, hidden, softcap):
    """Validate the head for the CUDA kernels: CUDA tensors on the same device,
    matching supported dtype, 2-D weight. Returns (weight, bias_f32_or_empty,
    softcap_float)."""
    weight, bias = _head_parts(adapter)
    if not hidden.is_cuda:
        raise RuntimeError("CUDA scoring kernels require CUDA hidden states")
    if weight.device != hidden.device:
        raise RuntimeError(f"lm_head weight on {weight.device} but hidden on {hidden.device}")
    if weight.dtype != hidden.dtype:
        # mixed precision is handled by float32 accumulation in the kernel, but
        # the two operands must still be a supported float dtype pair
        if weight.dtype not in SUPPORTED_HEAD_DTYPES or hidden.dtype not in SUPPORTED_HEAD_DTYPES:
            raise RuntimeError(f"unsupported dtype pair hidden={hidden.dtype} weight={weight.dtype}")
    b = bias.to(torch.float32).contiguous() if bias is not None else \
        torch.empty(0, device=hidden.device, dtype=torch.float32)
    sc = softcap if softcap is not None else _model_softcap(adapter)
    return weight.contiguous(), b, float(sc or 0.0)


def fused_candidate_logits_cuda(adapter, hidden, targets, softcap=None):
    """CUDA kernel: candidate logits only (projection onto candidate weight rows)."""
    weight, bias, sc = _cuda_head_args(adapter, hidden, softcap)
    return _cuda_out.candidate_logits(
        _expand_hidden_for_targets(hidden, targets), weight,
        targets.to(torch.long).to(hidden.device), bias, sc)


def streaming_lse_cuda(adapter, hidden, softcap=None):
    """CUDA kernel: full-vocab log-sum-exp streamed per row, never (N, V)."""
    weight, bias, sc = _cuda_head_args(adapter, hidden, softcap)
    return _cuda_out.streaming_lse(hidden.contiguous(), weight, bias, sc)


def fused_candidate_nll_cuda(adapter, hidden, targets, softcap=None, exact=True):
    """CUDA kernel: the actual fused candidate scorer; exact=True streams the
    full-vocab LSE in the SAME kernel launch and returns lse - cand,
    exact=False returns -cand (ranking proxy, shared normalizer)."""
    weight, bias, sc = _cuda_head_args(adapter, hidden, softcap)
    return _cuda_out.fused_candidate_nll(
        _expand_hidden_for_targets(hidden, targets), weight,
        targets.to(torch.long).to(hidden.device), bias, sc, bool(exact))


def batched_readback(tensors):
    """One host transfer for a list of device tensors (vs per-item .item()):
    concatenates on device, then a single .cpu()/.tolist()."""
    if not tensors:
        return []
    flat = torch.cat([t.detach().reshape(-1).to(torch.float32) for t in tensors])
    return flat.cpu().tolist()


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
    # last REAL prompt position — computed before any right-padding, so padding
    # can never move the scored position to the padded width
    last = torch.tensor([len(prompt_ids) - 1], dtype=torch.long, device=device)
    if padded_width is not None and padded_width > ids.size(1):
        ids = F.pad(ids, (0, padded_width - ids.size(1)), value=pad_token_id)
    tgts = torch.tensor(targets, dtype=torch.long, device=device)
    if mode == "full_proj_gather":
        allpos = torch.arange(ids.size(1), device=device)
        logits = adapter.project_logits(ids, allpos)  # (T, V): full-vocab projection
        row = logits[int(last[0])]                    # (V,) gather the last REAL prompt position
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
    kind = "ranking_proxy" if mode == "fused_candidate_rank" else "nll"
    return {"mean_nll": nll.tolist(), "winner": winner, "mode": mode,
            "backend_used": be_used, "kind": kind}


# -----------------------------------------------------------------------------
# Batched single-token scoring: ONE prompt row + ONE head row per question
# -----------------------------------------------------------------------------

def score_single_token_batch(adapter, prompts, targets_per_q, pad_token_id, device,
                             padded_width=None, mode="native", backend="auto", stats=None):
    """Score many single-token questions in one forward + one head projection.

    prompts: list of prompt token lists (one per eligible question);
    targets_per_q: list of per-option target token ids (option order preserved).

    Exactly ONE prompt row per question is forwarded and exactly ONE head row
    per question is projected (the last REAL prompt position), however many
    options the question has. Modes:
      - "native"           : project the last positions through the native
                             lm_head -> (E, V) logits; per question gather the
                             candidate columns and compute the exact NLL with
                             ONE shared logsumexp over that single row.
      - "candidate_rank"   : candidate-target logits only; ranking proxy
                             (-logit; the full-vocab normalizer is shared
                             across the options of one prompt). NOT an NLL.
      - "candidate_exact"  : candidate logits + ONE shared full-vocab LSE per
                             question row (streamed; CUDA: the fused kernel),
                             exact NLL = lse - cand.
    backend: 'auto' | 'torch' | 'cuda' (cuda = strict fused CUDA kernel).
    Returns list of per-question dicts {mean_nll, winner, mode, backend_used, kind}.
    """
    if mode not in ("native", "candidate_rank", "candidate_exact"):
        raise ValueError(mode)
    be = _resolve_backend(backend)
    E = len(prompts)
    nll_rows = []
    from .data import stack_sequences
    ids = stack_sequences(prompts, pad_token_id)
    if padded_width is not None and padded_width > ids.size(1):
        ids = F.pad(ids, (0, padded_width - ids.size(1)), value=pad_token_id)
    if stats is not None:
        stats.add(ids.size(0), ids.size(1), sum(len(p) for p in prompts), projected=E)
    ids = ids.to(device)
    width = ids.size(1)
    last_real = torch.tensor([len(p) - 1 for p in prompts], dtype=torch.long, device=device)
    flat = torch.arange(E, device=device) * width + last_real   # one head row per question

    if mode == "native":
        logits = adapter.project_logits(ids, flat)              # (E, V) native head
        for e in range(E):
            row = logits[e].float()
            tg = torch.as_tensor(targets_per_q[e], dtype=torch.long, device=device)
            cand = row[tg]
            lse = torch.logsumexp(row, dim=-1)                   # ONE shared LSE per question
            nll_rows.append(lse - cand)
        be_used, kind = "torch", "nll"
    else:
        hidden = adapter.hidden_at(ids, flat)                    # (E, d), projection skipped
        if be == "cuda":
            cand_rows = []
            for e in range(E):
                tg = torch.as_tensor(targets_per_q[e], dtype=torch.long, device=device)
                if mode == "candidate_exact":
                    nll_rows.append(fused_candidate_nll_cuda(adapter, hidden[e:e + 1], tg,
                                                             exact=True).reshape(-1))
                else:
                    cand_rows.append(fused_candidate_logits_cuda(adapter, hidden[e:e + 1], tg))
            if mode == "candidate_exact":
                be_used, kind = "cuda", "nll"
            else:
                nll_rows = [-c for c in cand_rows]
                be_used, kind = "cuda", "ranking_proxy"
        else:
            lse = streaming_lse(adapter, hidden)                 # (E,) ONE LSE per question
            for e in range(E):
                tg = torch.as_tensor(targets_per_q[e], dtype=torch.long, device=device)
                cand = fused_candidate_logits(adapter, hidden[e:e + 1], tg)
                if mode == "candidate_exact":
                    nll_rows.append((lse[e] - cand).reshape(-1))     # shared LSE row e
                else:
                    nll_rows.append((-cand).reshape(-1))
            be_used = "torch"
            kind = "nll" if mode == "candidate_exact" else "ranking_proxy"

    proj_skipped = bool(getattr(adapter, "hidden_at_skips_projection", False))
    out = []
    for e in range(E):
        nll = nll_rows[e]
        winner = int(torch.argmin(nll).item())
        out.append({"mean_nll": nll.tolist(), "winner": winner, "mode": mode,
                    "backend_used": be_used, "kind": kind,
                    "projection_skipped": proj_skipped})
    return out


# -----------------------------------------------------------------------------
# Multi-token / schema scoring at selected predictor positions
# -----------------------------------------------------------------------------

def score_positions(adapter, input_ids, flat_positions, targets, backend="auto",
                    exact=True, softcap=None):
    """NLLs at selected predictor positions of a (possibly multi-token) batch.

    input_ids: (R, W) padded rows; flat_positions: flat indices into (R*W) of
    the predictor positions; targets: the (N,) next-token ids.

    torch backend: hidden states at the predictor positions (projection
    skipped via the adapter capability), candidate logits + streamed full-vocab
    LSE (the PyTorch reference composition of the fused kernel).
    cuda backend: the ACTUAL fused CUDA NLL kernel (one launch, LSE streamed in
    the same kernel) — not project_logits+CE and not separate candidate/LSE
    calls. exact=False returns the ranking proxy -cand.

    Returns (nll (N,) float32 device tensor, kind).
    """
    be = _resolve_backend(backend)
    flat = flat_positions.to(torch.long)
    tg = targets.to(torch.long)
    proj_skipped = bool(getattr(adapter, "hidden_at_skips_projection", False))
    if be == "cuda":
        hidden = adapter.hidden_at(input_ids, flat)             # projection skipped
        nll = fused_candidate_nll_cuda(adapter, hidden, tg, softcap=softcap, exact=exact)
        return nll.reshape(-1).float(), ("nll" if exact else "ranking_proxy"), proj_skipped
    hidden = adapter.hidden_at(input_ids, flat)
    cand = fused_candidate_logits(adapter, hidden, tg, softcap=softcap)
    if not exact:
        return (-cand).float(), "ranking_proxy", proj_skipped
    lse = streaming_lse(adapter, hidden, softcap=softcap)
    return exact_nll_from(cand, lse), "nll", proj_skipped
