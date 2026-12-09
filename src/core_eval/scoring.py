"""Output scoring — exactly two mathematical operations.

  1. Exact conditional NLL at a predictor position: lse(full trimmed vocab) -
     candidate logit. Precision contract (native, gpt-lab@3a2b132 model/gpt.py):
     fp32 dot+bias ROUNDED to the head dtype (projection rounding), softcap
     applied per-op IN the head dtype, then fp32 upcast for the LSE/NLL loss
     math. Used for multi-token/schema positions (score_positions) and as the
     "candidate_exact"/"native" modes of score_single_token_batch.
  2. Candidate-only ranking (-candidate logit) — ONLY for single-token options
     sharing one prompt state, where the full-vocab normalizer is identical
     across options, so argmin(-logit) == argmin(NLL). Never used across
     different predictor states (multi-token/schema always get exact NLL), and
     never computes the full-vocab LSE.

Head behavior (weight/bias, trimmed vocab size, softcap) comes exclusively
from the adapter's explicit head_metadata(); nothing is guessed from
attribute names. The published HF Kernels artifact (kernels/output_scoring/,
loaded via kernels.get_kernel at a pinned revision) implements the same
dtype contract (fp32 accumulation, round to the head dtype, head-dtype
softcap, fp32 loss) and is used only when loadable.
"""

import torch
import torch.nn.functional as F

# The forward-only CUDA output-scoring kernel is an HF Kernels project
# (kernels/output_scoring/, repo-id below) built ONCE per target with the
# official kernel-builder and published to the Hub; it is loaded at a PINNED
# immutable revision via kernels.get_kernel — never compiled or manually
# installed during evaluation or package installation. Until publication
# (OUTPUT_KERNEL_REVISION = None) or on CPU/MPS hosts, every mode below uses
# the PyTorch reference composition and records backend_used="torch".
OUTPUT_KERNEL_REPO = "core-eval/output-scoring"  # [general.hub].repo-id in kernels/output_scoring/build.toml
OUTPUT_KERNEL_REVISION = None  # set to the published commit sha at publish time

_cuda_out = None


def _load_cuda_out():
    """Load the exported output-scoring kernel via kernels.get_kernel at the
    pinned revision. Returns the kernel module, or None when it is not
    published yet / the kernels library is missing / loading failed."""
    global _cuda_out
    if _cuda_out is not None or OUTPUT_KERNEL_REVISION is None:
        return _cuda_out
    try:
        from kernels import get_kernel
        _cuda_out = get_kernel(OUTPUT_KERNEL_REPO, revision=OUTPUT_KERNEL_REVISION)
    except Exception:
        _cuda_out = None
    return _cuda_out


def cuda_output_kernel_available():
    """True when the published output-scoring kernel loads at the pinned revision."""
    return _load_cuda_out() is not None


def _resolve_backend(backend):
    """backend: 'auto' | 'torch' | 'cuda'. Returns 'cuda' or 'torch'; strict
    'cuda' raises when the kernel is not loadable (no silent fallback)."""
    out = _load_cuda_out()
    if backend == "cuda" and out is None:
        raise RuntimeError(
            "CUDA output-scoring kernel not loadable: build and publish it once with "
            "kernel-builder (kernels/output_scoring/) and load via "
            f"kernels.get_kernel({OUTPUT_KERNEL_REPO!r}, revision=<pinned sha>) — set "
            "scoring.OUTPUT_KERNEL_REVISION to the published commit sha")
    if backend == "torch":
        return "torch"
    return "cuda" if out is not None else "torch"


SUPPORTED_HEAD_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _head_parts(adapter):
    """Validated (weight, bias, vocab, softcap) from the adapter's EXPLICIT
    head_metadata() — head behavior is never guessed from attribute names.
    A 2-D weight in a supported float dtype is required; unsupported heads
    (non-2D, quantized, float64, ...) are rejected instead of scored wrong.
    vocab is the TRIMMED vocab size (padded head rows beyond it are excluded
    from the LSE); None means no trimming."""
    meta_fn = getattr(adapter, "head_metadata", None)
    if not callable(meta_fn):
        raise AttributeError(
            "scoring requires the adapter to declare head_metadata() "
            "({weight, bias, vocab_size, softcap}); refusing to guess head "
            "behavior from attribute names")
    meta = meta_fn()
    weight = meta.get("weight")
    if weight is None or weight.dim() != 2:
        raise RuntimeError(f"unsupported lm_head: weight must be 2-D (V, d), got "
                           f"{None if weight is None else tuple(weight.shape)}")
    if weight.dtype not in SUPPORTED_HEAD_DTYPES:
        raise RuntimeError(f"unsupported lm_head dtype {weight.dtype}; supported: "
                           f"{[str(d) for d in SUPPORTED_HEAD_DTYPES]}")
    bias = meta.get("bias")
    if bias is not None and bias.dim() != 1:
        raise RuntimeError("unsupported lm_head bias (must be (V,) or None)")
    vocab = meta.get("vocab_size")
    if vocab is not None:
        vocab = int(vocab)
        if vocab <= 0 or vocab > weight.size(0):
            raise RuntimeError(f"head_metadata vocab_size {vocab} outside weight rows "
                               f"{weight.size(0)}")
    softcap = meta.get("softcap")
    return weight, bias, vocab, (float(softcap) if softcap else None)


def _round_head(x, dtype):
    """Native projection rounding: the lm_head matmul produces logits in the
    head dtype, and the FP32 loss math (LSE/NLL) sees the fp32 upcast of those
    ROUNDED logits. The CUDA kernels apply the identical rounding."""
    return x.to(dtype).float()


def _apply_softcap_head(x, softcap, dtype):
    """Native logits softcap in the HEAD dtype: gpt-lab@3a2b132 (model/gpt.py)
    computes `softcap * tanh(logits / softcap)` on the head-dtype logits
    BEFORE the fp32 upcast, so every op rounds to the head dtype. `x` is the
    fp32 upcast of the already-rounded logit (lossless). Returns fp32."""
    if softcap is None or softcap <= 0:
        return x
    xh = x.to(dtype)
    return (softcap * torch.tanh(xh / softcap)).float()


def _apply_logits_extras(logits, adapter, softcap=None):
    """Preserve native trimming (logits[..., :vocab_size]) and logits softcap."""
    _, _, vocab, sc = _head_parts(adapter)
    if vocab is not None and logits.size(-1) > vocab:
        logits = logits[..., :vocab]
    sc = softcap if softcap is not None else sc
    if sc is not None and sc > 0:
        logits = sc * torch.tanh(logits / sc)
    return logits


def fused_candidate_logits(adapter, hidden, targets, softcap=None):
    """Candidate-target logits only: (N, d) hidden x W[targets] -> (N,).

    Preserves the trimmed-vocab target bounds, native bias, logits softcap and
    the native projection rounding (fp32 dot+bias rounded to the head dtype)
    before the fp32 loss upcast.
    """
    weight, bias, vocab, sc = _head_parts(adapter)
    targets = targets.to(torch.long)
    V = weight.size(0) if vocab is None else vocab
    if targets.numel() and (int(targets.min()) < 0 or int(targets.max()) >= V):
        raise ValueError(f"targets out of bounds for trimmed vocab {V}")
    w = weight[targets]                                  # (N, d) head dtype
    acc = (hidden.float() * w.float()).sum(dim=-1)       # fp32 accumulation
    if bias is not None:
        acc = acc + bias[targets].float()
    cand = _round_head(acc, weight.dtype)                # native projection rounding
    sc = softcap if softcap is not None else sc
    return _apply_softcap_head(cand, sc, weight.dtype)   # softcap in the head dtype


def streaming_lse(adapter, hidden, chunk=4096, softcap=None):
    """Full-TRIMMED-vocab log-sum-exp at the scored rows only, streamed in
    vocab chunks (never materializes (N, V)); padded head rows beyond the
    trimmed vocab are excluded. Each streamed logit is rounded to the head
    dtype (native projection rounding) before the fp32 LSE. Returns (N,)."""
    weight, bias, vocab, sc = _head_parts(adapter)
    N, d = hidden.shape
    V = weight.size(0) if vocab is None else vocab
    h = hidden.float()
    m = torch.full((N,), float("-inf"), device=hidden.device, dtype=torch.float32)
    l = torch.zeros(N, device=hidden.device, dtype=torch.float32)
    sc = softcap if softcap is not None else sc
    for v0 in range(0, V, chunk):
        v1 = min(V, v0 + chunk)
        x = h @ weight[v0:v1].float().t()                # (N, C) fp32
        if bias is not None:
            x = x + bias[v0:v1].float()
        x = _round_head(x, weight.dtype)                 # projection rounding
        x = _apply_softcap_head(x, sc, weight.dtype)     # softcap in the head dtype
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


def _expand_rows_per_choice(hidden, counts):
    """One row per (question, choice): repeat each unique predictor state by
    its choice count. `repeats` must be a TENSOR — a Python list is not a
    valid repeat_interleave argument."""
    repeats = torch.as_tensor(counts, dtype=torch.long, device=hidden.device)
    return hidden.repeat_interleave(repeats, dim=0).contiguous()


def _head_args_trimmed(adapter, hidden, softcap):
    """Device-agnostic head args: validate via head_metadata and TRIM the
    weight/bias to the metadata vocab size (padded head rows never enter the
    LSE). Returns (weight_trimmed, bias_f32_or_empty, softcap_float)."""
    weight, bias, vocab, sc = _head_parts(adapter)
    if vocab is not None:
        weight = weight[:vocab]
        if bias is not None:
            bias = bias[:vocab]
    b = bias.to(torch.float32).contiguous() if bias is not None else \
        torch.empty(0, device=hidden.device, dtype=torch.float32)
    sc = softcap if softcap is not None else sc
    return weight.contiguous(), b, float(sc or 0.0)


def _cuda_head_args(adapter, hidden, softcap):
    """Validate the head for the CUDA kernels and enforce the mixed-dtype
    contract: hidden and weight must be CUDA tensors on the same device with
    the SAME supported dtype; the kernels accumulate in fp32 and round the
    logit to that dtype (native projection rounding), exactly like the
    PyTorch reference. Returns the trimmed args from _head_args_trimmed."""
    weight, _, _, _ = _head_parts(adapter)
    if not hidden.is_cuda:
        raise RuntimeError("CUDA scoring kernels require CUDA hidden states")
    if weight.device != hidden.device:
        raise RuntimeError(f"lm_head weight on {weight.device} but hidden on {hidden.device}")
    if weight.dtype != hidden.dtype:
        raise RuntimeError(
            f"CUDA scoring contract requires hidden and lm_head weight in the same dtype, "
            f"got hidden={hidden.dtype} weight={weight.dtype} (fp32 accumulation + rounding "
            f"happen inside the kernel)")
    return _head_args_trimmed(adapter, hidden, softcap)


def fused_candidate_nll_cuda(adapter, hidden, targets, softcap=None, exact=True):
    """CUDA kernel: the actual fused candidate scorer; exact=True streams the
    full-vocab LSE in the SAME kernel launch and returns lse - cand,
    exact=False returns -cand (candidate-only ranking, shared normalizer —
    only valid for single-token options sharing one prompt state)."""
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
    if E == 0:
        return []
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
            weight, bias, sc = _cuda_head_args(adapter, hidden, None)
            counts = [len(t) for t in targets_per_q]
            tg_all = torch.cat([torch.as_tensor(t, dtype=torch.long, device=device)
                                for t in targets_per_q])
            # candidate logits need one row per (question, choice) ...
            hidden_rep = _expand_rows_per_choice(hidden, counts)
            cand_all = _cuda_out.candidate_logits(hidden_rep, weight, tg_all, bias, sc)
            # ... but the full-vocab LSE is computed ONCE per unique predictor
            # state (the E prompt rows) and reused across that question's
            # choices; rank mode never computes it
            lse = _cuda_out.streaming_lse(hidden, weight, bias, sc) \
                if mode == "candidate_exact" else None
            off = 0
            for e in range(E):
                c = counts[e]
                cand = cand_all[off:off + c]
                nll_rows.append((lse[e] - cand) if lse is not None else (-cand))
                off += c
            be_used = "cuda"
            kind = "nll" if mode == "candidate_exact" else "ranking_proxy"
        else:
            # the shared full-vocab LSE is computed ONCE for all E question rows
            # and ONLY for exact scoring — candidate_rank never computes it
            lse = streaming_lse(adapter, hidden) if mode == "candidate_exact" else None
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
                    softcap=None):
    """Exact conditional NLLs at selected predictor positions of a (possibly
    multi-token) batch — the ONLY operation for arbitrary predictor states;
    candidate-only ranking is never applied across different states.

    input_ids: (R, W) padded rows; flat_positions: flat indices into (R*W) of
    the predictor positions; targets: the (N,) next-token ids.

    torch backend: hidden states at the predictor positions (projection
    skipped via the adapter capability), candidate logits + streamed
    full-trimmed-vocab LSE (the PyTorch reference composition of the fused
    kernel). cuda backend: the ACTUAL fused CUDA NLL kernel (one launch, LSE
    streamed in the same kernel) — not project_logits+CE and not separate
    candidate/LSE calls.

    Returns (nll (N,) float32 device tensor, kind, projection_skipped).
    """
    be = _resolve_backend(backend)
    flat = flat_positions.to(torch.long)
    tg = targets.to(torch.long)
    proj_skipped = bool(getattr(adapter, "hidden_at_skips_projection", False))
    hidden = adapter.hidden_at(input_ids, flat)                 # projection skipped
    if be == "cuda":
        nll = fused_candidate_nll_cuda(adapter, hidden, tg, softcap=softcap, exact=True)
        return nll.reshape(-1).float(), "nll", proj_skipped
    cand = fused_candidate_logits(adapter, hidden, tg, softcap=softcap)
    lse = streaming_lse(adapter, hidden, softcap=softcap)
    return exact_nll_from(cand, lse), "nll", proj_skipped
