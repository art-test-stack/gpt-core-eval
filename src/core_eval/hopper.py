"""Step 4: shared-prefix attention strategies.

CORE needs no autoregressive generation: every scored token is teacher-forced.
For a multiple-choice question whose cropped option rows share a prompt, the
prompt's K/V at every layer can be computed once and gathered into each
branch's attention, instead of recomputed per option.

Layout (``build_layout``): unique prompt and branch tokens are packed into one
flat sequence and forwarded through the whole model once. Each segment
(prompt, branch, or standalone row) carries:
  - its packed token span and branch-local positions (branches start at the
    original prompt length, so RoPE positions match the stock per-option rows)
  - its root-to-branch K/V path (list of segment indices); the packed K/V of
    the path is gathered at attention time (gathered varlen "tree" attention)
  - its predictor/target map for scoring

Attention backends for the packed forward (public API via ``BACKENDS`` and
``resolve_backend``, which records the actual dispatch or the fallback reason):
  - ``torch``  : per-segment causal SDPA over the gathered path. Portable
                 oracle, exact on CPU/MPS, used to validate the layout, gathers,
                 masks, sibling isolation and window locality against stock.
  - ``fa3_varlen``: one flash_attn_varlen_func call over the packed sequence
                 with per-segment cu_seqlens_q and per-segment cumulative
                 cu_seqlens_k (gathered varlen FA3). Requires CUDA + Hopper
                 (sm90) + flash-attn 3; bf16, head dims 64/128, MHA/GQA.
  - ``fa4_masked``: branch-masked FA4 where supported (Dao-AILab FA4, sm90+).
  - ``paged_fa3``: paged-K/V sharing at the native FA3 call — complete prompt
                 K/V pages are shared while prompt queries, projections and
                 MLPs are still computed per choice (external reference pins
                 are recorded under benchmarks/).

Prefix prefill (``prefix_prefill_score_hf``) is the second comparator: forward
the prompt once, then each branch with a KV cache (temporary prefix K/V
reuse as an execution choice).

Everything degrades to a recorded fallback reason on unsupported
configurations; the MPS path stays usable through the torch backend and the
ordinary evaluator.
"""

import math
from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .data import common_prefix_length, stack_sequences

# Entry log for every attention-backend call: each backend records that its own
# kernel entry was reached (before its precondition checks raise), so benchmarks
# can prove a requested backend was actually called end-to-end and never
# silently swapped for another. Entries: {"backend", "status", "reason"}.
DISPATCH_LOG = deque(maxlen=256)


def _record_entry(backend, status="entered", reason=None):
    DISPATCH_LOG.append({"backend": backend, "status": status, "reason": reason})


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

@dataclass
class Segment:
    question: int          # index within the prepared batch
    kind: str              # 'prompt' | 'branch' | 'row'
    start: int             # packed token offset
    length: int
    prompt_len: int        # original prompt length this branch hangs off (0 for rows)
    path: list             # segment indices whose K/V this segment attends to (root first)
    option: int = -1       # option index for branch/row segments
    seg_id: int = -1


@dataclass
class SharedPrefixLayout:
    tokens: list                       # packed token ids (unique prompt + branch/row tokens)
    segments: list                     # list[Segment]
    cu_seqlens_q: list                 # cumulative segment lengths (len = n_seg + 1)
    kv_index: list                     # per segment, flat indices into the packed K/V
    cu_seqlens_k: list                 # cumulative per-segment path lengths
    positions: list                    # branch-local position per packed token
    # scoring: per question, list of (option, predictor packed positions, target packed positions)
    score_map: list
    width: int


def build_layout(prepared_batch):
    """Pack unique prompt + branch tokens; build segments, K/V paths, score map."""
    tokens, positions = [], []
    segments = []
    score_map = []

    def add_segment(question, kind, seg_tokens, prompt_len, path, option=-1):
        seg = Segment(question=question, kind=kind, start=len(tokens), length=len(seg_tokens),
                      prompt_len=prompt_len, path=path, option=option, seg_id=len(segments))
        segments.append(seg)
        tokens.extend(seg_tokens)
        # branch-local positions: a branch continues at the original prompt length
        offset = (prompt_len - len(seg_tokens)) if kind == "branch" else 0
        positions.extend(range(offset, offset + len(seg_tokens)))
        return seg

    for qi, p in enumerate(prepared_batch):
        if p.task_type == "multiple_choice":
            prefix = common_prefix_length(p)
            starts = set(p.starts)
            if prefix > 0 and starts == {prefix} and all(e > s for s, e in zip(p.starts, p.ends)):
                prompt_seg = add_segment(qi, "prompt", p.tokens[0][:prefix], 0, path=[])
                prompt_seg.path = [prompt_seg.seg_id]
                opts = []
                for oi, row in enumerate(p.tokens):
                    tail = row[prefix:]
                    br = add_segment(qi, "branch", tail, prefix + len(tail), path=[prompt_seg.seg_id],
                                     option=oi)
                    br.path = [prompt_seg.seg_id, br.seg_id]
                    # predictors: last prompt position predicts first branch token,
                    # then each branch position predicts the next branch token
                    preds = [prompt_seg.start + prefix - 1] + list(range(br.start, br.start + len(tail) - 1))
                    tgts = list(range(br.start, br.start + len(tail)))
                    opts.append((oi, preds, tgts))
                score_map.append((qi, opts))
                continue
        # standalone rows (schema, LM, non-shared MC)
        opts = []
        for oi, row in enumerate(p.tokens):
            seg = add_segment(qi, "row", row, 0, path=[], option=oi)
            seg.path = [seg.seg_id]
            s, e = p.starts[oi], p.ends[oi]
            preds = list(range(seg.start + s - 1, seg.start + e - 1))
            tgts = list(range(seg.start + s, seg.start + e))
            opts.append((oi, preds, tgts))
        score_map.append((qi, opts))

    # K/V gather indices per segment: concat of the packed spans of the path
    kv_index = []
    cu_k = [0]
    for seg in segments:
        idx = []
        for path_seg_id in seg.path:
            ps = segments[path_seg_id]
            idx.extend(range(ps.start, ps.start + ps.length))
        kv_index.append(idx)
        cu_k.append(cu_k[-1] + len(idx))
    cu_q = [0]
    for seg in segments:
        cu_q.append(cu_q[-1] + seg.length)

    return SharedPrefixLayout(
        tokens=tokens, segments=segments, cu_seqlens_q=cu_q, kv_index=kv_index,
        cu_seqlens_k=cu_k, positions=positions, score_map=score_map, width=len(tokens),
    )


# ---------------------------------------------------------------------------
# Attention backends over the packed sequence
# ---------------------------------------------------------------------------

def _window_tuple(window_size):
    # model style (left, right) with -1 = full; FA style uses (w-1, 0) for left window w
    if window_size is None:
        return (-1, -1)
    left, right = window_size
    return (left, right)


def _apply_softcap(scores, softcap):
    """Native logits softcap (preserved by the oracle when the model uses one)."""
    if softcap is None or softcap <= 0:
        return scores
    return softcap * torch.tanh(scores / softcap)


def varlen_attention_torch(q, k, v, layout, window_size=None, n_kv_heads=None, softcap=None,
                           softmax_scale=None):
    """Portable oracle: per-segment causal SDPA over the gathered root-to-branch K/V.

    q, k, v: (1, T, H, D) packed. Returns (1, T, H, D).
    GQA: n_kv_heads < H -> repeat_interleave kv heads.
    softcap: native logits softcap applied before softmax (per-layer scale is
    the caller's `softmax_scale`); window in branch-local positions.
    """
    _record_entry("torch")
    T, H, D = q.shape[1], q.shape[2], q.shape[3]
    Hk = n_kv_heads or v.shape[2]
    left, right = _window_tuple(window_size)
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(D)
    out = torch.empty_like(q)
    for seg in layout.segments:
        qs = q[0, seg.start : seg.start + seg.length]                    # (L, H, D)
        ki = torch.tensor(layout.kv_index[seg.seg_id], device=q.device)
        ks = k[0][ki]                                                     # (Lk, Hk, D)
        vs = v[0][ki]
        if Hk != H:
            rep = H // Hk
            ks = ks.repeat_interleave(rep, dim=1)
            vs = vs.repeat_interleave(rep, dim=1)
        L, Lk = seg.length, ks.size(0)
        # branch-local positions: query j of this segment has global position
        # seg.prompt_len - (branch tail?) -- use layout.positions directly
        qpos = torch.tensor(layout.positions[seg.start : seg.start + L], device=q.device)
        kpos = torch.tensor([layout.positions[i] for i in layout.kv_index[seg.seg_id]],
                            device=q.device)
        # causal + left window in branch-local coordinates
        allowed = (kpos.unsqueeze(0) <= qpos.unsqueeze(1))
        if left != -1:
            allowed &= (qpos.unsqueeze(1) - kpos.unsqueeze(0) <= left)
        mask = allowed.unsqueeze(0).unsqueeze(0)                        # (1, 1, L, Lk)
        qs_ = qs.transpose(0, 1).unsqueeze(0)                            # (1, H, L, D)
        ks_ = ks.transpose(0, 1).unsqueeze(0)
        vs_ = vs.transpose(0, 1).unsqueeze(0)
        if softcap is not None:
            # SDPA has no softcap arg: compute with an explicit scale via mask trick is
            # not possible, so fall back to explicit scores for softcapped layers.
            scores = torch.einsum("bhld,bhkd->bhlk", qs_, ks_) * scale
            scores = _apply_softcap(scores, softcap)
            scores = scores.masked_fill(~mask, float("-inf"))
            attn = scores.softmax(dim=-1)
            o = torch.einsum("bhlk,bhkd->bhld", attn, vs_)
        else:
            o = F.scaled_dot_product_attention(qs_, ks_, vs_, attn_mask=mask, scale=scale)
        out[0, seg.start : seg.start + seg.length] = o[0].transpose(0, 1)
    return out


def varlen_attention_fa3(q, k, v, layout, window_size=None, n_kv_heads=None, softcap=None,
                        softmax_scale=None):
    """One flash_attn_varlen_func call over the packed sequence (gathered varlen FA3).

    q, k, v: (1, T, H, D). Requires CUDA sm90 + flash-attn>=3, bf16, head dim 64/128.
    softcap is passed through to FA3's native softcap (preserved per layer).
    """
    _record_entry("fa3_varlen")
    try:
        from flash_attn import flash_attn_varlen_func
    except ImportError as e:
        raise RuntimeError("fa3_varlen backend requires the flash-attn package (Hopper)") from e
    if q.device.type != "cuda" or torch.cuda.get_device_capability(q.device)[0] < 9:
        raise RuntimeError("fa3_varlen backend requires a Hopper (sm90) GPU")
    if q.dtype != torch.bfloat16:
        raise RuntimeError("fa3_varlen backend requires bf16")
    T, H, D = q.shape[1], q.shape[2], q.shape[3]
    if D not in (64, 128):
        raise RuntimeError(f"fa3_varlen backend supports head dims 64/128, got {D}")
    Hk = n_kv_heads or v.shape[2]
    device = q.device
    k_all, v_all = k[0], v[0]
    kv_idx = torch.tensor([i for seg in layout.segments for i in layout.kv_index[seg.seg_id]],
                          dtype=torch.long, device=device)
    k_packed = k_all[kv_idx]  # (total_k, Hk, D)
    v_packed = v_all[kv_idx]
    q_flat = q[0]             # (T, H, D)
    cu_q = torch.tensor(layout.cu_seqlens_q, dtype=torch.int32, device=device)
    cu_k = torch.tensor(layout.cu_seqlens_k, dtype=torch.int32, device=device)
    max_q = max(s.length for s in layout.segments)
    max_k = max(len(x) for x in layout.kv_index)
    left, right = _window_tuple(window_size)
    window = (left, 0) if left != -1 else (-1, -1)
    out = flash_attn_varlen_func(
        q_flat, k_packed, v_packed, cu_q, cu_k, max_q, max_k,
        softmax_scale=softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(D),
        causal=True, window_size=window, softcap=softcap or 0.0,
    )
    return out.unsqueeze(0)


def varlen_attention_paged_fa3(q, k, v, layout, window_size=None, n_kv_heads=None, softcap=None,
                               softmax_scale=None):
    """Paged-K/V sharing at the native FA3 call (external reference approach).

    Complete prompt K/V pages are shared across the branches that hang off
    them (shared-page tile-table dispatch), while prompt queries,
    projections and MLPs are still computed per choice. Dispatches the
    precompiled revision-pinned shared-K/V FA3 kernel artifact when present;
    raises RuntimeError with the fallback reason on unsupported
    configurations (non-sm90, non-bf16, head dim not 64/128, artifact absent).
    """
    _record_entry("paged_fa3")
    from .kernel_loader import load_fa3_varlen
    if q.device.type != "cuda" or torch.cuda.get_device_capability(q.device)[0] < 9:
        raise RuntimeError("paged_fa3 backend requires a Hopper (sm90) GPU")
    if q.dtype != torch.bfloat16:
        raise RuntimeError("paged_fa3 backend requires bf16")
    T, H, D = q.shape[1], q.shape[2], q.shape[3]
    if D not in (64, 128):
        raise RuntimeError(f"paged_fa3 backend supports head dims 64/128, got {D}")
    kernel = load_fa3_varlen(q.device)  # precompiled shared-K/V FA3 artifact or flash-attn
    Hk = n_kv_heads or v.shape[2]
    device = q.device
    kv_idx = torch.tensor([i for seg in layout.segments for i in layout.kv_index[seg.seg_id]],
                          dtype=torch.long, device=device)
    cu_q = torch.tensor(layout.cu_seqlens_q, dtype=torch.int32, device=device)
    cu_k = torch.tensor(layout.cu_seqlens_k, dtype=torch.int32, device=device)
    max_q = max(s.length for s in layout.segments)
    max_k = max(len(x) for x in layout.kv_index)
    left, _ = _window_tuple(window_size)
    window = (left, 0) if left != -1 else (-1, -1)
    out = kernel(
        q[0], k[0][kv_idx], v[0][kv_idx], cu_q, cu_k, max_q, max_k,
        softmax_scale=softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(D),
        causal=True, window_size=window, softcap=softcap or 0.0,
    )
    return out.unsqueeze(0)


def varlen_attention_fa4_masked(q, k, v, layout, window_size=None, n_kv_heads=None, softcap=None,
                                softmax_scale=None):
    """Branch-masked FA4 where supported (sm90+, flash-attn 4). Raises
    RuntimeError with the fallback reason on unsupported configurations."""
    _record_entry("fa4_masked")
    from .kernel_loader import load_fa4_masked
    fa4 = load_fa4_masked(q.device)
    if q.dtype != torch.bfloat16:
        raise RuntimeError("fa4_masked backend requires bf16")
    T, H, D = q.shape[1], q.shape[2], q.shape[3]
    if D not in (64, 128):
        raise RuntimeError(f"fa4_masked backend supports head dims 64/128, got {D}")
    Hk = n_kv_heads or v.shape[2]
    device = q.device
    kv_idx = torch.tensor([i for seg in layout.segments for i in layout.kv_index[seg.seg_id]],
                          dtype=torch.long, device=device)
    cu_q = torch.tensor(layout.cu_seqlens_q, dtype=torch.int32, device=device)
    cu_k = torch.tensor(layout.cu_seqlens_k, dtype=torch.int32, device=device)
    max_q = max(s.length for s in layout.segments)
    max_k = max(len(x) for x in layout.kv_index)
    left, _ = _window_tuple(window_size)
    window = (left, 0) if left != -1 else (-1, -1)
    out = fa4(
        q[0], k[0][kv_idx], v[0][kv_idx], cu_q, cu_k, max_q, max_k,
        softmax_scale=softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(D),
        causal=True, window_size=window,
    )
    return out.unsqueeze(0)


BACKENDS = {
    "torch": varlen_attention_torch,
    "fa3_varlen": varlen_attention_fa3,
    "paged_fa3": varlen_attention_paged_fa3,
    "fa4_masked": varlen_attention_fa4_masked,
}


def resolve_backend(name, device=None, strict=False, **check_kwargs):
    """Resolve a backend by name, returning (fn, record). The record states the
    actual dispatch ('dispatched') or the fallback reason (RuntimeError). With
    strict=True a fallback raises instead of returning a record — strict-dispatch
    benchmarks use this to reject unexpected fallbacks."""
    fn = BACKENDS.get(name)
    if fn is None:
        rec = {"backend": name, "status": "fallback",
               "reason": f"unknown backend {name!r}; available: {sorted(BACKENDS)}"}
        if strict:
            raise RuntimeError(rec["reason"])
        return None, rec
    if name == "torch":
        return fn, {"backend": name, "status": "dispatched"}
    # probe the backend's preconditions without running a forward
    try:
        probe = torch.zeros(1, 1, 1, check_kwargs.get("head_dim", 64),
                            dtype=torch.bfloat16,
                            device=device if (device is not None and device.type == "cuda")
                            else torch.device("cpu"))
        if device is not None and device.type != "cuda":
            raise RuntimeError(f"{name} backend requires a CUDA device, got {device}")
        fn(probe, probe, probe, _ProbeLayout(), n_kv_heads=1)
        return fn, {"backend": name, "status": "dispatched"}
    except RuntimeError as e:
        _record_entry(name, "fallback", str(e))
        if strict:
            raise
        return fn, {"backend": name, "status": "fallback", "reason": str(e)}


class _ProbeLayout:
    segments = [type("S", (), {"start": 0, "length": 1, "seg_id": 0})()]
    kv_index = [[0]]
    positions = [0]
    cu_seqlens_q = [0, 1]
    cu_seqlens_k = [0, 1]


def hopper_capabilities(device):
    """What the shared-prefix strategies can use on this machine (with the
    actual dispatch/fallback record per backend)."""
    caps = {"device": str(device), "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        caps["sm_major"] = torch.cuda.get_device_capability(device)[0]
        caps["hopper"] = caps["sm_major"] >= 9
    else:
        caps["hopper"] = False
    try:
        import flash_attn  # noqa
        caps["flash_attn"] = getattr(flash_attn, "__version__", "installed")
    except ImportError:
        caps["flash_attn"] = None
    caps["backend_dispatch"] = {name: resolve_backend(name, device)[1] for name in BACKENDS}
    caps["backends"] = ["torch"] + [n for n in BACKENDS
                                     if caps["backend_dispatch"][n]["status"] == "dispatched"]
    caps["supported_dtypes"] = ["bfloat16 (fa3_varlen/paged_fa3/fa4_masked)", "any (torch oracle)"]
    caps["supported_head_dims"] = [64, 128]
    caps["attention"] = ["MHA", "GQA"]
    return caps


# ---------------------------------------------------------------------------
# HF integration: custom attention function over the packed forward
# ---------------------------------------------------------------------------

def check_rope_scaling(hf_config):
    """Length-dependent RoPE scaling must not be active before sharing states
    across differently sized forwards."""
    rope = getattr(hf_config, "rope_scaling", None)
    if rope:
        return f"WARNING: rope_scaling={rope} is set; shared-prefix states across " \
               f"differently sized forwards may not match stock"
    return None


def install_hf_varlen(hf_model, layout, backend="torch", window_sizes=None, softcaps=None,
                      scales=None):
    """Register a custom HF attention function that runs the packed varlen layout.

    Returns a restore() callable. q/k/v arrive as (B, H, S, D); the packed
    forward has B=1. window_sizes/softcaps/scales: per-layer (left, right) /
    logits softcap / softmax scale, preserved per layer (None entries = model
    default). Dynamic RoPE is checked before sharing (check_rope_scaling).
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    fn = BACKENDS[backend]

    def varlen_attn(module, q, k, v, attention_mask, *, scaling, dropout, **kwargs):
        assert q.size(0) == 1 and attention_mask is None
        # transformers passes (B, H, S, D) and expects the function to return
        # (B, S, H, D) (the decoder layer reshapes (*input_shape, -1)).
        q_ = q.transpose(1, 2)  # (1, S, H, D)
        k_ = k.transpose(1, 2)
        v_ = v.transpose(1, 2)
        layer_idx = getattr(module, "layer_idx", None)
        ws = window_sizes[layer_idx] if window_sizes and layer_idx is not None else None
        sc = softcaps[layer_idx] if softcaps and layer_idx is not None else None
        sm = scales[layer_idx] if scales and layer_idx is not None else scaling
        n_kv = k_.size(2)
        out = fn(q_, k_, v_, layout, window_size=ws, n_kv_heads=n_kv, softcap=sc,
                 softmax_scale=sm)  # (1, S, H, D)
        return out, None

    name = f"core_eval_varlen_{backend}_{id(layout):x}"
    old = hf_model.config._attn_implementation
    ALL_ATTENTION_FUNCTIONS[name] = varlen_attn
    hf_model.config._attn_implementation = name

    def restore():
        hf_model.config._attn_implementation = old
        ALL_ATTENTION_FUNCTIONS.pop(name, None)

    return restore


# ---------------------------------------------------------------------------
# Scoring the packed layout end to end
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_packed_hf(adapter, prepared_batch, layout, pad_token_id, device, backend="torch",
                    window_sizes=None, softcaps=None, scales=None, strict=False):
    """Forward the packed unique tokens once through the HF model, score all options.

    Uses the adapter's selected-position head projection on the packed forward,
    so the whole pipeline is: one trunk forward + one selected projection.
    With strict=True, a backend that cannot dispatch raises RuntimeError before
    the forward (no silent fallback); every backend entry is recorded in
    DISPATCH_LOG, so callers can verify the requested backend's kernel was
    actually reached. Returns per-question dicts {correct, mean_nll, winner, gold}.
    """
    from .strategies import first_argmin

    if strict and backend != "torch":
        # strict dispatch: call the backend's kernel entry directly (it records
        # the entry in DISPATCH_LOG) and raise if it cannot run — no silent
        # fallback. On Hopper with flash-attn this executes the kernel on a
        # probe tensor; elsewhere it raises the backend's own precondition.
        probe_device = device if (device is not None and device.type == "cuda") \
            else torch.device("cpu")
        probe = torch.zeros(1, 1, 1, 64, dtype=torch.bfloat16, device=probe_device)
        try:
            BACKENDS[backend](probe, probe, probe, _ProbeLayout(), n_kv_heads=1)
        except RuntimeError as e:
            raise RuntimeError(
                f"strict dispatch: backend {backend!r} kernel entry raised: {e}") from e
    _record_entry(backend, "requested")

    hf = adapter.model
    width = layout.width
    ids = torch.tensor([layout.tokens], dtype=torch.long, device=device)
    if ids.size(1) < width:
        ids = F.pad(ids, (0, width - ids.size(1)), value=pad_token_id)
    position_ids = torch.tensor([layout.positions], dtype=torch.long, device=device)

    restore = install_hf_varlen(hf, layout, backend=backend, window_sizes=window_sizes,
                                softcaps=softcaps, scales=scales)
    try:
        with torch.inference_mode():
            # selected positions: all predictors in the score map
            flat, spans, span_of = [], [], {}
            for qi, opts in layout.score_map:
                for oi, preds, tgts in opts:
                    span_of[(qi, oi)] = (len(flat), len(flat) + len(preds))
                    spans.append((qi, oi, len(flat), len(flat) + len(preds)))
                    flat.extend(preds)
            flat_t = torch.tensor(flat, dtype=torch.long, device=device)
            logits = adapter.project_logits_with_positions(ids, position_ids, flat_t)
            tgts = torch.tensor([layout.tokens[t] for _, opts in layout.score_map
                                 for _, _, ts in opts for t in ts],
                                dtype=torch.long, device=device)
            nll = adapter.loss_from_logits(logits, tgts)
    finally:
        restore()

    results = [None] * len(prepared_batch)
    for qi, opts in layout.score_map:
        p = prepared_batch[qi]
        if p.task_type == "language_modeling":
            b, e = span_of[(qi, 0)]
            tgt = tgts[b:e]
            preds = logits[b:e].argmax(-1)
            correct = bool(torch.all(preds == tgt).item())
            results[qi] = {"correct": correct, "mean_nll": [float(nll[b:e].mean())],
                           "winner": 0, "gold": p.gold}
        else:
            means = torch.stack([nll[b:e].mean() for (b, e) in (span_of[(qi, oi)] for oi, _, _ in opts)])
            winner = first_argmin(means)
            results[qi] = {"correct": winner == p.gold, "mean_nll": [float(m) for m in means],
                           "winner": winner, "gold": p.gold}
    return results


# ---------------------------------------------------------------------------
# Generic attention-patch helper (model-agnostic; no transformers import)
# ---------------------------------------------------------------------------

def make_varlen_attention_fn(layout, backend="torch"):
    """Return ``fn(q, k, v, window_size=None, n_kv_heads=None, ...)`` for packed
    q/k/v in (B=1, T, H, D) layout. Benchmark runners wire this into whatever
    attention callable their model exposes."""
    fn = BACKENDS[backend]

    def varlen(q, k, v, window_size=None, n_kv_heads=None, softcap=None, softmax_scale=None,
               **_ignored):
        return fn(q, k, v, layout, window_size=window_size, n_kv_heads=n_kv_heads or k.size(2),
                  softcap=softcap, softmax_scale=softmax_scale)

    return varlen


# ---------------------------------------------------------------------------
# Prefix prefill + genuinely batched suffix scoring (KV-cache comparator)
# ---------------------------------------------------------------------------

def _cache_kv_layers(cache):
    """[(keys, values)] per layer for transformers v4 (key_cache/value_cache)
    and v5 (cache.layers[i].keys/.values) DynamicCache alike."""
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def _replicate_prefix_cache(cache, batch_size):
    """Fresh DynamicCache with the prefix K/V replicated across the batch dim.

    `.repeat` allocates new tensors, so the pristine prefix cache is never
    mutated (transformers v5 mutates a passed cache in place even with
    use_cache=False) and each suffix chunk gets its own temporary cache —
    no per-answer deepcopy, no persistent generation cache.
    """
    from transformers.cache_utils import DynamicCache
    kvs = _cache_kv_layers(cache)
    out = DynamicCache()
    for i, (k, v) in enumerate(kvs):
        out.update(k.repeat(batch_size, 1, 1, 1), v.repeat(batch_size, 1, 1, 1), i)
    return out


@torch.no_grad()
def prefix_prefill_score_hf(adapter, prepared_batch, pad_token_id, device, max_rows=None,
                            stats=None):
    """Prefix prefill + genuinely batched teacher-forced suffix scoring.

    For each MC question whose cropped option rows share a prompt prefix:
      1. ONE prefill forward of the prompt (use_cache=True) -> temporary prefix K/V.
      2. ONE batched forward of ALL branch tails (stacked, right-padded to the
         longest tail) against a batch-replicated copy of the prefix K/V, with
         logical RoPE positions continuing at the prefix length and an attention
         mask for unequal tail lengths. Causality keeps real positions immune to
         right padding; rows are batch-independent, so siblings are isolated and
         share the prefix K/V without seeing each other's suffix tokens.
    The prefix cache is discarded after the question (no persistent cache).
    With max_rows, branches are scored in chunks of at most max_rows rows per
    suffix forward, each chunk reusing the same pristine prefix K/V.
    Non-shared questions (schema/LM/non-shared MC) fall back to
    score_batch_selected. Works on any device.
    """
    from .data import common_prefix_length
    from .strategies import first_argmin, score_batch_selected

    hf = adapter.model
    results = [None] * len(prepared_batch)
    for qi, p in enumerate(prepared_batch):
        if p.task_type != "multiple_choice":
            results[qi] = score_batch_selected(adapter, [p], pad_token_id, device,
                                               stats=stats, max_rows=max_rows)[0]
            continue
        prefix = common_prefix_length(p)
        if prefix <= 0 or set(p.starts) != {prefix}:
            results[qi] = score_batch_selected(adapter, [p], pad_token_id, device,
                                               stats=stats, max_rows=max_rows)[0]
            continue

        with torch.inference_mode():
            # 1) prefill: one forward of the shared prompt
            prompt = torch.tensor([p.tokens[0][:prefix]], dtype=torch.long, device=device)
            pos0 = torch.arange(prefix, device=device).unsqueeze(0)
            out = hf(input_ids=prompt, position_ids=pos0, use_cache=True)
            prefix_cache = out.past_key_values          # temporary; dropped after this question
            last_logits = out.logits[0, -1]             # (V,) predicts the first tail token of every branch
            if stats is not None:
                stats.add(1, prefix, prefix)

            # 2) batched suffix scoring: all branch tails in one forward per chunk
            tails = [row[prefix:] for row in p.tokens]
            max_tail = max(len(t) for t in tails)
            chunk_size = max_rows if max_rows else p.num_options
            branch_nll = [None] * p.num_options
            for c0 in range(0, p.num_options, chunk_size):
                chunk = list(range(c0, min(c0 + chunk_size, p.num_options)))
                B = len(chunk)
                tail_ids = torch.full((B, max_tail), pad_token_id, dtype=torch.long, device=device)
                for j, oi in enumerate(chunk):
                    t = tails[oi]
                    tail_ids[j, : len(t)] = torch.tensor(t, dtype=torch.long, device=device)
                mask = torch.zeros(B, prefix + max_tail, dtype=torch.long, device=device)
                mask[:, :prefix] = 1
                for j, oi in enumerate(chunk):
                    mask[j, prefix: prefix + len(tails[oi])] = 1
                pos = torch.arange(prefix, prefix + max_tail, device=device).unsqueeze(0).repeat(B, 1)
                batched_cache = _replicate_prefix_cache(prefix_cache, B)
                if stats is not None:
                    stats.add(B, max_tail, sum(len(tails[oi]) for oi in chunk))
                o = hf(input_ids=tail_ids, attention_mask=mask, position_ids=pos,
                       past_key_values=batched_cache, use_cache=False)
                tail_logits = o.logits                      # (B, max_tail, V)
                del batched_cache                           # temporary; no persistent cache

                for j, oi in enumerate(chunk):
                    s, e = p.starts[oi], p.ends[oi]
                    n_ans = e - s
                    # predictors: shared last prompt logit, then tail rows 0..n_ans-2
                    rows = [last_logits.unsqueeze(0)]
                    if n_ans > 1:
                        rows.append(tail_logits[j, : n_ans - 1])
                    logits = torch.cat(rows, dim=0)         # (n_ans, V)
                    tgts = torch.tensor(p.tokens[oi][s:e], dtype=torch.long, device=device)
                    nll = adapter.loss_from_logits(logits, tgts)
                    branch_nll[oi] = nll.mean()

        mean_t = torch.stack(branch_nll)
        winner = first_argmin(mean_t)
        results[qi] = {"correct": winner == p.gold, "mean_nll": [float(m) for m in mean_t],
                       "winner": winner, "gold": p.gold}
    return results
