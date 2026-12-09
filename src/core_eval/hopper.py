"""Shared-prefix attention strategies (packed layout + backends + KV comparator).

For questions whose cropped option rows share a prompt, the prompt K/V is
computed once and reused by every answer branch (branch-local RoPE positions,
per-segment causal/window masks). Backends (BACKENDS): torch (portable exact
oracle), fa3_varlen / fa4_varlen (gathered varlen stock FA3/FA4, Hopper), and
shared_prefix_fa3 (dedicated packed shared-prefix kernel from
kernels/shared_prefix_attn/: unique paged K/V + a per-branch page table, no
gather; layout metadata built ONCE per batch by build_page_layout). The
KV-cache prefix-prefill comparator lives under benchmarks/
(benchmarks/prefix_prefill.py), not here.
Every backend entry is recorded in DISPATCH_LOG; resolve_backend probes kernel
entries without claiming a model dispatch.
"""

import math
from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .data import common_prefix_length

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
# Paged branch layout for the dedicated shared-prefix kernel (built ONCE per
# batch, reused by every layer; the kernel only receives tensors)
# ---------------------------------------------------------------------------

DEFAULT_PAGE_SIZE = 128


@dataclass
class PageLayout:
    """Branch-layout metadata for the dedicated packed shared-prefix kernel.

    The packed unique tokens are stored as pages of ``page_size`` rows; each
    segment gets its own consecutive pages, and a segment's page-table row
    covers its whole K/V path (shared prompt pages first, then its own suffix
    pages) — so the prompt K/V exists ONCE and every branch reads the same
    pages. Partial last pages are explicit: the per-segment logical KV length
    (cu_seqlens_k) makes the kernel mask the tail of the last partial page.
    """
    page_size: int
    num_pages: int
    page_table: list          # (n_seg, max_pages) page indices, 0-padded
    cu_seqlens_q: list        # (n_seg+1,) per-segment query lengths
    cu_seqlens_k: list        # (n_seg+1,) per-segment LOGICAL kv lengths
    max_seqlen_q: int
    max_seqlen_k: int
    scatter: list             # per packed token: flat row into the paged buffer
    seg_first_page: list      # per segment: first page index
    buffers: dict = field(default_factory=dict)  # (T, Hk, D, device) -> (k_pages, v_pages), reused per layer


def build_page_layout(layout, page_size=DEFAULT_PAGE_SIZE):
    """Build the paged branch layout for a packed batch ONCE (not per layer).

    Segments are assigned consecutive pages in packed order; since a segment's
    K/V path is contiguous in the packing (prompt then its branches, or a lone
    row), each page-table row is the consecutive page range covering the path.
    """
    segments = layout.segments
    seg_first_page = []
    num_pages = 0
    for seg in segments:
        seg_first_page.append(num_pages)
        num_pages += (seg.length + page_size - 1) // page_size
    width = getattr(layout, "width", None)
    if width is None:
        width = sum(s.length for s in segments)
    scatter = [0] * width
    for seg in segments:
        base = seg_first_page[seg.seg_id]
        for o in range(seg.length):
            scatter[seg.start + o] = (base + o // page_size) * page_size + (o % page_size)
    rows, cu_q, cu_k = [], [0], [0]
    for seg in segments:
        path = getattr(seg, "path", None) or [seg.seg_id]
        first = seg_first_page[path[0]]
        last_seg = segments[path[-1]]
        last = seg_first_page[last_seg.seg_id] + (last_seg.length + page_size - 1) // page_size - 1
        rows.append(list(range(first, last + 1)))
        cu_q.append(cu_q[-1] + seg.length)
        cu_k.append(cu_k[-1] + len(layout.kv_index[seg.seg_id]))
    max_pages = max(len(r) for r in rows)
    page_table = [r + [0] * (max_pages - len(r)) for r in rows]
    return PageLayout(
        page_size=page_size, num_pages=num_pages, page_table=page_table,
        cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
        max_seqlen_q=max(s.length for s in segments),
        max_seqlen_k=max(cu_k[i + 1] - cu_k[i] for i in range(len(segments))),
        scatter=scatter, seg_first_page=seg_first_page,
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
    H, D = q.shape[2], q.shape[3]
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
        L = seg.length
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
    D = q.shape[3]
    if D not in (64, 128):
        raise RuntimeError(f"fa3_varlen backend supports head dims 64/128, got {D}")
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


def varlen_attention_fa4_varlen(q, k, v, layout, window_size=None, n_kv_heads=None, softcap=None,
                                softmax_scale=None):
    """FA4 varlen (flash-attn 4) over the gathered root-to-branch K/V — honest
    name: FA4's varlen entry takes cu_seqlens, NOT a branch mask, so this is
    gathered-K/V varlen attention (FA3-varlen semantics on the FA4 kernel), not
    a branch-masked call. Requires sm90+ and flash-attn>=4; raises RuntimeError
    with the fallback reason otherwise."""
    _record_entry("fa4_varlen")
    from .kernel_loader import load_fa4_varlen
    if q.device.type != "cuda" or torch.cuda.get_device_capability(q.device)[0] < 9:
        raise RuntimeError("fa4_varlen backend requires a Hopper (sm90) GPU")
    fa4 = load_fa4_varlen(q.device)
    if q.dtype != torch.bfloat16:
        raise RuntimeError("fa4_varlen backend requires bf16")
    D = q.shape[3]
    if D not in (64, 128):
        raise RuntimeError(f"fa4_varlen backend supports head dims 64/128, got {D}")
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


def varlen_attention_shared_prefix(q, k, v, layout, page_layout=None, window_size=None,
                                   n_kv_heads=None, softcap=None, softmax_scale=None,
                                   page_size=DEFAULT_PAGE_SIZE):
    """Dedicated packed shared-prefix backend (kernels/shared_prefix_attn/).

    One call per layer over the packed unique tokens: q (1, T, H, D) packed;
    k/v (1, T, Hk, D) are scattered into the UNIQUE paged buffer (prompt pages
    shared by all branches — no gather) using page_layout.scatter, then the
    published kernel runs the stock FA3 SM90a paged-TMA forward with the
    per-branch page table. page_layout is built once per batch (see
    make_varlen_attention_fn) and its paged buffers are reused across layers.
    Requires Hopper + the published kernel (raises otherwise — expected
    off-Hopper rejection on CPU/MPS). bf16, head dims 64/128, MHA/GQA.
    """
    _record_entry("shared_prefix_fa3")
    from .kernel_loader import load_shared_prefix_attn
    if q.device.type != "cuda" or torch.cuda.get_device_capability(q.device)[0] < 9:
        raise RuntimeError("shared_prefix_fa3 backend requires a Hopper (sm90) GPU")
    if q.dtype != torch.bfloat16:
        raise RuntimeError("shared_prefix_fa3 backend requires bf16")
    D = q.shape[3]
    if D not in (64, 128):
        raise RuntimeError(f"shared_prefix_fa3 backend supports head dims 64/128, got {D}")
    kernel = load_shared_prefix_attn(q.device)  # raises before publication / off Hopper
    pl = page_layout if page_layout is not None else build_page_layout(layout, page_size)
    device = q.device
    T, Hk = q.shape[1], k.shape[2]
    key = (T, Hk, D, str(device))
    bufs = pl.buffers.setdefault(key, (
        torch.empty((pl.num_pages, pl.page_size, Hk, D), dtype=q.dtype, device=device),
        torch.empty((pl.num_pages, pl.page_size, Hk, D), dtype=q.dtype, device=device),
    ))
    k_pages, v_pages = bufs
    scatter = torch.as_tensor(pl.scatter, dtype=torch.long, device=device)
    k_pages.view(-1, Hk, D)[scatter] = k[0]   # unique storage: each packed token once
    v_pages.view(-1, Hk, D)[scatter] = v[0]
    page_table = torch.as_tensor(pl.page_table, dtype=torch.int32, device=device)
    cu_q = torch.as_tensor(pl.cu_seqlens_q, dtype=torch.int32, device=device)
    cu_k = torch.as_tensor(pl.cu_seqlens_k, dtype=torch.int32, device=device)
    left, _ = _window_tuple(window_size)
    out = kernel.forward(
        q[0].contiguous(), k_pages, v_pages, page_table, cu_q, cu_k,
        pl.max_seqlen_q, pl.max_seqlen_k,
        softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(D),
        True, left if left != -1 else -1, softcap or 0.0,
    )
    return out.unsqueeze(0)


BACKENDS = {
    "torch": varlen_attention_torch,
    "fa3_varlen": varlen_attention_fa3,
    "fa4_varlen": varlen_attention_fa4_varlen,
    "shared_prefix_fa3": varlen_attention_shared_prefix,
}


def classify_fallback(device, reason):
    """Distinguish an EXPECTED off-Hopper rejection (no CUDA device: the kernel
    preconditions reject before any launch) from a HOPPER FAILURE (on a Hopper
    device the kernel entry was reached and still failed). A reason containing
    'unsupported' on CUDA is a known-unsupported ABI/capability, not a hardware
    failure."""
    if device is None or getattr(device, "type", None) != "cuda":
        return "expected_off_hopper_rejection"
    if "unsupported" in reason:
        return "unsupported_on_hopper"
    return "hopper_failure"


def resolve_backend(name, device=None, strict=False, **check_kwargs):
    """Resolve a backend by name, returning (fn, record).

    The record states 'kernel_entry_ok' when the backend's own kernel entry was
    reached by a probe tensor (NOT a successful model dispatch — that is only
    proven by DISPATCH_LOG 'entered' entries during a real packed forward), or
    'fallback' with the reason plus its classification (expected off-Hopper
    rejection vs Hopper failure). With strict=True a fallback raises."""
    fn = BACKENDS.get(name)
    if fn is None:
        rec = {"backend": name, "status": "fallback",
               "reason": f"unknown backend {name!r}; available: {sorted(BACKENDS)}",
               "classification": "wrong_backend"}
        if strict:
            raise RuntimeError(rec["reason"])
        return None, rec
    if name == "torch":
        return fn, {"backend": name, "status": "dispatched"}
    # probe the backend's kernel entry without running a model forward
    try:
        if device is not None and device.type != "cuda":
            raise RuntimeError(f"{name} backend requires a CUDA device, got {device}")
        probe = torch.zeros(1, 1, 1, check_kwargs.get("head_dim", 64),
                            dtype=torch.bfloat16,
                            device=device if device is not None else torch.device("cuda"))
        fn(probe, probe, probe, _ProbeLayout(), n_kv_heads=1)
        return fn, {"backend": name, "status": "kernel_entry_ok"}
    except RuntimeError as e:
        _record_entry(name, "fallback", str(e))
        rec = {"backend": name, "status": "fallback", "reason": str(e),
               "classification": classify_fallback(device, str(e))}
        if strict:
            raise
        return fn, rec


class _ProbeLayout:
    segments = [type("S", (), {"start": 0, "length": 1, "seg_id": 0, "path": [0]})()]
    kv_index = [[0]]
    positions = [0]
    cu_seqlens_q = [0, 1]
    cu_seqlens_k = [0, 1]
    width = 1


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
                                     if caps["backend_dispatch"][n]["status"] == "kernel_entry_ok"]
    caps["note"] = ("kernel_entry_ok means the backend's kernel entry was reached by a probe; "
                    "a successful model dispatch is only proven by DISPATCH_LOG 'entered' "
                    "entries during a real packed forward")
    caps["supported_dtypes"] = ["bfloat16 (fa3_varlen/fa4_varlen/shared_prefix_fa3)", "any (torch oracle)"]
    caps["supported_head_dims"] = [64, 128]
    caps["attention"] = ["MHA", "GQA"]
    caps["shared_prefix_layout"] = (
        "dedicated packed backend (shared_prefix_fa3) consumes unique paged K/V + a per-branch "
        "page table built ONCE per batch by build_page_layout (partial last pages masked via "
        "cu_seqlens_k); kernel project kernels/shared_prefix_attn/ loaded via kernels.get_kernel "
        "at a pinned revision")
    return caps


# ---------------------------------------------------------------------------
# Generic adapter capabilities for the packed forward (no transformers import)
# ---------------------------------------------------------------------------

def check_rope_scaling(model_config):
    """Length-dependent RoPE scaling must not be active before sharing states
    across differently sized forwards. Dynamic/length-scaling RoPE types are
    unsupported for the packed path (positions are branch-local, so any
    length-dependent scaling would diverge from stock)."""
    rope = getattr(model_config, "rope_scaling", None)
    if not rope:
        return None
    rtype = rope.get("type") if isinstance(rope, dict) else getattr(rope, "type", None)
    if rtype in ("dynamic", "longrope", "llama3", "yarn"):
        return (f"unsupported rope_scaling type {rtype!r} for the packed shared-prefix path: "
                "length-dependent RoPE scaling is rejected (fallback required); positions are "
                "branch-local and must match stock per-option rows")
    return f"WARNING: rope_scaling={rope} is set; shared-prefix states across differently " \
           f"sized forwards may not match stock"


def score_packed(adapter, prepared_batch, layout, pad_token_id, device, backend="torch",
                 strict=False, layer_params=None, notes=None):
    """Forward the packed unique tokens once through the model, score all options.

    Model-agnostic: the packed attention is installed through the adapter's
    ``attention_override(layer_params, attention_fn)`` context-manager
    capability (HFAdapter implements it; repo-specific adapters live under
    benchmarks/), and per-layer window/softcap/scale come from the adapter's
    ``layer_attention_params()``. Uses the adapter's selected-position head
    projection on the packed forward: one trunk forward + one selected
    projection. With strict=True a backend that cannot dispatch raises
    RuntimeError before the forward (no silent fallback); every backend entry
    is recorded in DISPATCH_LOG so callers can verify the requested backend's
    kernel was actually reached end-to-end. Returns per-question dicts
    {correct, mean_nll, winner, gold, token_nlls}.
    """
    from .strategies import first_argmin, _with_token_nlls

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

    rope_warn = check_rope_scaling(getattr(adapter.model, "config", None))
    if rope_warn:
        if rope_warn.startswith("unsupported") and strict:
            raise RuntimeError(f"strict dispatch: {rope_warn}")
        if notes is not None:
            notes.append(rope_warn)

    if layer_params is None:
        lap = getattr(adapter, "layer_attention_params", None)
        layer_params = lap() if callable(lap) else None

    varlen_fn = make_varlen_attention_fn(layout, backend=backend)
    override = getattr(adapter, "attention_override", None)
    if not callable(override):
        raise NotImplementedError(
            "adapter must implement the attention_override(layer_params, attention_fn) "
            "context-manager capability for the packed strategy (see HFAdapter; "
            "repo-specific adapters live under benchmarks/)")

    width = layout.width
    ids = torch.tensor([layout.tokens], dtype=torch.long, device=device)
    if ids.size(1) < width:
        ids = F.pad(ids, (0, width - ids.size(1)), value=pad_token_id)
    position_ids = torch.tensor([layout.positions], dtype=torch.long, device=device)

    try:
        with adapter.attention_override(layer_params, varlen_fn), torch.inference_mode():
            # selected positions: all predictors in the score map
            flat, span_of = [], {}
            for qi, opts in layout.score_map:
                for oi, preds, tgts in opts:
                    span_of[(qi, oi)] = (len(flat), len(flat) + len(preds))
                    flat.extend(preds)
            flat_t = torch.tensor(flat, dtype=torch.long, device=device)
            logits = adapter.project_logits_with_positions(ids, position_ids, flat_t)
            tgts = torch.tensor([layout.tokens[t] for _, opts in layout.score_map
                                 for _, _, ts in opts for t in ts],
                                dtype=torch.long, device=device)
            nll = adapter.loss_from_logits(logits, tgts)
    except RuntimeError as e:
        _record_entry(backend, "runtime_error", str(e))
        raise

    results = [None] * len(prepared_batch)
    for qi, opts in layout.score_map:
        p = prepared_batch[qi]
        if p.task_type == "language_modeling":
            b, e = span_of[(qi, 0)]
            tgt = tgts[b:e]
            preds = logits[b:e].argmax(-1)
            correct = bool(torch.all(preds == tgt).item())
            results[qi] = _with_token_nlls(
                {"correct": correct, "mean_nll": [float(nll[b:e].mean())],
                 "winner": 0, "gold": p.gold}, [nll[b:e].tolist()])
        else:
            means = torch.stack([nll[b:e].mean() for (b, e) in
                                 (span_of[(qi, oi)] for oi, _, _ in opts)])
            tok = [nll[b:e].tolist() for (b, e) in
                   (span_of[(qi, oi)] for oi, _, _ in opts)]
            winner = first_argmin(means)
            results[qi] = _with_token_nlls(
                {"correct": winner == p.gold, "mean_nll": [float(m) for m in means],
                 "winner": winner, "gold": p.gold}, tok)
    return results


# ---------------------------------------------------------------------------
# Generic attention-patch helper (model-agnostic; no transformers import)
# ---------------------------------------------------------------------------

def make_varlen_attention_fn(layout, backend="torch"):
    """Return ``fn(q, k, v, window_size=None, n_kv_heads=None, ...)`` for packed
    q/k/v in (B=1, T, H, D) layout. Benchmark runners wire this into whatever
    attention callable their model exposes. For the dedicated shared-prefix
    backend the paged branch layout is built ONCE here (per batch, reused by
    every layer), not once per layer."""
    fn = BACKENDS[backend]
    page_layout = build_page_layout(layout) if backend == "shared_prefix_fa3" else None

    def varlen(q, k, v, window_size=None, n_kv_heads=None, softcap=None, softmax_scale=None,
               **_ignored):
        if page_layout is not None:
            return fn(q, k, v, layout, page_layout=page_layout, window_size=window_size,
                      n_kv_heads=n_kv_heads or k.size(2), softcap=softcap,
                      softmax_scale=softmax_scale)
        return fn(q, k, v, layout, window_size=window_size, n_kv_heads=n_kv_heads or k.size(2),
                  softcap=softcap, softmax_scale=softmax_scale)

    return varlen
