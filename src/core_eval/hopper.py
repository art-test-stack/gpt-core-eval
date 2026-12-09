"""Shared-prefix attention strategies (packed layout + backends + KV comparator).

For questions whose cropped option rows share a prompt, the prompt K/V is
computed once and reused by every answer branch (branch-local RoPE positions,
per-segment causal/window masks). Backends (BACKENDS): torch (portable exact
oracle), fa3_varlen / fa4_varlen (gathered varlen stock FA3/FA4, Hopper), and
the PAGED comparators paged_fa3_stock (stock flash_attn_with_kvcache) and
shared_prefix_fa3 (dedicated kernel from kernels/shared_prefix_attn/: unique
paged K/V + per-branch page table; layout built ONCE per batch by
build_page_layout). The paged implementations are FROZEN EXPERIMENTAL
COMPARATORS: their source stays, their launchers are not extended, and no GPU
qualification is claimed for them. The primary research direction is DIRECT
CONTIGUOUS packed shared-prefix attention over the plain SharedPrefixLayout
(unique packed q/k/v in (1, T, H, D) + segment spans — no page tables, no
gathered K/V in that interface); varlen_attention_torch is its mathematical
contract (see its docstring). The KV-cache prefix-prefill comparator lives
under benchmarks/ (benchmarks/prefix_prefill.py), not here.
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
# Paged branch layout for the paged shared-prefix backends (stock
# flash_attn_with_kvcache and the dedicated kernel; built ONCE per batch,
# reused by every layer — the kernel only receives tensors)
# ---------------------------------------------------------------------------

DEFAULT_PAGE_SIZE = 128


@dataclass
class PageLayout:
    """Branch-layout metadata for paged shared-prefix attention.

    Packed unique tokens are stored as pages of ``page_size`` rows. Each
    page-table row is built from ``seg.path`` (NEVER a consecutive page range:
    that would include sibling branches' pages). Complete prompt pages are
    SHARED by every branch; because stock paged attention cannot skip holes
    in a partial prompt page, only the partial boundary (the last
    ``prompt_len % page_size`` prompt rows) is COPIED into each branch's
    private first page, followed immediately by that branch's suffix tokens.
    The per-segment logical KV length (``cache_seqlens``) masks the tail of
    the last partial page explicitly.

    page_src maps every paged row to its source packed token (-1 = unused),
    so per layer the packed K/V is scattered into the paged buffer exactly
    once per unique token plus the small boundary copies.
    """
    page_size: int
    num_pages: int
    page_table: list          # (n_seg, max_pages) page indices per segment, 0-padded
    cu_seqlens_q: list        # (n_seg+1,) cumulative per-segment query lengths
    cache_seqlens: list       # (n_seg,) per-segment LOGICAL kv length (= len(kv_index))
    max_seqlen_q: int
    max_seqlen_k: int
    page_src: list            # (num_pages*page_size,) source packed token per paged row
    seg_first_page: list      # per segment: first PRIVATE page index
    seg_n_pages: list         # per segment: number of private pages
    seg_boundary: list        # per segment: partial-boundary rows copied into private page 0
    tensors: dict = field(default_factory=dict)   # device -> {page_table, cu_seqlens_q, cache_seqlens, page_src}
    buffers: dict = field(default_factory=dict)   # (T, Hk, D, device) -> (k_pages, v_pages), reused per layer

    def device_tensors(self, device):
        """Device layout tensors, built ONCE per batch per device (not per layer)."""
        key = str(device)
        if key not in self.tensors:
            self.tensors[key] = {
                "page_table": torch.tensor(self.page_table, dtype=torch.int32, device=device),
                "cu_seqlens_q": torch.tensor(self.cu_seqlens_q, dtype=torch.int32, device=device),
                "cache_seqlens": torch.tensor(self.cache_seqlens, dtype=torch.int32, device=device),
                "page_src": torch.tensor(self.page_src, dtype=torch.long, device=device),
            }
        return self.tensors[key]


def build_page_layout(layout, page_size=DEFAULT_PAGE_SIZE):
    """Build the paged branch layout for a packed batch ONCE (not per layer).

    Pages are assigned per segment in packed order. A branch's page-table row
    is assembled from its path: the prompt contributes only its COMPLETE pages
    (the partial boundary is copied into the branch's private pages); the
    branch contributes its own private pages (boundary copy first, then suffix).
    """
    segments = layout.segments
    seg_first_page, seg_n_pages, seg_boundary = [], [], []
    num_pages = 0
    for seg in segments:
        path = getattr(seg, "path", None) or [seg.seg_id]
        if len(path) > 1:
            # branch: private pages hold the partial-boundary copy + suffix
            prompt = segments[path[0]]
            r = prompt.length % page_size
            seg_boundary.append(r)
            priv_len = r + seg.length
        else:
            seg_boundary.append(0)
            priv_len = seg.length
        seg_first_page.append(num_pages)
        n = (priv_len + page_size - 1) // page_size
        seg_n_pages.append(n)
        num_pages += n
    page_src = [-1] * (num_pages * page_size)
    rows = []
    for seg in segments:
        path = getattr(seg, "path", None) or [seg.seg_id]
        row = []
        for ps_id in path:
            ps = segments[ps_id]
            base, n = seg_first_page[ps.seg_id], seg_n_pages[ps.seg_id]
            if ps_id == seg.seg_id:
                # own pages: all of them (a prompt row keeps its partial page,
                # masked by cache_seqlens; branch/row private pages include
                # the boundary copy at the start — page_src filled below)
                row.extend(range(base, base + n))
            else:
                # shared ancestor (prompt): only its COMPLETE pages — the
                # partial boundary is copied into this segment's private page 0
                complete = ps.length // page_size
                row.extend(range(base, base + complete))
        rows.append(row)
        # fill page_src for this segment's private pages
        base, n, r = seg_first_page[seg.seg_id], seg_n_pages[seg.seg_id], seg_boundary[seg.seg_id]
        if len(path) > 1:
            prompt = segments[path[0]]
            for j in range(r):  # partial-boundary copy from the prompt's last partial page
                page_src[base * page_size + j] = prompt.start + prompt.length - r + j
            for j in range(seg.length):  # suffix tokens follow immediately
                page_src[base * page_size + r + j] = seg.start + j
        else:
            for j in range(seg.length):
                page_src[base * page_size + j] = seg.start + j
    max_pages = max(len(r) for r in rows)
    page_table = [r + [0] * (max_pages - len(r)) for r in rows]
    cu_q, cache_seqlens = [0], []
    for seg in segments:
        cu_q.append(cu_q[-1] + seg.length)
        cache_seqlens.append(len(layout.kv_index[seg.seg_id]))
    return PageLayout(
        page_size=page_size, num_pages=num_pages, page_table=page_table,
        cu_seqlens_q=cu_q, cache_seqlens=cache_seqlens,
        max_seqlen_q=max(s.length for s in segments),
        max_seqlen_k=max(cache_seqlens),
        page_src=page_src, seg_first_page=seg_first_page, seg_n_pages=seg_n_pages,
        seg_boundary=seg_boundary,
    )


def reconstruct_kv_indices(pl, layout):
    """CPU verification: walking each segment's page-table row for its logical
    KV length and mapping paged rows back through page_src must reproduce
    layout.kv_index exactly (same packed token indices, same order)."""
    out = []
    for seg in layout.segments:
        kv_len = pl.cache_seqlens[seg.seg_id]
        row = pl.page_table[seg.seg_id]
        idx = []
        for i in range(kv_len):
            flat = row[i // pl.page_size] * pl.page_size + (i % pl.page_size)
            src = pl.page_src[flat]
            assert src >= 0, f"segment {seg.seg_id}: logical kv row {i} maps to an unused page row"
            idx.append(src)
        out.append(idx)
    return out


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
    """Portable oracle — the MATHEMATICAL CONTRACT for direct contiguous packed
    shared-prefix attention.

    q, k, v: (1, T, H, D) packed UNIQUE tokens (one contiguous buffer; the only
    layout metadata used is the segment spans/paths, never page tables or a
    pre-gathered K/V). Returns (1, T, H, D).

    Contract: for every segment, each query attends exactly to its own causal
    history plus the shared prompt prefix (its path), in branch-local logical
    positions — never to sibling branches or other questions. The prompt
    segment itself is purely causal. MHA/GQA (n_kv_heads < H ->
    repeat_interleave kv heads), native softmax_scale, native logits softcap
    (applied to scores before softmax), and sliding left window in branch-local
    positions are preserved. Verified against independent causal sequences in
    tests/test_core_eval.py (test_packed_oracle_matches_independent_causal_sequences).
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


def _paged_buffers(pl, q, k, device):
    """The unique paged K/V buffers for one batch, allocated once per
    (T, Hk, D, device) and REUSED across layers (no per-layer allocation)."""
    T, Hk, D = q.shape[1], k.shape[2], q.shape[3]
    key = (T, Hk, D, str(device))
    bufs = pl.buffers.get(key)
    if bufs is None:
        bufs = (
            torch.empty((pl.num_pages, pl.page_size, Hk, D), dtype=q.dtype, device=device),
            torch.empty((pl.num_pages, pl.page_size, Hk, D), dtype=q.dtype, device=device),
        )
        pl.buffers[key] = bufs
    return bufs


def _fill_paged(pl, k, v, device, bufs):
    """Scatter the packed K/V (T, Hk, D) into the paged buffers via page_src:
    every unique packed token exactly once, plus the small partial-boundary
    copies. Returns (k_pages, v_pages)."""
    k_pages, v_pages = bufs
    t = pl.device_tensors(device)
    src = t["page_src"]
    valid = src >= 0
    k_pages.view(-1, k.shape[2], k.shape[3])[valid] = k[0][src[valid]]
    v_pages.view(-1, v.shape[2], v.shape[3])[valid] = v[0][src[valid]]
    return k_pages, v_pages


def _paged_prelude(q, k, layout, page_layout, page_size, name):
    """Shared precondition checks + page layout for the paged backends."""
    if q.device.type != "cuda" or torch.cuda.get_device_capability(q.device)[0] < 9:
        raise RuntimeError(f"{name} backend requires a Hopper (sm90) GPU")
    if q.dtype != torch.bfloat16:
        raise RuntimeError(f"{name} backend requires bf16")
    D = q.shape[3]
    if D not in (64, 128):
        raise RuntimeError(f"{name} backend supports head dims 64/128, got {D}")
    pl = page_layout if page_layout is not None else build_page_layout(layout, page_size)
    return pl, D


def varlen_attention_paged_fa3_stock(q, k, v, layout, page_layout=None, window_size=None,
                                     n_kv_heads=None, softcap=None, softmax_scale=None,
                                     page_size=DEFAULT_PAGE_SIZE):
    """STOCK paged shared-prefix comparator: the public FA3 API
    ``flash_attn_with_kvcache`` with page_table + cache_seqlens + cu_seqlens_q
    (the pinned FA3 rejects cu_seqlens_k together with page_table, so the
    per-branch logical KV length goes through cache_seqlens). K/V is populated
    temporarily per layer into the batch's paged buffer (no persistent
    generation cache); q is the packed unique queries. Requires Hopper +
    flash-attn 3 (raises otherwise — expected off-Hopper rejection on CPU/MPS).
    bf16, head dims 64/128, MHA/GQA, native window/softcap/scale passed through.
    """
    _record_entry("paged_fa3_stock")
    from .kernel_loader import load_fa3_kvcache
    pl, D = _paged_prelude(q, k, layout, page_layout, page_size, "paged_fa3_stock")
    fa3_kvcache = load_fa3_kvcache(q.device)
    device = q.device
    k_pages, v_pages = _fill_paged(pl, k, v, device, _paged_buffers(pl, q, k, device))
    t = pl.device_tensors(device)
    left, _ = _window_tuple(window_size)
    out = fa3_kvcache(
        q[0], k_pages, v_pages,
        cache_seqlens=t["cache_seqlens"], page_table=t["page_table"],
        cu_seqlens_q=t["cu_seqlens_q"], max_seqlen_q=pl.max_seqlen_q,
        softmax_scale=softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(D),
        causal=True, window_size=(left, 0) if left != -1 else (-1, -1),
        softcap=softcap or 0.0,
    )
    return out.unsqueeze(0)


def varlen_attention_shared_prefix(q, k, v, layout, page_layout=None, window_size=None,
                                   n_kv_heads=None, softcap=None, softmax_scale=None,
                                   page_size=DEFAULT_PAGE_SIZE):
    """Dedicated packed shared-prefix backend (kernels/shared_prefix_attn/).

    One call per layer over the packed unique tokens: q (1, T, H, D) packed;
    k/v (1, T, Hk, D) are scattered into the UNIQUE paged buffer (complete
    prompt pages shared by all branches; only the partial boundary is copied
    into branch-private pages — no gather of prompt K/V), then the published
    kernel runs the stock FA3 SM90a paged-TMA forward with the per-branch page
    table and cache_seqlens (NOT cu_seqlens_k — the pinned FA3 rejects that
    combination with page_table). page_layout + device tensors are built once
    per batch (see make_varlen_attention_fn) and buffers reused across layers.
    Requires Hopper + the published kernel (raises otherwise — expected
    off-Hopper rejection on CPU/MPS). bf16, head dims 64/128, MHA/GQA.
    """
    _record_entry("shared_prefix_fa3")
    from .kernel_loader import load_shared_prefix_attn
    pl, D = _paged_prelude(q, k, layout, page_layout, page_size, "shared_prefix_fa3")
    kernel = load_shared_prefix_attn(q.device)  # raises before publication / off Hopper
    device = q.device
    k_pages, v_pages = _fill_paged(pl, k, v, device, _paged_buffers(pl, q, k, device))
    t = pl.device_tensors(device)
    left, _ = _window_tuple(window_size)
    out = kernel.forward(
        q[0].contiguous(), k_pages, v_pages, t["page_table"], t["cache_seqlens"],
        t["cu_seqlens_q"], pl.max_seqlen_q, pl.max_seqlen_k,
        softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(D),
        True, left if left != -1 else -1, softcap or 0.0,
    )
    return out.unsqueeze(0)


# Backends that consume the paged branch layout (built once per batch).
PAGED_BACKENDS = ("paged_fa3_stock", "shared_prefix_fa3")

BACKENDS = {
    "torch": varlen_attention_torch,
    "fa3_varlen": varlen_attention_fa3,
    "fa4_varlen": varlen_attention_fa4_varlen,
    "paged_fa3_stock": varlen_attention_paged_fa3_stock,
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
    caps["supported_dtypes"] = ["bfloat16 (fa3_varlen/fa4_varlen/paged_fa3_stock/shared_prefix_fa3)",
                                "any (torch oracle)"]
    caps["supported_head_dims"] = [64, 128]
    caps["attention"] = ["MHA", "GQA"]
    caps["paged_layout"] = (
        "paged backends (paged_fa3_stock = stock flash_attn_with_kvcache; shared_prefix_fa3 = "
        "dedicated kernel from kernels/shared_prefix_attn/) consume unique paged K/V + per-branch "
        "page-table rows built from seg.path ONCE per batch by build_page_layout: complete prompt "
        "pages shared, only the partial boundary copied into branch-private pages, logical KV "
        "lengths via cache_seqlens (the pinned FA3 rejects cu_seqlens_k with page_table). "
        "reconstruct_kv_indices verifies the page rows reproduce layout.kv_index")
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
    # length-dependent or unknown RoPE scaling would diverge from stock
    # per-option rows (positions are branch-local in the packed path) — reject
    if rtype not in (None, "default"):
        return (f"unsupported rope_scaling type {rtype!r} for the packed shared-prefix path: "
                "length-dependent or non-default RoPE scaling is rejected (fallback required); "
                "positions are branch-local and must match stock per-option rows")
    return None


def score_packed(adapter, prepared_batch, layout, pad_token_id, device, backend="torch",
                 strict=False, layer_params=None, notes=None):
    """Forward the packed unique tokens once through the model, score all options.

    Model-agnostic: the packed attention is installed through the adapter's
    ``attention_override(layer_params, attention_fn, layout)`` context-manager
    capability (HFAdapter implements it; repo-specific adapters live under
    benchmarks/), and per-layer window/softcap/scale come from the adapter's
    ``layer_attention_params()`` (HF's native module scaling takes precedence
    over the inferred scale). Uses the adapter's selected-position head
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
        with adapter.attention_override(layer_params, varlen_fn, layout), torch.inference_mode():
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
    page_layout = build_page_layout(layout) if backend in PAGED_BACKENDS else None

    def varlen(q, k, v, window_size=None, n_kv_heads=None, softcap=None, softmax_scale=None,
               **_ignored):
        if page_layout is not None:
            return fn(q, k, v, layout, page_layout=page_layout, window_size=window_size,
                      n_kv_heads=n_kv_heads or k.size(2), softcap=softcap,
                      softmax_scale=softmax_scale)
        return fn(q, k, v, layout, window_size=window_size, n_kv_heads=n_kv_heads or k.size(2),
                  softcap=softcap, softmax_scale=softmax_scale)

    return varlen
