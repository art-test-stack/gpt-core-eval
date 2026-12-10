"""K2a — FA4 sparse tile metadata (CPU-verifiable), matching the actual pinned
block-sparse interface ``BlockSparseTensorsTorch``.

This module produces **only compact per-tile metadata** for the FA4 block-sparse
forward; it contains no CUDA/DSL code and no execution path (that is K2b).  It
reuses the K1 batch metadata (:func:`branch_mask.build_metadata`, 3 x ``(T,)``
int32 aux tensors built once per batch) and the common C3 layout — no second
layout framework — and classifies each ``(q_tile, k_tile)`` pair for the actual
kernel tile dimensions as **fully visible** (goes to ``full_block_idx``, the
kernel runs it with ``mask_mod=None``), **partial** (goes to ``mask_block_idx``,
the kernel applies the K1 element ``branch_mask_mod``), or **fully invisible**
(skipped entirely).  No ``O(T^2)`` dense mask is ever produced as metadata or
fed to the kernel; the classification scratch is a transient ``tile_m x T`` CPU
chunk, and the emitted tensors are ``O(M * max_entries)`` int32.  A CPU oracle
(:func:`expand_sparse_visibility`) may expand a tiny dense mask to *verify*
exact equality with the independent token-level connectivity (L1
``core_eval.attention.build_visibility`` / K1 ``expand_visibility``).

Pinned upstream (TODO.md §14, K0-FA4 record — same pins as K1
``branch_mask.py``):

* kernels-community @ ``4003e9fbc75c7c769d32ba85c3d3c3c677159ea3``
  (``flash-attn4`` project, vendored byte-identical from Dao-AILab);
* Dao-AILab/flash-attention @ ``9d61d35ba876834539af7df369fbabef1ad1e5d7``
  (``flash_attn/cute/`` CuTe DSL), version ``4.0.0.beta30``;
* HF Hub ``kernels/kernels-community`` flash-attn4 rev
  ``6f0a3157b30853ce92fca25800538a57d82383cc``.

Verified interface facts at the pins (source references, Dao-AILab pin):

* ``flash_attn/cute/block_sparsity.py::BlockSparseTensorsTorch`` — fields
  ``mask_block_cnt (B,H,M)``, ``mask_block_idx (B,H,M,max_entries)``,
  optional ``full_block_cnt/full_block_idx``, optional varlen
  ``cu_total_m_blocks``/``cu_block_idx_offsets``, plus ``block_size``.
  ``infer_block_sparse_expected_shapes``: fixed-length ``cnt`` must be 3D
  ``(B,H,M)``, ``idx`` 4D ``(B,H,M,E)`` with ``E <= N`` ("compact block sparse
  indices: FA4 only accesses indices 0..cnt-1 per query tile"); batch/head
  dims may be 1 and are broadcast (``_expand_sparsity_tensor``).
* SM90 constraints: ``normalize_block_sparse_config`` requires
  ``block_size[1] % tile_n == 0`` and, with ``allow_kv_subtile=False`` on SM90
  (``interface.py``: ``allow_kv_subtile=arch // 10 in [10, 11]``), effectively
  ``block_size[1] == tile_n``; ``block_size[0]`` must be a multiple of
  ``q_stage * tile_m`` (``q_stage == 1`` on SM90 forward).  We therefore emit
  ``block_size == (tile_m, tile_n)`` — one sparse block per kernel tile.
* ``interface.py::_flash_attn_fwd``: with ``pack_gqa`` (GQA, auto when
  ``qhead_per_kvhead > 1``) the block-sparse head dim must be 1 (broadcast) —
  visibility is head-independent, so we emit ``(1, 1, M, ...)`` and GQA is
  handled natively.  Varlen (``cu_seqlens_q``) would require
  ``cu_total_m_blocks`` (and ``cu_block_idx_offsets`` with varlen K); the C5
  single packed sequence uses batch size 1 with ``cu_seqlens=None``, i.e. the
  fixed-length path, so those fields stay ``None`` here.
* ``flash_attn/cute/compute_block_sparsity.py::BlockSparsityKernel`` — the
  upstream on-GPU classifier; its semantics are mirrored exactly by
  :func:`classify_tiles`: per ``(m_block, n_block)`` over **real pairs only**
  (``q < seqlen_q``, ``k < seqlen_k``) — partial if any masked and any
  unmasked (→ ``mask_block_idx``), full if all unmasked (→ ``full_block_idx``),
  skipped if all masked.  Indices are written in **ascending** n_block order
  (loop ascending, packed left).
* ``flash_attn/cute/block_sparse_utils.py::consume_block_sparse_loads`` (SM90
  path, ``flash_fwd_sm90.py``) — full-list blocks run with
  ``mask_mod=None``; mask-list blocks run with the element ``mask_mod``.
  ``mask_seqlen=True`` is applied to the **first processed** block of each
  list, i.e. the **last stored** index, so ascending storage guarantees the
  tail KV block (the only one that can contain ``k >= T`` lanes) gets its
  out-of-range lanes masked by the kernel.  "Fully visible" therefore means
  every *real* pair in the tile is permitted; padded lanes never leak.
* ``interface.py::_tile_size_fwd_sm90`` — SM90 forward tile sizes.  Because a
  ``mask_mod`` forces ``causal=False, local=False``
  (``_resolve_causal_local_window``), the applicable rule is the non-causal
  one; :func:`sm90_fwd_tile_size` mirrors it (head_dim_v == head_dim, as K1
  requires ``k.shape[2] == q.shape[2]``).

Packing used (same as K1): one packed sequence, batch size 1, over the
original contiguous unique ``(T, H, D)`` Q/K/V.  Metadata is built **once per
(batch, tile-size, window) config** and cached (:class:`SparseMetadataCache`),
so identical layers share it — never rebuilt per layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Optional

import torch

try:  # package import (tests, runtime)
    from .branch_mask import (
        DAO_FLASH_ATTENTION_PIN,
        FA4_HUB_REV,
        FA4_VERSION,
        KERNELS_COMMUNITY_PIN,
        BranchMaskMetadata,
        build_metadata,
        validate_layout,
        window_scalar,
    )
except ImportError:  # direct file import with fa4/ on sys.path
    from branch_mask import (  # type: ignore
        DAO_FLASH_ATTENTION_PIN,
        FA4_HUB_REV,
        FA4_VERSION,
        KERNELS_COMMUNITY_PIN,
        BranchMaskMetadata,
        build_metadata,
        validate_layout,
        window_scalar,
    )

__all__ = [
    "KERNELS_COMMUNITY_PIN",
    "DAO_FLASH_ATTENTION_PIN",
    "FA4_VERSION",
    "FA4_HUB_REV",
    "BlockSparseTensorsTorchView",
    "SparseTileMetadata",
    "SparseMetadataCache",
    "sm90_fwd_tile_size",
    "ceildiv",
    "classify_tiles",
    "build_sparse_metadata",
    "validate_sparse_metadata",
    "expand_sparse_visibility",
    "tile_stats",
    "get_sparse_metadata",
]


def ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def sm90_fwd_tile_size(head_dim: int, *, sparse_block_size_q: Optional[int] = None) -> tuple[int, int]:
    """SM90 forward ``(tile_m, tile_n)`` — mirror of ``interface.py::_tile_size_fwd_sm90``.

    arch 9.x, ``is_causal=False, is_local=False`` (a ``mask_mod`` forces both
    off via ``_resolve_causal_local_window``) and ``head_dim_v == head_dim``
    (K1 requires ``k.shape[2] == q.shape[2]``).  ``sparse_block_size_q`` mirrors
    the upstream feedback of ``block_size[0]`` into the tile heuristic.
    """
    if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim % 8 != 0 or not 8 <= head_dim <= 256:
        raise ValueError(f"head_dim must be a multiple of 8 in [8, 256], got {head_dim!r}")
    if head_dim <= 64:
        if sparse_block_size_q is not None and sparse_block_size_q % 192 != 0:
            return (128, 128)
        return (192, 128)
    if head_dim <= 96:
        if sparse_block_size_q is not None and sparse_block_size_q % 192 != 0:
            return (128, 128)
        return (192, 144)  # non-causal
    if head_dim <= 128:
        return (128, 128)
    if head_dim <= 192:
        return (128, 112)  # head_dim_v > 128
    return (128, 80)  # head_dim 256


class BlockSparseTensorsTorchView(NamedTuple):
    """Duck-typed mirror of ``block_sparsity.BlockSparseTensorsTorch``.

    Same fields in the same order, so it can be passed directly as
    ``block_sparse_tensors=`` to the pinned ``flash_attn_func`` (K2b); upstream
    only accesses attributes (``.mask_block_cnt`` etc.) and shapes.  Built
    without importing the CuTe DSL, so this module stays CPU-importable.
    """

    mask_block_cnt: torch.Tensor
    mask_block_idx: torch.Tensor
    full_block_cnt: Optional[torch.Tensor] = None
    full_block_idx: Optional[torch.Tensor] = None
    cu_total_m_blocks: Optional[torch.Tensor] = None
    cu_block_idx_offsets: Optional[torch.Tensor] = None
    block_size: Optional[tuple[int, int]] = None
    dq_write_order: Optional[torch.Tensor] = None
    dq_write_order_full: Optional[torch.Tensor] = None
    spt: Optional[bool] = None


@dataclass(frozen=True)
class SparseTileMetadata:
    """Compact FA4 block-sparse metadata for one packed batch + tile/window config.

    Fixed-length packing (batch size 1, ``cu_seqlens=None``): ``mask_block_cnt``
    is ``(1, 1, M)`` int32 and ``mask_block_idx`` is ``(1, 1, M, E_mask)`` int32
    (``E_mask = max(1, max_m cnt)``; only entries ``< cnt`` are read by FA4,
    padding is 0); likewise ``full_block_cnt``/``full_block_idx``.  The head
    dim is 1 and broadcasts (required for ``pack_gqa``, harmless for MHA):
    visibility is head-independent, so GQA needs no per-head metadata.
    ``block_size == (tile_m, tile_n)`` (one sparse block per kernel tile, as
    SM90 requires).  ``cu_total_m_blocks``/``cu_block_idx_offsets`` stay
    ``None`` — they are only required on the varlen path, which the C5 single
    packed sequence does not use.  Index lists are **ascending** in n_block so
    the tail KV block (the only one that may contain ``k >= T`` lanes) is the
    last stored entry of its list and receives the kernel's ``mask_seqlen``
    masking.
    """

    mask_block_cnt: torch.Tensor  # (1, 1, M) int32
    mask_block_idx: torch.Tensor  # (1, 1, M, E_mask) int32, ascending, 0-padded
    full_block_cnt: torch.Tensor  # (1, 1, M) int32
    full_block_idx: torch.Tensor  # (1, 1, M, E_full) int32, ascending, 0-padded
    block_size: tuple[int, int]  # (tile_m, tile_n)
    T: int
    window: Optional[int]  # logical sliding window as passed (None = no window)
    cu_total_m_blocks: Optional[torch.Tensor] = None
    cu_block_idx_offsets: Optional[torch.Tensor] = None

    @property
    def tile_m(self) -> int:
        return self.block_size[0]

    @property
    def tile_n(self) -> int:
        return self.block_size[1]

    @property
    def num_m_blocks(self) -> int:
        return ceildiv(self.T, self.tile_m)

    @property
    def num_n_blocks(self) -> int:
        return ceildiv(self.T, self.tile_n)

    def to(self, device) -> "SparseTileMetadata":
        return SparseTileMetadata(
            mask_block_cnt=self.mask_block_cnt.to(device),
            mask_block_idx=self.mask_block_idx.to(device),
            full_block_cnt=self.full_block_cnt.to(device),
            full_block_idx=self.full_block_idx.to(device),
            block_size=self.block_size,
            T=self.T,
            window=self.window,
            cu_total_m_blocks=None if self.cu_total_m_blocks is None else self.cu_total_m_blocks.to(device),
            cu_block_idx_offsets=None
            if self.cu_block_idx_offsets is None
            else self.cu_block_idx_offsets.to(device),
        )

    def as_block_sparse_tensors_torch(self) -> BlockSparseTensorsTorchView:
        """The pinned ``BlockSparseTensorsTorch`` interface (fixed-length path)."""
        return BlockSparseTensorsTorchView(
            mask_block_cnt=self.mask_block_cnt,
            mask_block_idx=self.mask_block_idx,
            full_block_cnt=self.full_block_cnt,
            full_block_idx=self.full_block_idx,
            cu_total_m_blocks=self.cu_total_m_blocks,
            cu_block_idx_offsets=self.cu_block_idx_offsets,
            block_size=self.block_size,
        )

    def tile_lists(self) -> tuple[list[list[int]], list[list[int]]]:
        """Per-m-block ``(full_lists, mask_lists)`` of ascending n-block indices."""
        full_lists, mask_lists = [], []
        for m in range(self.num_m_blocks):
            fc = int(self.full_block_cnt[0, 0, m])
            mc = int(self.mask_block_cnt[0, 0, m])
            full_lists.append([int(x) for x in self.full_block_idx[0, 0, m, :fc].tolist()])
            mask_lists.append([int(x) for x in self.mask_block_idx[0, 0, m, :mc].tolist()])
        return full_lists, mask_lists


def _check_tile_size(name: str, v) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ValueError(f"{name} must be a positive int, got {v!r}")
    return v


def classify_tiles(
    md: BranchMaskMetadata,
    window=None,
    *,
    tile_m: int,
    tile_n: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """Classify every ``(q_tile, k_tile)`` pair — mirror of upstream BlockSparsityKernel.

    Returns ``(full_lists, mask_lists)``: per m-block, the ascending lists of
    fully-visible (all real pairs permitted) and partial (some but not all
    real pairs permitted) n-blocks; fully invisible tiles appear in neither.
    Only real pairs (``q < T``, ``k < T``) are classified — padded lanes are
    handled by the kernel's ``mask_seqlen`` on the last-listed block.

    The predicate is evaluated from the K1 batch metadata (aux tensors) in
    ``tile_m x T`` transient chunks — never a materialized ``(T, T)`` mask.
    """
    tile_m = _check_tile_size("tile_m", tile_m)
    tile_n = _check_tile_size("tile_n", tile_n)
    T = md.T
    w = window_scalar(window)
    M, N = ceildiv(T, tile_m), ceildiv(T, tile_n)
    seg_id = md.seg_id.to(torch.long)
    pl = md.seg_prefix_len.to(torch.long)
    pos = md.positions.to(torch.long)
    idx = torch.arange(T)
    full_lists: list[list[int]] = []
    mask_lists: list[list[int]] = []
    for m in range(M):
        q0, q1 = m * tile_m, min((m + 1) * tile_m, T)
        q = torch.arange(q0, q1)
        # vis[q, k] for k in [0, T) — the K1 predicate, chunked over q-tiles
        same_segment = seg_id[None, :] == seg_id[q][:, None]
        in_shared_prefix = idx[None, :] < pl[q][:, None]
        causal = pos[None, :] <= pos[q][:, None]
        in_window = (pos[q][:, None] - pos[None, :]) < w
        vis = (same_segment | in_shared_prefix) & causal & in_window  # (qm, T)
        fulls: list[int] = []
        masks: list[int] = []
        for n in range(N):
            k0, k1 = n * tile_n, min((n + 1) * tile_n, T)
            sub = vis[:, k0:k1]
            c = int(sub.sum())
            if c == sub.numel():
                fulls.append(n)
            elif c > 0:
                masks.append(n)
        full_lists.append(fulls)
        mask_lists.append(masks)
    return full_lists, mask_lists


def build_sparse_metadata(
    segments,
    positions,
    *,
    head_dim: Optional[int] = None,
    tile_m: Optional[int] = None,
    tile_n: Optional[int] = None,
    window=None,
    device=None,
) -> SparseTileMetadata:
    """Build the compact FA4 block-sparse metadata for one packed batch.

    Tile dimensions come either from ``head_dim`` (production mapping:
    :func:`sm90_fwd_tile_size`, i.e. the SM90 kernel tiles for that head dim
    with ``mask_mod`` forcing causal/local off) or from explicit ``tile_m``/
    ``tile_n`` (CPU tests with small adversarial tiles).  Exactly one of the
    two forms must be given.  ``window`` is the per-layer logical sliding
    window; it is part of the metadata (and of the cache key), not baked into
    the batch aux tensors.
    """
    if head_dim is not None and (tile_m is not None or tile_n is not None):
        raise ValueError("pass either head_dim or explicit tile_m/tile_n, not both")
    if head_dim is not None:
        tile_m, tile_n = sm90_fwd_tile_size(head_dim)
        # Consistency with the upstream feedback of block_size[0] into the
        # tile heuristic (interface.py::get_fwd_config -> _tile_size_fwd_sm90).
        if sm90_fwd_tile_size(head_dim, sparse_block_size_q=tile_m) != (tile_m, tile_n):
            raise ValueError(
                f"block_size[0]={tile_m} is not self-consistent for head_dim={head_dim}"
            )
    else:
        if tile_m is None or tile_n is None:
            raise ValueError("provide head_dim or both tile_m and tile_n")
        tile_m = _check_tile_size("tile_m", tile_m)
        tile_n = _check_tile_size("tile_n", tile_n)

    md = build_metadata(segments, positions)  # validates the C3 layout
    T = md.T
    w = window_scalar(window)
    M, N = ceildiv(T, tile_m), ceildiv(T, tile_n)
    full_lists, mask_lists = classify_tiles(md, window, tile_m=tile_m, tile_n=tile_n)

    e_mask = max([1] + [len(l) for l in mask_lists])
    e_full = max([1] + [len(l) for l in full_lists])
    mask_cnt = torch.zeros((1, 1, M), dtype=torch.int32)
    mask_idx = torch.zeros((1, 1, M, e_mask), dtype=torch.int32)
    full_cnt = torch.zeros((1, 1, M), dtype=torch.int32)
    full_idx = torch.zeros((1, 1, M, e_full), dtype=torch.int32)
    for m in range(M):
        mask_cnt[0, 0, m] = len(mask_lists[m])
        full_cnt[0, 0, m] = len(full_lists[m])
        if mask_lists[m]:
            mask_idx[0, 0, m, : len(mask_lists[m])] = torch.tensor(mask_lists[m], dtype=torch.int32)
        if full_lists[m]:
            full_idx[0, 0, m, : len(full_lists[m])] = torch.tensor(full_lists[m], dtype=torch.int32)

    meta = SparseTileMetadata(
        mask_block_cnt=mask_cnt,
        mask_block_idx=mask_idx,
        full_block_cnt=full_cnt,
        full_block_idx=full_idx,
        block_size=(tile_m, tile_n),
        T=T,
        window=window,
    )
    # sanity: encoded window must round-trip
    assert window_scalar(meta.window) == w
    meta = validate_sparse_metadata(meta, segments, positions, window=window)
    if device is not None:
        meta = meta.to(device)
    return meta


def validate_sparse_metadata(
    meta: SparseTileMetadata,
    segments,
    positions,
    *,
    window=None,
) -> SparseTileMetadata:
    """Structural validation against the pinned fixed-length interface rules.

    Checks shapes/dtypes, ``block_size == (tile_m, tile_n)`` with
    ``M == ceildiv(T, tile_m)``, ``N == ceildiv(T, tile_n)``, ``1 <= E <= N``,
    counts in ``[0, E]``, indices ``< N``, strictly ascending within each list,
    zero padding past the count, full/mask lists disjoint, varlen fields
    ``None`` on the fixed-length path, and that the encoded window matches.
    Returns ``meta`` unchanged (raises on any violation).
    """
    if not isinstance(meta, SparseTileMetadata):
        raise TypeError(f"expected SparseTileMetadata, got {type(meta).__name__}")
    seg, pos = validate_layout(segments, positions, meta.T, window)
    T = meta.T
    tile_m, tile_n = meta.block_size
    _check_tile_size("block_size[0]", tile_m)
    _check_tile_size("block_size[1]", tile_n)
    M, N = ceildiv(T, tile_m), ceildiv(T, tile_n)
    if window_scalar(meta.window) != window_scalar(window):
        raise ValueError(f"metadata window {meta.window!r} != requested window {window!r}")
    if meta.cu_total_m_blocks is not None or meta.cu_block_idx_offsets is not None:
        raise ValueError(
            "cu_total_m_blocks/cu_block_idx_offsets are varlen-only; the C5 single packed "
            "sequence (b=1, cu_seqlens=None) uses the fixed-length path and must leave them None"
        )
    for name, cnt, idx in (
        ("mask", meta.mask_block_cnt, meta.mask_block_idx),
        ("full", meta.full_block_cnt, meta.full_block_idx),
    ):
        if cnt.dtype != torch.int32 or idx.dtype != torch.int32:
            raise ValueError(f"{name}_block_cnt/idx must be int32, got {cnt.dtype}/{idx.dtype}")
        if cnt.shape != (1, 1, M) or idx.shape[:3] != (1, 1, M):
            raise ValueError(
                f"{name}_block_cnt must be (1,1,{M}) and {name}_block_idx (1,1,{M},E), "
                f"got {tuple(cnt.shape)}/{tuple(idx.shape)}"
            )
        E = idx.shape[3]
        if not 1 <= E <= max(N, 1):
            raise ValueError(f"{name}_block_idx last dim E={E} must be in [1, {max(N, 1)}]")
        for m in range(M):
            c = int(cnt[0, 0, m])
            if not 0 <= c <= E:
                raise ValueError(f"{name}_block_cnt[{m}]={c} out of [0, {E}]")
            entries = [int(x) for x in idx[0, 0, m, :c].tolist()]
            if any(not 0 <= x < N for x in entries):
                raise ValueError(f"{name}_block_idx[{m}] has out-of-range n_block: {entries} (N={N})")
            if entries != sorted(entries) or len(set(entries)) != len(entries):
                raise ValueError(
                    f"{name}_block_idx[{m}] must be strictly ascending (tail block last for "
                    f"mask_seqlen), got {entries}"
                )
            if any(int(x) != 0 for x in idx[0, 0, m, c:].tolist()):
                raise ValueError(f"{name}_block_idx[{m}] padding past cnt must be 0")
    full_lists, mask_lists = meta.tile_lists()
    for m in range(M):
        if set(full_lists[m]) & set(mask_lists[m]):
            raise ValueError(f"n_block in both full and mask lists for m={m}")
    return meta


def expand_sparse_visibility(
    meta: SparseTileMetadata,
    md: Optional[BranchMaskMetadata] = None,
    *,
    segments=None,
    positions=None,
    window=None,
) -> torch.Tensor:
    """CPU oracle: expand the sparse metadata back to a dense ``(T, T)`` mask.

    Full tiles contribute all their real pairs; partial tiles contribute
    exactly the K1 element predicate; invisible tiles contribute nothing.
    Test/oracle helper only — never produced on the kernel path.  Must equal
    ``core_eval.attention.build_visibility`` exactly (see tests).
    """
    if md is None:
        if segments is None or positions is None:
            raise ValueError("provide md or segments+positions")
        md = build_metadata(segments, positions)
    if md.T != meta.T:
        raise ValueError(f"metadata T={meta.T} != batch T={md.T}")
    if window is None:
        window = meta.window
    if window_scalar(window) != window_scalar(meta.window):
        raise ValueError(f"window {window!r} does not match metadata window {meta.window!r}")
    w = window_scalar(window)
    T = meta.T
    tile_m, tile_n = meta.block_size
    seg_id = md.seg_id.to(torch.long)
    pl = md.seg_prefix_len.to(torch.long)
    pos = md.positions.to(torch.long)
    idx = torch.arange(T)
    vis = torch.zeros((T, T), dtype=torch.bool)
    full_lists, mask_lists = meta.tile_lists()
    for m in range(meta.num_m_blocks):
        q0, q1 = m * tile_m, min((m + 1) * tile_m, T)
        for n in full_lists[m]:
            k0, k1 = n * tile_n, min((n + 1) * tile_n, T)
            vis[q0:q1, k0:k1] = True
        if mask_lists[m]:
            q = torch.arange(q0, q1)
            same_segment = seg_id[None, :] == seg_id[q][:, None]
            in_shared_prefix = idx[None, :] < pl[q][:, None]
            causal = pos[None, :] <= pos[q][:, None]
            in_window = (pos[q][:, None] - pos[None, :]) < w
            pred = (same_segment | in_shared_prefix) & causal & in_window
            for n in mask_lists[m]:
                k0, k1 = n * tile_n, min((n + 1) * tile_n, T)
                vis[q0:q1, k0:k1] = pred[:, k0:k1]
    return vis


def tile_stats(meta: SparseTileMetadata) -> dict:
    """Tile counts and metadata size vs a dense ``(T, T)`` mask."""
    full_lists, mask_lists = meta.tile_lists()
    n_full = sum(len(l) for l in full_lists)
    n_mask = sum(len(l) for l in mask_lists)
    total = meta.num_m_blocks * meta.num_n_blocks
    n_entries = int(meta.mask_block_idx.numel() + meta.full_block_idx.numel())
    n_cnt = int(meta.mask_block_cnt.numel() + meta.full_block_cnt.numel())
    return {
        "T": meta.T,
        "tile_m": meta.tile_m,
        "tile_n": meta.tile_n,
        "num_m_blocks": meta.num_m_blocks,
        "num_n_blocks": meta.num_n_blocks,
        "total_tiles": total,
        "full_tiles": n_full,
        "partial_tiles": n_mask,
        "skipped_tiles": total - n_full - n_mask,
        "executed_tiles": n_full + n_mask,
        "metadata_int32_entries": n_cnt + n_entries,
        "dense_mask_entries": meta.T * meta.T,
    }


class SparseMetadataCache:
    """Cache of :class:`SparseTileMetadata` per (batch, tile-size, window) config.

    The expensive part (layout validation + tile classification) is done once
    per distinct ``(segments, positions, block_size, window)``; layers sharing
    the same batch and window reuse the same metadata object instead of
    rebuilding it per layer.
    """

    def __init__(self) -> None:
        self._cache: dict = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(segments, positions, tile_m, tile_n, window) -> tuple:
        # pure-torch value key (no numpy dependency)
        seg = tuple(torch.as_tensor(segments).to(torch.int32).cpu().reshape(-1).tolist())
        pos = tuple(torch.as_tensor(positions).to(torch.int32).cpu().reshape(-1).tolist())
        return (seg, pos, tile_m, tile_n, window)

    def get(
        self,
        segments,
        positions,
        *,
        head_dim: Optional[int] = None,
        tile_m: Optional[int] = None,
        tile_n: Optional[int] = None,
        window=None,
    ) -> SparseTileMetadata:
        if head_dim is not None:
            tm, tn = sm90_fwd_tile_size(head_dim)
        else:
            tm = _check_tile_size("tile_m", tile_m)
            tn = _check_tile_size("tile_n", tile_n)
        key = self._key(segments, positions, tm, tn, window)
        if key in self._cache:
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        meta = build_sparse_metadata(
            segments, positions, tile_m=tm, tile_n=tn, window=window
        )
        self._cache[key] = meta
        return meta

    def cache_info(self) -> tuple[int, int, int]:
        return (self.hits, self.misses, len(self._cache))


_DEFAULT_CACHE = SparseMetadataCache()


def get_sparse_metadata(
    segments,
    positions,
    *,
    head_dim: Optional[int] = None,
    tile_m: Optional[int] = None,
    tile_n: Optional[int] = None,
    window=None,
) -> SparseTileMetadata:
    """Module-level cached variant of :func:`build_sparse_metadata`."""
    return _DEFAULT_CACHE.get(
        segments, positions, head_dim=head_dim, tile_m=tile_m, tile_n=tile_n, window=window
    )
