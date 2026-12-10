"""K2b — connect the K2a sparse tile scheduling to the ACTUAL pinned FA4 op.

This module is the **sparse execution arm**: it invokes the pinned
``flash_attn.cute.interface.flash_attn_func`` with

* ``block_sparse_tensors=`` — the K2a :class:`SparseTileMetadata` as a
  :class:`BlockSparseTensorsTorchView` (duck-typed
  ``block_sparsity.BlockSparseTensorsTorch``), and
* ``mask_mod=`` — the K1 :func:`branch_mask.branch_mask_mod` element predicate,

on the **original contiguous unique** ``(T, H, D)`` Q/K/V (batch size 1,
``unsqueeze(0)`` views — no copy, no K/V expansion, no concatenated
prompt/suffix K/V, no paged attention).  Per the pinned source
(``block_sparse_utils.py::consume_block_sparse_loads``, SM90 path in
``flash_fwd_sm90.py``), full-list blocks run with ``mask_mod=None`` and
mask-list blocks run with the element ``mask_mod``; fully masked tiles are
skipped entirely.  The kernel keeps its native online softmax, MMA and memory
pipeline — nothing here reimplements them.  The K1 mask-only arm
(:func:`branch_mask.shared_prefix_attn_fa4`) is preserved as a separate
hypothesis sharing the exact same invocation path
(:func:`branch_mask._fa4_invoke`): it passes ``block_sparse_tensors=None`` and
still executes masked tiles, isolating the benefit of sparse traversal.

Pinned upstream (TODO.md §14, K0-FA4 record — same pins as K1/K2a):

* kernels-community @ ``4003e9fbc75c7c769d32ba85c3d3c3c677159ea3``;
* Dao-AILab/flash-attention @ ``9d61d35ba876834539af7df369fbabef1ad1e5d7``
  (``flash_attn/cute/`` CuTe DSL), version ``4.0.0.beta30``;
* HF Hub ``kernels/kernels-community`` flash-attn4 rev
  ``6f0a3157b30853ce92fca25800538a57d82383cc``.

Verified interface facts at the pins (K0-FA4 record + K2a docstrings):

* ``interface.py::_flash_attn_fwd`` accepts ``block_sparse_tensors`` together
  with ``mask_mod``; ``block_sparsity.normalize_block_sparse_config`` enforces
  the SM90 constraints ``block_size[1] == tile_n`` (``allow_kv_subtile`` is
  False on SM90) and ``block_size[0]`` a multiple of ``q_stage * tile_m``
  (``q_stage == 1`` on SM90 forward) — checked in
  :func:`_validate_sparse_for_invocation` against
  :func:`sparse_tiles.sm90_fwd_tile_size` (which mirrors
  ``interface.py::_tile_size_fwd_sm90`` incl. the ``block_size[0]`` feedback).
* With ``pack_gqa`` (auto when ``qhead_per_kvhead > 1``) the block-sparse head
  dim must be 1 and is broadcast (``_expand_sparsity_tensor``); visibility is
  head-independent, so K2a emits ``(1, 1, M, ...)`` — enforced here.
* Lists are ascending so the tail KV block is the last stored entry of each
  list and receives the kernel's ``mask_seqlen`` masking (K2a docstring,
  ``consume_block_sparse_loads``).
* ``mask_mod`` forces ``causal=False, local=False``
  (``_resolve_causal_local_window``); we pass ``causal=False`` and no
  ``window_size`` — the mod encodes logical causality + window from the K1
  aux tensors + ``aux_scalars``.

Device metadata (K1 aux tensors + K2a sparse tensors) is built and uploaded
**once per (batch, head_dim, window, device)** via :func:`get_device_metadata`
(:class:`DeviceMetadataCache`); layers sharing the layout reuse the same device
tensors — no per-layer CPU tensor creation or re-upload.  Unsupported
combinations (non-CUDA/non-SM90, non-bf16/fp16, bad head dim, malformed layout,
tampered/inconsistent sparse metadata, varlen fields on the fixed-length path,
block_size violating SM90 constraints, head dim > 1) are rejected explicitly
*before* any kernel call.
"""

from __future__ import annotations

from typing import Optional

import torch

try:  # package import (tests, runtime)
    from .branch_mask import (
        DAO_FLASH_ATTENTION_PIN,
        FA4_HUB_REV,
        FA4_VERSION,
        KERNELS_COMMUNITY_PIN,
        _FA4_DTYPES,
        _fa4_invoke,
        _validate_layer_config,
        _validate_qkv,
        BranchMaskMetadata,
        branch_mask_mod,
        build_metadata,
        expand_visibility_from_metadata,
        validate_layout,
        window_scalar,
    )
    from .sparse_tiles import (
        BlockSparseTensorsTorchView,
        SparseTileMetadata,
        build_sparse_metadata,
        expand_sparse_visibility,
        get_sparse_metadata,
        sm90_fwd_tile_size,
        tile_stats,
        validate_sparse_metadata,
    )
except ImportError:  # direct file import with fa4/ on sys.path
    from branch_mask import (  # type: ignore
        DAO_FLASH_ATTENTION_PIN,
        FA4_HUB_REV,
        FA4_VERSION,
        KERNELS_COMMUNITY_PIN,
        _FA4_DTYPES,
        _fa4_invoke,
        _validate_layer_config,
        _validate_qkv,
        BranchMaskMetadata,
        branch_mask_mod,
        build_metadata,
        expand_visibility_from_metadata,
        validate_layout,
        window_scalar,
    )
    from sparse_tiles import (  # type: ignore
        BlockSparseTensorsTorchView,
        SparseTileMetadata,
        build_sparse_metadata,
        expand_sparse_visibility,
        get_sparse_metadata,
        sm90_fwd_tile_size,
        tile_stats,
        validate_sparse_metadata,
    )

__all__ = [
    "KERNELS_COMMUNITY_PIN",
    "DAO_FLASH_ATTENTION_PIN",
    "FA4_VERSION",
    "FA4_HUB_REV",
    "DeviceMetadataCache",
    "get_device_metadata",
    "validate_sparse_for_invocation",
    "shared_prefix_attn_fa4_sparse",
    "prepared_tile_metrics",
]


# ---------------------------------------------------------------------------
# Device metadata cache: built + uploaded ONCE per (batch, head_dim, window,
# device); layers reusing the same layout share the same device tensors.
# ---------------------------------------------------------------------------


class DeviceMetadataCache:
    """Cache of ``(BranchMaskMetadata, SparseTileMetadata)`` on one device.

    Keyed by ``(segments, positions, head_dim, window, device)``; the K1 aux
    tensors are built once per batch and the K2a sparse classification once per
    (batch, tile-size, window) (via :func:`sparse_tiles.get_sparse_metadata`),
    then moved to ``device`` once.  Repeated calls for the same config (e.g.
    every layer of a batch) return the identical objects — no per-layer CPU
    tensor creation or re-upload.
    """

    def __init__(self) -> None:
        # Retain at most eight configurations in FIFO order while reusing layer metadata.
        self._cache: dict = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(segments, positions, head_dim: int, window, device) -> tuple:
        # pure-torch value key (no numpy dependency)
        seg = tuple(torch.as_tensor(segments).to(torch.int32).cpu().reshape(-1).tolist())
        pos = tuple(torch.as_tensor(positions).to(torch.int32).cpu().reshape(-1).tolist())
        return (seg, pos, int(head_dim), window, str(device))

    def get(self, segments, positions, *, head_dim: int, window=None, device=None):
        key = self._key(segments, positions, head_dim, window, device)
        if key in self._cache:
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        md = build_metadata(segments, positions, device=device)
        meta = get_sparse_metadata(segments, positions, head_dim=head_dim, window=window).to(device)
        if len(self._cache) >= 8:
            del self._cache[next(iter(self._cache))]
        self._cache[key] = (md, meta)
        return md, meta

    def cache_info(self) -> tuple[int, int, int]:
        return (self.hits, self.misses, len(self._cache))


_DEFAULT_DEVICE_CACHE = DeviceMetadataCache()


def get_device_metadata(segments, positions, *, head_dim: int, window=None, device=None):
    """Module-level cached ``(BranchMaskMetadata, SparseTileMetadata)`` on ``device``.

    Build once per batch/config, reuse across layers: identical calls return the
    same device-resident objects.
    """
    return _DEFAULT_DEVICE_CACHE.get(segments, positions, head_dim=head_dim, window=window, device=device)


# ---------------------------------------------------------------------------
# Invocation-time validation of the sparse metadata against the pinned SM90
# interface rules — every check raises BEFORE any kernel call.
# ---------------------------------------------------------------------------


def validate_sparse_for_invocation(
    meta,
    segments,
    positions,
    *,
    T: int,
    head_dim: int,
    window=None,
    device=None,
) -> SparseTileMetadata:
    """Validate K2a sparse metadata for the pinned FA4 SM90 invocation.

    Enforces, in order (all ``ValueError``/``TypeError``, before any call):
    type; ``meta.T == T``; all four index/count tensors on ``device``; head dim
    1 (broadcast — required with ``pack_gqa``); SM90 ``block_size`` constraints
    against :func:`sm90_fwd_tile_size` for this ``head_dim`` (``block_size[1] ==
    tile_n``, ``block_size[0]`` a multiple of ``tile_m``, self-consistent with
    the ``block_size[0]`` feedback into the tile heuristic); then the full
    structural validation of :func:`sparse_tiles.validate_sparse_metadata`
    (shapes/dtypes, ascending compact lists, disjoint full/mask, varlen fields
    ``None`` on the fixed-length path, window match).  Returns ``meta``.
    """
    if not isinstance(meta, SparseTileMetadata):
        raise TypeError(f"sparse_metadata must be a SparseTileMetadata, got {type(meta).__name__}")
    if meta.T != T:
        raise ValueError(f"sparse metadata T={meta.T} does not match q T={T} (same batch required)")
    for name in ("mask_block_cnt", "mask_block_idx", "full_block_cnt", "full_block_idx"):
        t = getattr(meta, name)
        if device is not None and t.device != torch.device(device):
            raise ValueError(
                f"sparse metadata {name} device {t.device} != q device {torch.device(device)} "
                "(build/upload once per batch via get_device_metadata)"
            )
    if (
        meta.mask_block_cnt.dim() != 3
        or meta.mask_block_idx.dim() != 4
        or meta.mask_block_cnt.shape[1] != 1
        or meta.mask_block_idx.shape[1] != 1
    ):
        raise ValueError(
            "block-sparse head dim must be 1 (broadcast over heads; required with pack_gqa), got "
            f"cnt {tuple(meta.mask_block_cnt.shape)} / idx {tuple(meta.mask_block_idx.shape)}"
        )
    # SM90 constraints (normalize_block_sparse_config at the pin): with
    # allow_kv_subtile=False on SM90, block_size[1] == tile_n; block_size[0] a
    # multiple of q_stage*tile_m (q_stage==1 on SM90 fwd).  tile_m/tile_n come
    # from _tile_size_fwd_sm90 with the block_size[0] feedback, mirrored by
    # sm90_fwd_tile_size(head_dim, sparse_block_size_q=block_size[0]).
    bs_m, bs_n = meta.block_size
    tile_m, tile_n = sm90_fwd_tile_size(head_dim, sparse_block_size_q=bs_m)
    if bs_n != tile_n:
        raise ValueError(
            f"SM90 requires block_size[1] == tile_n: got block_size={meta.block_size}, "
            f"tile_n={tile_n} for head_dim={head_dim} (allow_kv_subtile=False on SM90)"
        )
    if bs_m % tile_m != 0:
        raise ValueError(
            f"SM90 requires block_size[0] to be a multiple of tile_m: got block_size[0]={bs_m}, "
            f"tile_m={tile_m} for head_dim={head_dim}"
        )
    # full structural validation (also checks the window matches)
    return validate_sparse_metadata(meta, segments, positions, window=window)


# ---------------------------------------------------------------------------
# Entry point: sparse FA4 shared-prefix attention over original Q/K/V.
# ---------------------------------------------------------------------------


def shared_prefix_attn_fa4_sparse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    segments,
    positions,
    scale=None,
    softcap=None,
    window=None,
    sparse_metadata: Optional[SparseTileMetadata] = None,
    mask_metadata: Optional[BranchMaskMetadata] = None,
) -> torch.Tensor:
    """Sparse FA4 shared-prefix attention (C5) over original contiguous Q/K/V.

    ``q`` is ``(T, Hq, D)``, ``k``/``v`` are ``(T, Hkv, D)`` (native GQA).  The
    pinned ``flash_attn_func`` is invoked once, batch size 1, with
    ``block_sparse_tensors=`` the validated K2a metadata (as
    ``BlockSparseTensorsTorch``) **plus** ``mask_mod=branch_mask_mod`` for the
    partial-tile element predicate; fully masked tiles are skipped by the
    kernel.  No dense mask, no K/V expansion/concatenation, no pages.
    Returns ``(T, Hq, D)`` in query order.

    ``sparse_metadata``/``mask_metadata`` may be prebuilt once per
    batch/config (see :func:`get_device_metadata`) and reused across layers;
    when omitted they are built+cached per ``(batch, head_dim, window,
    device)``.  Per-layer ``scale``/``softcap``/``window`` pass through
    natively (window as the ``aux_scalars`` entry).  Unsupported combos are
    rejected explicitly before any kernel call.
    """
    T, Hq, D = _validate_qkv(q, k, v)
    scale, softcap = _validate_layer_config(scale, softcap, window, D)
    if q.dtype not in _FA4_DTYPES:
        raise ValueError(
            f"FA4 CuTe supports bf16/fp16 Q/K/V (fp8 only on SM100); got {q.dtype}. "
            "Use the L1 Torch oracle (core_eval.attention.shared_prefix_attn) for other dtypes."
        )
    if D % 8 != 0 or D > 256:
        raise ValueError(f"FA4 requires head_dim a multiple of 8 and <= 256, got D={D}")
    if T == 0:
        return q.clone()

    seg, pos = validate_layout(segments, positions, T, window)

    # Build/upload device metadata once per (batch, head_dim, window, device);
    # layers sharing the layout reuse the identical tensors.
    if sparse_metadata is None or mask_metadata is None:
        md_cached, meta_cached = get_device_metadata(seg, pos, head_dim=D, window=window, device=q.device)
        if mask_metadata is None:
            mask_metadata = md_cached
        if sparse_metadata is None:
            sparse_metadata = meta_cached

    if not isinstance(mask_metadata, BranchMaskMetadata):
        raise TypeError(f"mask_metadata must be a BranchMaskMetadata, got {type(mask_metadata).__name__}")
    if mask_metadata.T != T:
        raise ValueError(f"mask metadata T={mask_metadata.T} does not match q T={T} (same batch required)")
    if mask_metadata.seg_id.device != q.device:
        raise ValueError(f"mask metadata device {mask_metadata.seg_id.device} != q device {q.device}")

    meta = validate_sparse_for_invocation(
        sparse_metadata, seg, pos, T=T, head_dim=D, window=window, device=q.device
    )

    w = window_scalar(window)
    # Shared invocation path with the K1 mask-only arm; here block_sparse_tensors
    # is set, so on SM90 full-list tiles run with mask_mod=None, mask-list tiles
    # with branch_mask_mod, and fully masked tiles are skipped.
    return _fa4_invoke(
        q,
        k,
        v,
        scale=scale,
        softcap=softcap,
        mask_mod=branch_mask_mod,
        aux_tensors=mask_metadata.aux_tensors(),
        aux_scalars=(w,),
        block_sparse_tensors=meta.as_block_sparse_tensors_torch(),
    )


# ---------------------------------------------------------------------------
# PREPARED metrics: executed tile counts vs theoretical allowed pairs.
# Oracle/reporting helper ONLY — the kernel path never expands a dense mask.
# ---------------------------------------------------------------------------


def prepared_tile_metrics(meta: SparseTileMetadata, segments=None, positions=None, *, window=None) -> dict:
    """Executed tile counts vs theoretical allowed pairs for one config.

    PREPARED metric for the K2b comparison report (and the prepared GPU test);
    expands the tiny dense predicate on CPU purely to count allowed pairs —
    never used on the kernel path.  ``theoretical_allowed_pairs`` is the exact
    number of visible ``(q, k)`` pairs (K1 predicate = L1 oracle);
    ``executed_tile_pairs`` is the padded upper bound ``executed_tiles *
    tile_m * tile_n`` of pairs the kernel may touch (full + partial tiles).
    """
    if segments is None or positions is None:
        raise ValueError("provide segments and positions for the metrics expansion")
    md = build_metadata(segments, positions)
    if md.T != meta.T:
        raise ValueError(f"metadata T={meta.T} != batch T={md.T}")
    if window is None:
        window = meta.window
    vis = expand_visibility_from_metadata(md, window)
    st = tile_stats(meta)
    allowed = int(vis.sum())
    executed_tile_pairs = st["executed_tiles"] * meta.tile_m * meta.tile_n
    # exactness cross-check (oracle only): the sparse expansion equals the
    # token-level predicate, so every allowed pair sits in an executed tile.
    assert torch.equal(expand_sparse_visibility(meta, md, window=window), vis)
    out = dict(st)
    out.update(
        theoretical_allowed_pairs=allowed,
        total_pairs=meta.T * meta.T,
        executed_tile_pairs=executed_tile_pairs,
        executed_tile_pairs_over_allowed=(executed_tile_pairs / allowed) if allowed else None,
        skip_ratio=(st["skipped_tiles"] / st["total_tiles"]) if st["total_tiles"] else None,
    )
    return out
