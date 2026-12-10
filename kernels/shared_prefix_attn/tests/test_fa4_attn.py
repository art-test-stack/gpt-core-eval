"""K1+K2a isolated CPU tests for the FA4 branch-aware arms.

K1 (mask-only) — executed here (CPU-only, deterministic):

1. The intended token-level predicate (CPU expansion of the DSL mask_mod,
   :func:`expand_visibility`) matches the L1 oracle
   ``core_eval.attention.build_visibility`` **exactly on full (T, T) matrices**
   across multiple questions, unequal/one-token branches, unaligned segment
   boundaries, several windows — plus the scalar mirror
   :func:`visibility_element` element-by-element.
2. Sibling + cross-question perturbation isolation in the expanded predicate
   (matrix assertions, and output invariance of the L1 oracle when V at
   invisible keys is perturbed).
3. The produced metadata/aux tensors (``build_metadata``) encode the same
   predicate, are compact int32 ``(T,)`` tensors, and are reusable across
   per-layer windows.
4. Explicit rejection of missing semantics (bad layouts, bad scale/softcap/
   window, bad shapes, fp32 on the FA4 path, no CUDA / no FA4 install).

K2a (sparse tile metadata) — executed here (CPU-only, deterministic):

5. For adversarial small layouts and many tile sizes, the sparse metadata
   (full/partial/skipped tiles) expanded back (:func:`expand_sparse_visibility`)
   is **exactly equal** to the independent token-level connectivity
   (L1 ``build_visibility`` and K1 ``expand_visibility``): no allowed pair is
   skipped (every visible pair sits in a full or partial tile) and no
   forbidden pair is admitted (full tiles are all-visible, skipped tiles are
   all-masked).  Tile counts, metadata sizes vs a dense mask, structural
   interface rules (shapes/dtypes/ascending/compact E/block_size), the SM90
   tile-size mapping, GQA head-broadcast, and per-(tile,window) caching are
   asserted; bad configs and tampered metadata are rejected explicitly.
6. A *prepared, not executed* GPU parity test (skipped without CUDA+FA4) and a
   check that the prepared parity plan + pins are tracked.

K2b (sparse execution connected to the pinned FA4 op) — executed here (CPU-only):

7. Routing: with the FA4 device gate + loader patched by a *capturing fake*
   (NOT a fake kernel — it only records the call), the sparse entry
   :func:`shared_prefix_attn_fa4_sparse` invokes the pinned ``flash_attn_func``
   with ``block_sparse_tensors=`` (the K2a metadata as BlockSparseTensorsTorch)
   **plus** ``mask_mod=branch_mask_mod``, the original Q/K/V as ``(1,T,H,D)``
   views (same storage — no copy), native ``softmax_scale``/``softcap``,
   ``causal=False``, ``pack_gqa=None``, K1 aux tensors + window aux scalar; the
   K1 mask-only arm shares the same invocation path but passes NO
   ``block_sparse_tensors`` (separate hypothesis, masked tiles still execute).
8. Rejection: tampered/inconsistent sparse metadata (wrong T, window mismatch,
   non-SM90 block_size, head dim > 1, varlen fields set, wrong device, wrong
   type) and bad Q/K/V/config are rejected BEFORE the callable is ever invoked.
9. Metadata lifetime: device metadata is built/uploaded once per
   (batch, head_dim, window, device) — repeated layer calls reuse the identical
   device tensors while per-layer scale/softcap/window still pass through.
10. PREPARED metrics: executed tile counts (full/partial/skipped) vs the
    theoretical allowed pairs, computed on CPU for the report; plus a
    *prepared, not executed* three-way GPU parity test (mask-only vs sparse vs
    L1 oracle on the same Q/K/V), skipped without CUDA+FA4.

No CUDA execution happens in this task; the GPU parity tests are prepared only.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

# Self-contained imports: repo root (namespace package kernels/...) + src/.
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
for _p in (_REPO, os.path.join(_REPO, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_eval.attention import build_visibility, shared_prefix_attn  # noqa: E402
from core_eval.layout import Row, pack_shared_prefix  # noqa: E402
from core_eval.attention import _import_fa4_glue

bm_module, sparse_attn = _import_fa4_glue()
sparse_tiles = sys.modules["sparse_tiles"]
AUX_POSITIONS = bm_module.AUX_POSITIONS
AUX_SEG_ID = bm_module.AUX_SEG_ID
AUX_SEG_PREFIX_LEN = bm_module.AUX_SEG_PREFIX_LEN
DAO_FLASH_ATTENTION_PIN = bm_module.DAO_FLASH_ATTENTION_PIN
FA4_HUB_REV = bm_module.FA4_HUB_REV
FA4_VERSION = bm_module.FA4_VERSION
KERNELS_COMMUNITY_PIN = bm_module.KERNELS_COMMUNITY_PIN
NO_WINDOW = bm_module.NO_WINDOW
BranchMaskMetadata = bm_module.BranchMaskMetadata
branch_mask_mod = bm_module.branch_mask_mod
build_metadata = bm_module.build_metadata
expand_visibility = bm_module.expand_visibility
expand_visibility_from_metadata = bm_module.expand_visibility_from_metadata
fa4_available = bm_module.fa4_available
shared_prefix_attn_fa4 = bm_module.shared_prefix_attn_fa4
visibility_element = bm_module.visibility_element
window_scalar = bm_module.window_scalar
DeviceMetadataCache = sparse_attn.DeviceMetadataCache
get_device_metadata = sparse_attn.get_device_metadata
prepared_tile_metrics = sparse_attn.prepared_tile_metrics
shared_prefix_attn_fa4_sparse = sparse_attn.shared_prefix_attn_fa4_sparse
validate_sparse_for_invocation = sparse_attn.validate_sparse_for_invocation
BlockSparseTensorsTorchView = sparse_tiles.BlockSparseTensorsTorchView
SparseMetadataCache = sparse_tiles.SparseMetadataCache
SparseTileMetadata = sparse_tiles.SparseTileMetadata
build_sparse_metadata = sparse_tiles.build_sparse_metadata
classify_tiles = sparse_tiles.classify_tiles
expand_sparse_visibility = sparse_tiles.expand_sparse_visibility
get_sparse_metadata = sparse_tiles.get_sparse_metadata
sm90_fwd_tile_size = sparse_tiles.sm90_fwd_tile_size
tile_stats = sparse_tiles.tile_stats
validate_sparse_metadata = sparse_tiles.validate_sparse_metadata

WINDOWS = [None, 1, 2, 3, 7, 100]


# ---------------------------------------------------------------------------
# Scenarios: realistic packed batches (via C3 pack_shared_prefix) plus
# hand-built adversarial segment tables (unaligned boundaries, one-token and
# unequal branches, positions that do NOT follow physical order).
# ---------------------------------------------------------------------------


def _rows_q1():
    # mc question, prompt [10,11,12,13]; all options share token 21 -> prefix 5
    p = [10, 11, 12, 13]
    return [
        Row("q1", 0, "mc", p + [21, 20], 4, 6, gold=0, task="t1"),
        Row("q1", 1, "mc", p + [21, 22], 4, 6, gold=0, task="t1"),
        Row("q1", 2, "mc", p + [21, 23, 24], 4, 7, gold=0, task="t1"),
    ]


def _rows_q2():
    # schema question with a ONE-TOKEN option
    p = [30, 31]
    return [
        Row("q2", 0, "schema", p + [40, 41], 2, 4, gold=1, task="t2"),
        Row("q2", 1, "schema", p + [42], 2, 3, gold=1, task="t2"),
    ]


def _row_q3():
    return Row("q3", 0, "lm", [50, 51, 52, 53, 54], 1, 5, gold=0, task="t3")


def _rows_q4():
    # empty answer span + short option
    p = [60, 61]
    return [
        Row("q4", 0, "mc", p, 1, 1, gold=0, task="t4"),
        Row("q4", 1, "mc", p + [62], 2, 3, gold=0, task="t4"),
    ]


def _batch_rows():
    # 4 rows per forward (laptop contract): one 3-branch mc question sharing a
    # prefix + one independent lm row from another question.
    return _rows_q1() + [_row_q3()]


def packed_scenarios():
    """(name, segments, positions) from real C3 packing (<=4 rows per batch)."""
    out = []
    b = pack_shared_prefix(_batch_rows())
    out.append(("packed-q1-3branches-plus-lm", b.segments, b.positions))
    b = pack_shared_prefix(_rows_q2() + _rows_q4())
    out.append(("packed-two-questions", b.segments, b.positions))
    b = pack_shared_prefix(_rows_q1())
    out.append(("packed-q1-only", b.segments, b.positions))
    b = pack_shared_prefix([_row_q3()])
    out.append(("packed-single-lm", b.segments, b.positions))
    b = pack_shared_prefix(_rows_q4())
    out.append(("packed-empty-span", b.segments, b.positions))
    return out


def hand_scenarios():
    """Adversarial hand-built (valid per C3/oracle) segment tables."""
    # unaligned boundaries: prefix 3, branches of len 1 / 2 / 4, one independent row
    segs = torch.tensor([[0, 3, 0], [3, 4, 3], [4, 6, 3], [6, 10, 3], [10, 12, 0]], dtype=torch.int32)
    pos = torch.tensor([0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 0, 1], dtype=torch.int32)
    a = ("hand-unaligned", segs, pos)
    # positions NOT in physical order / not starting at prefix_len (cropped-style
    # logical positions): predicate must follow positions, not packed indices
    segs = torch.tensor([[0, 2, 0], [2, 5, 2], [5, 8, 2]], dtype=torch.int32)
    pos = torch.tensor([0, 1, 7, 3, 9, 2, 0, 4], dtype=torch.int32)
    b = ("hand-odd-positions", segs, pos)
    # one-token branch next to a long sibling; single shared prefix
    segs = torch.tensor([[0, 1, 0], [1, 2, 1], [2, 9, 1]], dtype=torch.int32)
    pos = torch.tensor([0, 1, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32)
    c = ("hand-one-token-branch", segs, pos)
    # no shared prefix at all: two independent questions
    segs = torch.tensor([[0, 3, 0], [3, 6, 0]], dtype=torch.int32)
    pos = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int32)
    d = ("hand-no-prefix", segs, pos)
    return [a, b, c, d]


def all_scenarios():
    return packed_scenarios() + hand_scenarios()


# ---------------------------------------------------------------------------
# 1. Predicate parity vs the L1 oracle on full (T, T) matrices.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,segments,positions", all_scenarios())
@pytest.mark.parametrize("window", WINDOWS)
def test_expand_visibility_matches_oracle_full_matrix(name, segments, positions, window):
    got = expand_visibility(segments, positions, window=window)
    want = build_visibility(segments, positions, window=window)
    assert got.shape == want.shape == (int(positions.shape[0]),) * 2
    assert got.dtype == torch.bool and want.dtype == torch.bool
    assert torch.equal(got, want), f"predicate mismatch: scenario={name} window={window}"


def test_scalar_predicate_mirror_matches_vectorized_and_oracle():
    for name, segments, positions in all_scenarios():
        md = build_metadata(segments, positions)
        for window in WINDOWS:
            mat = expand_visibility_from_metadata(md, window)
            want = build_visibility(segments, positions, window=window)
            assert torch.equal(mat, want)
            w = window_scalar(window)
            T = md.T
            for q in range(T):
                for k in range(T):
                    assert visibility_element(
                        md.seg_id, md.seg_prefix_len, md.positions, w, q, k
                    ) == bool(mat[q, k]), (name, window, q, k)


# ---------------------------------------------------------------------------
# 2. Sibling + cross-question isolation in the expanded predicate.
# ---------------------------------------------------------------------------


def _seg_of(segments, T):
    seg_of = torch.full((T,), -1, dtype=torch.long)
    for s in range(segments.shape[0]):
        a, b = int(segments[s, 0]), int(segments[s, 1])
        if b > a:
            seg_of[a:b] = s
    return seg_of


@pytest.mark.parametrize("window", WINDOWS)
def test_sibling_and_cross_question_isolation_matrix(window):
    # packed batch with q1 (3 sibling branches sharing a prefix) + q3
    b = pack_shared_prefix(_batch_rows())
    segs, pos = b.segments, b.positions
    T = int(pos.shape[0])
    vis = expand_visibility(segs, pos, window=window)
    seg_of = _seg_of(segs, T)
    pl_of_seg = segs[:, 2].long()
    # q1 group: row_segment for q1 rows are segments 1..3, prefix segment 0, pl=5
    q1_segs = [int(s) for s in b.row_segment[:3].tolist()]
    prefix_len = int(b.prefix_len)
    assert prefix_len > 0
    for q in range(T):
        sq = int(seg_of[q])
        pl_q = int(pl_of_seg[sq])
        for k in range(T):
            sk = int(seg_of[k])
            on_path = sk == sq or k < pl_q
            if not on_path:
                # sibling branch keys and other-question keys are never visible
                assert not bool(vis[q, k]), (q, k, sq, sk)
            else:
                causal = int(pos[k]) <= int(pos[q])
                win = window is None or (int(pos[q]) - int(pos[k])) < window
                assert bool(vis[q, k]) == (causal and win), (q, k)
    # explicit: for a query in q1 branch 0, every key of the sibling branches
    # (physical >= prefix_len, different segment) is masked
    q_in_b0 = int(segs[q1_segs[0], 0])
    for sib in q1_segs[1:]:
        a, bb = int(segs[sib, 0]), int(segs[sib, 1])
        assert not bool(vis[q_in_b0, a:bb].any())
    # ... while the shared prefix keys follow exactly causal+window on positions
    q0pos = int(pos[q_in_b0])
    want_prefix = [
        k for k in range(prefix_len)
        if int(pos[k]) <= q0pos and (window is None or q0pos - int(pos[k]) < window)
    ]
    assert [k for k in range(prefix_len) if bool(vis[q_in_b0, k])] == want_prefix
    # cross-question: q3 (independent row) sees only its own segment
    q3_seg = int(b.row_segment[-1])
    a, bb = int(segs[q3_seg, 0]), int(segs[q3_seg, 1])
    for q in range(a, bb):
        assert int(vis[q, a:bb].sum()) == sum(
            1 for k in range(a, bb) if int(pos[k]) <= int(pos[q]) and (window is None or int(pos[q]) - int(pos[k]) < window)
        )
        assert not bool(vis[q, :a].any()) and not bool(vis[q, bb:].any())


def test_perturbation_isolation_through_oracle():
    # GQA-shaped random tensors; perturbing V at keys invisible to a query must
    # not change that query's oracle output (bit-exact), while queries that do
    # see the perturbed keys must change.
    torch.manual_seed(0)
    b = pack_shared_prefix(_batch_rows())
    segs, pos = b.segments, b.positions
    T = int(pos.shape[0])
    Hq, Hkv, D = 4, 2, 16  # GQA ratio 2
    q = torch.randn(T, Hq, D)
    k = torch.randn(T, Hkv, D)
    v = torch.randn(T, Hkv, D)
    for window in (None, 3):
        vis = expand_visibility(segs, pos, window=window)
        out0 = shared_prefix_attn(q, k, v, segments=segs, positions=pos, scale=0.31, softcap=30.0, window=window)
        seg_of = _seg_of(segs, T)
        q1_segs = [int(s) for s in b.row_segment[:3].tolist()]
        # a query in q1 branch 0: perturbing V at keys masked for q0 (sibling
        # branches + the other question) must not change q0's output (bit-exact)
        q0 = int(segs[q1_segs[0], 0])
        masked_for_q0 = torch.nonzero(~vis[q0]).flatten()
        assert masked_for_q0.numel() > 0
        v_pert = v.clone()
        v_pert[masked_for_q0] += 1000.0
        out1 = shared_prefix_attn(q, k, v_pert, segments=segs, positions=pos, scale=0.31, softcap=30.0, window=window)
        assert torch.equal(out0[q0], out1[q0]), "sibling/cross-question perturbation leaked into q0"
        # a query in q3 (independent row, other question) sees none of q1's keys;
        # perturbing keys masked for q3 (all of q1) must not change q3's output
        q3_seg = int(b.row_segment[-1])
        q3 = int(segs[q3_seg, 0])
        assert not bool(vis[q3, int(segs[q1_segs[0], 0]) : int(segs[q1_segs[-1], 1])].any())
        masked_for_q3 = torch.nonzero(~vis[q3]).flatten()
        v_pert3 = v.clone()
        v_pert3[masked_for_q3] += 1000.0
        out3 = shared_prefix_attn(q, k, v_pert3, segments=segs, positions=pos, scale=0.31, softcap=30.0, window=window)
        assert torch.equal(out0[q3], out3[q3]), "cross-question perturbation leaked into q3"
        # sanity: queries that DO see a q0-masked key change under the q0 perturbation
        changed = (out0 - out1).abs().amax(dim=(1, 2)) > 0
        assert bool(changed.any())


# ---------------------------------------------------------------------------
# 3. Metadata/aux tensors encode the same predicate; built once, reused.
# ---------------------------------------------------------------------------


def test_metadata_layout_and_predicate_encoding():
    for name, segments, positions in all_scenarios():
        md = build_metadata(segments, positions)
        T = int(positions.shape[0])
        assert isinstance(md, BranchMaskMetadata)
        assert md.T == T
        for t in (md.seg_id, md.seg_prefix_len, md.positions):
            assert t.dtype == torch.int32 and t.shape == (T,) and t.device.type == "cpu"
        assert len(md.aux_tensors()) == 3
        # aux slot contract
        seg = torch.as_tensor(segments).to(torch.long)
        seg_of = _seg_of(seg, T)
        assert torch.equal(md.seg_id.long(), seg_of.to(torch.int32).long())
        assert torch.equal(md.seg_prefix_len.long(), seg[:, 2][seg_of])
        assert torch.equal(md.positions.long(), torch.as_tensor(positions).to(torch.long))
        # metadata alone encodes the oracle predicate for every window
        for window in WINDOWS:
            got = expand_visibility_from_metadata(md, window)
            want = build_visibility(segments, positions, window=window)
            assert torch.equal(got, want), (name, window)


def test_metadata_reuse_across_layers_and_windows():
    b = pack_shared_prefix(_rows_q1() + [_row_q3()])
    md = build_metadata(b.segments, b.positions)  # once per batch
    ref_none = build_visibility(b.segments, b.positions, window=None)
    ref_w2 = build_visibility(b.segments, b.positions, window=2)
    assert torch.equal(expand_visibility_from_metadata(md, None), ref_none)
    assert torch.equal(expand_visibility_from_metadata(md, 2), ref_w2)
    # window travels as an int aux scalar, not baked into metadata
    assert window_scalar(None) == NO_WINDOW
    assert window_scalar(5) == 5
    # device move keeps the encoding (cpu->cpu here; gpu in the parity plan)
    md2 = build_metadata(b.segments, b.positions, device=torch.device("cpu"))
    assert torch.equal(expand_visibility_from_metadata(md2, None), ref_none)


# ---------------------------------------------------------------------------
# 4. Explicit rejection of missing semantics.
# ---------------------------------------------------------------------------


def test_rejects_bad_layouts():
    T = 6
    good_pos = torch.arange(T, dtype=torch.int32)
    bad_segments = [
        torch.tensor([[0, 3, 0], [4, 6, 0]], dtype=torch.int32),  # gap
        torch.tensor([[0, 4, 0], [3, 6, 0]], dtype=torch.int32),  # overlap
        torch.tensor([[1, 6, 0]], dtype=torch.int32),  # does not start at 0
        torch.tensor([[0, 6, 0]], dtype=torch.int32)[:, :2],  # wrong width
        torch.tensor([[0, 3, 3], [3, 6, 3]], dtype=torch.int32),  # root must have pl=0
        torch.tensor([[0, 2, 0], [2, 4, 2], [4, 6, 3]], dtype=torch.int32),  # unequal pl
        torch.tensor([[0, 3, 0], [2, 6, 3]], dtype=torch.int32),  # branch starts before prefix
    ]
    for seg in bad_segments:
        with pytest.raises(ValueError):
            expand_visibility(seg, good_pos)
        with pytest.raises(ValueError):
            build_visibility(seg, good_pos)  # oracle rejects the same inputs
    with pytest.raises(ValueError):
        expand_visibility(torch.tensor([[0, 6, 0]], dtype=torch.int32), torch.tensor([0, 1, -1, 3, 4, 5], dtype=torch.int32))
    with pytest.raises(ValueError):
        expand_visibility(torch.tensor([[0, 6, 0]], dtype=torch.int32), torch.arange(5, dtype=torch.int32))
    with pytest.raises(ValueError):
        expand_visibility(torch.tensor([[0, 6, 0]], dtype=torch.int32), torch.arange(6, dtype=torch.float32))


@pytest.mark.parametrize("bad_window", [0, -1, True, 1.5, "3"])
def test_rejects_bad_window(bad_window):
    seg = torch.tensor([[0, 4, 0]], dtype=torch.int32)
    pos = torch.arange(4, dtype=torch.int32)
    with pytest.raises(ValueError):
        expand_visibility(seg, pos, window=bad_window)
    with pytest.raises(ValueError):
        build_visibility(seg, pos, window=bad_window)
    with pytest.raises(ValueError):
        window_scalar(bad_window)


def test_rejects_bad_qkv_and_layer_config():
    T, Hq, Hkv, D = 5, 4, 2, 16
    q = torch.randn(T, Hq, D)
    k = torch.randn(T, Hkv, D)
    v = torch.randn(T, Hkv, D)
    seg = torch.tensor([[0, T, 0]], dtype=torch.int32)
    pos = torch.arange(T, dtype=torch.int32)
    # shape / GQA / dtype mismatches
    with pytest.raises(ValueError):
        shared_prefix_attn_fa4(q[:, :3], k, v, segments=seg, positions=pos)  # Hq%Hkv!=0
    with pytest.raises(ValueError):
        shared_prefix_attn_fa4(q, k[:, :, :8], v, segments=seg, positions=pos)  # head dim mismatch
    with pytest.raises(ValueError):
        shared_prefix_attn_fa4(q, k[: T - 1], v, segments=seg, positions=pos)  # T mismatch
    with pytest.raises(ValueError):
        shared_prefix_attn_fa4(q, k, v.float(), segments=seg, positions=pos)  # dtype mismatch... (v fp32)
    with pytest.raises((ValueError, TypeError)):
        shared_prefix_attn_fa4(q, k, v.to(torch.float32), segments=seg, positions=pos)
    # fp32 on the FA4 path is rejected explicitly (bf16/fp16 only)
    with pytest.raises(ValueError, match="bf16/fp16"):
        shared_prefix_attn_fa4(
            q.float(), k.float(), v.float(), segments=seg, positions=pos
        )
    # bad head dim (not multiple of 8)
    with pytest.raises(ValueError, match="head_dim"):
        shared_prefix_attn_fa4(
            torch.randn(T, Hq, 12, dtype=torch.bfloat16),
            torch.randn(T, Hkv, 12, dtype=torch.bfloat16),
            torch.randn(T, Hkv, 12, dtype=torch.bfloat16),
            segments=seg,
            positions=pos,
        )
    # invalid scale / softcap
    for bad in (0, -1.0, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            shared_prefix_attn_fa4(q, k, v, segments=seg, positions=pos, scale=bad)
        with pytest.raises(ValueError):
            shared_prefix_attn_fa4(q, k, v, segments=seg, positions=pos, softcap=bad)
    # bad window
    with pytest.raises(ValueError):
        shared_prefix_attn_fa4(q, k, v, segments=seg, positions=pos, window=0)
    # metadata T mismatch (bf16 so the dtype gate passes first)
    qb = torch.randn(T, Hq, D, dtype=torch.bfloat16)
    kb = torch.randn(T, Hkv, D, dtype=torch.bfloat16)
    vb = torch.randn(T, Hkv, D, dtype=torch.bfloat16)
    md = build_metadata(torch.tensor([[0, 3, 0]], dtype=torch.int32), torch.arange(3, dtype=torch.int32))
    with pytest.raises(ValueError, match="metadata T"):
        shared_prefix_attn_fa4(qb, kb, vb, segments=seg, positions=pos, metadata=md)


def test_fa4_entry_requires_cuda_and_install():
    # On this CPU-only box the FA4 entry must reject explicitly (no fake path).
    T, Hq, Hkv, D = 5, 2, 1, 64
    q = torch.randn(T, Hq, D, dtype=torch.bfloat16)
    k = torch.randn(T, Hkv, D, dtype=torch.bfloat16)
    v = torch.randn(T, Hkv, D, dtype=torch.bfloat16)
    seg = torch.tensor([[0, T, 0]], dtype=torch.int32)
    pos = torch.arange(T, dtype=torch.int32)
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            shared_prefix_attn_fa4(q, k, v, segments=seg, positions=pos)
    assert not fa4_available() or torch.cuda.is_available()
    # the DSL callback is not a fake Python mask: without the DSL it raises
    if not fa4_available():
        with pytest.raises(RuntimeError, match="CuTe-DSL"):
            branch_mask_mod(0, 0, 0, 0, None, [], (NO_WINDOW,))


def test_empty_T():
    seg = torch.zeros((0, 3), dtype=torch.int32)
    pos = torch.zeros((0,), dtype=torch.int32)
    assert expand_visibility(seg, pos).shape == (0, 0)
    assert torch.equal(expand_visibility(seg, pos), build_visibility(seg, pos))


# ---------------------------------------------------------------------------
# 5. Prepared (NOT executed here) GPU parity vs the pinned FA4 callable.
# ---------------------------------------------------------------------------

_PLAN = os.path.join(os.path.dirname(__file__), "..", "fa4", "gpu_parity_plan.md")


def test_gpu_parity_plan_tracked_with_pins():
    assert os.path.exists(_PLAN), "prepared GPU parity plan must be tracked in the fa4/ subtree"
    text = open(_PLAN).read()
    for pin in (KERNELS_COMMUNITY_PIN, DAO_FLASH_ATTENTION_PIN, FA4_VERSION, FA4_HUB_REV):
        assert pin in text
    assert "PREPARED" in text and "not executed" in text.lower()


requires_fa4_gpu = pytest.mark.skipif(
    not (torch.cuda.is_available() and fa4_available()),
    reason="PREPARED isolated GPU parity (H100/SM90, pinned FA4 callable) — not executed in this CPU-only task",
)


@requires_fa4_gpu
def test_fa4_gpu_parity_prepared():
    """Prepared parity: pinned FA4 mask-only op vs L1 oracle on GPU.

    Runs only where CUDA + the pinned FA4 DSL exist (see gpu_parity_plan.md):
    BF16, head dims 64/128, MHA (Hq=Hkv=2) and GQA (Hq=2, Hkv=1 / Hq=4, Hkv=2),
    actual scale/softcap/window, sibling perturbation isolation.
    """
    torch.manual_seed(0)
    b = pack_shared_prefix(_batch_rows())
    T = int(b.positions.shape[0])
    md = build_metadata(b.segments, b.positions, device="cuda")
    for D in (64, 128):
        for Hq, Hkv in ((2, 2), (2, 1), (4, 2)):
            q = torch.randn(T, Hq, D, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(T, Hkv, D, device="cuda", dtype=torch.bfloat16)
            v = torch.randn(T, Hkv, D, device="cuda", dtype=torch.bfloat16)
            for window in (None, 3):
                for softcap in (None, 30.0):
                    out_fa4 = shared_prefix_attn_fa4(
                        q, k, v,
                        segments=b.segments, positions=b.positions,
                        scale=0.17, softcap=softcap, window=window,
                        metadata=md,
                    )
                    out_ref = shared_prefix_attn(
                        q.float(), k.float(), v.float(),
                        segments=b.segments, positions=b.positions,
                        scale=0.17, softcap=softcap, window=window,
                    )
                    assert out_fa4.shape == (T, Hq, D)
                    assert torch.allclose(out_fa4.float(), out_ref, atol=2e-2, rtol=2e-2), (
                        D, Hq, Hkv, window, softcap, (out_fa4.float() - out_ref).abs().max().item()
                    )
    # sibling perturbation isolation on GPU: perturb V at keys masked for q0
    vis = expand_visibility(b.segments, b.positions, window=None)
    q0 = int(b.segments[int(b.row_segment[0]), 0])
    masked = torch.nonzero(~vis[q0]).flatten().cpu()
    D, Hq, Hkv = 64, 2, 1
    q = torch.randn(T, Hq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(T, Hkv, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(T, Hkv, D, device="cuda", dtype=torch.bfloat16)
    out0 = shared_prefix_attn_fa4(q, k, v, segments=b.segments, positions=b.positions, metadata=md)
    v2 = v.clone()
    v2[masked.to("cuda")] += 1000.0
    out1 = shared_prefix_attn_fa4(q, k, v2, segments=b.segments, positions=b.positions, metadata=md)
    assert torch.allclose(out0[q0], out1[q0], atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# K2a — sparse tile metadata (CPU-verifiable, matches BlockSparseTensorsTorch).
# ---------------------------------------------------------------------------

TILE_SIZES = [(1, 1), (2, 3), (3, 2), (4, 4), (5, 7), (8, 8), (16, 16), (192, 128), (128, 144)]


def test_sm90_tile_size_mapping():
    # mirror of interface.py::_tile_size_fwd_sm90, arch 9.x, causal=local=False
    # (mask_mod forces them off), head_dim_v == head_dim
    expected = {
        8: (192, 128),
        64: (192, 128),
        96: (192, 144),
        128: (128, 128),
        136: (128, 112),
        192: (128, 112),
        256: (128, 80),
    }
    for D, want in expected.items():
        got = sm90_fwd_tile_size(D)
        assert got == want, (D, got, want)
        # self-consistency with the block_size[0] feedback into the heuristic
        assert sm90_fwd_tile_size(D, sparse_block_size_q=got[0]) == got
    for bad in (0, 7, 12, 264, True, 64.0, "64"):
        with pytest.raises(ValueError):
            sm90_fwd_tile_size(bad)


@pytest.mark.parametrize("name,segments,positions", all_scenarios())
@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("tile_m,tile_n", TILE_SIZES)
def test_sparse_expansion_exactly_equals_token_level_oracle(name, segments, positions, window, tile_m, tile_n):
    meta = build_sparse_metadata(segments, positions, tile_m=tile_m, tile_n=tile_n, window=window)
    # structural interface validation passes (also re-run explicitly)
    validate_sparse_metadata(meta, segments, positions, window=window)
    T = int(torch.as_tensor(positions).shape[0])
    got = expand_sparse_visibility(meta, segments=segments, positions=positions, window=window)
    want_oracle = build_visibility(segments, positions, window=window)  # L1 independent
    want_k1 = expand_visibility(segments, positions, window=window)  # K1 predicate
    assert torch.equal(want_oracle, want_k1)
    assert got.shape == (T, T) and got.dtype == torch.bool
    assert torch.equal(got, want_oracle), (
        f"sparse expansion mismatch: scenario={name} window={window} tile=({tile_m},{tile_n}) "
        f"diff={(got ^ want_oracle).sum().item()}"
    )
    # no allowed pair skipped / no forbidden pair admitted, at tile granularity:
    full_lists, mask_lists = meta.tile_lists()
    for m in range(meta.num_m_blocks):
        q0, q1 = m * tile_m, min((m + 1) * tile_m, T)
        seen = set(full_lists[m]) | set(mask_lists[m])
        for n in range(meta.num_n_blocks):
            k0, k1 = n * tile_n, min((n + 1) * tile_n, T)
            sub = want_oracle[q0:q1, k0:k1]
            if n in full_lists[m]:
                assert bool(sub.all()), ("full tile admits a forbidden pair", name, window, m, n)
            elif n in mask_lists[m]:
                assert 0 < int(sub.sum()) < sub.numel(), ("partial tile degenerate", name, window, m, n)
            else:
                assert not bool(sub.any()), ("skipped tile hides an allowed pair", name, window, m, n)
            if bool(sub.any()):
                assert n in seen, ("allowed pair in a skipped tile", name, window, m, n)


def test_sparse_metadata_structure_block_size_and_interface_view():
    for name, segments, positions in all_scenarios():
        for window in (None, 3):
            meta = build_sparse_metadata(segments, positions, tile_m=4, tile_n=3, window=window)
            T = int(torch.as_tensor(positions).shape[0])
            M = (T + 3) // 4
            N = (T + 2) // 3
            assert meta.block_size == (4, 3)
            assert meta.num_m_blocks == M and meta.num_n_blocks == N
            # fixed-length interface shapes: (B=1, H=1 broadcast, M[, E]) int32
            assert meta.mask_block_cnt.shape == (1, 1, M) and meta.mask_block_cnt.dtype == torch.int32
            assert meta.mask_block_idx.shape[:3] == (1, 1, M) and meta.mask_block_idx.dtype == torch.int32
            assert 1 <= meta.mask_block_idx.shape[3] <= N  # compact E allowed (<= N)
            assert meta.full_block_cnt.shape == (1, 1, M)
            assert meta.full_block_idx.shape[:3] == (1, 1, M) and 1 <= meta.full_block_idx.shape[3] <= N
            # head dim 1: broadcast; required for pack_gqa (GQA), harmless for MHA
            assert meta.mask_block_cnt.shape[1] == 1 and meta.mask_block_idx.shape[1] == 1
            # varlen-only fields stay None on the single packed sequence path
            assert meta.cu_total_m_blocks is None and meta.cu_block_idx_offsets is None
            view = meta.as_block_sparse_tensors_torch()
            assert view.mask_block_cnt is meta.mask_block_cnt
            assert view.full_block_idx is meta.full_block_idx
            assert view.block_size == (4, 3)
            assert view.cu_total_m_blocks is None and view.spt is None
            # field names/order match upstream BlockSparseTensorsTorch
            assert type(view).__name__ == "BlockSparseTensorsTorchView"
            assert view._fields[:7] == (
                "mask_block_cnt", "mask_block_idx", "full_block_cnt", "full_block_idx",
                "cu_total_m_blocks", "cu_block_idx_offsets", "block_size",
            )
            # device move keeps values (cpu->cpu here)
            meta2 = meta.to(torch.device("cpu"))
            assert torch.equal(meta2.mask_block_idx, meta.mask_block_idx)
            assert expand_sparse_visibility(meta2, segments=segments, positions=positions) .shape == (T, T)


def test_tile_stats_counts_and_metadata_compact_vs_dense():
    # multi-question packed batch: tiles spanning questions/siblings exist
    b = pack_shared_prefix(_rows_q2() + _rows_q4())
    meta = build_sparse_metadata(b.segments, b.positions, tile_m=3, tile_n=3, window=2)
    st = tile_stats(meta)
    assert st["total_tiles"] == st["num_m_blocks"] * st["num_n_blocks"]
    assert st["executed_tiles"] == st["full_tiles"] + st["partial_tiles"]
    assert st["skipped_tiles"] == st["total_tiles"] - st["executed_tiles"]
    # cross-question tiles are skipped or partial, never full
    assert st["skipped_tiles"] > 0 and st["partial_tiles"] > 0
    # compact: metadata int32 entries far below a dense (T,T) mask
    assert st["metadata_int32_entries"] < st["dense_mask_entries"]
    # larger synthetic layout: 10 independent rows of length 10 (T=100)
    segs = torch.tensor([[10 * i, 10 * i + 10, 0] for i in range(10)], dtype=torch.int32)
    pos = torch.tensor([j for _ in range(10) for j in range(10)], dtype=torch.int32)
    meta = build_sparse_metadata(segs, pos, tile_m=16, tile_n=16, window=None)
    st = tile_stats(meta)
    assert st["T"] == 100 and st["total_tiles"] == 7 * 7
    assert torch.equal(
        expand_sparse_visibility(meta, segments=segs, positions=pos),
        build_visibility(segs, pos),
    )
    # causal-only: roughly half the tiles execute; metadata stays O(tiles), not O(T^2)
    assert st["executed_tiles"] < st["total_tiles"]
    assert st["metadata_int32_entries"] < st["dense_mask_entries"] // 10


def test_head_dim_mapping_and_config_errors():
    b = pack_shared_prefix(_batch_rows())
    segs, pos = b.segments, b.positions
    for D, want in ((64, (192, 128)), (96, (192, 144)), (128, (128, 128))):
        meta = build_sparse_metadata(segs, pos, head_dim=D, window=2)
        assert meta.block_size == want
        assert torch.equal(
            expand_sparse_visibility(meta, segments=segs, positions=pos, window=2),
            build_visibility(segs, pos, window=2),
        )
    with pytest.raises(ValueError):
        build_sparse_metadata(segs, pos, head_dim=64, tile_m=4, tile_n=4)  # both forms
    with pytest.raises(ValueError):
        build_sparse_metadata(segs, pos)  # neither form
    with pytest.raises(ValueError):
        build_sparse_metadata(segs, pos, tile_m=0, tile_n=4)
    with pytest.raises(ValueError):
        build_sparse_metadata(segs, pos, tile_m=4, tile_n=-2)
    with pytest.raises(ValueError):
        build_sparse_metadata(segs, pos, tile_m=2.5, tile_n=4)
    with pytest.raises(ValueError):
        build_sparse_metadata(segs, pos, head_dim=12)  # not multiple of 8
    for bad_window in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            build_sparse_metadata(segs, pos, tile_m=4, tile_n=4, window=bad_window)


def test_gqa_head_broadcast_metadata_is_head_independent():
    # visibility is head-independent -> a single (1,1,M,...) set broadcasts over
    # all heads; with pack_gqa the interface requires head dim == 1
    b = pack_shared_prefix(_batch_rows())
    meta = build_sparse_metadata(b.segments, b.positions, tile_m=4, tile_n=4, window=None)
    assert meta.mask_block_cnt.shape[1] == 1 and meta.mask_block_idx.shape[1] == 1
    assert torch.equal(
        expand_sparse_visibility(meta, segments=b.segments, positions=b.positions),
        build_visibility(b.segments, b.positions),
    )
    # and it drives the GQA oracle identically (Hq=4, Hkv=2)
    torch.manual_seed(1)
    T = int(b.positions.shape[0])
    q = torch.randn(T, 4, 16)
    k = torch.randn(T, 2, 16)
    v = torch.randn(T, 2, 16)
    out = shared_prefix_attn(q, k, v, segments=b.segments, positions=b.positions, scale=0.5)
    assert out.shape == (T, 4, 16)


def test_cache_per_tile_window_config_not_per_layer():
    b = pack_shared_prefix(_batch_rows())
    cache = SparseMetadataCache()
    m1 = cache.get(b.segments, b.positions, tile_m=4, tile_n=4, window=2)
    m2 = cache.get(b.segments, b.positions, tile_m=4, tile_n=4, window=2)  # same layer config
    assert m1 is m2, "identical (batch, tile, window) must reuse the same metadata"
    assert cache.cache_info() == (1, 1, 1)
    m3 = cache.get(b.segments, b.positions, tile_m=4, tile_n=4, window=None)  # other layer window
    assert m3 is not m1 and m3.window is None and m1.window == 2
    m4 = cache.get(b.segments, b.positions, tile_m=8, tile_n=4, window=2)  # other tile config
    assert m4 is not m1 and m4.block_size == (8, 4)
    assert cache.cache_info() == (1, 3, 3)
    # module-level cached entry point
    g1 = get_sparse_metadata(b.segments, b.positions, tile_m=4, tile_n=4, window=2)
    g2 = get_sparse_metadata(b.segments, b.positions, tile_m=4, tile_n=4, window=2)
    assert torch.equal(g1.mask_block_idx, g2.mask_block_idx)
    # cached metadata still expands exactly to the oracle
    assert torch.equal(
        expand_sparse_visibility(m1, segments=b.segments, positions=b.positions, window=2),
        build_visibility(b.segments, b.positions, window=2),
    )


def test_validate_rejects_tampered_metadata():
    b = pack_shared_prefix(_batch_rows())
    segs, pos = b.segments, b.positions
    meta = build_sparse_metadata(segs, pos, tile_m=4, tile_n=4, window=2)
    validate_sparse_metadata(meta, segs, pos, window=2)

    def tampered(**kw):
        m = SparseTileMetadata(
            mask_block_cnt=kw.get("mask_block_cnt", meta.mask_block_cnt.clone()),
            mask_block_idx=kw.get("mask_block_idx", meta.mask_block_idx.clone()),
            full_block_cnt=kw.get("full_block_cnt", meta.full_block_cnt.clone()),
            full_block_idx=kw.get("full_block_idx", meta.full_block_idx.clone()),
            block_size=kw.get("block_size", meta.block_size),
            T=kw.get("T", meta.T),
            window=kw.get("window", meta.window),
            cu_total_m_blocks=kw.get("cu_total_m_blocks", None),
            cu_block_idx_offsets=kw.get("cu_block_idx_offsets", None),
        )
        with pytest.raises(ValueError):
            validate_sparse_metadata(m, segs, pos, window=2)

    # count beyond E
    cnt = meta.mask_block_cnt.clone()
    cnt[0, 0, 0] = meta.mask_block_idx.shape[3] + 1
    tampered(mask_block_cnt=cnt)
    # out-of-range n_block
    idx = meta.mask_block_idx.clone()
    idx[0, 0, 0, 0] = meta.num_n_blocks + 5
    tampered(mask_block_idx=idx)
    # unsorted list (tail block must be last for mask_seqlen)
    idx = meta.mask_block_idx.clone()
    c = int(meta.mask_block_cnt[0, 0, 0])
    if c >= 2:
        idx[0, 0, 0, 0], idx[0, 0, 0, 1] = idx[0, 0, 0, 1], idx[0, 0, 0, 0]
        tampered(mask_block_idx=idx)
    # nonzero padding past cnt
    idx = meta.mask_block_idx.clone()
    idx[0, 0, 0, -1] = 1 if int(meta.mask_block_cnt[0, 0, 0]) < idx.shape[3] else 0
    if int(meta.mask_block_cnt[0, 0, 0]) < idx.shape[3]:
        tampered(mask_block_idx=idx)
    # same n_block in full and mask lists
    fc = int(meta.full_block_cnt[0, 0, 0])
    mc = int(meta.mask_block_cnt[0, 0, 0])
    if fc > 0 and mc > 0:
        fidx = meta.full_block_idx.clone()
        midx = meta.mask_block_idx.clone()
        fidx[0, 0, 0, 0] = midx[0, 0, 0, 0]
        tampered(full_block_idx=fidx)
    # wrong window baked in
    tampered(window=None)
    # varlen fields set on the fixed-length path
    tampered(cu_total_m_blocks=torch.tensor([0, meta.num_m_blocks], dtype=torch.int32))
    # wrong block_size
    tampered(block_size=(4, 8))
    # fp32 tensors
    tampered(mask_block_cnt=meta.mask_block_cnt.float())


def test_sparse_empty_and_single_token():
    seg = torch.zeros((0, 3), dtype=torch.int32)
    pos = torch.zeros((0,), dtype=torch.int32)
    meta = build_sparse_metadata(seg, pos, tile_m=4, tile_n=4)
    assert meta.num_m_blocks == 0 and meta.mask_block_cnt.shape == (1, 1, 0)
    assert expand_sparse_visibility(meta, segments=seg, positions=pos).shape == (0, 0)
    assert torch.equal(
        expand_sparse_visibility(meta, segments=seg, positions=pos), build_visibility(seg, pos)
    )
    # single token, standalone row
    seg = torch.tensor([[0, 1, 0]], dtype=torch.int32)
    pos = torch.tensor([0], dtype=torch.int32)
    for tm, tn in ((1, 1), (128, 128)):
        meta = build_sparse_metadata(seg, pos, tile_m=tm, tile_n=tn, window=1)
        assert tile_stats(meta)["executed_tiles"] == 1
        assert torch.equal(
            expand_sparse_visibility(meta, segments=seg, positions=pos, window=1),
            build_visibility(seg, pos, window=1),
        )


def test_window_turns_diagonal_tiles_partial():
    # one standalone row of length 8; tile (2,2): without window all causal
    # tiles are full except the diagonal ones; with window=2 the diagonal
    # tiles stay partial and far-left tiles may become skipped
    seg = torch.tensor([[0, 8, 0]], dtype=torch.int32)
    pos = torch.arange(8, dtype=torch.int32)
    full_none = build_sparse_metadata(seg, pos, tile_m=2, tile_n=2, window=None)
    full_w2 = build_sparse_metadata(seg, pos, tile_m=2, tile_n=2, window=2)
    st_none, st_w2 = tile_stats(full_none), tile_stats(full_w2)
    assert st_none["partial_tiles"] > 0  # diagonal tiles need the element mask
    assert st_w2["skipped_tiles"] > st_none["skipped_tiles"]  # window skips far tiles
    for meta, w in ((full_none, None), (full_w2, 2)):
        assert torch.equal(
            expand_sparse_visibility(meta, segments=seg, positions=pos, window=w),
            build_visibility(seg, pos, window=w),
        )


# ---------------------------------------------------------------------------
# K2b — sparse execution connected to the pinned FA4 op (CPU routing tests +
# PREPARED GPU parity).  The capturing fake below is NOT a fake kernel: it only
# records the exact call the entry point makes to the pinned flash_attn_func.
# ---------------------------------------------------------------------------


@pytest.fixture
def captured_fa4_call(monkeypatch):
    """Patch the FA4 device gate + loader with a capturing fake (CPU routing).

    Proves on CPU which arguments/kwargs the entry points pass to the pinned
    ``flash_attn.cute.interface.flash_attn_func``; the real numerical GPU
    parity stays in the PREPARED skip-marked test below.
    """
    captured = {"called": False}

    def fake_flash_attn_func(q_, k_, v_, **kwargs):
        captured["called"] = True
        captured["q"] = q_
        captured["k"] = k_
        captured["v"] = v_
        captured["kwargs"] = kwargs
        return q_  # (1, T, H, D) view; the entry point squeezes it back

    monkeypatch.setattr(bm_module, "_require_sm90_cuda", lambda q: None)
    monkeypatch.setattr(bm_module, "_load_fa4_flash_attn_func", lambda: fake_flash_attn_func)
    monkeypatch.setattr(bm_module, "_softcap_with_aux_scalars", lambda cap: cap)
    return captured


def _bf16_qkv(T, Hq, Hkv, D, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(T, Hq, D, generator=g).to(torch.bfloat16)
    k = torch.randn(T, Hkv, D, generator=g).to(torch.bfloat16)
    v = torch.randn(T, Hkv, D, generator=g).to(torch.bfloat16)
    return q, k, v


@pytest.mark.parametrize("Hq,Hkv", [(2, 2), (2, 1), (4, 2)])
def test_k2b_sparse_invocation_selects_block_sparse_tensors_plus_mask_mod(captured_fa4_call, Hq, Hkv):
    b = pack_shared_prefix(_batch_rows())
    segs, pos = b.segments, b.positions
    T = int(pos.shape[0])
    D = 64  # SM90 tile (192, 128)
    q, k, v = _bf16_qkv(T, Hq, Hkv, D)
    out = shared_prefix_attn_fa4_sparse(
        q, k, v, segments=segs, positions=pos, scale=0.17, softcap=30.0, window=3
    )
    assert out.shape == (T, Hq, D)
    cap = captured_fa4_call
    assert cap["called"]
    # original contiguous unique Q/K/V passed as (1, T, H, D) views — no copy
    assert cap["q"].shape == (1, T, Hq, D) and cap["q"].data_ptr() == q.data_ptr()
    assert cap["k"].shape == (1, T, Hkv, D) and cap["k"].data_ptr() == k.data_ptr()
    assert cap["v"].shape == (1, T, Hkv, D) and cap["v"].data_ptr() == v.data_ptr()
    kw = cap["kwargs"]
    # sparse scheduling metadata AND the element mask mod are both passed
    bst = kw["block_sparse_tensors"]
    assert isinstance(bst, BlockSparseTensorsTorchView)
    meta = get_sparse_metadata(segs, pos, head_dim=D, window=3)
    tile_m, tile_n = sm90_fwd_tile_size(D)
    assert bst.block_size == (tile_m, tile_n)  # SM90: block_size[1]==tile_n, block_size[0] % tile_m == 0
    assert torch.equal(bst.mask_block_cnt, meta.mask_block_cnt)
    assert torch.equal(bst.mask_block_idx, meta.mask_block_idx)
    assert torch.equal(bst.full_block_cnt, meta.full_block_cnt)
    assert torch.equal(bst.full_block_idx, meta.full_block_idx)
    assert bst.cu_total_m_blocks is None and bst.cu_block_idx_offsets is None
    assert kw["mask_mod"] is bm_module.branch_mask_mod
    # native parameters preserved
    assert kw["causal"] is False and kw["pack_gqa"] is None
    assert kw["softmax_scale"] == 0.17 and kw["softcap"] is None and kw["score_mod"] == 30.0
    # K1 batch aux tensors + per-layer window aux scalar
    md = build_metadata(segs, pos)
    assert len(kw["aux_tensors"]) == 3
    for got, want in zip(kw["aux_tensors"], md.aux_tensors()):
        assert torch.equal(got, want)
    assert tuple(kw["aux_scalars"]) == (window_scalar(3),)


def test_k2b_mask_only_arm_shares_path_without_block_sparse_tensors(captured_fa4_call):
    # the K1 mask-only hypothesis is preserved as a separate arm: same shared
    # invocation path, but NO block_sparse_tensors (masked tiles still execute)
    b = pack_shared_prefix(_batch_rows())
    segs, pos = b.segments, b.positions
    T = int(pos.shape[0])
    q, k, v = _bf16_qkv(T, 4, 2, 64)
    md = build_metadata(segs, pos)
    out = shared_prefix_attn_fa4(
        q, k, v, segments=segs, positions=pos, scale=0.17, softcap=30.0, window=3, metadata=md
    )
    assert out.shape == (T, 4, 64)
    kw = captured_fa4_call["kwargs"]
    assert captured_fa4_call["called"]
    assert "block_sparse_tensors" not in kw
    assert kw["mask_mod"] is bm_module.branch_mask_mod
    assert kw["causal"] is False and kw["pack_gqa"] is None
    assert kw["softmax_scale"] == 0.17 and kw["softcap"] is None and kw["score_mod"] == 30.0
    assert tuple(kw["aux_scalars"]) == (window_scalar(3),)
    assert len(kw["aux_tensors"]) == 3


def _tampered_meta(meta, **kw):
    return SparseTileMetadata(
        mask_block_cnt=kw.get("mask_block_cnt", meta.mask_block_cnt.clone()),
        mask_block_idx=kw.get("mask_block_idx", meta.mask_block_idx.clone()),
        full_block_cnt=kw.get("full_block_cnt", meta.full_block_cnt.clone()),
        full_block_idx=kw.get("full_block_idx", meta.full_block_idx.clone()),
        block_size=kw.get("block_size", meta.block_size),
        T=kw.get("T", meta.T),
        window=kw.get("window", meta.window),
        cu_total_m_blocks=kw.get("cu_total_m_blocks", meta.cu_total_m_blocks),
        cu_block_idx_offsets=kw.get("cu_block_idx_offsets", meta.cu_block_idx_offsets),
    )


def test_k2b_invocation_rejects_bad_input_before_any_call(captured_fa4_call):
    b = pack_shared_prefix(_batch_rows())
    segs, pos = b.segments, b.positions
    T = int(pos.shape[0])
    D = 64
    q, k, v = _bf16_qkv(T, 2, 1, D)
    meta = build_sparse_metadata(segs, pos, head_dim=D, window=3)
    md = build_metadata(segs, pos)
    other = pack_shared_prefix(_rows_q2() + _rows_q4())
    meta_other_T = build_sparse_metadata(other.segments, other.positions, head_dim=D, window=3)
    meta_small_tiles = build_sparse_metadata(segs, pos, tile_m=4, tile_n=4, window=3)
    M = meta.num_m_blocks
    E = meta.mask_block_idx.shape[3]
    meta_head2 = _tampered_meta(
        meta,
        mask_block_cnt=torch.zeros((1, 2, M), dtype=torch.int32),
        mask_block_idx=torch.zeros((1, 2, M, E), dtype=torch.int32),
    )
    meta_varlen = _tampered_meta(
        meta, cu_total_m_blocks=torch.tensor([0, M], dtype=torch.int32)
    )
    meta_meta_device = _tampered_meta(
        meta,
        mask_block_cnt=meta.mask_block_cnt.to("meta"),
        mask_block_idx=meta.mask_block_idx.to("meta"),
        full_block_cnt=meta.full_block_cnt.to("meta"),
        full_block_idx=meta.full_block_idx.to("meta"),
    )

    def assert_rejects(exc, match, **call_kw):
        captured_fa4_call["called"] = False
        with pytest.raises(exc, match=match):
            shared_prefix_attn_fa4_sparse(q, k, v, segments=segs, positions=pos, **call_kw)
        assert not captured_fa4_call["called"], "rejected input must not reach the FA4 callable"

    base = dict(scale=0.17, window=3, sparse_metadata=meta, mask_metadata=md)
    # wrong type / wrong T / wrong device / head dim > 1 / varlen fields
    assert_rejects(TypeError, "SparseTileMetadata", **{**base, "sparse_metadata": object()})
    assert_rejects(ValueError, "does not match q T", **{**base, "sparse_metadata": meta_other_T})
    assert_rejects(ValueError, "device", **{**base, "sparse_metadata": meta_meta_device})
    assert_rejects(ValueError, "head dim must be 1", **{**base, "sparse_metadata": meta_head2})
    assert_rejects(ValueError, "varlen-only", **{**base, "sparse_metadata": meta_varlen})
    # block_size violating the SM90 constraints for head_dim=64 (tile 192x128)
    assert_rejects(ValueError, "block_size", **{**base, "sparse_metadata": meta_small_tiles})
    # window mismatch between metadata and call
    assert_rejects(ValueError, "window", **{**base, "window": None})
    # bad mask metadata
    assert_rejects(TypeError, "BranchMaskMetadata", **{**base, "mask_metadata": object()})
    bad_md = build_metadata(torch.tensor([[0, 3, 0]], dtype=torch.int32), torch.arange(3, dtype=torch.int32))
    assert_rejects(ValueError, "mask metadata T", **{**base, "mask_metadata": bad_md})
    # bad Q/K/V / layer config still rejected on the sparse path
    captured_fa4_call["called"] = False
    with pytest.raises(ValueError, match="bf16/fp16"):
        shared_prefix_attn_fa4_sparse(
            q.float(), k.float(), v.float(), segments=segs, positions=pos, sparse_metadata=meta, mask_metadata=md
        )
    assert not captured_fa4_call["called"]
    assert_rejects(ValueError, "scale", **{**base, "scale": 0})
    assert_rejects(ValueError, "window", **{**base, "window": 0})
    with pytest.raises(ValueError, match="head_dim"):
        q12 = torch.randn(T, 2, 12, dtype=torch.bfloat16)
        shared_prefix_attn_fa4_sparse(
            q12, torch.randn(T, 1, 12, dtype=torch.bfloat16), torch.randn(T, 1, 12, dtype=torch.bfloat16),
            segments=segs, positions=pos, sparse_metadata=meta, mask_metadata=md,
        )
    assert not captured_fa4_call["called"]
    # sanity: the valid call DOES reach the callable
    shared_prefix_attn_fa4_sparse(q, k, v, segments=segs, positions=pos, scale=0.17, window=3,
                                  sparse_metadata=meta, mask_metadata=md)
    assert captured_fa4_call["called"]


def test_k2b_device_metadata_built_once_per_batch_config(captured_fa4_call):
    b = pack_shared_prefix(_batch_rows())
    segs, pos = b.segments, b.positions
    T = int(pos.shape[0])
    q, k, v = _bf16_qkv(T, 2, 1, 64)
    # cache semantics of the (batch, head_dim, window, device) key
    cache = DeviceMetadataCache()
    md1, meta1 = cache.get(segs, pos, head_dim=64, window=3, device=torch.device("cpu"))
    md2, meta2 = cache.get(segs, pos, head_dim=64, window=3, device=torch.device("cpu"))
    assert md1 is md2 and meta1 is meta2, "same config must return the identical metadata objects"
    assert cache.cache_info() == (1, 1, 1)
    md3, meta3 = cache.get(segs, pos, head_dim=64, window=None, device=torch.device("cpu"))
    assert meta3 is not meta1 and md3 is not md1
    assert cache.cache_info() == (1, 2, 2)
    # through the entry point (module-level cache): two "layers" (different
    # per-layer scale) reuse the SAME device tensors — no per-layer rebuild
    shared_prefix_attn_fa4_sparse(q, k, v, segments=segs, positions=pos, scale=0.2, window=3)
    bst1 = captured_fa4_call["kwargs"]["block_sparse_tensors"]
    aux1 = captured_fa4_call["kwargs"]["aux_tensors"]
    shared_prefix_attn_fa4_sparse(q, k, v, segments=segs, positions=pos, scale=0.9, window=3)
    bst2 = captured_fa4_call["kwargs"]["block_sparse_tensors"]
    aux2 = captured_fa4_call["kwargs"]["aux_tensors"]
    assert bst1.mask_block_cnt is bst2.mask_block_cnt
    assert bst1.mask_block_idx is bst2.mask_block_idx
    assert aux1[0] is aux2[0] and aux1[2] is aux2[2]
    # ... while the per-layer scale still passes through natively
    assert captured_fa4_call["kwargs"]["softmax_scale"] == 0.9
    # module-level cached getter
    g1 = get_device_metadata(segs, pos, head_dim=64, window=3, device="cpu")
    g2 = get_device_metadata(segs, pos, head_dim=64, window=3, device="cpu")
    assert g1[0] is g2[0] and g1[1] is g2[1]


@pytest.mark.parametrize("name,segments,positions", all_scenarios())
@pytest.mark.parametrize("window", [None, 2, 3])
@pytest.mark.parametrize("tile_m,tile_n", [(4, 4), (8, 8)])
def test_k2b_prepared_tile_metrics_executed_vs_allowed_pairs(name, segments, positions, window, tile_m, tile_n):
    meta = build_sparse_metadata(segments, positions, tile_m=tile_m, tile_n=tile_n, window=window)
    m = prepared_tile_metrics(meta, segments, positions, window=window)
    vis = build_visibility(segments, positions, window=window)  # L1 independent oracle
    # theoretical allowed pairs = exact visible (q, k) pairs
    assert m["theoretical_allowed_pairs"] == int(vis.sum())
    assert m["total_pairs"] == meta.T * meta.T
    # executed = full + partial; skipped tiles contain zero allowed pairs and
    # every allowed pair sits in an executed tile (exact expansion equality)
    assert m["executed_tiles"] == m["full_tiles"] + m["partial_tiles"]
    assert m["skipped_tiles"] == m["total_tiles"] - m["executed_tiles"]
    assert torch.equal(
        expand_sparse_visibility(meta, segments=segments, positions=positions, window=window), vis
    )
    # padded executed-tile pair upper bound covers all allowed pairs
    assert m["executed_tile_pairs"] >= m["theoretical_allowed_pairs"]
    # metadata stays compact vs a dense (T, T) mask
    assert m["metadata_int32_entries"] <= m["dense_mask_entries"]
    if m["theoretical_allowed_pairs"] > 0:
        assert m["executed_tile_pairs_over_allowed"] >= 1.0
    # PREPARED metric line for the report (visible with pytest -s)
    print(
        f"\nK2b PREPARED metrics scenario={name} window={window} tile=({tile_m},{tile_n}) "
        f"T={m['T']} total_tiles={m['total_tiles']} executed={m['executed_tiles']} "
        f"(full={m['full_tiles']} partial={m['partial_tiles']}) skipped={m['skipped_tiles']} "
        f"allowed_pairs={m['theoretical_allowed_pairs']} executed_tile_pairs={m['executed_tile_pairs']} "
        f"metadata_int32={m['metadata_int32_entries']} dense={m['dense_mask_entries']}"
    )


def test_k2b_prepared_metrics_sm90_head_dim_tiles():
    # SM90-realistic configs (tile from head_dim via _tile_size_fwd_sm90):
    # with T below one tile everything is a single partial tile; use a bigger
    # synthetic multi-question layout so skipping is visible at SM90 tiles.
    segs = torch.tensor([[16 * i, 16 * i + 16, 0] for i in range(16)], dtype=torch.int32)  # 16 independent rows, T=256
    pos = torch.tensor([j for _ in range(16) for j in range(16)], dtype=torch.int32)
    for D, (tm, tn) in ((64, (192, 128)), (128, (128, 128))):
        meta = build_sparse_metadata(segs, pos, head_dim=D, window=None)
        assert meta.block_size == (tm, tn)
        m = prepared_tile_metrics(meta, segs, pos, window=None)
        assert m["executed_tiles"] < m["total_tiles"]  # cross-row tiles skipped
        assert torch.equal(
            expand_sparse_visibility(meta, segments=segs, positions=pos),
            build_visibility(segs, pos),
        )
        print(f"\nK2b PREPARED metrics SM90 head_dim={D} tile=({tm},{tn}): {m}")


@requires_fa4_gpu
def test_fa4_sparse_gpu_parity_prepared():
    """PREPARED three-way parity on the same Q/K/V (H100/SM90, pinned FA4):

    sparse (:func:`shared_prefix_attn_fa4_sparse`, block_sparse_tensors +
    mask_mod) vs mask-only (:func:`shared_prefix_attn_fa4`) vs the L1 Torch
    oracle, BF16, head dims 64/128, MHA + GQA, actual scale/softcap/window,
    plus sibling-perturbation isolation on the sparse arm and the executed
    tile counts vs theoretical allowed pairs.  Runs only where CUDA + the
    pinned FA4 DSL exist (see gpu_parity_plan.md).
    """
    torch.manual_seed(0)
    segs, pos = _sparse_sibling_tile_layout()
    T = int(pos.shape[0])
    for D in (64, 128):
        for Hq, Hkv in ((2, 2), (2, 1)):
            q = torch.randn(T, Hq, D, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(T, Hkv, D, device="cuda", dtype=torch.bfloat16)
            v = torch.randn(T, Hkv, D, device="cuda", dtype=torch.bfloat16)
            for window in (None, 3):
                for softcap in (None, 30.0):
                    md, meta = get_device_metadata(segs, pos, head_dim=D, window=window, device="cuda")
                    out_sparse = shared_prefix_attn_fa4_sparse(
                        q, k, v, segments=segs, positions=pos, scale=0.17, softcap=softcap,
                        window=window, sparse_metadata=meta, mask_metadata=md,
                    )
                    out_mask = shared_prefix_attn_fa4(
                        q, k, v, segments=segs, positions=pos, scale=0.17, softcap=softcap,
                        window=window, metadata=md,
                    )
                    out_ref = shared_prefix_attn(
                        q.float(), k.float(), v.float(), segments=segs, positions=pos,
                        scale=0.17, softcap=softcap, window=window,
                    )
                    assert out_sparse.shape == (T, Hq, D) == out_mask.shape
                    assert torch.allclose(out_sparse.float(), out_ref, atol=2e-2, rtol=2e-2), (
                        "sparse vs oracle", D, Hq, Hkv, window, softcap,
                        (out_sparse.float() - out_ref).abs().max().item(),
                    )
                    assert torch.allclose(out_mask.float(), out_ref, atol=2e-2, rtol=2e-2), (
                        "mask-only vs oracle", D, Hq, Hkv, window, softcap,
                    )
                    assert torch.allclose(out_sparse.float(), out_mask.float(), atol=1e-2, rtol=1e-2), (
                        "sparse vs mask-only", D, Hq, Hkv, window, softcap,
                        (out_sparse.float() - out_mask.float()).abs().max().item(),
                    )
    # PREPARED metrics on GPU config: executed tiles vs theoretical allowed pairs
    meta = build_sparse_metadata(segs, pos, head_dim=64, window=None)
    print("\nK2b PREPARED tile metrics (256-token-two-sibling-layout, head_dim=64):",
          prepared_tile_metrics(meta, segs, pos, window=None))
    # sibling perturbation isolation on the sparse arm: perturb V at keys
    # masked for a q1-branch query -> that query's sparse output unchanged
    md, meta = get_device_metadata(segs, pos, head_dim=64, window=None, device="cuda")
    vis = expand_visibility(segs, pos, window=None)
    q0 = int(segs[1, 0])
    masked = torch.nonzero(~vis[q0]).flatten().cpu()
    D, Hq, Hkv = 64, 2, 1
    q = torch.randn(T, Hq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(T, Hkv, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(T, Hkv, D, device="cuda", dtype=torch.bfloat16)
    out0 = shared_prefix_attn_fa4_sparse(q, k, v, segments=segs, positions=pos,
                                         sparse_metadata=meta, mask_metadata=md)
    v2 = v.clone()
    v2[masked.to("cuda")] += 1000.0
    out1 = shared_prefix_attn_fa4_sparse(q, k, v2, segments=segs, positions=pos,
                                         sparse_metadata=meta, mask_metadata=md)
    assert torch.allclose(out0[q0], out1[q0], atol=1e-5, rtol=1e-5)


def test_softcap_callback_accepts_mask_aux_scalars(monkeypatch):
    import types

    def native_factory(cap):
        def native(scores, batch, head, q_idx, kv_idx, seqlen, aux_tensors):
            return cap * torch.tanh(scores / cap)
        return native

    utils = types.ModuleType("flash_attn.cute.utils")
    utils.create_softcap_scoremod = native_factory
    monkeypatch.setitem(sys.modules, "flash_attn.cute.utils", utils)
    monkeypatch.setattr(bm_module, "cute", types.SimpleNamespace(jit=lambda fn: fn), raising=False)
    scores = torch.tensor([-2., 0., 3.])
    callback = bm_module._softcap_with_aux_scalars(2.)
    assert torch.equal(callback(scores, 0, 0, 0, 0, None, [], (7,)),
                       native_factory(2.)(scores, 0, 0, 0, 0, None, []))


def _sparse_sibling_tile_layout():
    segments = torch.tensor([[0, 1, 0], [1, 128, 1], [128, 256, 1]], dtype=torch.int32)
    positions = torch.tensor([0] + list(range(1, 128)) + list(range(1, 129)), dtype=torch.int32)
    return segments, positions


def test_sparse_sibling_tile_layout_and_bounded_device_cache():
    segments, positions = _sparse_sibling_tile_layout()
    metadata = build_sparse_metadata(segments, positions, head_dim=128)
    assert (metadata.tile_m, metadata.tile_n) == (128, 128)
    full_count = int(metadata.full_block_cnt[0, 0, 0])
    mask_count = int(metadata.mask_block_cnt[0, 0, 0])
    assert 1 not in metadata.full_block_idx[0, 0, 0, :full_count]
    assert 1 not in metadata.mask_block_idx[0, 0, 0, :mask_count]
    visibility = expand_visibility(segments, positions)
    assert not visibility[1:128, 128:256].any()
    cache = DeviceMetadataCache()
    first = cache.get(segments, positions, head_dim=64, window=1, device="cpu")
    repeated = cache.get(segments, positions, head_dim=64, window=1, device="cpu")
    assert repeated[0] is first[0] and repeated[1] is first[1]
    for window in range(2, 11):
        cache.get(segments, positions, head_dim=64, window=window, device="cpu")
    assert cache.cache_info() == (1, 10, 8)
