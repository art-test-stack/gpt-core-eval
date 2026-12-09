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

No CUDA execution happens in this task; the GPU parity test is prepared only.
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
from kernels.shared_prefix_attn.fa4.branch_mask import (  # noqa: E402
    AUX_POSITIONS,
    AUX_SEG_ID,
    AUX_SEG_PREFIX_LEN,
    DAO_FLASH_ATTENTION_PIN,
    FA4_HUB_REV,
    FA4_VERSION,
    KERNELS_COMMUNITY_PIN,
    NO_WINDOW,
    BranchMaskMetadata,
    branch_mask_mod,
    build_metadata,
    expand_visibility,
    expand_visibility_from_metadata,
    fa4_available,
    shared_prefix_attn_fa4,
    visibility_element,
    window_scalar,
)
from kernels.shared_prefix_attn.fa4.sparse_tiles import (  # noqa: E402
    SparseMetadataCache,
    SparseTileMetadata,
    build_sparse_metadata,
    classify_tiles,
    expand_sparse_visibility,
    get_sparse_metadata,
    sm90_fwd_tile_size,
    tile_stats,
    validate_sparse_metadata,
)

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
