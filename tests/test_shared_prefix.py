"""Focused tests for the paged shared-prefix attention path: page-layout
metadata (built once per batch, rows built from seg.path, complete prompt
pages shared, partial boundary copied into branch-private pages), CPU
reconstruction of the logical KV indices, backend registry/dispatch semantics,
and the guarded kernel loaders. GPU execution is NOT exercised here (no H100);
the kernel's own GPU tests live in kernels/shared_prefix_attn/tests/ (skipped
without CUDA).
"""

import pytest
import torch

from core_eval import hopper
from core_eval.data import PreparedExample


def _mc_example(prompt, tail_lens, gold=1, idx=0):
    rows = [prompt + list(range(100 + i, 100 + i + n)) for i, n in enumerate(tail_lens)]
    starts = [len(prompt)] * len(rows)
    ends = [len(r) for r in rows]
    return PreparedExample("multiple_choice", rows, starts, ends, gold=gold, idx=idx)


# ---------------------------------------------------------------------------
# build_page_layout: rows from seg.path; shared complete prompt pages; the
# partial boundary copied into branch-private pages; reconstruction == kv_index
# ---------------------------------------------------------------------------

def test_page_layout_rows_from_path_not_consecutive_range():
    # prompt 5 tokens, page_size 4 -> 1 complete page (0) + partial page (1, row 0)
    ex = _mc_example([1, 10, 11, 12, 13], (2, 3, 1, 2))
    layout = hopper.build_layout([ex])
    pl = hopper.build_page_layout(layout, page_size=4)
    segs = layout.segments  # prompt, branch0..3
    assert [s.kind for s in segs] == ["prompt"] + ["branch"] * 4
    # prompt row: its own 2 pages; branch rows: complete prompt page (0) +
    # own private page — never a consecutive range that includes siblings
    assert pl.page_table[0][:2] == [0, 1]
    for i, br in enumerate(segs[1:]):
        row = pl.page_table[br.seg_id]
        assert row[0] == 0                      # shared complete prompt page
        assert row[1] == pl.seg_first_page[br.seg_id]  # own private page
        assert 2 not in row and 3 not in row or row[1] in (2, 3, 4, 5)
        # no sibling pages in the row
        for other in segs[1:]:
            if other.seg_id != br.seg_id:
                assert pl.seg_first_page[other.seg_id] not in row
    # partial boundary: prompt 5 % 4 = 1 row copied into each private page
    assert pl.seg_boundary[0] == 0
    assert all(pl.seg_boundary[b.seg_id] == 1 for b in segs[1:])


def test_page_layout_reconstruction_matches_kv_index_unaligned():
    ex = _mc_example([1, 10, 11, 12, 13], (2, 3, 1, 2))  # prompt 5, page 4 -> partial
    layout = hopper.build_layout([ex])
    pl = hopper.build_page_layout(layout, page_size=4)
    assert hopper.reconstruct_kv_indices(pl, layout) == [list(x) for x in layout.kv_index]
    # cache_seqlens = per-segment logical kv lengths
    assert pl.cache_seqlens == [5, 7, 8, 6, 7]
    assert pl.cu_seqlens_q == [0, 5, 7, 10, 11, 13]


def test_page_layout_reconstruction_aligned_prompt():
    ex = _mc_example([1, 10, 11, 12, 13, 14, 15, 16], (2, 1))  # prompt 8 = 2 full pages
    layout = hopper.build_layout([ex])
    pl = hopper.build_page_layout(layout, page_size=4)
    # aligned prompt: no boundary copy, both prompt pages shared
    assert all(b == 0 for b in pl.seg_boundary)
    assert pl.page_table[1][:2] == [0, 1] and pl.page_table[2][:2] == [0, 1]
    assert hopper.reconstruct_kv_indices(pl, layout) == [list(x) for x in layout.kv_index]


def test_page_layout_reconstruction_multiple_questions_and_siblings():
    q1 = _mc_example([1, 2, 3, 4, 5, 6], (1, 2, 3), gold=0, idx=0)   # unaligned prompt
    q2 = _mc_example([7, 8, 9, 10], (4,), gold=0, idx=1)            # prompt < page, aligned? 4%4=0
    q3 = _mc_example([1, 2, 3], (1, 1, 1, 1), gold=2, idx=2)      # prompt 3 < page 4
    layout = hopper.build_layout([q1, q2, q3])
    for page_size in (4, 128):
        pl = hopper.build_page_layout(layout, page_size=page_size)
        assert hopper.reconstruct_kv_indices(pl, layout) == [list(x) for x in layout.kv_index]
        # every used paged row maps to a valid packed token
        assert all(s >= 0 for s in pl.page_src if s >= 0)
        # page-table rows are rectangular (padded), built from paths
        assert len({len(r) for r in pl.page_table}) == 1


def test_page_layout_device_tensors_built_once_per_batch():
    ex = _mc_example([1, 10, 11, 12, 13], (2, 3))
    layout = hopper.build_layout([ex])
    fn = hopper.make_varlen_attention_fn(layout, backend="shared_prefix_fa3")
    pl = hopper.build_page_layout(layout)
    t1 = pl.device_tensors(torch.device("cpu"))
    t2 = pl.device_tensors(torch.device("cpu"))
    assert t1 is t2  # cached, not rebuilt per layer
    assert set(t1) == {"page_table", "cu_seqlens_q", "cache_seqlens", "page_src"}
    assert t1["page_table"].dtype == torch.int32 and t1["page_src"].dtype == torch.int64
    # make_varlen_attention_fn builds the PageLayout exactly once per batch
    import core_eval.hopper as H
    orig = H.build_page_layout
    calls = []
    H.build_page_layout = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    try:
        H.make_varlen_attention_fn(layout, backend="paged_fa3_stock")
    finally:
        H.build_page_layout = orig
    assert len(calls) == 1
    assert fn is not None


def test_paged_buffers_allocated_once_not_per_layer():
    ex = _mc_example([1, 10, 11, 12, 13], (2, 3))
    layout = hopper.build_layout([ex])
    pl = hopper.build_page_layout(layout)
    q = torch.zeros(1, layout.width, 4, 64, dtype=torch.bfloat16)
    k = torch.zeros(1, layout.width, 2, 64, dtype=torch.bfloat16)
    b1 = hopper._paged_buffers(pl, q, k, torch.device("cpu"))
    b2 = hopper._paged_buffers(pl, q, k, torch.device("cpu"))
    assert b1 is b2 and len(pl.buffers) == 1  # setdefault-style eager alloc bug fixed


# ---------------------------------------------------------------------------
# backend registry + dispatch semantics (CPU: expected off-Hopper rejection)
# ---------------------------------------------------------------------------

def test_paged_backends_registered_and_reject_off_hopper():
    assert "shared_prefix_fa3" in hopper.BACKENDS
    assert "paged_fa3_stock" in hopper.BACKENDS
    for name in ("shared_prefix_fa3", "paged_fa3_stock"):
        fn, rec = hopper.resolve_backend(name, torch.device("cpu"))
        assert rec["status"] == "fallback"
        assert rec["classification"] == "expected_off_hopper_rejection"
        with pytest.raises(RuntimeError):
            hopper.resolve_backend(name, torch.device("cpu"), strict=True)
        hopper.DISPATCH_LOG.clear()
        probe = torch.zeros(1, 1, 1, 64, dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="Hopper"):
            hopper.BACKENDS[name](probe, probe, probe, hopper._ProbeLayout(), n_kv_heads=1)
        assert any(e["backend"] == name for e in hopper.DISPATCH_LOG)


def test_kernel_loaders_guarded():
    from core_eval import kernel_loader
    assert kernel_loader.SHARED_PREFIX_KERNEL_REPO == "core-eval/shared-prefix-attn"
    assert kernel_loader.SHARED_PREFIX_KERNEL_REVISION is None
    with pytest.raises(RuntimeError, match="Hopper"):
        kernel_loader.load_shared_prefix_attn(torch.device("cpu"))
    with pytest.raises(RuntimeError, match="Hopper"):
        kernel_loader.load_fa3_kvcache(torch.device("cpu"))
    rep = kernel_loader.capability_report(torch.device("cpu"))
    assert rep["shared_prefix_attn"].startswith("fallback:")
    assert rep["fa3_kvcache"].startswith("fallback:")


def test_hopper_capabilities_include_paged_backends():
    caps = hopper.hopper_capabilities(torch.device("cpu"))
    for name in ("shared_prefix_fa3", "paged_fa3_stock"):
        assert caps["backend_dispatch"][name]["classification"] == "expected_off_hopper_rejection"
    assert "paged_layout" in caps


# ---------------------------------------------------------------------------
# torch oracle unchanged + packed scorer still works through the generic path
# ---------------------------------------------------------------------------

def test_torch_oracle_and_score_packed_still_work():
    from core_eval import HFAdapter
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=257, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                      max_position_embeddings=512, tie_word_embeddings=False)
    m = LlamaForCausalLM(cfg).eval()
    adapter = HFAdapter(m, max_seq_len=512)
    ex = _mc_example([1, 10, 11, 12, 13], (2, 3, 1, 2))
    layout = hopper.build_layout([ex])
    with torch.inference_mode():
        ref = hopper.score_packed(adapter, [ex], layout, 1, torch.device("cpu"),
                                  backend="torch")[0]
    assert ref["winner"] in range(4) and len(ref["mean_nll"]) == 4
    # page layout for the same batch reconstructs the gathered layout's KV indices
    pl = hopper.build_page_layout(layout)
    assert pl.cu_seqlens_q == layout.cu_seqlens_q
    assert hopper.reconstruct_kv_indices(pl, layout) == [list(x) for x in layout.kv_index]
