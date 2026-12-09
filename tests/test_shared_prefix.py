"""Focused tests for the restored dedicated packed shared-prefix attention path:
page-layout metadata (built once per batch, shared pages, partial pages),
the shared_prefix_fa3 backend registry/dispatch semantics, and the guarded
kernel loader. GPU execution is NOT exercised here (no H100); the kernel's own
GPU tests live in kernels/shared_prefix_attn/tests/ (skipped without CUDA).
"""

import pytest
import torch

from core_eval import hopper
from core_eval.data import PreparedExample


def _mc_example(prefix=5, tail_lens=(2, 3, 1, 2), gold=1, idx=0):
    prompt = [1, 10, 11, 12, 13, 14][:prefix]
    rows = [prompt + list(range(100 + i, 100 + i + n)) for i, n in enumerate(tail_lens)]
    starts = [len(prompt)] * len(rows)
    ends = [len(r) for r in rows]
    return PreparedExample("multiple_choice", rows, starts, ends, gold=gold, idx=idx)


# ---------------------------------------------------------------------------
# build_page_layout: metadata built once per batch, shared prompt pages,
# partial pages explicit via cu_seqlens_k
# ---------------------------------------------------------------------------

def test_page_layout_shared_prompt_pages_and_scatter():
    ex = _mc_example(prefix=5, tail_lens=(2, 3, 1, 2))
    layout = hopper.build_layout([ex])
    pl = hopper.build_page_layout(layout, page_size=4)
    # segments: prompt(5) + 4 branches(2,3,1,2) -> pages of 4: prompt 2 pages,
    # branches 1 page each -> 6 pages total
    assert pl.num_pages == 2 + 4
    assert pl.seg_first_page == [0, 2, 3, 4, 5]
    # every branch row starts at the SAME shared prompt pages (0, 1)
    for row in pl.page_table[1:]:
        assert row[:2] == [0, 1]
    # prompt row covers only its own pages
    assert pl.page_table[0][:2] == [0, 1] and all(p == 0 for p in pl.page_table[0][2:])
    # scatter maps each packed token to its (page, offset) row, uniquely
    assert len(pl.scatter) == layout.width
    assert len(set(pl.scatter)) == layout.width  # unique storage: no duplication
    # cu_seqlens_k are cumulative OFFSETS; the per-branch logical kv length is
    # the increment (prompt 5; branch i: 5 + tail_len_i) — the last page of a
    # branch row is partial and masked via exactly this length
    assert pl.cu_seqlens_k == [0, 5, 12, 20, 26, 33]
    assert [pl.cu_seqlens_k[i + 1] - pl.cu_seqlens_k[i] for i in range(5)] == [5, 7, 8, 6, 7]
    assert pl.cu_seqlens_q == [0, 5, 7, 10, 11, 13]
    assert pl.max_seqlen_q == 5 and pl.max_seqlen_k == 8  # branch1: 5+3


def test_page_layout_partial_page_and_padding():
    # prompt of 6 with page_size 4 -> 2 pages, second page partial (2 valid of 4)
    ex = _mc_example(prefix=6, tail_lens=(1, 1))
    layout = hopper.build_layout([ex])
    pl = hopper.build_page_layout(layout, page_size=4)
    assert pl.num_pages == 2 + 1 + 1  # prompt 2 pages + one page per branch
    # branch row: prompt 6 + tail 1 = 7 -> last page of the row is partial
    assert pl.cu_seqlens_k == [0, 6, 13, 20]
    assert pl.cu_seqlens_k[2] - pl.cu_seqlens_k[1] == 7
    # rows padded to equal width with 0
    assert all(len(r) == len(pl.page_table[0]) for r in pl.page_table)


def test_page_layout_built_once_per_batch_and_reused_across_layers():
    ex = _mc_example()
    layout = hopper.build_layout([ex])
    fn = hopper.make_varlen_attention_fn(layout, backend="shared_prefix_fa3")
    # the fn closes over ONE PageLayout built once per batch
    import core_eval.hopper as H
    orig = H.build_page_layout
    calls = []
    H.build_page_layout = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    try:
        fn2 = H.make_varlen_attention_fn(layout, backend="shared_prefix_fa3")
    finally:
        H.build_page_layout = orig
    assert len(calls) == 1
    assert fn is not fn2


# ---------------------------------------------------------------------------
# backend registry + dispatch semantics (CPU: expected off-Hopper rejection)
# ---------------------------------------------------------------------------

def test_shared_prefix_backend_registered_and_rejects_off_hopper():
    assert "shared_prefix_fa3" in hopper.BACKENDS
    fn, rec = hopper.resolve_backend("shared_prefix_fa3", torch.device("cpu"))
    assert rec["status"] == "fallback"
    assert rec["classification"] == "expected_off_hopper_rejection"
    with pytest.raises(RuntimeError):
        hopper.resolve_backend("shared_prefix_fa3", torch.device("cpu"), strict=True)
    # the backend entry itself records the attempt and raises on CPU
    hopper.DISPATCH_LOG.clear()
    probe = torch.zeros(1, 1, 1, 64, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="Hopper"):
        hopper.BACKENDS["shared_prefix_fa3"](probe, probe, probe, hopper._ProbeLayout(),
                                             n_kv_heads=1)
    assert any(e["backend"] == "shared_prefix_fa3" for e in hopper.DISPATCH_LOG)


def test_kernel_loader_shared_prefix_guarded():
    from core_eval import kernel_loader
    assert kernel_loader.SHARED_PREFIX_KERNEL_REPO == "core-eval/shared-prefix-attn"
    assert kernel_loader.SHARED_PREFIX_KERNEL_REVISION is None
    with pytest.raises(RuntimeError, match="Hopper"):
        kernel_loader.load_shared_prefix_attn(torch.device("cpu"))
    rep = kernel_loader.capability_report(torch.device("cpu"))
    assert "shared_prefix_attn" in rep and rep["shared_prefix_attn"].startswith("fallback:")


def test_hopper_capabilities_include_shared_prefix():
    caps = hopper.hopper_capabilities(torch.device("cpu"))
    assert "shared_prefix_fa3" in caps["backend_dispatch"]
    assert caps["backend_dispatch"]["shared_prefix_fa3"]["classification"] == \
        "expected_off_hopper_rejection"
    assert "shared_prefix_layout" in caps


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
    ex = _mc_example(prefix=5, tail_lens=(2, 3, 1, 2))
    layout = hopper.build_layout([ex])
    with torch.inference_mode():
        ref = hopper.score_packed(adapter, [ex], layout, 1, torch.device("cpu"),
                                  backend="torch")[0]
    assert ref["winner"] in range(4) and len(ref["mean_nll"]) == 4
    # page layout for the same batch is consistent with the gathered layout
    pl = hopper.build_page_layout(layout)
    assert pl.cu_seqlens_q == layout.cu_seqlens_q
    # gathered varlen packs each segment's path contiguously; the paged layout
    # shares prompt pages instead — same per-branch logical kv lengths
    assert ([pl.cu_seqlens_k[i + 1] - pl.cu_seqlens_k[i] for i in range(len(layout.segments))]
            == [layout.cu_seqlens_k[i + 1] - layout.cu_seqlens_k[i]
                for i in range(len(layout.segments))])
