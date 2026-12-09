"""Kernel tests must load the kernel as it will be used: via get_kernel.

Run on a Hopper GPU host with the published kernel:
    python -m pytest kernels/shared_prefix_attn/tests/
These are skipped without CUDA / the published kernel.

Fixture layout (page_size=4): one shared prompt of 6 tokens + two branches of
1 and 2 tokens. Prompt occupies pages 0-1 (page 1 partial: rows 0-1 valid).
Only the COMPLETE prompt page (0) is shared; the partial boundary (prompt
tokens 4,5) is copied into each branch's private page, followed immediately by
the suffix: branch0 -> page 2 rows [p4, p5, s0], branch1 -> page 3 rows
[p4, p5, s0, s1]. Page-table rows are built from the segment paths:
prompt -> [0, 1]; branch0 -> [0, 2]; branch1 -> [0, 3] (padded to equal width).
cache_seqlens (per-branch logical KV length) = [6, 7, 8]; cu_seqlens_q =
[0, 6, 7, 9]. Causal is BOTTOM-RIGHT (FA semantics): a query at absolute
position kv_len - q_len + m may attend to keys n <= kv_len - q_len + m.
"""

import math

import pytest
import torch

kernels = pytest.importorskip("kernels")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

PAGE = 4
PROMPT = 6
BRANCHES = [1, 2]


def _kernel():
    return kernels.get_kernel("core-eval/shared-prefix-attn", version=1)


def _fixture(h, h_k, d, device):
    torch.manual_seed(0)
    seg_lens = [PROMPT] + BRANCHES
    total_q = sum(seg_lens)
    q = torch.randn(total_q, h, d, device=device, dtype=torch.bfloat16)
    # pages: 0-1 prompt, 2 branch0-private, 3 branch1-private
    k = torch.randn(4, PAGE, h_k, d, device=device, dtype=torch.bfloat16)
    v = torch.randn(4, PAGE, h_k, d, device=device, dtype=torch.bfloat16)
    # overwrite the deterministic content mapping: page rows hold logical KV
    # rows of the owning segment as described in the module docstring; random
    # content is fine because the oracle below reads the same pages.
    page_table = torch.tensor([[0, 1, 0, 0],   # prompt: own pages (padded)
                               [0, 2, 0, 0],   # branch0: complete prompt page + private
                               [0, 3, 0, 0]],  # branch1
                              device=device, dtype=torch.int32)
    cache_seqlens = torch.tensor([6, 7, 8], device=device, dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 6, 7, 9], device=device, dtype=torch.int32)
    return q, k, v, page_table, cache_seqlens, cu_seqlens_q, 6, 8


def _torch_oracle(q, k, v, h, h_k, d, device):
    """Per-segment causal attention over the page-table rows, bottom-right
    aligned (FA causal semantics), GQA via repeat_interleave."""
    scale = 1.0 / math.sqrt(d)
    kf, vf = k.float(), v.float()
    segs = [(6, 6, [0, 1]), (1, 7, [0, 2]), (2, 8, [0, 3])]  # (q_len, kv_len, page row)
    outs, off = [], 0
    for ql, kv_len, row in segs:
        qb = q[off:off + ql].float()
        kb = torch.cat([kf[p] for p in row], dim=0)[:kv_len]   # (kv_len, h_k, d)
        vb = torch.cat([vf[p] for p in row], dim=0)[:kv_len]
        kb = kb.repeat_interleave(h // h_k, dim=1)
        vb = vb.repeat_interleave(h // h_k, dim=1)
        scores = torch.einsum("qhd,khd->hqk", qb, kb) * scale
        # bottom-right causal: query m is at absolute position kv_len - ql + m
        pos = torch.arange(kv_len - ql, kv_len, device=device)
        mask = torch.arange(kv_len, device=device).unsqueeze(0) > pos.unsqueeze(1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = scores.softmax(dim=-1)
        outs.append(torch.einsum("hqk,khd->qhd", attn, vb))
        off += ql
    return torch.cat(outs, dim=0)


def test_forward_matches_torch_oracle_partial_pages():
    kernel = _kernel()
    dev = torch.device("cuda")
    h, h_k, d = 8, 4, 64
    q, k, v, page_table, cache_seqlens, cu_q, max_q, max_k = _fixture(h, h_k, d, dev)
    out = kernel.forward(q, k, v, page_table, cache_seqlens, cu_q, max_q, max_k,
                         1.0 / (d ** 0.5), True, -1, 0.0)
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    ref = _torch_oracle(q, k, v, h, h_k, d, dev)
    torch.testing.assert_close(out.float(), ref, rtol=0.05, atol=0.05)


def test_forward_head_dim_128_and_softcap():
    kernel = _kernel()
    dev = torch.device("cuda")
    h, h_k, d = 4, 4, 128
    q, k, v, page_table, cache_seqlens, cu_q, max_q, max_k = _fixture(h, h_k, d, dev)
    out = kernel.forward(q, k, v, page_table, cache_seqlens, cu_q, max_q, max_k,
                         1.0 / 128 ** 0.5, True, -1, 30.0)
    assert out.shape == q.shape
