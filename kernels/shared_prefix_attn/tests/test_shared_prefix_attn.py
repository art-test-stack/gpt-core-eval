"""Kernel tests must load the kernel as it will be used: via get_kernel.

Run on a Hopper GPU host with the published kernel:
    python -m pytest kernels/shared_prefix_attn/tests/
These are skipped without CUDA / the published kernel.
"""

import math

import pytest
import torch

kernels = pytest.importorskip("kernels")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _kernel():
    return kernels.get_kernel("core-eval/shared-prefix-attn", version=1)


def _case(page_size, prompt_len, branch_lens, h, h_k, d, device):
    """One shared prompt + answer branches. Segments (q rows in order):
    prompt, branch0, branch1, ... Page 0 = prompt (partial page when
    prompt_len < page_size), page 1+i = branch i (partial pages allowed)."""
    seg_lens = [prompt_len] + list(branch_lens)
    total_q = sum(seg_lens)
    q = torch.randn(total_q, h, d, device=device, dtype=torch.bfloat16)
    num_pages = 1 + len(branch_lens)
    k = torch.randn(num_pages, page_size, h_k, d, device=device, dtype=torch.bfloat16)
    v = torch.randn(num_pages, page_size, h_k, d, device=device, dtype=torch.bfloat16)
    rows = [[0]] + [[0, 1 + i] for i in range(len(branch_lens))]
    page_table = torch.tensor(rows, device=device, dtype=torch.int32)
    cu_q = [0]
    for s in seg_lens:
        cu_q.append(cu_q[-1] + s)
    # cu_seqlens_k: prompt row -> prompt_len; branch i row -> prompt_len + branch_lens[i]
    cu_k = [0, prompt_len]
    for bl in branch_lens:
        cu_k.append(prompt_len + bl)
    return (q, k, v, page_table,
            torch.tensor(cu_q, device=device, dtype=torch.int32),
            torch.tensor(cu_k, device=device, dtype=torch.int32),
            max(seg_lens), max(cu_k[1:]))


def _torch_oracle(q, k, v, prompt_len, branch_lens, h, h_k, d, device):
    scale = 1.0 / math.sqrt(d)
    kf, vf = k.float(), v.float()
    outs = []
    off = 0
    # segments: prompt (attends to its own page), then each branch (prompt + own suffix)
    segs = [(prompt_len, prompt_len)] + [(bl, prompt_len + bl) for bl in branch_lens]
    for si, (ql, kv_len) in enumerate(segs):
        qb = q[off:off + ql].float()
        if si == 0:
            kb = kf[0, :prompt_len]
            vb = vf[0, :prompt_len]
        else:
            kb = torch.cat([kf[0, :prompt_len], kf[si, :branch_lens[si - 1]]], dim=0)
            vb = torch.cat([vf[0, :prompt_len], vf[si, :branch_lens[si - 1]]], dim=0)
        kb = kb.repeat_interleave(h // h_k, dim=1)
        vb = vb.repeat_interleave(h // h_k, dim=1)
        scores = torch.einsum("qhd,khd->hqk", qb, kb) * scale
        mask = torch.triu(torch.ones(ql, kv_len, device=device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = scores.softmax(dim=-1)
        outs.append(torch.einsum("hqk,khd->qhd", attn, vb))
        off += ql
    return torch.cat(outs, dim=0)


def test_forward_matches_torch_oracle_partial_pages():
    kernel = _kernel()
    torch.manual_seed(0)
    dev = torch.device("cuda")
    page_size, prompt_len, branch_lens, h, h_k, d = 128, 100, [7, 5], 8, 4, 64
    q, k, v, page_table, cu_q, cu_k, max_q, max_k = _case(
        page_size, prompt_len, branch_lens, h, h_k, d, dev)
    out = kernel.forward(q, k, v, page_table, cu_q, cu_k, max_q, max_k,
                         1.0 / (d ** 0.5), True, -1, 0.0)
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    ref = _torch_oracle(q, k, v, prompt_len, branch_lens, h, h_k, d, dev)
    torch.testing.assert_close(out.float(), ref, rtol=0.05, atol=0.05)


def test_forward_head_dim_128():
    kernel = _kernel()
    torch.manual_seed(1)
    dev = torch.device("cuda")
    q, k, v, page_table, cu_q, cu_k, max_q, max_k = _case(
        64, 40, [6], 4, 4, 128, dev)
    out = kernel.forward(q, k, v, page_table, cu_q, cu_k, max_q, max_k,
                         1.0 / 128 ** 0.5, True, -1, 30.0)
    assert out.shape == q.shape
