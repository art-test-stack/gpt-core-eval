"""Kernel tests must load the kernel as it will be used: via get_kernel.

Run on a GPU host with the published kernel:
    python -m pytest kernels/output_scoring/tests/
These are skipped without CUDA / the published kernel.
"""

import pytest
import torch

kernels = pytest.importorskip("kernels")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _kernel():
    return kernels.get_kernel("core-eval/output-scoring", version=1)


def test_candidate_logits_and_fused_nll_match_torch():
    kernel = _kernel()
    torch.manual_seed(0)
    dev = torch.device("cuda")
    hidden = torch.randn(4, 64, device=dev, dtype=torch.bfloat16)
    weight = torch.randn(128, 64, device=dev, dtype=torch.bfloat16)
    targets = torch.tensor([3, 7, 11, 42], device=dev)
    cand = kernel.candidate_logits(hidden, weight, targets, None, 0.0)
    ref = (hidden.float() * weight[targets].float()).sum(-1)
    ref = ref.to(torch.bfloat16).float()
    torch.testing.assert_close(cand.float(), ref, rtol=0.05, atol=0.05)
    nll = kernel.fused_candidate_nll(hidden, weight, targets, None, 0.0, exact=True)
    lse = torch.logsumexp((hidden.float() @ weight.float().t()).to(torch.bfloat16).float(), dim=-1)
    torch.testing.assert_close(nll.float(), (lse - cand.float()), rtol=0.05, atol=0.05)
