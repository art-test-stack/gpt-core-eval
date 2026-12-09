"""Example: load the published output-scoring kernel from the Hub and run it.

Requires a CUDA (Hopper) host, `pip install -U kernels`, and the published
kernel repo at a pinned revision:

    from kernels import get_kernel
    kernel = get_kernel("core-eval/output-scoring", revision="<pinned sha>")

    import torch
    hidden = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
    targets = torch.tensor([3, 7, 11, 42], device="cuda")
    cand = kernel.candidate_logits(hidden, weight, targets, None, 0.0)
    nll = kernel.fused_candidate_nll(hidden, weight, targets, None, 0.0, exact=True)
"""
