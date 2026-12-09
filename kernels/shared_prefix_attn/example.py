"""Example: load the published shared-prefix attention kernel and run it.

Requires a Hopper (sm90) CUDA host, `pip install -U kernels`, and the published
kernel repo at a pinned revision:

    from kernels import get_kernel
    kernel = get_kernel("core-eval/shared-prefix-attn", revision="<pinned sha>")

    # one shared prompt of 100 tokens + two answer branches of 5 tokens each,
    # page_size 128: prompt occupies page 0 (partial), branch A page 1,
    # branch B page 2. Branches attend to prompt + own suffix causally.
    import torch
    page_size, h, h_k, d = 128, 8, 4, 64
    q = torch.randn(110, h, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(3, page_size, h_k, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(3, page_size, h_k, d, device="cuda", dtype=torch.bfloat16)
    page_table = torch.tensor([[0, 1], [0, 2]], device="cuda", dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 100, 110], device="cuda", dtype=torch.int32)
    cu_seqlens_k = torch.tensor([0, 100, 105], device="cuda", dtype=torch.int32)
    out = kernel.forward(q, k, v, page_table, cu_seqlens_q, cu_seqlens_k,
                         100, 100, 1.0 / (d ** 0.5), True, -1, 0.0)

Layout metadata (page_table/cu_seqlens) is built once per batch by
core_eval.hopper.build_page_layout; per layer only the unique packed K/V rows
are scattered into the paged buffer.
"""
