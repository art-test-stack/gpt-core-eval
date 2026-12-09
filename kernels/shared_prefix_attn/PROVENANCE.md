# Provenance

`shared_prefix_attn_cuda/shared_prefix_attn.cu` is recovered from this repo's Git
history (`kernels/shared_fa3/shared_fa3.cu` at `a3102f9`, itself adapted from
GPT-Lab PR #63, commit `9267733befd2139f25ac581ea741f850860db94d`, FA port
`0816ef12f424c6ec94b057a72c275b14f6e6edb2`) and reworked to the true FA3
varlen + paged-KV ABI:

- upstream FlashAttention-3 port: `huggingface/kernels-community`
  `flash-attn3/src` @ `71242fd3e91e5b51a70b75d7b8f418e25d881336`
  (upstream `Dao-AILab/flash-attention` FA3 Hopper branch; the same pinned
  port declares `kernel-depends` in `build.toml` / `kernels.lock` here)
- CUTLASS v4.0.0 @ `b995f933179c22d3fe0d871c3a53d11e4681950f`
  (provided by kernel-builder as `cutlass_4_0`)
- FA3 license: BSD-3-Clause (Dao-AILab/flash-attention LICENSE); this launcher's
  own code: MIT (see LICENSE)

Differences from the recovered prototype (`benchmarks/shared_fa3_prototype/`,
kept unqualified as the PR #63 custom-patch reference):

1. The prototype dispatched `run_flash_fwd` with `Varlen=false` on equal-width
   batched Q (the recorded 6-argument d=64 square page kernel) while callers
   passed varlen arguments — the old ABI mismatch. This launcher fills
   `Flash_fwd_params` for genuine varlen (`cu_seqlens_q/k`, `total_q`) +
   paged KV (`page_table`, `page_size`, `num_pages`, `pagedkv_tma=true`) and
   calls `run_mha_fwd_`, which performs the causal/local/varlen/softcap
   switches itself.
2. Branch-layout metadata (page table, cu_seqlens, scatter indices) is built
   ONCE per batch by `core_eval.hopper.build_page_layout` and passed in — the
   kernel never constructs layout metadata per call/layer.
3. Head dims 64 AND 128 are dispatched (the prototype hardcoded d=64).
4. Partial pages are explicit: per-branch logical KV length comes from
   `cu_seqlens_k`, so the stock kernel masks the tail of the last partial page.

The PR #63 custom row-remap patch (`stock_patch.py`, `shared_load.cuh`) is NOT
part of this project; it remains a benchmark-side experimental reference only.

## ABI (matches the pinned FA3 restriction)

`flash_api_stable.cpp` @71242fd rejects `cu_seqlens_k` together with
`page_table` ("If cu_seqlens_k is passed in, then page table is not
supported"). The launcher therefore uses the exact `flash_attn_with_kvcache`
ABI: varlen Q (`cu_seqlens_q`, `total_q`) + `page_table` + per-branch logical
KV length via `seqused_k` == `cache_seqlens` (NOT `cu_seqlens_k`), with
`prepare_varlen_num_blocks` called before the launch so the varlen scheduler
has its semaphore/metadata. `flash_attn_with_kvcache` is the stock comparator
(`paged_fa3_stock` backend); this project preserves the custom-kernel research
direction on top of the same page layout.

## Exact requirement for a custom kernel (why stock paged is not enough)

Stock paged attention cannot skip holes in a partial prompt page, so
`core_eval.hopper.build_page_layout` shares only COMPLETE prompt pages and
copies the partial boundary (<= page_size-1 rows) into each branch-private
page. A custom kernel is justified ONLY to (a) eliminate that small
boundary copy, or (b) exploit branch-specific tile scheduling (e.g. schedule
prompt tiles once for all siblings instead of per branch). Minimal options,
in increasing cost: (1) keep the stock kernel, accept the boundary copy
(current state — smallest genuine implementation); (2) custom paged kernel
that takes an extra per-row "logical row remap" table so branch rows address
the prompt's partial page directly (no copy) — one extra params field + an
index translation in the paged load path; (3) a PR #63-style fully custom
kernel with per-answer metadata (the unqualified prototype in
benchmarks/shared_fa3_prototype/) — most flexible, most code, never
qualified. Option (1) is implemented; (2)/(3) are NOT implemented and remain
pending Hopper measurements before any redesign.
