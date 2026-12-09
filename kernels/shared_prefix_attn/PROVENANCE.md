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
