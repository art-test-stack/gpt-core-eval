#pragma once

#include <torch/extension.h>

// Dedicated packed shared-prefix attention forward (implemented in
// shared_prefix_attn_cuda/shared_prefix_attn.cu, registered as a torch op in
// torch_binding.cpp). Public tensor-only interface of the kernel.
//
// q: (total_q, h, d) bf16 — unique packed queries
// k, v: (num_pages, page_size, h_k, d) bf16 — unique paged K/V (shared prompt
//       pages reused across branches through the page table; no gather)
// page_table: (b, max_pages) int32 — per-branch page rows (layout metadata,
//       built once per batch by core_eval.hopper.build_page_layout)
// cache_seqlens: (b,) int32 — per-branch LOGICAL kv length (passed as
//       seqused_k; the pinned FA3 rejects cu_seqlens_k with page_table).
//       Partial last pages are masked explicitly via these lengths.
// cu_seqlens_q: (b+1,) int32 — per-branch query lengths (varlen Q)
// max_seqlen_q/k: int — max logical lengths
// softmax_scale, causal, window_size_left (-1 = none), softcap (0 = none)

at::Tensor shared_prefix_attn_forward(at::Tensor q, at::Tensor k, at::Tensor v,
                                      at::Tensor page_table, at::Tensor cache_seqlens,
                                      at::Tensor cu_seqlens_q, int64_t max_seqlen_q,
                                      int64_t max_seqlen_k, double softmax_scale,
                                      bool causal, int64_t window_size_left,
                                      double softcap);
