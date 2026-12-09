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
// cu_seqlens_q/k: (b+1,) int32 — per-branch query / logical kv lengths
//       (partial last pages are masked explicitly via cu_seqlens_k)
// max_seqlen_q/k: int — max logical lengths
// softmax_scale, causal, window_size_left (-1 = none), softcap (0 = none)

at::Tensor shared_prefix_attn_forward(at::Tensor q, at::Tensor k, at::Tensor v,
                                      at::Tensor page_table, at::Tensor cu_seqlens_q,
                                      at::Tensor cu_seqlens_k, int64_t max_seqlen_q,
                                      int64_t max_seqlen_k, double softmax_scale,
                                      bool causal, int64_t window_size_left,
                                      double softcap);
