// Dedicated packed shared-prefix attention launcher (Hopper SM90a, BF16).
//
// Recovered from kernels/shared_fa3 @ a3102f9 (GPT-Lab PR #63 lineage) and
// reworked to the TRUE FA3 varlen + paged-KV ABI of the pinned
// kernels-community/flash-attn3 port @ 71242fd (see PROVENANCE.md):
//   q:            (total_q, h, d)      unique packed queries, bf16
//   k, v:         (num_pages, page_size, h_k, d)  unique paged K/V — the shared
//                 prompt occupies its pages ONCE; every answer branch's page
//                 table row points at those same pages (shared storage, no
//                 gather, no duplicated prompt K/V)
//   page_table:   (b, max_pages_per_branch) int32 — branch layout metadata,
//                 built ONCE per batch by core_eval.hopper.build_page_layout
//   cache_seqlens: (b,) int32 — per-branch LOGICAL kv length (prompt + own
//                 suffix); passed as seqused_k (the pinned FA3 REJECTS
//                 cu_seqlens_k together with page_table — flash_api_stable.cpp
//                 "If cu_seqlens_k is passed in, then page table is not
//                 supported"), and the stock kernel masks the tail of the
//                 last partial page explicitly via these lengths
//   cu_seqlens_q: (b+1,) int32 — per-branch query lengths (varlen Q IS allowed
//                 with page_table — this is exactly flash_attn_with_kvcache's
//                 internal setup)
// The kernel code itself is the STOCK FA3 SM90a paged-TMA forward
// (run_mha_fwd_ performs the causal/local/varlen/softcap switches internally);
// nothing in FA3 is patched. Head dims 64 and 128 are dispatched; MHA/GQA via
// h/h_k; per-layer scale/window/softcap are plain arguments.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "flash.h"
#include "tile_size.h"
#include "flash_fwd_launch_template.h"

template <int kHeadDim>
at::Tensor shared_prefix_launch(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& page_table, const at::Tensor& cache_seqlens,
    const at::Tensor& cu_seqlens_q, int max_seqlen_q, int max_seqlen_k,
    float softmax_scale, bool causal, int window_size_left, float softcap,
    cudaStream_t stream) {

    const int total_q = q.size(0);
    const int h = q.size(1);
    const int h_k = k.size(2);
    const int b = page_table.size(0);
    const int page_size = k.size(1);

    auto out = at::empty_like(q);                                    // (total_q, h, d)
    auto lse = at::empty({h, total_q}, q.options().dtype(at::kFloat));  // varlen LSE layout
    auto semaphore = at::zeros({1}, q.options().dtype(at::kInt));

    Flash_fwd_params p{};
    p.q_ptr = q.data_ptr();
    p.k_ptr = k.data_ptr();
    p.v_ptr = v.data_ptr();
    p.o_ptr = out.data_ptr();
    p.softmax_lse_ptr = lse.data_ptr();
    p.tile_count_semaphore = semaphore.data_ptr<int>();
    // varlen Q (allowed with page_table) + per-branch logical KV length via
    // seqused_k == cache_seqlens (cu_seqlens_k + page_table is REJECTED by the
    // pinned FA3); the tail of the last partial page is masked via seqused_k
    p.cu_seqlens_q = cu_seqlens_q.data_ptr<int>();
    p.seqused_k = cache_seqlens.data_ptr<int>();
    p.total_q = total_q;
    // paged K/V — shared prompt pages addressed through the per-branch page table
    p.page_table = page_table.data_ptr<int>();
    p.page_table_batch_stride = page_table.stride(0);
    p.page_size = page_size;
    p.num_pages = k.size(0);
    p.pagedkv_tma = true;
    // strides: q/o are varlen-packed rows; k/v are pages
    p.q_batch_stride = q.numel();
    p.q_row_stride = q.stride(0);
    p.q_head_stride = q.stride(1);
    p.k_batch_stride = k.stride(0);
    p.k_row_stride = k.stride(1);
    p.k_head_stride = k.stride(2);
    p.v_batch_stride = v.stride(0);
    p.v_row_stride = v.stride(1);
    p.v_head_stride = v.stride(2);
    p.v_dim_stride = 1;
    p.o_batch_stride = out.numel();
    p.o_row_stride = out.stride(0);
    p.o_head_stride = out.stride(1);
    p.b = b;
    p.h = h;
    p.h_k = h_k;
    p.b_k = b;
    p.seqlen_q = max_seqlen_q;
    p.seqlen_k = max_seqlen_k;
    p.seqlen_q_rounded = (max_seqlen_q + 127) / 128 * 128;
    p.seqlen_k_rounded = (max_seqlen_k + page_size - 1) / page_size * page_size;
    p.d = p.d_rounded = kHeadDim;
    p.dv = p.dv_rounded = kHeadDim;
    p.scale_softmax = softmax_scale;
    p.p_dropout = 0.f;
    p.rp_dropout = 1.f;
    p.p_dropout_in_uint8_t = 0;
    p.is_bf16 = true;
    p.softcap = softcap;
    const bool is_local = window_size_left >= 0;
    p.is_local = is_local;
    p.is_causal = causal && !is_local;
    p.window_size_left = is_local ? window_size_left
                                  : (p.is_causal ? max_seqlen_q - 1 : -1);
    p.window_size_right = 0;
    p.num_splits = 1;
    p.pack_gqa = false;
    p.arch = 90;
    p.num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    p.prepare_varlen_pdl = false;
    p.skip_scheduler_metadata_computation = false;

    using BF16 = cutlass::bfloat16_t;
    // varlen needs the tile-count semaphore prepared before the launch
    auto kBlockMN = tile_size_fwd_sm90(kHeadDim, kHeadDim, p.is_causal, p.is_local,
                                        sizeof(BF16), false /*v_colmajor*/,
                                        false /*PagedKVNonTMA*/, softcap > 0.f);
    prepare_varlen_num_blocks(p, stream, false /*packgqa*/, std::get<0>(kBlockMN),
                              std::get<1>(kBlockMN), false /*enable_pdl*/);
    if (softcap > 0.f) {
        run_mha_fwd_<90, BF16, kHeadDim, kHeadDim, false, false, true, false>(p, stream);
    } else {
        run_mha_fwd_<90, BF16, kHeadDim, kHeadDim, false, false, false, false>(p, stream);
    }
    return out;
}

at::Tensor shared_prefix_attn_forward(
    at::Tensor q,               // (total_q, h, d) bf16 contiguous
    at::Tensor k,               // (num_pages, page_size, h_k, d) bf16 contiguous
    at::Tensor v,               // (num_pages, page_size, h_k, d) bf16 contiguous
    at::Tensor page_table,      // (b, max_pages) int32
    at::Tensor cache_seqlens,   // (b,) int32 — per-branch logical KV length
    at::Tensor cu_seqlens_q,    // (b+1,) int32
    int64_t max_seqlen_q,
    int64_t max_seqlen_k,
    double softmax_scale,
    bool causal,
    int64_t window_size_left,   // -1 = no local window
    double softcap) {           // 0 = no softcap

    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.scalar_type() == at::kBFloat16,
                "q must be (total_q, h, d) bf16 CUDA");
    const int d = q.size(2);
    TORCH_CHECK(d == 64 || d == 128, "head dim must be 64 or 128, got ", d);
    TORCH_CHECK(k.is_cuda() && k.dim() == 4 && k.scalar_type() == at::kBFloat16 &&
                k.size(3) == d && v.sizes() == k.sizes(),
                "k/v must be (num_pages, page_size, h_k, d) bf16 CUDA matching q's d");
    const int h = q.size(1);
    const int h_k = k.size(2);
    TORCH_CHECK(h % h_k == 0, "GQA requires h % h_k == 0, got h=", h, " h_k=", h_k);
    TORCH_CHECK(page_table.is_cuda() && page_table.dim() == 2 &&
                page_table.scalar_type() == at::kInt && page_table.size(0) > 0,
                "page_table must be (b, max_pages) int32 CUDA");
    const int b = page_table.size(0);
    TORCH_CHECK(cache_seqlens.is_cuda() && cache_seqlens.dim() == 1 &&
                cache_seqlens.size(0) == b && cache_seqlens.scalar_type() == at::kInt,
                "cache_seqlens must be (b,) int32 CUDA");
    TORCH_CHECK(cu_seqlens_q.is_cuda() && cu_seqlens_q.dim() == 1 &&
                cu_seqlens_q.size(0) == b + 1 && cu_seqlens_q.scalar_type() == at::kInt,
                "cu_seqlens_q must be (b+1,) int32 CUDA");
    for (const auto& t : {q, k, v, page_table, cache_seqlens, cu_seqlens_q}) {
        TORCH_CHECK(t.is_contiguous() && t.device() == q.device());
    }
    TORCH_CHECK(max_seqlen_q > 0 && max_seqlen_k > 0 &&
                max_seqlen_k <= (int64_t)k.size(1) * page_table.size(1),
                "invalid max_seqlen_k vs page table");
    TORCH_CHECK(window_size_left >= -1);

    c10::cuda::CUDAGuard guard(q.device());
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(properties->major == 9 && properties->minor == 0,
                "shared_prefix_attn requires a Hopper (sm90) GPU");

    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (d == 64) {
        return shared_prefix_launch<64>(q, k, v, page_table, cache_seqlens, cu_seqlens_q,
                                        (int)max_seqlen_q, (int)max_seqlen_k,
                                        (float)softmax_scale, causal, (int)window_size_left,
                                        (float)softcap, stream);
    }
    return shared_prefix_launch<128>(q, k, v, page_table, cache_seqlens, cu_seqlens_q,
                                     (int)max_seqlen_q, (int)max_seqlen_k,
                                     (float)softmax_scale, causal, (int)window_size_left,
                                     (float)softcap, stream);
}

// Registered as a torch op in torch-ext/torch_binding.cpp (kernel-builder
// generates registration.h); the Python export lives in
// torch-ext/shared_prefix_attn/__init__.py.
