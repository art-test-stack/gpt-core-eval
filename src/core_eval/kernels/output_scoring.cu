// Forward-only output-scoring kernels for CORE multiple-choice heads.
//
// Three entry points, all inference-only (no autograd), float32 accumulation:
//   candidate_logits(hidden, weight, targets, bias, softcap)
//       -> (N,) candidate logits: h_n . W[target_n] (+ bias), native logits
//          softcap applied elementwise (softcap is elementwise, so applying it
//          to the candidate column matches the native row). One block per row,
//          block reduction over D.
//   streaming_lse(hidden, weight, bias, softcap)
//       -> (N,) full-vocab log-sum-exp per row, streamed: thread t owns vocab
//          entries t, t+blockDim, ... and keeps a running (max, sumexp) pair;
//          a final block combine yields the LSE. Never materializes (N, V).
//   fused_candidate_nll(hidden, weight, targets, bias, softcap, exact)
//       -> (N,) NLL per row: exact ? lse - cand : -cand. Ranking mode needs no
//          vocabulary normalizer (shared across options of one prompt); exact
//          NLL streams the full-vocab LSE in the same kernel. One block per row.
//
// hidden: (N, D) row-major; weight: (V, D) row-major (lm_head.weight);
// targets: (N,) int64; bias: (V,) or empty. hidden/weight: fp16/bf16/fp32.
// Build: python -m core_eval.kernels.build_output --install (needs nvcc and a
// CUDA-enabled torch; arch flags from TORCH_CUDA_ARCH_LIST, sm_90a included).
// Compilation/execution/qualification is GPU-side only; on CPU/MPS hosts the
// PyTorch reference path in core_eval.scoring is used and recorded as such.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <math.h>

#define BLOCK 256

__device__ __forceinline__ float apply_softcap(float x, float softcap) {
    return (softcap > 0.f) ? softcap * tanhf(x / softcap) : x;
}

// Block-wide sum reduction; result valid in sdata[0] (all threads after sync).
__device__ __forceinline__ float block_sum(float x, float* sdata) {
    sdata[threadIdx.x] = x;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    return sdata[0];
}

// Combine per-thread (m, l) online-softmax pairs across the block.
__device__ __forceinline__ void block_combine_lse(float& m, float& l, float* sm, float* sl) {
    sm[threadIdx.x] = m;
    sl[threadIdx.x] = l;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float m_new = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]);
            sl[threadIdx.x] = sl[threadIdx.x] * expf(sm[threadIdx.x] - m_new)
                            + sl[threadIdx.x + s] * expf(sm[threadIdx.x + s] - m_new);
            sm[threadIdx.x] = m_new;
        }
        __syncthreads();
    }
    m = sm[0];
    l = sl[0];
}

// One block per row n: candidate logit = dot(h_n, W[target_n]) (+ bias, softcap).
template <typename scalar_t>
__global__ void candidate_logits_kernel(
    const scalar_t* __restrict__ hidden,   // (N, D)
    const scalar_t* __restrict__ weight,   // (V, D)
    const int64_t* __restrict__ targets,   // (N,)
    const scalar_t* __restrict__ bias,     // (V,) or nullptr
    float softcap,
    float* __restrict__ out,               // (N,)
    int N, int V, int D)
{
    const int n = blockIdx.x;
    if (n >= N) return;
    const scalar_t* h = hidden + (size_t)n * D;
    const int64_t t = targets[n];
    const scalar_t* w = weight + (size_t)t * D;
    __shared__ float sdata[BLOCK];
    float acc = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) acc += (float)h[i] * (float)w[i];
    float total = block_sum(acc, sdata);
    if (threadIdx.x == 0) {
        if (bias != nullptr) total += (float)bias[t];
        out[n] = apply_softcap(total, softcap);
    }
}

// One block per row n: full-vocab LSE streamed over strided vocab entries.
template <typename scalar_t>
__global__ void streaming_lse_kernel(
    const scalar_t* __restrict__ hidden,   // (N, D)
    const scalar_t* __restrict__ weight,   // (V, D)
    const scalar_t* __restrict__ bias,     // (V,) or nullptr
    float softcap,
    float* __restrict__ out,               // (N,)
    int N, int V, int D)
{
    const int n = blockIdx.x;
    if (n >= N) return;
    const scalar_t* h = hidden + (size_t)n * D;
    float m = -INFINITY, l = 0.f;  // this thread's running online softmax
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        const scalar_t* w = weight + (size_t)v * D;
        float x = 0.f;
        for (int i = 0; i < D; i++) x += (float)h[i] * (float)w[i];
        if (bias != nullptr) x += (float)bias[v];
        x = apply_softcap(x, softcap);
        float m_new = fmaxf(m, x);
        l = l * expf(m - m_new) + expf(x - m_new);
        m = m_new;
    }
    __shared__ float sm[BLOCK], sl[BLOCK];
    block_combine_lse(m, l, sm, sl);
    if (threadIdx.x == 0) out[n] = m + logf(l);
}

// One block per row n: fused candidate scorer, optionally exact (streams LSE).
template <typename scalar_t>
__global__ void fused_candidate_nll_kernel(
    const scalar_t* __restrict__ hidden,
    const scalar_t* __restrict__ weight,
    const int64_t* __restrict__ targets,
    const scalar_t* __restrict__ bias,
    float softcap,
    bool exact,
    float* __restrict__ out,
    int N, int V, int D)
{
    const int n = blockIdx.x;
    if (n >= N) return;
    const scalar_t* h = hidden + (size_t)n * D;
    const int64_t t = targets[n];
    const scalar_t* wt = weight + (size_t)t * D;
    __shared__ float sdata[BLOCK];
    float acc = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) acc += (float)h[i] * (float)wt[i];
    float cand = block_sum(acc, sdata);
    if (threadIdx.x == 0) {
        if (bias != nullptr) cand += (float)bias[t];
        cand = apply_softcap(cand, softcap);
        if (!exact) out[n] = -cand;
    }
    if (!exact) return;
    // exact: stream the full-vocab LSE in this same block
    float m = -INFINITY, l = 0.f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        const scalar_t* w = weight + (size_t)v * D;
        float x = 0.f;
        for (int i = 0; i < D; i++) x += (float)h[i] * (float)w[i];
        if (bias != nullptr) x += (float)bias[v];
        x = apply_softcap(x, softcap);
        float m_new = fmaxf(m, x);
        l = l * expf(m - m_new) + expf(x - m_new);
        m = m_new;
    }
    __shared__ float sm[BLOCK], sl[BLOCK];
    block_combine_lse(m, l, sm, sl);
    if (threadIdx.x == 0) out[n] = (m + logf(l)) - cand;
}

static inline at::Tensor _prep_hidden(const at::Tensor& hidden) {
    TORCH_CHECK(hidden.is_cuda() && hidden.dim() == 2, "hidden must be (N, D) CUDA");
    return hidden.contiguous();
}

static at::Tensor candidate_logits(at::Tensor hidden, at::Tensor weight, at::Tensor targets,
                                   c10::optional<at::Tensor> bias, double softcap) {
    hidden = _prep_hidden(hidden);
    auto w = weight.contiguous();
    auto t = targets.to(at::kLong).contiguous();
    const int N = hidden.size(0), D = hidden.size(1), V = w.size(0);
    TORCH_CHECK(w.dim() == 2 && w.size(1) == D, "weight must be (V, D)");
    TORCH_CHECK(t.numel() == N, "targets must be (N,)");
    auto out = at::empty({N}, hidden.options().dtype(at::kFloat));
    c10::cuda::CUDAGuard guard(hidden.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, hidden.scalar_type(),
                                     "candidate_logits", [&] {
        const scalar_t* bp = nullptr;
        at::Tensor b;
        if (bias.has_value() && bias->numel() > 0) {
            b = bias->to(hidden.dtype()).contiguous();
            bp = b.data_ptr<scalar_t>();
        }
        candidate_logits_kernel<scalar_t><<<N, BLOCK, 0, stream>>>(
            hidden.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(), t.data_ptr<int64_t>(),
            bp, (float)softcap, out.data_ptr<float>(), N, V, D);
    });
    return out;
}

static at::Tensor streaming_lse(at::Tensor hidden, at::Tensor weight,
                                c10::optional<at::Tensor> bias, double softcap) {
    hidden = _prep_hidden(hidden);
    auto w = weight.contiguous();
    const int N = hidden.size(0), D = hidden.size(1), V = w.size(0);
    TORCH_CHECK(w.dim() == 2 && w.size(1) == D, "weight must be (V, D)");
    auto out = at::empty({N}, hidden.options().dtype(at::kFloat));
    c10::cuda::CUDAGuard guard(hidden.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, hidden.scalar_type(),
                                     "streaming_lse", [&] {
        const scalar_t* bp = nullptr;
        at::Tensor b;
        if (bias.has_value() && bias->numel() > 0) {
            b = bias->to(hidden.dtype()).contiguous();
            bp = b.data_ptr<scalar_t>();
        }
        streaming_lse_kernel<scalar_t><<<N, BLOCK, 0, stream>>>(
            hidden.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(), bp, (float)softcap,
            out.data_ptr<float>(), N, V, D);
    });
    return out;
}

static at::Tensor fused_candidate_nll(at::Tensor hidden, at::Tensor weight, at::Tensor targets,
                                      c10::optional<at::Tensor> bias, double softcap, bool exact) {
    hidden = _prep_hidden(hidden);
    auto w = weight.contiguous();
    auto t = targets.to(at::kLong).contiguous();
    const int N = hidden.size(0), D = hidden.size(1), V = w.size(0);
    TORCH_CHECK(w.dim() == 2 && w.size(1) == D, "weight must be (V, D)");
    TORCH_CHECK(t.numel() == N, "targets must be (N,)");
    auto out = at::empty({N}, hidden.options().dtype(at::kFloat));
    c10::cuda::CUDAGuard guard(hidden.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, hidden.scalar_type(),
                                     "fused_candidate_nll", [&] {
        const scalar_t* bp = nullptr;
        at::Tensor b;
        if (bias.has_value() && bias->numel() > 0) {
            b = bias->to(hidden.dtype()).contiguous();
            bp = b.data_ptr<scalar_t>();
        }
        fused_candidate_nll_kernel<scalar_t><<<N, BLOCK, 0, stream>>>(
            hidden.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(), t.data_ptr<int64_t>(),
            bp, (float)softcap, exact, out.data_ptr<float>(), N, V, D);
    });
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("candidate_logits", &candidate_logits, "candidate logits (N,) [CUDA, forward-only]");
    m.def("streaming_lse", &streaming_lse, "streamed full-vocab LSE (N,) [CUDA, forward-only]");
    m.def("fused_candidate_nll", &fused_candidate_nll,
          "fused candidate scorer: -cand (rank) or lse-cand (exact) [CUDA, forward-only]");
}
