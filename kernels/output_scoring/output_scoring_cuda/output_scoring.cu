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
// hidden: (N, D) row-major; weight: (V, D) row-major (lm_head.weight, already
// TRIMMED to the metadata vocab size by the caller);
// targets: (N,) int64; bias: (V,) or empty. hidden/weight: fp16/bf16/fp32 and
// MUST share one dtype (mixed-precision contract, enforced host-side).
//
// Dtype contract (identical in the PyTorch reference, core_eval.scoring):
// dot products accumulate in float32, the logit (dot + bias) is ROUNDED to
// the operand dtype — the native projection rounding of the lm_head matmul —
// then the logits softcap is applied per-op IN the operand dtype (native
// semantics, gpt-lab@3a2b132 model/gpt.py: softcap * tanh(logits / softcap)
// on the head-dtype logits BEFORE the fp32 upcast), and the LSE/NLL loss math
// runs in float32 over the upcast values.
//
// Built once per supported target with the official kernel-builder
// (`kernel-builder build` in kernels/output_scoring/, needs nix + nvcc + a CUDA
// torch on a GPU host; see build.toml/flake.nix) and published to the Hub
// (`kernel-builder upload`). The evaluator loads it via
// `kernels.get_kernel("core-eval/output-scoring", revision=<pinned sha>)`.
// Compilation/execution never happens during evaluation or package install;
// on CPU/MPS hosts the PyTorch reference path in core_eval.scoring is used.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <math.h>
#include <cmath>

#define BLOCK 256

// Native logits softcap in the operand (head) dtype: each op rounds to
// scalar_t, matching `softcap * tanh(logits / softcap)` on head-dtype logits
// before the fp32 upcast (gpt-lab@3a2b132 model/gpt.py).
template <typename scalar_t>
__device__ __forceinline__ float apply_softcap_head(float x, float softcap) {
    if (softcap <= 0.f) return x;
    const scalar_t sc = (scalar_t)softcap;
    scalar_t r = (scalar_t)x / sc;
    r = (scalar_t)tanhf((float)r);
    r = r * sc;
    return (float)r;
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
// Threads that saw no vocab entry carry (m=-inf, l=0); combining two -inf
// maxima must NOT compute expf(-inf - -inf) (= expf(NaN) = NaN): when the
// new max is -inf both contributions are empty, so the scale factors are 1
// and l stays 0.
__device__ __forceinline__ float lse_rescale(float m_old, float m_new) {
    if (m_new == -INFINITY) return 1.0f;   // both empty: keep l (which is 0)
    if (m_old == -INFINITY) return 0.0f;   // old empty: contributes nothing
    return expf(m_old - m_new);
}

__device__ __forceinline__ void block_combine_lse(float& m, float& l, float* sm, float* sl) {
    sm[threadIdx.x] = m;
    sl[threadIdx.x] = l;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float m_new = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]);
            sl[threadIdx.x] = sl[threadIdx.x] * lse_rescale(sm[threadIdx.x], m_new)
                            + sl[threadIdx.x + s] * lse_rescale(sm[threadIdx.x + s], m_new);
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
    const float* __restrict__ bias,     // (V,) or nullptr
    float softcap,
    float* __restrict__ out,               // (N,)
    int N, int V, int D)
{
    const int n = blockIdx.x;
    if (n >= N) return;
    const scalar_t* h = hidden + (size_t)n * D;
    const int64_t t = targets[n];
    if (t < 0 || t >= V) {  // target bounds: never index out of the weight rows
        if (threadIdx.x == 0) out[n] = NAN;
        return;
    }
    const scalar_t* w = weight + (size_t)t * D;
    __shared__ float sdata[BLOCK];
    float acc = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) acc += (float)h[i] * (float)w[i];
    float total = block_sum(acc, sdata);
    if (threadIdx.x == 0) {
        if (bias != nullptr) total += bias[t];
        total = (float)(scalar_t)total;  // native projection rounding to the head dtype
        out[n] = apply_softcap_head<scalar_t>(total, softcap);
    }
}

// One block per row n: full-vocab LSE streamed over strided vocab entries.
template <typename scalar_t>
__global__ void streaming_lse_kernel(
    const scalar_t* __restrict__ hidden,   // (N, D)
    const scalar_t* __restrict__ weight,   // (V, D)
    const float* __restrict__ bias,     // (V,) or nullptr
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
        if (bias != nullptr) x += bias[v];
        x = (float)(scalar_t)x;  // native projection rounding to the head dtype
        x = apply_softcap_head<scalar_t>(x, softcap);
        float m_new = fmaxf(m, x);
        l = l * lse_rescale(m, m_new) + (x == -INFINITY ? 0.0f : expf(x - m_new));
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
    const float* __restrict__ bias,
    float softcap,
    bool exact,
    float* __restrict__ out,
    int N, int V, int D)
{
    const int n = blockIdx.x;
    if (n >= N) return;
    const scalar_t* h = hidden + (size_t)n * D;
    const int64_t t = targets[n];
    if (t < 0 || t >= V) {  // target bounds: never index out of the weight rows
        if (threadIdx.x == 0) out[n] = NAN;
        return;
    }
    const scalar_t* wt = weight + (size_t)t * D;
    __shared__ float sdata[BLOCK];
    float acc = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) acc += (float)h[i] * (float)wt[i];
    float cand = block_sum(acc, sdata);
    if (threadIdx.x == 0) {
        if (bias != nullptr) cand += bias[t];
        cand = (float)(scalar_t)cand;  // native projection rounding to the head dtype
        cand = apply_softcap_head<scalar_t>(cand, softcap);
        if (!exact) out[n] = -cand;
    }
    if (!exact) return;
    // exact: stream the full-vocab LSE in this same block
    float m = -INFINITY, l = 0.f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        const scalar_t* w = weight + (size_t)v * D;
        float x = 0.f;
        for (int i = 0; i < D; i++) x += (float)h[i] * (float)w[i];
        if (bias != nullptr) x += bias[v];
        x = (float)(scalar_t)x;  // native projection rounding to the head dtype
        x = apply_softcap_head<scalar_t>(x, softcap);
        float m_new = fmaxf(m, x);
        l = l * lse_rescale(m, m_new) + (x == -INFINITY ? 0.0f : expf(x - m_new));
        m = m_new;
    }
    __shared__ float sm[BLOCK], sl[BLOCK];
    block_combine_lse(m, l, sm, sl);
    if (threadIdx.x == 0) out[n] = (m + logf(l)) - cand;
}

static inline at::Tensor _prep_hidden(const at::Tensor& hidden) {
    TORCH_CHECK(hidden.is_cuda() && hidden.dim() == 2, "hidden must be (N, D) CUDA");
    TORCH_CHECK(hidden.size(1) > 0, "hidden must have D > 0");
    return hidden.contiguous();
}

// Shared validation for all three entry points: devices, dtypes, shapes,
// target bounds. bias is consumed in float32 (mixed precision: the dot
// products accumulate in float32 regardless of the operand dtype).
struct ScoringArgs {
    at::Tensor hidden, weight, targets, bias_f32, out;
    int N, D, V;
    float softcap;
};

static ScoringArgs _validate(at::Tensor hidden, at::Tensor weight, at::Tensor targets,
                             c10::optional<at::Tensor> bias, double softcap,
                             bool need_targets) {
    ScoringArgs a;
    a.hidden = _prep_hidden(hidden);
    TORCH_CHECK(weight.is_cuda(), "weight must be CUDA");
    TORCH_CHECK(weight.device() == a.hidden.device(), "weight and hidden must be on the same device");
    TORCH_CHECK(weight.scalar_type() == a.hidden.scalar_type(),
                "weight and hidden must have the same dtype (mixed precision is handled by "
                "float32 accumulation inside the kernels)");
    TORCH_CHECK(weight.dim() == 2, "weight must be (V, D)");
    a.weight = weight.contiguous();
    a.N = a.hidden.size(0);
    a.D = a.hidden.size(1);
    a.V = a.weight.size(0);
    TORCH_CHECK(a.V > 0, "weight must have V > 0");
    TORCH_CHECK(a.weight.size(1) == a.D, "weight must be (V, D) with D == hidden.size(1)");
    TORCH_CHECK(std::isfinite(softcap), "softcap must be finite");
    a.softcap = (float)softcap;
    if (need_targets) {
        TORCH_CHECK(targets.is_cuda() || targets.device().is_cpu(), "targets must be a tensor");
        auto t = targets.to(at::kLong).to(a.hidden.device()).contiguous();
        TORCH_CHECK(t.dim() == 1 && t.numel() == a.N, "targets must be (N,)");
        if (a.N > 0) {
            // host-side bounds check (the kernels also guard per-row)
            auto tmin = t.min().item<int64_t>();
            auto tmax = t.max().item<int64_t>();
            TORCH_CHECK(tmin >= 0 && tmax < a.V,
                        "targets out of bounds: [" + std::to_string(tmin) + ", " +
                        std::to_string(tmax) + "] vs V=" + std::to_string(a.V));
        }
        a.targets = t;
    }
    if (bias.has_value() && bias->numel() > 0) {
        TORCH_CHECK(bias->dim() == 1 && bias->numel() == a.V, "bias must be (V,)");
        a.bias_f32 = bias->to(at::kFloat).to(a.hidden.device()).contiguous();
    } else {
        a.bias_f32 = at::empty({0}, a.hidden.options().dtype(at::kFloat));
    }
    a.out = at::empty({a.N}, a.hidden.options().dtype(at::kFloat));
    return a;
}

at::Tensor candidate_logits(at::Tensor hidden, at::Tensor weight, at::Tensor targets,
                                   c10::optional<at::Tensor> bias, double softcap) {
    auto a = _validate(hidden, weight, targets, bias, softcap, /*need_targets=*/true);
    c10::cuda::CUDAGuard guard(a.hidden.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (a.N == 0) return a.out;  // empty input: no launch (gridDim 0 is invalid)
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, a.hidden.scalar_type(),
                                     "candidate_logits", [&] {
        const float* bp = a.bias_f32.numel() ? a.bias_f32.data_ptr<float>() : nullptr;
        candidate_logits_kernel<scalar_t><<<a.N, BLOCK, 0, stream>>>(
            a.hidden.data_ptr<scalar_t>(), a.weight.data_ptr<scalar_t>(),
            a.targets.data_ptr<int64_t>(), bp, a.softcap, a.out.data_ptr<float>(),
            a.N, a.V, a.D);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    return a.out;
}

at::Tensor streaming_lse(at::Tensor hidden, at::Tensor weight,
                                c10::optional<at::Tensor> bias, double softcap) {
    auto a = _validate(hidden, weight, at::Tensor(), bias, softcap, /*need_targets=*/false);
    c10::cuda::CUDAGuard guard(a.hidden.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (a.N == 0) return a.out;  // empty input: no launch
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, a.hidden.scalar_type(),
                                     "streaming_lse", [&] {
        const float* bp = a.bias_f32.numel() ? a.bias_f32.data_ptr<float>() : nullptr;
        streaming_lse_kernel<scalar_t><<<a.N, BLOCK, 0, stream>>>(
            a.hidden.data_ptr<scalar_t>(), a.weight.data_ptr<scalar_t>(), bp, a.softcap,
            a.out.data_ptr<float>(), a.N, a.V, a.D);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    return a.out;
}

at::Tensor fused_candidate_nll(at::Tensor hidden, at::Tensor weight, at::Tensor targets,
                                      c10::optional<at::Tensor> bias, double softcap, bool exact) {
    auto a = _validate(hidden, weight, targets, bias, softcap, /*need_targets=*/true);
    c10::cuda::CUDAGuard guard(a.hidden.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (a.N == 0) return a.out;  // empty input: no launch
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, a.hidden.scalar_type(),
                                     "fused_candidate_nll", [&] {
        const float* bp = a.bias_f32.numel() ? a.bias_f32.data_ptr<float>() : nullptr;
        fused_candidate_nll_kernel<scalar_t><<<a.N, BLOCK, 0, stream>>>(
            a.hidden.data_ptr<scalar_t>(), a.weight.data_ptr<scalar_t>(),
            a.targets.data_ptr<int64_t>(), bp, a.softcap, exact, a.out.data_ptr<float>(),
            a.N, a.V, a.D);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    return a.out;
}

