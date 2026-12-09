// Torch-extension CUDA host + kernel for the candidate-only output
// projection (task S2a, TODO §10; contract C6 rank-only path).
//
// This is the kernel-builder compiled-backend source (task K5 owns
// build.toml / flake / lockfiles / registration; this file is backend source
// only).  It follows the pinned upstream kernels-community @ 4003e9f
// `relu/relu_cuda/relu.cu` conventions: a plain `__global__` kernel, a C++
// host function with TORCH_CHECK input validation, `OptionalCUDAGuard`, and
// dispatch on the current torch CUDA stream
// (`at::cuda::getCurrentCUDAStream()`), plus a PYBIND11_MODULE so the same
// source builds as a torch extension (dev loop via
// `torch.utils.cpp_extension.load`; production artifact built by K5).
//
// Op semantics (S2a): given unique hidden rows `hidden` (U, d), the possibly
// padded head weight `weight` (V_pad, d), an optional bias (V_pad,), and a
// flat list of E (state, target) pairs, compute
//
//     out[e] = to_output( softcap( dot(hidden[state[e]], weight[target[e]])
//                                  + bias[target[e]] ) )
//
// in the head compute dtype.  Only the candidate weight rows `target[e]`
// are ever read — padded rows [valid_vocab, V_pad) are never touched and no
// full-vocabulary projection or logsumexp is ever computed (rank-only mode;
// `n_lse == 0` by construction).  One kernel launch covers the whole batch of
// questions with variable choice counts; there is no per-option launch or
// per-option host sync (a single int32 error flag is checked once per call).
//
// Native rounding semantics (C4/C6, matching `NativeHead.project` in
// `src/core_eval/scoring.py`): hidden / weight / bias are cast to the compute
// dtype with ATen `.to()` (existing op), the dot product accumulates in the
// CUDA accumulation type (fp32 for fp32/fp16/bf16 — exact products, matching
// HMMA fp32 accumulation; fp64 for fp64), the bias is added in the
// accumulator like a GEMM bias epilogue, the result is rounded once to the
// compute dtype, the tanh softcap `(x / sc).tanh() * sc` is applied with
// per-op rounding to the compute dtype, and the final result is cast to the
// output (loss) dtype with ATen `.to()`.
//
// ABI (Python binding in output_scoring.py):
//   candidate_scores(hidden, weight, bias?, states, targets,
//                    valid_vocab, softcap, compute_dtype, output_dtype)
//     -> (out (E,) in output_dtype, err (1,) int32)
//   hidden (U, d) / weight (V_pad, d) CUDA floating contiguous; states/targets
//   (E,) integer on the same device; valid_vocab in [1, V_pad]; softcap <= 0
//   disables; compute_dtype/output_dtype are dtype names ("float32",
//   "float64", "half", "bfloat16").
//   err[0] != 0 signals an out-of-bounds pair (state in [0, U),
//   target in [0, valid_vocab)) — checked once by the caller.

#include <ATen/acc_type.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <tuple>

namespace {

at::ScalarType parse_scalar_type(const std::string& name) {
  if (name == "float32" || name == "torch.float32") return at::kFloat;
  if (name == "float64" || name == "torch.float64") return at::kDouble;
  if (name == "half" || name == "float16" || name == "torch.float16") return at::kHalf;
  if (name == "bfloat16" || name == "torch.bfloat16") return at::kBFloat16;
  TORCH_CHECK(false, "unsupported dtype name '", name,
              "' (supported: float32, float64, half, bfloat16)");
}

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 8;  // 256 threads per block, one warp per pair

// Per-op rounding to the compute dtype, matching native torch op semantics on
// reduced dtypes (each CUDA unary/binary op computes in opmath and rounds the
// result back to the compute dtype).
template <typename scalar_t, typename acc_t>
__device__ __forceinline__ scalar_t round_step(acc_t x) {
  return static_cast<scalar_t>(x);
}

// Native tanh softcap order (x / sc).tanh() * sc, per-op rounding.
template <typename scalar_t, typename acc_t>
__device__ __forceinline__ scalar_t softcap_step(scalar_t x, acc_t sc) {
  scalar_t d = round_step<scalar_t, acc_t>(static_cast<acc_t>(x) / sc);
  scalar_t t = round_step<scalar_t, acc_t>(tanh(static_cast<acc_t>(d)));
  return round_step<scalar_t, acc_t>(static_cast<acc_t>(t) * sc);
}

// One warp per (state, target) pair: strided dot product over the head dim
// with warp-shuffle reduction in the accumulation type.
template <typename scalar_t>
__global__ void candidate_dot_kernel(
    const scalar_t* __restrict__ hidden,   // (U, d)
    const scalar_t* __restrict__ weight,   // (V_pad, d)
    const scalar_t* __restrict__ bias,     // (V_pad,) or nullptr
    const int64_t* __restrict__ states,    // (E,)
    const int64_t* __restrict__ targets,   // (E,)
    scalar_t* __restrict__ out,            // (E,) compute dtype
    int32_t* __restrict__ err,             // (1,)
    const int64_t U, const int64_t valid_vocab, const int64_t d,
    const int64_t E, const float softcap) {
  const int64_t pair = (static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock) +
                       (threadIdx.x >> 5);
  const int lane = threadIdx.x & (kWarpSize - 1);
  if (pair >= E) return;
  const int64_t s = states[pair];
  const int64_t t = targets[pair];
  if (s < 0 || s >= U || t < 0 || t >= valid_vocab) {
    if (lane == 0) err[0] = 1;  // out-of-bounds pair; caller raises once
    return;
  }
  using acc_t = at::acc_type<scalar_t, true>;
  const scalar_t* h = hidden + s * d;
  const scalar_t* w = weight + t * d;
  acc_t acc = static_cast<acc_t>(0);
  for (int64_t i = lane; i < d; i += kWarpSize) {
    acc += static_cast<acc_t>(h[i]) * static_cast<acc_t>(w[i]);
  }
#pragma unroll
  for (int off = kWarpSize / 2; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    if (bias != nullptr) acc += static_cast<acc_t>(bias[t]);
    scalar_t logit = static_cast<scalar_t>(acc);
    out[pair] = softcap > 0.0f ? softcap_step<scalar_t, acc_t>(logit, static_cast<acc_t>(softcap))
                               : logit;
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> candidate_scores(
    torch::Tensor hidden,                   // (U, d) CUDA floating
    torch::Tensor weight,                   // (V_pad, d) CUDA floating
    c10::optional<torch::Tensor> bias,      // (V_pad,) or nullopt
    torch::Tensor states,                   // (E,) integer
    torch::Tensor targets,                  // (E,) integer
    int64_t valid_vocab,
    double softcap,                         // <= 0 disables
    const std::string& compute_dtype,       // "float32"/"float64"/"half"/"bfloat16"
    const std::string& output_dtype) {
  const auto cdtype = parse_scalar_type(compute_dtype);
  const auto odtype = parse_scalar_type(output_dtype);
  TORCH_CHECK(hidden.device().is_cuda(), "hidden must be a CUDA tensor");
  TORCH_CHECK(weight.device().is_cuda(), "weight must be a CUDA tensor");
  TORCH_CHECK(hidden.dim() == 2, "hidden must be (U, d), got ", hidden.sizes());
  TORCH_CHECK(weight.dim() == 2, "weight must be (V_pad, d), got ", weight.sizes());
  TORCH_CHECK(hidden.size(1) == weight.size(1),
              "hidden dim ", hidden.size(1), " != weight dim ", weight.size(1));
  // Mixed input dtypes are part of the C4/C6 contract: hidden and weight may
  // have different floating dtypes; both are cast to the compute dtype below.
  for (const auto& t : {hidden, weight}) {
    TORCH_CHECK(t.scalar_type() == at::ScalarType::Float ||
                    t.scalar_type() == at::ScalarType::Double ||
                    t.scalar_type() == at::ScalarType::Half ||
                    t.scalar_type() == at::ScalarType::BFloat16,
                "hidden/weight must have a floating dtype, got ", t.scalar_type());
  }
  const int64_t U = hidden.size(0);
  const int64_t d = hidden.size(1);
  const int64_t V_pad = weight.size(0);
  TORCH_CHECK(d >= 1, "head dim must be >= 1, got ", d);
  TORCH_CHECK(valid_vocab >= 1 && valid_vocab <= V_pad,
              "valid_vocab must be in [1, ", V_pad, "], got ", valid_vocab);
  if (bias.has_value()) {
    TORCH_CHECK(bias->dim() == 1 && bias->size(0) == V_pad,
                "bias must be (V_pad,), got ", bias->sizes());
    TORCH_CHECK(bias->scalar_type() == at::ScalarType::Float ||
                    bias->scalar_type() == at::ScalarType::Double ||
                    bias->scalar_type() == at::ScalarType::Half ||
                    bias->scalar_type() == at::ScalarType::BFloat16,
                "bias must have a floating dtype, got ", bias->scalar_type());
    TORCH_CHECK(bias->device() == hidden.device(), "bias must be on the hidden device");
  }
  TORCH_CHECK(states.dim() == 1 && targets.dim() == 1 && states.numel() == targets.numel(),
              "states/targets must be 1D with equal numel, got ", states.sizes(),
              " and ", targets.sizes());
  TORCH_CHECK(states.scalar_type() == at::ScalarType::Long ||
                  states.scalar_type() == at::ScalarType::Int,
              "states must be an integer tensor, got ", states.scalar_type());
  TORCH_CHECK(states.device() == hidden.device() && targets.device() == hidden.device(),
              "states/targets must be on the hidden device");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(hidden));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // Cast hidden / weight / bias to the compute dtype with ATen (existing
  // optimized op; no-op when already in the compute dtype).
  auto h = hidden.to(cdtype).contiguous();
  auto w = weight.to(cdtype).contiguous();
  c10::optional<torch::Tensor> b;
  if (bias.has_value()) b = bias->to(cdtype).contiguous();
  auto s = states.to(at::kLong).contiguous();
  auto t = targets.to(at::kLong).contiguous();

  const int64_t E = s.numel();
  auto out = torch::empty({E}, h.options());
  auto err = torch::zeros({1}, h.options().dtype(at::kInt));
  if (E > 0) {
    dim3 block(kWarpsPerBlock * kWarpSize);
    dim3 grid(static_cast<unsigned int>((E + kWarpsPerBlock - 1) / kWarpsPerBlock));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, cdtype,
                                    "candidate_scores", [&] {
      candidate_dot_kernel<scalar_t><<<grid, block, 0, stream>>>(
          h.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(),
          b.has_value() ? b->data_ptr<scalar_t>() : nullptr,
          s.data_ptr<int64_t>(), t.data_ptr<int64_t>(),
          out.data_ptr<scalar_t>(), err.data_ptr<int32_t>(),
          U, valid_vocab, d, E, static_cast<float>(softcap));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  // Final cast to the output (loss) dtype with ATen.
  return std::make_tuple(out.to(odtype), err);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("candidate_scores", &candidate_scores,
        "Candidate-only rank-mode output projection (S2a): one launch over all "
        "(state, target) pairs; returns (logits (E,) in output dtype, int32 "
        "error flag). No full-vocab projection, no LSE.");
}
