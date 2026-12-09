# output_scoring — CUDA backend (S2a)

Candidate-only CUDA output-projection op (TODO §10 S2a; scoring contract C6,
rank-only path): tensor-only, selects candidate weight rows, **no**
full-vocabulary normalization/projection and **no LSE in rank-only mode**.

## Files

- `candidate_scores.cu` — the CUDA kernel plus torch-extension host glue,
  following the pinned upstream kernels-community @ `4003e9f`
  `relu/relu_cuda/relu.cu` conventions (plain `__global__`, `TORCH_CHECK`
  validation, `OptionalCUDAGuard`, dispatch on
  `at::cuda::getCurrentCUDAStream()`, `PYBIND11_MODULE` so the same source
  builds as a torch extension).  One warp per `(state, target)` pair: strided
  dot over the head dim with warp-shuffle reduction in the CUDA accumulation
  type (fp32 for fp32/fp16/bf16 — exact products, HMMA-style fp32 accumulate;
  fp64 for fp64), bias added in the accumulator (GEMM-epilogue style), single
  rounding to the compute dtype, then the native tanh softcap
  `(x / sc).tanh() * sc` with per-op rounding, then ATen cast to the output
  (loss) dtype.  One launch covers the whole batch of questions with variable
  choice counts; index bounds are enforced in-kernel through a single int32
  error flag checked once per call (no per-option launch or host sync).  Only
  candidate rows `target < valid_vocab` are read — padded rows
  `[valid_vocab, V_pad)` are never projected.
- `output_scoring.py` + `__init__.py` — Python host binding: C4/C6 contract
  validation, `build_candidate_pairs` (variable choice counts → flat pairs via
  `torch.repeat_interleave` with tensor repeat counts), metadata-only
  `plan_candidate_scores` (records candidate-dot FLOPs `2*E*d` and row count
  `E` for later benchmarks; `n_lse == 0`), and `candidate_scores` dispatching
  the single kernel launch.  Extension loading is dev-only:
  `CORE_EVAL_OUTPUT_SCORING_SO=/path/to/ext.so` or a local
  `torch.utils.cpp_extension.load` build of the `.cu` (needs nvcc, no GPU
  needed to build); the production artifact is the K5-built kernel-builder
  extension (build.toml/flake/lock/registration are K5-owned, not in this
  subtree).  Actual dispatches are recorded in `kernel_stats()`.
- `../tests/test_output_scoring.py` — CPU dispatch/composition tests (pair
  mapping with variable counts, plan/audit incl. `n_lse == 0`, routing, bounds,
  mixed-dtype contract, equivalence of the pair mapping with the S1
  `candidate_logits` rank path) plus **prepared** deterministic GPU tests
  (real CUDA device, parity vs S1 full-head candidate columns, valid target
  bounds incl. the padded-row boundary, ties, different choice counts, BF16,
  real softcap values) that skip when no CUDA device/toolchain is present.

## Status (S2a)

- Source + API written against the pinned kernel-builder conventions;
  CPU dispatch/composition tests run and pass (see tests).  No CUDA execution
  performed or authorized on this host (no GPU, no nvcc) — **all hardware
  results are pending, not passed**.  Build-only verification was not
  possible locally (nvcc absent); the `.cu` is prepared for a build-only
  `nvcc` compile check when a toolchain is available.
- Not in scope here (S2b): exact/streamed full-vocab normalization, LSE
  reuse, exact conditional NLL.  No Metal output kernel (not approved).
