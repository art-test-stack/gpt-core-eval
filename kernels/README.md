# kernels/ — independent HF Kernels projects

These directories are **not** part of the `core_eval` package (which lives in
`src/core_eval/` and installs via `pyproject.toml`). They are standalone
kernel projects following the official kernel-builder conventions: each has its
CUDA source(s), a `build.toml`, and reproducible build/publication scripts.

Compilation happens **once per supported target configuration**, on a GPU host
with the CUDA toolchain — never during evaluation, package installation, or on
CPU/MPS hosts. The evaluation package only *loads* the built artifacts at
runtime, guarded and at pinned immutable revisions (`core_eval/kernel_loader.py`).

- `output_scoring/` — forward-only output scoring (candidate logits, streamed
  full-vocab LSE, fused candidate NLL). Build: `python kernels/output_scoring/build.py --install`
  (installs `_core_eval_output_scoring`). GPU checks: `python -m pytest tests/test_scoring_gpu.py`.
- `shared_fa3/` — shared-K/V FA3 varlen forward for packed suffix scoring
  (SM90a, BF16, head dim 64/128). Build: `python kernels/shared_fa3/build.py`;
  stage the HF Kernels artifact: `python kernels/shared_fa3/package.py --output <dir>`.
  The artifact `core-eval-shared-fa3` is published to the Hub only at a pinned
  commit (set `KERNEL_ARTIFACT_REVISION` in `core_eval/kernel_loader.py`); unpinned
  artifact loads are rejected at runtime.

No kernel is compiled, executed or published by the test suite on CPU/MPS hosts.
