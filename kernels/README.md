# kernels/ — Hugging Face Kernels projects (kernel-builder)

This directory is **not** part of the `core_eval` package (`src/core_eval/`,
installed via `pyproject.toml`). It contains kernel projects in the official
[kernel-builder](https://huggingface.co/docs/kernels/builder/writing-kernels)
layout (`build.toml` edition 6, `<name>_cuda/` sources, `torch-ext/` bindings +
Python export, `CARD.md`, `flake.nix`), following the
`kernels-community` examples (e.g. `flash-attn4`).

Compilation happens **once per supported target** on a GPU host with the
official tooling — never during evaluation or package installation:

    kernel-builder build        # in kernels/output_scoring/ (nix + nvcc + CUDA torch)
    kernel-builder upload       # publishes to the [general.hub] repo-id

The evaluation package loads the published kernel at a pinned immutable
revision:

    from kernels import get_kernel
    kernel = get_kernel("core-eval/output-scoring", revision="<pinned sha>")

## Projects

- `output_scoring/` — forward-only output scoring (candidate logits, streamed
  full-vocab LSE, fused candidate NLL; tensor-only interface). Hub repo-id
  `core-eval/output-scoring`. The evaluator (`core_eval.scoring`) loads it via
  `kernels.get_kernel(...)` at the pinned revision; before publication (or on
  CPU/MPS hosts) it uses the PyTorch reference path and records that.

The experimental shared-K/V FA3 prototype is NOT here: it is an unqualified
benchmark reference under `benchmarks/shared_fa3_prototype/` (see its README).
Stock FA3/FA4 varlen kernels are used directly for attention.
