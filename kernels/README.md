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
- `shared_prefix_attn/` — the DEDICATED packed shared-prefix attention kernel
  (Hopper SM90a, BF16, head dims 64/128, MHA/GQA). Hub repo-id
  `core-eval/shared-prefix-attn`. It reuses the stock FA3 SM90a paged-TMA
  forward from the pinned `kernels-community/flash-attn3` kernel dependency
  (see `build.toml` `kernel-depends` and `PROVENANCE.md`): the single exported
  op `forward(q, k, v, page_table, cu_seqlens_q, cu_seqlens_k, ...)` consumes
  unique packed queries and unique paged K/V plus branch-layout metadata
  (page table + cu_seqlens) built ONCE per batch by
  `core_eval.hopper.build_page_layout` — the shared prompt K/V lives in shared
  pages read by every branch (no gather), and partial last pages are masked
  via the per-branch logical KV lengths. Loaded at runtime by
  `core_eval.kernel_loader.load_shared_prefix_attn` via `kernels.get_kernel`
  at a pinned revision; unpinned/unpublished loads are rejected (strict
  dispatch), never silently swapped for another backend.

The original PR #63 custom-patched FA3 prototype (its own kernel patch, the
recorded 6-arg square paged d=64 ABI) is NOT a supported backend: it remains
an unqualified benchmark reference under `benchmarks/shared_fa3_prototype/`.
Stock FA3/FA4 varlen kernels are used directly for the gathered-varlen arm.
