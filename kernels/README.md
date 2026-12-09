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
  op `forward(q, k, v, page_table, cache_seqlens, cu_seqlens_q, ...)` consumes
  unique packed queries and unique paged K/V plus branch-layout metadata built
  ONCE per batch by `core_eval.hopper.build_page_layout`. Page-table rows are
  built from `seg.path`: complete prompt pages are shared by every branch; only
  the partial boundary is copied into branch-private pages. The per-branch
  logical KV length goes through `cache_seqlens` (seqused_k — the pinned FA3
  rejects `cu_seqlens_k` with `page_table`), which masks partial last pages;
  `reconstruct_kv_indices` (CPU-tested) verifies the rows reproduce
  `layout.kv_index` exactly. Loaded at runtime by
  `core_eval.kernel_loader.load_shared_prefix_attn` via `kernels.get_kernel`
  at a pinned revision; unpinned/unpublished loads are rejected (strict
  dispatch), never silently swapped for another backend. The stock paged
  comparator (`paged_fa3_stock`, public `flash_attn_with_kvcache`) is the
  reference this kernel is compared against before any custom redesign.

The original PR #63 custom-patched FA3 prototype (its own kernel patch, the
recorded 6-arg square paged d=64 ABI) is NOT a supported backend: it remains
an unqualified benchmark reference under `benchmarks/shared_fa3_prototype/`.
Stock FA3/FA4 varlen kernels are used directly for the gathered-varlen arm.
