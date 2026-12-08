"""Precompiled Hopper CUDA kernel sources shipped with core-eval (optional).

Contents:
  shared_fa3.cu / shared_load.cuh  -- shared-K/V FA3 forward source (SM90a,
      BF16, head dim 64/128), adapted from Dao-AILab/flash-attention's Hopper
      tile-loading path (port revision pinned in build_fa3.py) with the
      shared-page tile-table dispatch pattern pinned under benchmarks/.
  stock_patch.py                   -- minimal, assert-guarded header patching of
      the pinned FA3 sources (no MMA/softmax changes).
  build_fa3.py                     -- compile the extension (requires CUDA 12.8,
      ninja, torch 2.11.0+cu128, SM90a target).
  package_fa3.py                   -- stage the precompiled, revision-pinned
      Hugging Face Kernels artifact `core-eval-shared-fa3`
      (variant torch211-cxx11-cu128-x86_64-linux).

Runtime loading is guarded in core_eval.kernel_loader (never imported on
MPS/CPU). This package name intentionally differs from the loader module so
the two do not collide.
"""

__all__ = ["build_fa3", "package_fa3"]
