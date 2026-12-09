# shared_fa3 prototype — UNQUALIFIED benchmark reference only (PR #63 arm)

This is the experimental shared-K/V FA3 (SM90a) prototype adapted from
GPT-Lab PR #63 (`9267733befd2139f25ac581ea741f850860db94d`, FA port
`0816ef12f424c6ec94b057a72c275b14f6e6edb2`). It is **not a supported
packed-varlen backend**: its custom-patched kernel ABI is the 6-argument
square paged d=64 kernel, which does not fit the packed varlen layout, and it
has never been qualified on hardware.

The DEDICATED packed shared-prefix kernel lives in its own HF kernel-builder
project at `kernels/shared_prefix_attn/` (restored from this source): it
reuses the stock pinned FA3 SM90a paged-TMA forward over unique paged K/V +
a per-branch page table built once per batch (`core_eval.hopper.build_page_layout`).
This directory keeps only the original PR #63 paged shared-K/V approach
(`stock_patch.py`, `shared_load.cuh`, `shared_fa3.cu`) as the unqualified
benchmark arm reported by step4_hopper.py (`paged_fa3_pr63`).

Production attention backends are the stock FA3/FA4 varlen APIs
(`flash_attn_varlen_func`, loaded by `core_eval.kernel_loader`), the restored
dedicated kernel (`core_eval.kernel_loader.load_shared_prefix_attn`), and the
torch oracle.

Do not build, package or publish anything from here as production
infrastructure. Any future use requires a real pinned FA3/FA4 API and Hopper
qualification.
