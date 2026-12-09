# shared_fa3 prototype — UNQUALIFIED benchmark reference only

This is the experimental shared-K/V FA3 (SM90a) prototype adapted from
GPT-Lab PR #63 (`9267733befd2139f25ac581ea741f850860db94d`, FA port
`0816ef12f424c6ec94b057a72c275b14f6e6edb2`). It is **not a supported
packed-varlen backend**: the pinned artifact's ABI is the 6-argument square
paged d=64 kernel, which does not fit the packed varlen layout, and it has
never been qualified on hardware.

Production attention backends are the stock FA3/FA4 varlen APIs
(`flash_attn_varlen_func`, loaded by `core_eval.kernel_loader`) and the torch
oracle. This directory is kept only so benchmarks can reference the prototype
sources (e.g. step4_hopper.py reports it as pending/benchmark-side).

Do not build, package or publish anything from here as production
infrastructure. Any future use requires a real pinned FA3/FA4 API and Hopper
qualification.
