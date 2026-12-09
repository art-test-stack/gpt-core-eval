"""Optional Hopper attention kernels (guarded; never imported on MPS/CPU).

Production attention backends are the STOCK flash-attn APIs:
  load_fa3_varlen  -> flash_attn.flash_attn_varlen_func (FA3 varlen, sm90+)
  load_fa3_kvcache -> flash_attn.flash_attn_with_kvcache (FA3 paged KV,
                      page_table + cache_seqlens + cu_seqlens_q, sm90+)
  load_fa4_varlen  -> flash-attn>=4 varlen entry (FA4 varlen, sm90+)

The dedicated packed shared-prefix attention kernel is a separate HF Kernels
project (kernels/shared_prefix_attn/) loaded via kernels.get_kernel at a
pinned revision (SHARED_PREFIX_KERNEL_REVISION = None until published; strict
callers get a clear error instead of a silent torch fallback). The PR #63
custom-patched FA3 prototype remains a benchmark reference only
(benchmarks/shared_fa3_prototype/). The output-scoring kernel is a separate
HF Kernels project (kernels/output_scoring/) loaded by core_eval.scoring via
kernels.get_kernel at a pinned revision.
"""

import torch

# Hub repo-id ([general.hub].repo-id in kernels/shared_prefix_attn/build.toml).
SHARED_PREFIX_KERNEL_REPO = "core-eval/shared-prefix-attn"
# Pinned published commit sha; None until the kernel is published — unpinned
# loads are rejected (strict dispatch) instead of silently falling back.
SHARED_PREFIX_KERNEL_REVISION = None

_shared_prefix_kernel = None


def hopper_ready(device=None):
    """True only on a Hopper (sm90+) CUDA device with a compatible torch build."""
    if not torch.cuda.is_available():
        return False
    dev = device or torch.cuda.current_device()
    major, _minor = torch.cuda.get_device_capability(dev)
    return major >= 9


def load_fa3_varlen(device=None):
    """The stock pinned FA3 varlen API ``flash_attn_varlen_func`` on Hopper, or
    raise RuntimeError with the fallback reason."""
    if not hopper_ready(device):
        raise RuntimeError("fa3 varlen kernel requires a Hopper (sm90+) CUDA device")
    try:
        from flash_attn import flash_attn_varlen_func
        return flash_attn_varlen_func
    except ImportError as e:
        raise RuntimeError(
            "no Hopper FA3 varlen kernel available: install flash-attn>=3 "
            f"({e})") from e


def load_fa3_kvcache(device=None):
    """The stock pinned FA3 paged-KV API ``flash_attn_with_kvcache`` on Hopper
    (page_table + cache_seqlens + cu_seqlens_q; the pinned FA3 rejects
    cu_seqlens_k together with page_table), or raise RuntimeError with the
    fallback reason. Used by the stock paged shared-prefix comparator — K/V is
    populated temporarily per layer, no persistent generation cache."""
    if not hopper_ready(device):
        raise RuntimeError("fa3 kvcache (flash_attn_with_kvcache) requires a Hopper (sm90+) CUDA device")
    try:
        import flash_attn
        major = int(getattr(flash_attn, "__version__", "0").split(".")[0])
        if major < 3:
            raise RuntimeError(f"flash_attn_with_kvcache needs flash-attn>=3, got {flash_attn.__version__}")
        return flash_attn.flash_attn_with_kvcache
    except ImportError as e:
        raise RuntimeError(
            "no Hopper FA3 kvcache kernel available: install flash-attn>=3 "
            f"({e})") from e


def load_fa4_varlen(device=None):
    """The real FA4 varlen entry (flash-attn 4 / flash_attn4 package) on sm90+,
    for gathered-K/V variable-length attention. Honest name: FA4's varlen API
    takes cu_seqlens, not a branch mask — there is no branch-masked FA4 varlen
    entry, so the "masked" arm is not offered."""
    if not hopper_ready(device):
        raise RuntimeError("FA4 varlen requires a Hopper (sm90+) CUDA device")
    try:
        from flash_attn4 import flash_attn_varlen_func as fa4  # type: ignore
        return fa4
    except ImportError:
        try:
            import flash_attn  # noqa
            ver = getattr(flash_attn, "__version__", "0")
            if int(ver.split(".")[0]) >= 4:
                from flash_attn import flash_attn_varlen_func  # type: ignore
                return flash_attn_varlen_func
        except ImportError:
            pass
        raise RuntimeError("FA4 varlen needs flash-attn>=4 (or the flash_attn4 package) on sm90+")


def load_shared_prefix_attn(device=None):
    """The dedicated packed shared-prefix attention kernel (kernels/
    shared_prefix_attn/, Hub repo-id SHARED_PREFIX_KERNEL_REPO) via
    kernels.get_kernel at the pinned revision, on Hopper only. Raises
    RuntimeError on CPU/MPS (an EXPECTED off-Hopper rejection, classified by
    hopper.classify_fallback) or before publication — never a silent fallback.
    """
    if not hopper_ready(device):
        raise RuntimeError("shared_prefix_attn kernel requires a Hopper (sm90+) CUDA device")
    global _shared_prefix_kernel
    if _shared_prefix_kernel is None:
        if SHARED_PREFIX_KERNEL_REVISION is None:
            raise RuntimeError(
                "shared-prefix attention kernel is unsupported until published: build "
                "kernels/shared_prefix_attn/ with kernel-builder on a GPU host, publish it, "
                f"and set kernel_loader.SHARED_PREFIX_KERNEL_REVISION; load with "
                f"kernels.get_kernel({SHARED_PREFIX_KERNEL_REPO!r}, revision=<pinned sha>)")
        from kernels import get_kernel
        _shared_prefix_kernel = get_kernel(SHARED_PREFIX_KERNEL_REPO,
                                           revision=SHARED_PREFIX_KERNEL_REVISION)
    return _shared_prefix_kernel


def capability_report(device=None):
    """Structured report of which kernel paths are usable here (for benchmarks)."""
    rep = {"cuda": torch.cuda.is_available(), "hopper": hopper_ready(device),
           "fa3_varlen": None, "fa4_varlen": None, "fa3_kvcache": None,
           "output_scoring_kernel": "kernels.get_kernel('core-eval/output-scoring', revision=<pinned>) — see core_eval.scoring",
           "shared_prefix_attn": "kernels/shared_prefix_attn/ project; load via "
                                 "kernels.get_kernel('core-eval/shared-prefix-attn', revision=<pinned>) — see load_shared_prefix_attn",
           "shared_fa3_prototype": "benchmark reference only (PR #63 custom patch): benchmarks/shared_fa3_prototype/"}
    for key, loader in (("fa3_varlen", load_fa3_varlen), ("fa4_varlen", load_fa4_varlen),
                        ("fa3_kvcache", load_fa3_kvcache),
                        ("shared_prefix_attn", load_shared_prefix_attn)):
        try:
            loader(device)
            rep[key] = "available"
        except RuntimeError as e:
            rep[key] = f"fallback: {e}"
    return rep
