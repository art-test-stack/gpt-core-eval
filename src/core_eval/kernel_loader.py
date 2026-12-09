"""Optional Hopper attention kernels (guarded; never imported on MPS/CPU).

Production attention backends are the STOCK flash-attn APIs:
  load_fa3_varlen -> flash_attn.flash_attn_varlen_func (FA3 varlen, sm90+)
  load_fa4_varlen -> flash-attn>=4 varlen entry (FA4 varlen, sm90+)

The experimental shared-K/V FA3 prototype is a benchmark reference only
(benchmarks/shared_fa3_prototype/); it is not a supported packed-varlen
backend and no precompiled artifact is loaded here. The output-scoring kernel
is a separate HF Kernels project (kernels/output_scoring/) loaded by
core_eval.scoring via kernels.get_kernel at a pinned revision.
"""

import torch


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


def capability_report(device=None):
    """Structured report of which kernel paths are usable here (for benchmarks)."""
    rep = {"cuda": torch.cuda.is_available(), "hopper": hopper_ready(device),
           "fa3_varlen": None, "fa4_varlen": None,
           "output_scoring_kernel": "kernels.get_kernel('core-eval/output-scoring', revision=<pinned>) — see core_eval.scoring",
           "shared_fa3_prototype": "benchmark reference only: benchmarks/shared_fa3_prototype/"}
    for key, loader in (("fa3_varlen", load_fa3_varlen), ("fa4_varlen", load_fa4_varlen)):
        try:
            loader(device)
            rep[key] = "available"
        except RuntimeError as e:
            rep[key] = f"fallback: {e}"
    return rep
