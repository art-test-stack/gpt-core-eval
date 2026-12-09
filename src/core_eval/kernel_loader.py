"""Optional precompiled CUDA kernels for Hopper (guarded; never imported on
MPS/CPU). load_fa3_varlen: the pinned HF Kernels artifact `core-eval-shared-fa3`
(only at a pinned immutable revision — unpinned loads are rejected) or the
stock flash-attn 3 varlen API. load_fa4_varlen: flash-attn>=4 varlen entry.
"""

import torch

# Pinned provenance for the precompiled artifact (see core_eval.kernels.package_fa3).
FA3_KERNEL_REPO = "core-eval-shared-fa3"
FLASH_REV = "0816ef12f424c6ec94b057a72c275b14f6e6edb2"  # Dao-AILab/flash-attention port
KERNEL_VARIANT = "torch211-cxx11-cu128-x86_64-linux"
# Immutable revision of the HF Kernels artifact. None until the artifact is
# published; at publish time this is set to the artifact repo's commit sha and
# every load is verified against it (see verify_kernel_revision), so a mutated
# or retagged artifact is rejected instead of silently loaded.
KERNEL_ARTIFACT_REVISION = None


def verify_kernel_revision(repo=FA3_KERNEL_REPO, revision=None):
    """Resolve `repo`@`revision` on the Hub and return the commit sha; raise if
    it does not match the pinned revision (immutable-revision loading)."""
    if revision is None:
        revision = KERNEL_ARTIFACT_REVISION
    if revision is None:
        raise RuntimeError(
            f"no pinned artifact revision for {repo!r}: set KERNEL_ARTIFACT_REVISION to the "
            "published commit sha before loading the HF Kernels artifact")
    from huggingface_hub import model_info
    info = model_info(repo, revision=revision)
    sha = getattr(info, "sha", None) or revision
    if sha != revision:
        raise RuntimeError(
            f"kernel artifact {repo}@{revision} resolved to {sha}: pinned revision mismatch")
    return sha


def hopper_ready(device=None):
    """True only on a Hopper (sm90+) CUDA device with a compatible torch build."""
    if not torch.cuda.is_available():
        return False
    dev = device or torch.cuda.current_device()
    major, _minor = torch.cuda.get_device_capability(dev)
    return major >= 9


def load_fa3_varlen(device=None, revision=None):
    """Return a callable ``forward(q, k, v, cu_q, cu_k, max_q, max_k, ...)`` for
    gathered variable-length FA3 on Hopper, or raise RuntimeError with the
    fallback reason.

    Sources, in order: (1) the precompiled HF Kernels artifact — loaded ONLY at
    a pinned immutable revision (an unpinned artifact load is rejected, never
    silently fetched); (2) the stock flash-attn 3 package's
    ``flash_attn_varlen_func`` — the real pinned FA3 varlen API, used as an
    honest fallback.
    """
    if not hopper_ready(device):
        raise RuntimeError("fa3 varlen kernel requires a Hopper (sm90+) CUDA device")
    revision = revision if revision is not None else KERNEL_ARTIFACT_REVISION
    try:
        from kernels import get_kernel
        if revision is None:
            raise RuntimeError(
                f"precompiled artifact {FA3_KERNEL_REPO!r} is not pinned: set "
                "KERNEL_ARTIFACT_REVISION to the published commit sha; unpinned artifact "
                "loads are rejected (strict dispatch)")
        verify_kernel_revision(FA3_KERNEL_REPO, revision)
        return get_kernel(FA3_KERNEL_REPO, revision=revision).forward
    except ImportError:
        pass
    except RuntimeError:
        raise
    except Exception:
        pass
    try:
        from flash_attn import flash_attn_varlen_func
        return flash_attn_varlen_func
    except ImportError as e:
        raise RuntimeError(
            "no Hopper FA3 varlen kernel available: install the pinned HF Kernels "
            f"artifact '{FA3_KERNEL_REPO}' at a pinned revision, or flash-attn>=3 ({e})") from e


def load_fa4_varlen(device=None):
    """The real pinned FA4 varlen entry (flash-attn 4 / flash_attn4 package) on
    sm90+, for gathered-K/V variable-length attention. Honest name: FA4's
    varlen API takes cu_seqlens, not a branch mask — there is no branch-masked
    FA4 varlen entry, so the "masked" arm is not offered."""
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
           "kernels_artifact": FA3_KERNEL_REPO,
           "kernels_artifact_revision": KERNEL_ARTIFACT_REVISION,
           "flash_rev": FLASH_REV, "variant": KERNEL_VARIANT}
    for key, loader in (("fa3_varlen", load_fa3_varlen), ("fa4_varlen", load_fa4_varlen)):
        try:
            loader(device)
            rep[key] = "available"
        except RuntimeError as e:
            rep[key] = f"fallback: {e}"
    return rep
