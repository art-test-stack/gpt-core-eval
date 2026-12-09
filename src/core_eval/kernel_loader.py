"""Optional precompiled CUDA kernels for Hopper shared-prefix attention.

(Named kernel_loader to avoid a collision with the kernels/ source package:
a module and a package of the same name cannot coexist — the package shadows
the module.)

Policy: if a custom kernel improves the qualified end-to-end result, it
reuses FlashAttention's Hopper tile-loading logic and ships as a precompiled,
revision-pinned Hugging Face Kernels artifact (the packaging pattern pinned
under benchmarks/):

  - artifact: `core-eval-shared-fa3`
  - variant:  `torch211-cxx11-cu128-x86_64-linux` (CPython 3.12, torch 2.11.0+cu128,
    CXX11 ABI, SM90a cubins verified with cuobjdump)
  - provenance: Dao-AILab/flash-attention @ FLASH_REV (port-provenance.json),
    CUTLASS pinned in the build; LICENSE/NOTICE bundled
  - loader gates: python==3.12, torch==2.11.0+cu128, cxx11 ABI, device sm90+

This module loads that artifact through the `kernels` hub when present, and
falls back to flash-attn's `flash_attn_varlen_func` / FA4 when installed. On
non-Hopper hardware everything reports a fallback reason and the torch oracle
in `hopper.py` remains the executable path.

Nothing here is required on MPS/CPU: importing this module never imports
`kernels` or `flash_attn` eagerly.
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
    honest fallback and recorded as source "flash-attn" (see
    load_fa3_varlen_with_source)."""
    fn, _source = load_fa3_varlen_with_source(device, revision)
    return fn


def load_fa3_varlen_with_source(device=None, revision=None):
    """Like load_fa3_varlen but also returns where the kernel came from:
    "artifact:<rev>" (precompiled pinned artifact) or "flash-attn:<ver>"."""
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
        kernel = get_kernel(FA3_KERNEL_REPO, revision=revision)
        return kernel.forward, f"artifact:{revision}"
    except ImportError:
        pass
    except RuntimeError:
        raise
    except Exception:
        pass
    try:
        import flash_attn
        from flash_attn import flash_attn_varlen_func
        return flash_attn_varlen_func, f"flash-attn:{getattr(flash_attn, '__version__', '?')}"
    except ImportError as e:
        raise RuntimeError(
            "no Hopper FA3 varlen kernel available: install the pinned HF Kernels "
            f"artifact '{FA3_KERNEL_REPO}' at a pinned revision, or flash-attn>=3 ({e})") from e


def load_paged_fa3(device=None, revision=None):
    """Load ONLY the precompiled shared-K/V paged FA3 artifact at a pinned
    immutable revision. Never falls back to stock FA3 (stock flash_attn has no
    shared-page tile-table entry — silently substituting it would run a
    different kernel than requested). Raises RuntimeError when the artifact is
    missing or unpinned, which strict dispatch reports as a rejection."""
    if not hopper_ready(device):
        raise RuntimeError("paged shared-K/V FA3 requires a Hopper (sm90+) CUDA device")
    revision = revision if revision is not None else KERNEL_ARTIFACT_REVISION
    if revision is None:
        raise RuntimeError(
            f"paged FA3 artifact {FA3_KERNEL_REPO!r} is not pinned (KERNEL_ARTIFACT_REVISION "
            "is None): strict dispatch rejects missing/unpinned artifacts; publish the "
            "artifact and set the pin before Hopper qualification")
    try:
        from kernels import get_kernel
    except ImportError as e:
        raise RuntimeError(
            f"paged FA3 requires the precompiled HF Kernels artifact {FA3_KERNEL_REPO!r} "
            f"at pinned revision {revision} (no stock-FA3 fallback): {e}") from e
    verify_kernel_revision(FA3_KERNEL_REPO, revision)
    kernel = get_kernel(FA3_KERNEL_REPO, revision=revision)
    return kernel.forward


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


def load_fa4_masked(device=None):
    """Deprecated dishonest name: FA4's varlen entry has no branch-mask
    argument; a gathered-K/V call is FA3-style varlen semantics. Use
    load_fa4_varlen (honest name) instead."""
    raise RuntimeError(
        "fa4_masked is not a real FA4 entry point: the pinned FA4 varlen API takes "
        "cu_seqlens, not a branch mask (gathering K/V instead of masking is FA3-varlen "
        "semantics — see fa3_varlen / load_fa4_varlen). Branch-masked FA4 is unsupported "
        "until a real masked entry exists")


def capability_report(device=None):
    """Structured report of which kernel paths are usable here (for benchmarks)."""
    rep = {"cuda": torch.cuda.is_available(), "hopper": hopper_ready(device),
           "fa3_varlen": None, "fa4_varlen": None, "paged_fa3": None,
           "kernels_artifact": FA3_KERNEL_REPO,
           "kernels_artifact_revision": KERNEL_ARTIFACT_REVISION,
           "flash_rev": FLASH_REV, "variant": KERNEL_VARIANT}
    for key, loader in (("fa3_varlen", load_fa3_varlen), ("fa4_varlen", load_fa4_varlen),
                        ("paged_fa3", load_paged_fa3)):
        try:
            loader(device)
            rep[key] = "available"
        except RuntimeError as e:
            rep[key] = f"fallback: {e}"
    return rep
