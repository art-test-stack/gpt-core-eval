"""Torch reference oracle for the shared-prefix attention op (contract C5).

``shared_prefix_attn(q, k, v, *, segments, positions, scale, softcap, window)``
operates on a single contiguous token axis ``T`` (no batch dim, no page/gather
API): ``q`` is ``(T, Hq, D)``, ``k``/``v`` are ``(T, Hkv, D)`` with GQA head
mapping ``kv_head = h // (Hq // Hkv)``.  A query token sees exactly the keys on
its own root-to-branch path — the shared prefix segment ``[0, prefix_len)``
plus its own segment — subject to logical causality (``pos_k <= pos_q``) and an
optional logical sliding window (``pos_q - pos_k < window``).  Sibling branches
and other questions are masked.  ``scale`` is the natively supplied scale
(default ``1/sqrt(D)``), ``softcap`` is applied to the scores *before* softmax,
and the output is ``(T, Hq, D)`` in query order.

This is the portable correctness oracle only: it materializes a dense ``(T, T)``
mask, which is allowed here and in tests but never enters the dedicated kernel
contract.  Unsupported window/position/attention features are rejected with
clear errors.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch

_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _as_int_tensor(x, name: str) -> torch.Tensor:
    t = torch.as_tensor(x)
    if t.dtype not in _INT_DTYPES:
        raise ValueError(f"{name} must be an integer tensor, got dtype {t.dtype}")
    return t.to(torch.long)


def _validate_layout(segments, positions, T: int, window) -> tuple[torch.Tensor, torch.Tensor]:
    seg = _as_int_tensor(segments, "segments")
    pos = _as_int_tensor(positions, "positions")
    if seg.dim() != 2 or seg.shape[1] != 3:
        raise ValueError(f"segments must have shape (S, 3) [start, end, prefix_len), got {tuple(seg.shape)}")
    if pos.dim() != 1 or pos.shape[0] != T:
        raise ValueError(f"positions must have shape ({T},), got {tuple(pos.shape)}")
    if bool((pos < 0).any()):
        raise ValueError("positions must be non-negative logical positions")
    if window is not None and (isinstance(window, bool) or not isinstance(window, int) or window < 1):
        raise ValueError(f"window must be None or a positive int, got {window!r}")

    if T == 0:
        return seg, pos
    starts, ends, pls = seg[:, 0], seg[:, 1], seg[:, 2]
    if bool((starts < 0).any()) or bool((ends > T).any()) or bool((starts > ends).any()):
        raise ValueError("segment [start, end) out of bounds or start > end")
    if bool((pls < 0).any()):
        raise ValueError("prefix_len must be >= 0")
    if seg.shape[0] > 0:
        if int(starts[0]) != 0 or int(ends[-1]) != T or not bool(torch.equal(starts[1:], ends[:-1])):
            raise ValueError("segments must be an ordered partition of [0, T) with no gaps/overlaps")
        pl_pos = pls[pls > 0]
        if pl_pos.numel() > 0:
            pl = int(pl_pos[0])
            if not bool(torch.equal(pl_pos, torch.full_like(pl_pos, pl))):
                raise ValueError("all sharing segments must use the same prefix_len")
            if not (int(starts[0]) == 0 and int(ends[0]) == pl and int(pls[0]) == 0):
                raise ValueError(
                    "the shared prefix [0, prefix_len) must be the root segment "
                    "[0, prefix_len, 0) listed first"
                )
            if bool((starts[pls == pl] < pl).any()):
                raise ValueError("sharing branch segments must start at or after the shared prefix")
    return seg, pos


def build_visibility(segments, positions, *, window=None) -> torch.Tensor:
    """Dense ``(T, T)`` boolean visibility mask (oracle/test helper only).

    ``vis[q, k]`` is True iff key ``k`` lies on query ``q``'s root-to-branch
    path (same segment, or inside the shared prefix of ``q``'s segment) and the
    logical causal/window condition on ``positions`` holds.
    """
    pos = _as_int_tensor(positions, "positions")
    if pos.dim() != 1:
        raise ValueError(f"positions must have shape (T,), got {tuple(pos.shape)}")
    T = int(pos.shape[0])
    seg, pos = _validate_layout(segments, pos, T, window)
    seg_of = torch.zeros(T, dtype=torch.long)
    for s in range(seg.shape[0]):
        a, b = int(seg[s, 0]), int(seg[s, 1])
        if b > a:
            seg_of[a:b] = s
    pl_of_seg = seg[:, 2]
    idx = torch.arange(T)
    same_path = (seg_of.unsqueeze(0) == seg_of.unsqueeze(1)) | (
        idx.unsqueeze(0) < pl_of_seg[seg_of].unsqueeze(1)
    )
    causal = pos.unsqueeze(0) <= pos.unsqueeze(1)  # pos_k <= pos_q
    if window is not None:
        causal = causal & ((pos.unsqueeze(1) - pos.unsqueeze(0)) < window)
    return same_path & causal


def shared_prefix_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    segments,
    positions,
    scale=None,
    softcap=None,
    window=None,
) -> torch.Tensor:
    """Shared-prefix causal attention oracle; see module docstring (C5)."""
    for name, t in (("q", q), ("k", k), ("v", v)):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
        if t.dim() != 3:
            raise ValueError(
                f"{name} must be 3D (T, H, D) on the single contiguous T axis "
                f"(no batch dim), got shape {tuple(t.shape)}"
            )
        if not t.is_floating_point():
            raise TypeError(f"{name} must have a floating dtype, got {t.dtype}")
    T, Hq, D = q.shape
    if k.shape[0] != T or v.shape[0] != T:
        raise ValueError(f"q/k/v must share the same T, got {q.shape[0]}, {k.shape[0]}, {v.shape[0]}")
    if k.shape[2] != D or v.shape[2] != D:
        raise ValueError(f"head dim mismatch: q D={D}, k D={k.shape[2]}, v D={v.shape[2]}")
    Hkv = k.shape[1]
    if v.shape[1] != Hkv:
        raise ValueError(f"k and v must have the same head count, got {Hkv} and {v.shape[1]}")
    if Hkv < 1 or Hq % Hkv != 0:
        raise ValueError(f"GQA head mapping requires Hq % Hkv == 0, got Hq={Hq}, Hkv={Hkv}")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(f"q/k/v dtypes must match, got {q.dtype}, {k.dtype}, {v.dtype}")
    if q.device != k.device or q.device != v.device:
        raise ValueError(f"q/k/v must be on the same device, got {q.device}, {k.device}, {v.device}")

    if scale is None:
        scale = 1.0 / math.sqrt(D)
    elif isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale must be a positive finite number, got {scale!r}")
    else:
        scale = float(scale)
    if softcap is not None:
        if (
            isinstance(softcap, bool)
            or not isinstance(softcap, (int, float))
            or not math.isfinite(softcap)
            or softcap <= 0
        ):
            raise ValueError(f"softcap must be a positive finite number, got {softcap!r}")
        softcap = float(softcap)
    if window is not None and (isinstance(window, bool) or not isinstance(window, int) or window < 1):
        raise ValueError(f"window must be None or a positive int, got {window!r}")

    if T == 0:
        return q.clone()

    vis = build_visibility(segments, positions, window=window).to(q.device)
    if q.device.type == "cpu" and q.dtype == torch.bfloat16 and softcap is None:
        # Match native CPU BF16 SDPA arithmetic, including its fused accumulation.
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0), attn_mask=vis, scale=scale,
            enable_gqa=Hq != Hkv,
        )
        return out.squeeze(0).transpose(0, 1)

    g = Hq // Hkv
    out = torch.empty_like(q)
    for h in range(Hq):
        kv = h // g  # GQA head mapping
        scores = torch.matmul(q[:, h, :], k[:, kv, :].transpose(0, 1)) * scale  # (T, T)
        if softcap is not None:
            scores = softcap * torch.tanh(scores / softcap)  # softcap before softmax
        scores = scores.masked_fill(~vis, float("-inf"))
        probs = torch.softmax(scores.to(torch.float32), dim=-1)
        out[:, h, :] = (probs @ v[:, kv, :].to(torch.float32)).to(q.dtype)
    return out


# --------------------------------------------------------------------------- #
# I1 — attention backend dispatch (TODO §11 I1)                              #
#                                                                          #
# ``get_attention_backend(name, ...)`` resolves the public ``attention_backend``#
# selector of the evaluator to an op factory with the C5 signature.  Supported:#
#   "torch"     -> the L1 oracle above (stateless, device-portable)            #
#   "native"    -> None (the model's own native attention; no override)       #
#   "metal"     -> the reviewed K4a native Metal op (kernels/shared_prefix_attn/#
#                  metal/), MPS only, consuming the original contiguous unique#
#                  Q/K/V of the C5 contract.                                 #
#   "fa4-mask"  -> the merged K1 mask-only FA4 arm                              #
#                  (kernels/shared_prefix_attn/fa4/branch_mask.py), CUDA/SM90  #
#                  only, original contiguous Q/K/V + compact C3/C5 metadata.  #
#   "fa4-sparse"-> the merged K2b sparse FA4 arm                               #
#                  (kernels/shared_prefix_attn/fa4/sparse_attn.py), same       #
#                  contract plus the K2a block-sparse tile metadata.          #
# Unknown names are rejected.  Unsupported hardware/config is rejected with   #
# :class:`UnsupportedBackendError` (chained to the original error); there is  #
# no silent fallback — the actual used backend is recorded in the result.     #
# --------------------------------------------------------------------------- #


class UnsupportedBackendError(RuntimeError):
    """A requested attention backend cannot be loaded or is unsupported on
    this hardware/config.  The original load/exec error is chained as
    ``__cause__`` (strict mode surfaces it); no silent fallback happens."""


ATTENTION_BACKENDS = ("torch", "native", "metal", "fa4-mask", "fa4-sparse")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_METAL_DEV_BINDING = _REPO_ROOT / "kernels" / "shared_prefix_attn" / "metal" / "metal_attn.py"

_METAL_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_METAL_MAX_HEAD_DIM = 256  # matches MAX_HEAD_DIM in the K4a shader

_DEV_BINDING_CACHE: dict = {}  # (path, mtime) -> imported K4a dev binding module


def _ordinary_segments(B: int, T: int) -> torch.Tensor:
    """Default C5 metadata for an ordinary (B, T) batch: isolated rows, no prefix."""
    return torch.tensor([[i * T, (i + 1) * T, 0] for i in range(B)], dtype=torch.int32)


def _ordinary_positions(B: int, T: int) -> torch.Tensor:
    return torch.arange(T, dtype=torch.int64).repeat(B)


class _StatelessBackend:
    """torch oracle / native: no per-batch state, no device metadata."""

    def __init__(self, name: str, impl: str):
        self.name = name
        self.impl = impl

    def op_for_batch(self, **_kw):
        # resolved at call time so tests can monkeypatch the module-level oracle
        return shared_prefix_attn if self.name == "torch" else None

    def stats(self) -> dict:
        return {
            "backend": self.name, "impl": self.impl,
            "kernel_imported": False, "kernel_executed": False, "kernel_calls": 0,
            "last_dispatch": None, "python_calls": 0,
            "metadata_transfers": 0, "batches": 0, "warmup_kernel_calls": 0,
        }


class MetalAttentionBackend:
    """Native Metal shared-prefix attention backend (K4a op, contract C5).

    Loading order:

    1. env ``CORE_EVAL_LOCAL_KERNELS=<path>`` -> official ``kernels`` loader
       ``get_local_kernel`` on a locally BUILT kernel-builder artifact (K5;
       the AOT ``.metallib`` torch extension).  Used for tests before
       publication, per the K5 contract.
    2. otherwise the in-repo K4a dev binding
       ``kernels/shared_prefix_attn/metal/metal_attn.py`` (importlib), which
       needs ``CORE_EVAL_METAL_DEV_JIT=1``/``allow_jit=True``
       (``torch.mps.compile_shader``) or ``CORE_EVAL_METAL_METALLIB=<path>``
       (``torch.mps.load_metallib``).  This is the dev/qualification loop only;
       without configuration the binding's own load error is surfaced chained
       in :class:`UnsupportedBackendError`.

    The op factory :meth:`op_for_batch` is called ONCE per batch: it validates
    the compact C5 metadata on the host once and transfers ``segments``/
    ``positions`` to the MPS device exactly once per batch; the returned C5 op
    reuses those device tensors for every layer of the batch (no repeated
    per-layer transfer/allocation/probe in the integration layer). Each backend
    instance counts its own successful dispatches.
    """

    name = "metal"

    def __init__(self, *, device=None, allow_jit=None, dtype=None):
        dev = torch.device(device) if device is not None else torch.device("mps")
        mps_ok = bool(torch.backends.mps.is_available())
        if dev.type != "mps" or not mps_ok:
            raise UnsupportedBackendError(
                f"attention_backend='metal' requires an MPS device, "
                f"got device={dev}, mps_available={mps_ok}; use 'torch' (portable "
                "oracle) or 'native' on this hardware — no fallback is performed silently"
            )
        self.device = dev
        self.dtype = dtype
        if dtype is not None and dtype not in _METAL_DTYPES:
            raise UnsupportedBackendError(
                f"attention_backend='metal' supports compute dtypes "
                f"{[str(d) for d in _METAL_DTYPES]}, got model compute dtype {dtype}"
            )
        self.allow_jit = bool(allow_jit) if allow_jit is not None else os.environ.get(
            "CORE_EVAL_METAL_DEV_JIT", ""
        ) == "1"
        self.module, self.impl = self._load_module()
        self._stats = {
            "python_calls": 0, "metadata_transfers": 0, "batches": 0,
            "warmup_kernel_calls": 0, "successful_calls": 0,
        }
        self._warmup()  # one-time load/compile/exec probe; surfaces original errors

    # ------------------------------------------------------------------ #
    # loading                                                            #
    # ------------------------------------------------------------------ #

    def _load_module(self):
        local = os.environ.get("CORE_EVAL_LOCAL_KERNELS", "")
        if local:
            try:
                from kernels import get_local_kernel  # official HF kernels loader (K5)
            except Exception as e:
                raise UnsupportedBackendError(
                    f"CORE_EVAL_LOCAL_KERNELS={local!r} set but the official `kernels` loader "
                    f"is not importable: {e}"
                ) from e
            try:
                pkg = get_local_kernel(Path(local))
            except Exception as e:
                raise UnsupportedBackendError(
                    f"official get_local_kernel({local!r}) failed to load the built Metal "
                    f"artifact (K5 AOT build pending?): {e}"
                ) from e
            return pkg, "kernels-local-artifact"
        if not _METAL_DEV_BINDING.is_file():
            raise UnsupportedBackendError(
                f"the K4a dev binding {_METAL_DEV_BINDING} is not present in this checkout; "
                "set CORE_EVAL_LOCAL_KERNELS to a locally built kernel-builder artifact"
            )
        import importlib.util

        # cache the dev-binding module per (path, mtime) so the compiled shader
        # library is loaded once per process, not once per backend instance
        key = (str(_METAL_DEV_BINDING), _METAL_DEV_BINDING.stat().st_mtime_ns)
        if key not in _DEV_BINDING_CACHE:
            spec = importlib.util.spec_from_file_location(
                "core_eval_metal_dev_binding", _METAL_DEV_BINDING
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _DEV_BINDING_CACHE[key] = mod
        impl = "dev-binding(metallib)" if os.environ.get("CORE_EVAL_METALLIB", "") else "dev-binding(jit)"
        return _DEV_BINDING_CACHE[key], impl

    def _warmup(self):
        """One tiny dispatch at load: separates load/compile errors from
        per-batch exec errors and proves the kernel actually executes."""
        dt = self.dtype if self.dtype in _METAL_DTYPES else torch.float32
        q = torch.zeros(2, 1, 8, dtype=dt, device=self.device)
        k = torch.zeros(2, 1, 8, dtype=dt, device=self.device)
        v = torch.zeros(2, 1, 8, dtype=dt, device=self.device)
        seg = torch.tensor([[0, 2, 0]], dtype=torch.int32)
        pos = torch.tensor([0, 1], dtype=torch.int32)
        try:
            kwargs = {} if self.impl == "kernels-local-artifact" else {"allow_jit": self.allow_jit}
            if self.impl == "kernels-local-artifact":
                seg, pos = seg.to(self.device), pos.to(self.device)
            self.module.shared_prefix_attn(
                q, k, v, segments=seg, positions=pos, **kwargs
            )
        except Exception as e:
            raise UnsupportedBackendError(
                f"metal backend load/exec probe failed (impl={self.impl}, "
                f"allow_jit={self.allow_jit}): {type(e).__name__}: {e}"
            ) from e
        self._stats["warmup_kernel_calls"] = 1
        self._stats["successful_calls"] = 1

    # ------------------------------------------------------------------ #
    # per-batch op factory                                               #
    # ------------------------------------------------------------------ #

    def op_for_batch(self, *, segments, positions, n_rows: int, row_width: int, device=None):
        """Build the C5 op for ONE batch: validate + transfer the compact
        metadata to the MPS device exactly once; the returned op reuses it
        for every layer of this batch.

        ``n_rows``/``row_width`` describe the NATIVE batch shape (B, W) the
        adapter flattens to the single C5 axis of length ``n_rows * row_width``
        (packed: n_rows=1, row_width=physical width).  ``segments``/``positions``
        are the batch metadata (flat positions of length n_rows*row_width);
        ``None`` means the ordinary per-row default.
        """
        dev = torch.device(device) if device is not None else self.device
        T = n_rows * row_width  # the single contiguous C5 axis the op will see
        if segments is None:
            segments = _ordinary_segments(n_rows, row_width)
        if positions is None:
            positions = _ordinary_positions(n_rows, row_width)
        seg_cpu, pos_cpu = _validate_layout(segments, positions, T, None)  # host-side, once
        seg_dev = seg_cpu.to(device=dev, dtype=torch.int32).contiguous()
        pos_dev = pos_cpu.to(device=dev, dtype=torch.int32).contiguous()
        self._stats["metadata_transfers"] += 1
        self._stats["batches"] += 1

        kwargs = {} if self.impl == "kernels-local-artifact" else {"allow_jit": self.allow_jit}

        def op(q, k, v, *, segments, positions, scale, softcap=None, window=None):
            self._stats["python_calls"] += 1
            # cheap host-side consistency check (the adapter hands the same
            # batch metadata to every layer; device-side compare would sync)
            if segments is not None:
                s = torch.as_tensor(segments)
                if s.device.type == "cpu" and not torch.equal(s.to(torch.long), seg_cpu):
                    raise ValueError(
                        "metal op: segments differ from the metadata this op was built for"
                    )
            if positions is not None:
                p = torch.as_tensor(positions)
                if p.device.type == "cpu" and not torch.equal(p.reshape(-1).to(torch.long), pos_cpu):
                    raise ValueError(
                        "metal op: positions differ from the metadata this op was built for"
                    )
            # dynamic attribute lookup: the reviewed K4a binding, actual dispatch
            result = self.module.shared_prefix_attn(
                q, k, v,
                segments=seg_dev, positions=pos_dev,
                scale=scale, softcap=softcap, window=window,
                **kwargs,
            )
            self._stats["successful_calls"] += 1
            return result

        return op

    def stats(self) -> dict:
        # Counts include this backend's single probe and its successful batch calls.
        last_dispatch = ({"kernel": "metal-aot"} if self.impl == "kernels-local-artifact"
                         else self.module.kernel_stats()["last_dispatch"])
        out = {
            "backend": "metal",
            "impl": self.impl,
            "kernel_imported": True,
            "kernel_executed": self._stats["successful_calls"] > 0,
            "kernel_calls": self._stats["successful_calls"],
            "last_dispatch": last_dispatch,
            "python_calls": self._stats["python_calls"],
            "metadata_transfers": self._stats["metadata_transfers"],
            "batches": self._stats["batches"],
            "warmup_kernel_calls": self._stats["warmup_kernel_calls"],
            "allow_jit": self.allow_jit,
        }
        return out


# --------------------------------------------------------------------------- #
# I1 follow-up — FA4 backend names (the B1 runner arms "packed-fa4-mask" /    #
# "packed-fa4-sparse", TODO §11 I1 + B1): the merged K1/K2b FA4 glue under     #
# kernels/shared_prefix_attn/fa4/, CUDA/SM90 only, wired into the same        #
# dispatch.  Loading follows the K5 contract ONLY — no runtime compile, no   #
# hand-copied .so, no fallback that claims fa4 when unavailable.             #
# --------------------------------------------------------------------------- #

_FA4_GLUE_DIR = _REPO_ROOT / "kernels" / "shared_prefix_attn" / "fa4"
_FA4_DTYPES = (torch.bfloat16, torch.float16)  # matches _FA4_DTYPES in the K1 glue
_FA4_ENTRY_NAMES = {
    "fa4-mask": "shared_prefix_attn_fa4",           # K1 mask-only arm (branch_mask.py)
    "fa4-sparse": "shared_prefix_attn_fa4_sparse",  # K2b sparse arm (sparse_attn.py)
}
_FA4_GLUE_CACHE: dict = {}  # (dir, mtimes) -> (branch_mask module, sparse_attn module)


def _fa4_device_gate(dev: torch.device) -> None:
    """Original device error for the FA4 arms, chained into
    :class:`UnsupportedBackendError` by :class:`FA4AttentionBackend`.

    Mirrors the K1/K2b glue device gate (``branch_mask._require_sm90_cuda``):
    CUDA only, SM90 (Hopper) target per the pinned K0-FA4 evidence; no CUDA
    execution is performed on CPU-only or MPS hosts.
    """
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            f"FA4 path requires a CUDA device (SM90/Hopper target per K0-FA4); got {dev} "
            f"(torch.cuda.is_available()={torch.cuda.is_available()}). No CUDA execution is "
            "performed on CPU-only or MPS hosts."
        )
    cc = torch.cuda.get_device_capability(dev)
    if cc[0] != 9:
        raise RuntimeError(
            f"FA4 arms target SM90 (Hopper) per the pinned K0-FA4 evidence; got compute "
            f"capability {cc[0]}.{cc[1]} on {dev}. Nothing Blackwell-specific (SM100+) is "
            "used or claimed."
        )


def _import_fa4_glue():
    """Import the in-repo K1/K2b FA4 python glue (``kernels/shared_prefix_attn/fa4/``).

    File-location import (like the K4a dev binding) so it works regardless of
    ``sys.path`` and of an installed HF ``kernels`` distribution shadowing the
    in-repo namespace directory.  Returns ``(branch_mask, sparse_attn)`` module
    objects, registered under their natural names in ``sys.modules`` first so
    the glue's own fallback imports (``from branch_mask import ...``) share the
    exact same module instances (class identity for ``isinstance`` checks).
    """
    import importlib.util
    import sys

    branch = _FA4_GLUE_DIR / "branch_mask.py"
    tiles = _FA4_GLUE_DIR / "sparse_tiles.py"
    sparse = _FA4_GLUE_DIR / "sparse_attn.py"
    if not (branch.is_file() and tiles.is_file() and sparse.is_file()):
        raise ImportError(
            f"the in-repo FA4 glue is incomplete under {_FA4_GLUE_DIR} "
            "(expected branch_mask.py, sparse_tiles.py, sparse_attn.py)"
        )
    key = (
        str(_FA4_GLUE_DIR),
        branch.stat().st_mtime_ns,
        tiles.stat().st_mtime_ns,
        sparse.stat().st_mtime_ns,
    )
    if key in _FA4_GLUE_CACHE:
        return _FA4_GLUE_CACHE[key]
    loaded: dict = {}
    for name, path in (("branch_mask", branch), ("sparse_tiles", tiles), ("sparse_attn", sparse)):
        existing = sys.modules.get(name)
        if existing is not None and getattr(existing, "__file__", None) == str(path):
            loaded[name] = existing
            continue
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod  # pre-register so the glue's fallback imports reuse it
        spec.loader.exec_module(mod)
        loaded[name] = mod
    out = (loaded["branch_mask"], loaded["sparse_attn"])
    _FA4_GLUE_CACHE[key] = out
    return out


def _fa4_resolve_on_artifact(pkg, entry_name: str):
    """Resolve the merged fa4 glue entry point + metadata helpers on a BUILT
    kernel-builder artifact (K5: the noarch fa4 project wraps ``fa4/``).

    Returns ``(entry, entry_path, helpers)``; raises ``AttributeError`` when the
    artifact does not export the expected entry callable.
    """
    sub = "branch_mask" if entry_name == "shared_prefix_attn_fa4" else "sparse_attn"
    entry_paths = [(entry_name,), ("fa4", entry_name), ("fa4", sub, entry_name)]
    build_paths = [("build_metadata",), ("fa4", "build_metadata"), ("fa4", "branch_mask", "build_metadata")]
    sparse_paths = [
        ("get_sparse_metadata",),
        ("fa4", "get_sparse_metadata"),
        ("fa4", "sparse_attn", "get_sparse_metadata"),
    ]

    def resolve(paths):
        for path in paths:
            cur = pkg
            try:
                for attr in path:
                    cur = getattr(cur, attr)
            except AttributeError:
                continue
            if callable(cur):
                return cur, ".".join(path)
        return None, None

    entry, entry_path = resolve(entry_paths)
    if entry is None or not callable(entry):
        raise AttributeError(
            f"the artifact does not export the merged fa4 glue entry {entry_name!r} "
            f"(tried: {['.'.join(p) for p in entry_paths]})"
        )
    build_md, _ = resolve(build_paths)
    get_sparse, _ = resolve(sparse_paths)
    helpers = {}
    if callable(build_md):
        helpers["build_metadata"] = build_md
    if callable(get_sparse):
        helpers["get_sparse_metadata"] = get_sparse
    return entry, entry_path, helpers


class FA4AttentionBackend:
    """Native FA4 (CuTe DSL, SM90) shared-prefix attention backends (K1/K2b arms).

    ``name`` is ``"fa4-mask"`` (K1 mask-only arm,
    ``kernels/shared_prefix_attn/fa4/branch_mask.py::shared_prefix_attn_fa4`` —
    the pinned ``flash_attn_func`` still executes masked tiles) or
    ``"fa4-sparse"`` (K2b sparse arm,
    ``kernels/shared_prefix_attn/fa4/sparse_attn.py::shared_prefix_attn_fa4_sparse``
    — additionally passes the K2a block-sparse tile metadata so fully masked
    tiles are skipped).  Both consume the ORIGINAL contiguous unique
    ``(T, H, D)`` Q/K/V plus the compact C3/C5 ``segments``/``positions``
    metadata, exactly like the K4a metal op.

    Loading follows the K5 contract ONLY — no runtime compile, no hand-copied
    ``.so``, no fallback that claims fa4 when unavailable:

    1. env ``CORE_EVAL_LOCAL_KERNELS=<path>`` -> official
       ``kernels.get_local_kernel`` on a locally BUILT noarch artifact wrapping
       the merged ``fa4/`` glue; the artifact must export the entry callable
       (resolved by :func:`_fa4_resolve_on_artifact`).
    2. otherwise the in-repo fa4 python glue (:func:`_import_fa4_glue`), which
       additionally requires the pinned FA4 DSL to be importable
       (``branch_mask.fa4_available()`` — the pinned
       ``flash_attn.cute.interface.flash_attn_func``); without it the original
       import error is chained.

    A non-CUDA device (or non-SM90 GPU, or a missing artifact/DSL) raises
    :class:`UnsupportedBackendError` with the original error chained — strict,
    exactly like the metal arm off-MPS: ``attention_backend="fa4-mask"`` on
    CPU/MPS surfaces the original error and is never silently replaced.

    Unlike the metal arm there is NO load-time exec probe: the pinned FA4 CuTe
    DSL is JIT-compiled on first dispatch (K0-FA4 record — disclosed and timed
    separately per K5), so load-time gates are device/dtype/import only and
    ``stats()`` reports actual dispatch counts (``kernel_executed`` flips only
    when a real op call returned).

    :meth:`op_for_batch` mirrors :class:`MetalAttentionBackend`: the compact C5
    metadata is validated on the host and built/uploaded to the device ONCE per
    batch (mask aux tensors; for the sparse arm the K2a tile metadata once per
    ``(head_dim, window)``); the returned C5 op reuses them for every layer of
    the batch and passes per-layer ``scale``/``softcap``/``window`` through
    natively to the pinned FA4 entry point.
    """

    def __init__(self, name: str, *, device=None, dtype=None):
        if name not in _FA4_ENTRY_NAMES:
            raise ValueError(
                f"unknown FA4 attention backend {name!r}; expected one of {list(_FA4_ENTRY_NAMES)}"
            )
        self.name = name
        self._entry_name = _FA4_ENTRY_NAMES[name]
        dev = torch.device(device) if device is not None else torch.device("cuda")
        try:
            _fa4_device_gate(dev)
        except RuntimeError as e:
            raise UnsupportedBackendError(
                f"attention_backend={name!r} requires a CUDA SM90 (Hopper) device for the "
                f"pinned FA4 op, got device={dev}: {e} Use 'torch' (portable oracle) or "
                "'native' on this hardware — no fallback is performed silently"
            ) from e
        self.device = dev
        if dtype is not None and dtype not in _FA4_DTYPES:
            raise UnsupportedBackendError(
                f"attention_backend={name!r} supports compute dtypes "
                f"{[str(d) for d in _FA4_DTYPES]} (FA4 CuTe bf16/fp16), got model compute "
                f"dtype {dtype}"
            )
        self.dtype = dtype
        self._entry, self.impl, self._helpers = self._load_module()
        self._stats = {
            "python_calls": 0, "metadata_transfers": 0, "batches": 0,
            "kernel_calls": 0, "kernel_executed": False, "last_dispatch": None,
        }

    # ------------------------------------------------------------------ #
    # loading                                                            #
    # ------------------------------------------------------------------ #

    def _load_module(self):
        local = os.environ.get("CORE_EVAL_LOCAL_KERNELS", "")
        if local:
            try:
                from kernels import get_local_kernel  # official HF kernels loader (K5)
            except Exception as e:
                raise UnsupportedBackendError(
                    f"CORE_EVAL_LOCAL_KERNELS={local!r} set but the official `kernels` loader "
                    f"is not importable: {e}"
                ) from e
            try:
                pkg = get_local_kernel(Path(local))
            except Exception as e:
                raise UnsupportedBackendError(
                    f"CORE_EVAL_LOCAL_KERNELS={local!r}: official get_local_kernel({local!r}) "
                    f"failed to load the built FA4 noarch artifact (K5 build pending?): {e}"
                ) from e
            try:
                entry, entry_path, helpers = _fa4_resolve_on_artifact(pkg, self._entry_name)
            except AttributeError as e:
                raise UnsupportedBackendError(
                    f"the built artifact {local!r} loaded but does not export the merged fa4 "
                    f"glue entry for attention_backend={self.name!r}: {e}"
                ) from e
            return entry, f"kernels-local-artifact({entry_path})", helpers
        try:
            branch_mask, sparse_attn = _import_fa4_glue()
        except Exception as e:
            raise UnsupportedBackendError(
                f"no CORE_EVAL_LOCAL_KERNELS artifact set and the in-repo FA4 glue "
                f"{_FA4_GLUE_DIR} is not importable: {type(e).__name__}: {e}"
            ) from e
        if not branch_mask.fa4_available():
            try:
                branch_mask._load_fa4_flash_attn_func()  # raises with the original import error
            except Exception as e:
                raise UnsupportedBackendError(
                    f"the in-repo FA4 glue is importable but the pinned FA4 DSL is not "
                    f"available in this environment (flash_attn.cute.interface."
                    f"flash_attn_func; kernels-community @ {branch_mask.KERNELS_COMMUNITY_PIN}, "
                    f"Dao-AILab/flash-attention @ {branch_mask.DAO_FLASH_ATTENTION_PIN}, "
                    f"version {branch_mask.FA4_VERSION}, Hub rev {branch_mask.FA4_HUB_REV}): {e}"
                ) from e
        if self.name == "fa4-mask":
            module, impl = branch_mask, "in-repo-fa4-glue(branch_mask)"
            helpers = {"build_metadata": branch_mask.build_metadata}
        else:
            module, impl = sparse_attn, "in-repo-fa4-glue(sparse_attn)"
            helpers = {
                "build_metadata": branch_mask.build_metadata,
                "get_sparse_metadata": getattr(sparse_attn, "get_sparse_metadata", None),
            }
        helpers = {k: v for k, v in helpers.items() if callable(v)}
        return getattr(module, self._entry_name), impl, helpers

    # ------------------------------------------------------------------ #
    # per-batch op factory                                               #
    # ------------------------------------------------------------------ #

    def op_for_batch(self, *, segments, positions, n_rows: int, row_width: int, device=None):
        """Build the C5 op for ONE batch (same contract as the metal backend).

        ``n_rows``/``row_width`` describe the NATIVE batch shape (B, W) the
        adapter flattens to the single C5 axis of length ``n_rows * row_width``
        (packed: n_rows=1, row_width=physical width).  ``segments``/``positions``
        are the batch metadata (flat positions of length n_rows*row_width);
        ``None`` means the ordinary per-row default.  The compact metadata is
        validated on the host once and the FA4 device metadata (mask aux
        tensors; for the sparse arm also the K2a tile metadata per
        ``(head_dim, window)``) is built/uploaded exactly once per batch; the
        returned op reuses them for every layer of this batch.
        """
        dev = torch.device(device) if device is not None else self.device
        T = n_rows * row_width  # the single contiguous C5 axis the op will see
        if segments is None:
            segments = _ordinary_segments(n_rows, row_width)
        if positions is None:
            positions = _ordinary_positions(n_rows, row_width)
        seg_cpu, pos_cpu = _validate_layout(segments, positions, T, None)  # host-side, once
        build_metadata = self._helpers.get("build_metadata")
        mask_md = build_metadata(seg_cpu, pos_cpu, device=dev) if build_metadata is not None else None
        self._stats["metadata_transfers"] += 1
        self._stats["batches"] += 1
        sparse_cache: dict = {}  # (head_dim, window) -> device sparse tile metadata, per batch

        def op(q, k, v, *, segments, positions, scale, softcap=None, window=None):
            self._stats["python_calls"] += 1
            # cheap host-side consistency check (the adapter hands the same
            # batch metadata to every layer; device-side compare would sync)
            if segments is not None:
                s = torch.as_tensor(segments)
                if s.device.type == "cpu" and not torch.equal(s.to(torch.long), seg_cpu):
                    raise ValueError(
                        "fa4 op: segments differ from the metadata this op was built for"
                    )
            if positions is not None:
                p = torch.as_tensor(positions)
                if p.device.type == "cpu" and not torch.equal(p.reshape(-1).to(torch.long), pos_cpu):
                    raise ValueError(
                        "fa4 op: positions differ from the metadata this op was built for"
                    )
            kwargs = {}
            if mask_md is not None:
                kwargs["mask_metadata" if self.name == "fa4-sparse" else "metadata"] = mask_md
            if self.name == "fa4-sparse":
                get_sparse = self._helpers.get("get_sparse_metadata")
                if get_sparse is not None:
                    D = int(q.shape[-1])
                    key = (D, window)
                    if key not in sparse_cache:
                        sparse_cache[key] = get_sparse(
                            seg_cpu, pos_cpu, head_dim=D, window=window
                        ).to(dev)
                    kwargs["sparse_metadata"] = sparse_cache[key]
            # Invoke the callable selected during loading.
            out = self._entry(
                q, k, v,
                segments=seg_cpu, positions=pos_cpu,
                scale=scale, softcap=softcap, window=window,
                **kwargs,
            )
            T_, Hq, D = q.shape
            self._stats["kernel_calls"] += 1
            self._stats["kernel_executed"] = True
            self._stats["last_dispatch"] = {
                "T": int(T_), "Hq": int(Hq), "Hkv": int(k.shape[1]), "D": int(D),
                "device": str(q.device), "dtype": str(q.dtype),
                "scale": scale, "softcap": softcap, "window": window,
                "variant": "mask" if self.name == "fa4-mask" else "sparse",
            }
            return out

        return op

    def stats(self) -> dict:
        return {
            "backend": self.name,
            "impl": self.impl,
            "kernel_imported": True,  # module + pinned entry resolved at load (see docstring)
            "kernel_executed": self._stats["kernel_executed"],
            "kernel_calls": self._stats["kernel_calls"],
            "last_dispatch": self._stats["last_dispatch"],
            "python_calls": self._stats["python_calls"],
            "metadata_transfers": self._stats["metadata_transfers"],
            "batches": self._stats["batches"],
            "warmup_kernel_calls": 0,  # no load-time exec probe: the FA4 DSL JITs on first dispatch (K5-disclosed)
            "fa4_variant": "mask" if self.name == "fa4-mask" else "sparse",
            "fa4_entry": self._entry_name,
            "dsl_jit_note": (
                "pinned flash-attn4 CuTe DSL JIT-compiles on first dispatch; disclosed and "
                "timed separately from warm execution per K5"
            ),
        }


def get_attention_backend(name, *, device=None, allow_metal_jit=None, dtype=None):
    """Resolve an ``attention_backend`` name to an op factory (I1 dispatch).

    ``"torch"`` -> L1 oracle op; ``"native"`` -> ``None`` op (model's own
    attention); ``"metal"`` -> :class:`MetalAttentionBackend` (MPS only);
    ``"fa4-mask"`` / ``"fa4-sparse"`` -> :class:`FA4AttentionBackend` (CUDA/SM90
    only, K5 artifact or in-repo fa4 glue).  Unknown names raise ``ValueError``;
    unsupported hardware/config raises :class:`UnsupportedBackendError` with the
    original error chained.
    """
    if name == "torch":
        return _StatelessBackend("torch", "torch-oracle")
    if name == "native":
        return _StatelessBackend("native", "model-native-attention")
    if name == "metal":
        return MetalAttentionBackend(device=device, allow_jit=allow_metal_jit, dtype=dtype)
    if name in _FA4_ENTRY_NAMES:
        return FA4AttentionBackend(name, device=device, dtype=dtype)
    raise ValueError(
        f"unknown attention_backend {name!r}; supported: {list(ATTENTION_BACKENDS)}"
    )
