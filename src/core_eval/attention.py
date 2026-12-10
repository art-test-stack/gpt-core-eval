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
#   "torch"  -> the L1 oracle above (stateless, device-portable)               #
#   "native" -> None (the model's own native attention; no override)          #
#   "metal"  -> the reviewed K4a native Metal op (kernels/shared_prefix_attn/  #
#               metal/), MPS only, consuming the original contiguous unique   #
#               Q/K/V of the C5 contract.                                    #
# Unknown names are rejected.  Unsupported hardware/config is rejected with   #
# :class:`UnsupportedBackendError` (chained to the original error); there is  #
# no silent fallback — the actual used backend is recorded in the result.     #
# --------------------------------------------------------------------------- #


class UnsupportedBackendError(RuntimeError):
    """A requested attention backend cannot be loaded or is unsupported on
    this hardware/config.  The original load/exec error is chained as
    ``__cause__`` (strict mode surfaces it); no silent fallback happens."""


ATTENTION_BACKENDS = ("torch", "native", "metal")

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
    per-layer transfer/allocation/probe in the integration layer).  The actual
    kernel dispatch is counted by the K4a binding's ``kernel_stats()``.
    """

    name = "metal"

    def __init__(self, *, device=None, allow_jit=None, dtype=None):
        dev = torch.device(device) if device is not None else torch.device("mps")
        mps_ok = bool(torch.backends.mps.is_available()) and hasattr(torch.mps, "compile_shader")
        if dev.type != "mps" or not mps_ok:
            raise UnsupportedBackendError(
                f"attention_backend='metal' requires an MPS device with the Metal shader "
                f"toolchain, got device={dev}, mps_available={mps_ok}; use 'torch' (portable "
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
            "warmup_kernel_calls": 0,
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
                pkg = get_local_kernel(local)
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
            self.module.shared_prefix_attn(
                q, k, v, segments=seg, positions=pos, allow_jit=self.allow_jit
            )
        except Exception as e:
            raise UnsupportedBackendError(
                f"metal backend load/exec probe failed (impl={self.impl}, "
                f"allow_jit={self.allow_jit}): {type(e).__name__}: {e}"
            ) from e
        self._stats["warmup_kernel_calls"] = int(self.module.kernel_stats()["kernel_calls"])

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
            return self.module.shared_prefix_attn(
                q, k, v,
                segments=seg_dev, positions=pos_dev,
                scale=scale, softcap=softcap, window=window,
                allow_jit=self.allow_jit,
            )

        return op

    def stats(self) -> dict:
        ks = self.module.kernel_stats()
        out = {
            "backend": "metal",
            "impl": self.impl,
            "kernel_imported": True,
            "kernel_executed": int(ks["kernel_calls"]) > 0,
            "kernel_calls": ks["kernel_calls"],
            "last_dispatch": ks["last_dispatch"],
            "python_calls": self._stats["python_calls"],
            "metadata_transfers": self._stats["metadata_transfers"],
            "batches": self._stats["batches"],
            "warmup_kernel_calls": self._stats["warmup_kernel_calls"],
            "allow_jit": self.allow_jit,
        }
        return out


def get_attention_backend(name, *, device=None, allow_metal_jit=None, dtype=None):
    """Resolve an ``attention_backend`` name to an op factory (I1 dispatch).

    ``"torch"`` -> L1 oracle op; ``"native"`` -> ``None`` op (model's own
    attention); ``"metal"`` -> :class:`MetalAttentionBackend` (MPS only).
    Unknown names raise ``ValueError``; unsupported hardware/config raises
    :class:`UnsupportedBackendError` with the original error chained.
    """
    if name == "torch":
        return _StatelessBackend("torch", "torch-oracle")
    if name == "native":
        return _StatelessBackend("native", "model-native-attention")
    if name == "metal":
        return MetalAttentionBackend(device=device, allow_jit=allow_metal_jit, dtype=dtype)
    raise ValueError(
        f"unknown attention_backend {name!r}; supported: {list(ATTENTION_BACKENDS)}"
    )
