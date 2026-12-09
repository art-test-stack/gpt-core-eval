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
