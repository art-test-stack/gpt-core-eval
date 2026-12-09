"""Python host binding for the candidate-only CUDA output projection (S2a).

Implements the tensor-only rank-only candidate operation of TODO §10 S2a on
top of the CUDA kernel in ``candidate_scores.cu`` (kernel-builder compiled
backend source; K5 owns build.toml/flake/lockfiles/registration):

* :func:`build_candidate_pairs` maps a batch of questions with *variable*
  choice counts to flat ``(state, target)`` pairs over unique hidden rows,
  using ``torch.repeat_interleave`` with the repeat counts given as a tensor.
* :func:`plan_candidate_scores` validates the C4/C6 head contract and returns
  a metadata-only :class:`CandidateBatchPlan` — no data reads, hence no device
  sync — recording the candidate-dot FLOPs and row count for later benchmarks
  and ``n_lse == 0`` (rank-only mode never computes a full-vocab LSE).
* :func:`candidate_scores` dispatches **one** kernel launch for the whole
  batch (no per-option launch/sync; a single int32 bounds-error flag is
  checked once per call) and returns the per-pair candidate logits in the
  output (loss) dtype plus the plan.

Semantics match the S1 reference (``core_eval.scoring``, contract C6): only
candidate weight rows ``target < valid_vocab`` are read — padded rows
``[valid_vocab, V_pad)`` are never projected — compute happens in
``compute_dtype`` (dot in the CUDA accumulation type, bias added in the
accumulator, single rounding, then the tanh softcap ``(x/sc).tanh()*sc`` with
per-op rounding), and the result is cast to ``output_dtype``.  The supported
mixed-dtype contract is respected explicitly: hidden/weight/bias may have
different floating dtypes and are cast to ``compute_dtype``; loss-downcast
(output precision below compute precision), quantized or non-floating inputs
are rejected, never silently cast.

Extension loading (dev/qualification loop only — the production artifact is
the K5-built kernel-builder extension):

* env ``CORE_EVAL_OUTPUT_SCORING_SO=/path/to/_output_scoring_cuda.so`` loads a
  prebuilt torch extension from an explicit path;
* otherwise the ``.cu`` source is compiled with ``torch.utils.cpp_extension``
  (requires a local nvcc; build dir under the repo's git-ignored
  ``.tmp/codex/s2a/``);
* otherwise a clear :class:`RuntimeError` is raised.

Every actual kernel dispatch is recorded in :func:`kernel_stats` so tests can
assert real invocation, not just import.
"""

from __future__ import annotations

import importlib.util
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import torch

__all__ = [
    "OutputScoringError",
    "UnsupportedBackendError",
    "CandidateBoundsError",
    "CandidateBatchPlan",
    "CandidateScores",
    "build_candidate_pairs",
    "plan_candidate_scores",
    "candidate_scores",
    "check_pair_bounds",
    "cuda_available",
    "kernel_stats",
    "reset_kernel_stats",
]

_CU_SOURCE = Path(__file__).with_name("candidate_scores.cu")
_REPO_ROOT = Path(__file__).resolve().parents[4]

#: Supported floating precisions for the head contract (mirrors C6).
_PRECISION = {torch.float64: 3, torch.float32: 2, torch.float16: 1, torch.bfloat16: 1}

_SO_ENV = "CORE_EVAL_OUTPUT_SCORING_SO"

_ext = None  # cached loaded torch extension module
_ext_key: Optional[str] = None
_stats: dict = {"kernel_calls": 0, "last_dispatch": None}


class OutputScoringError(ValueError):
    """Inputs violate the S2a candidate-projection contract."""


class UnsupportedBackendError(OutputScoringError):
    """The candidate op was routed to a backend that is not available."""


class CandidateBoundsError(OutputScoringError):
    """A (state, target) pair is out of bounds (kernel-side error flag)."""


@dataclass(frozen=True)
class CandidateBatchPlan:
    """Metadata-only plan for one batched candidate projection.

    Computed without reading tensor data (no device sync).  ``n_lse`` is
    always ``0``: the rank-only path never computes a full-vocabulary LSE.
    ``candidate_dot_flops`` is ``2 * n_pairs * hidden_dim`` (one MAC = 2
    flops per pair) and ``n_pairs`` is the candidate-dot row count, recorded
    for later benchmarks.
    """

    backend: str  # "cuda" when hidden is a CUDA tensor, else "unsupported"
    n_states: int  # U unique hidden rows
    hidden_dim: int  # d
    n_pairs: int  # E candidate-dot rows
    valid_vocab: int
    compute_dtype: torch.dtype
    output_dtype: torch.dtype
    softcap: Optional[float]
    has_bias: bool
    n_lse: int  # always 0 in rank-only mode
    n_launches: int  # 1 when E > 0 else 0 (one launch for the whole batch)
    candidate_dot_flops: int  # 2 * E * d
    ops: tuple[str, ...]  # ("candidate_dot",) — no logsumexp op


@dataclass(frozen=True)
class CandidateScores:
    """Result of one batched rank-only candidate projection.

    ``logits`` is an ``(E,)`` tensor in ``output_dtype`` on the hidden device;
    ``logits[e]`` is the (optionally softcapped) candidate logit of pair
    ``(states[e], targets[e])``.  ``plan`` carries the audit metadata.
    """

    logits: torch.Tensor
    plan: CandidateBatchPlan

    @property
    def n_lse(self) -> int:
        """Full-vocab LSE reductions executed: always 0 (rank-only)."""
        return self.plan.n_lse

    @property
    def n_rows(self) -> int:
        """Candidate-dot rows projected in this call."""
        return self.plan.n_pairs

    @property
    def candidate_dot_flops(self) -> int:
        return self.plan.candidate_dot_flops


def cuda_available() -> bool:
    """True when a real CUDA device is present on this host."""
    try:
        return bool(torch.cuda.is_available()) and torch.cuda.device_count() > 0
    except Exception:
        return False


def kernel_stats() -> dict:
    """Invocation introspection: ``kernel_calls`` counts actual dispatches."""
    return {"kernel_calls": _stats["kernel_calls"], "last_dispatch": _stats["last_dispatch"]}


def reset_kernel_stats() -> None:
    _stats["kernel_calls"] = 0
    _stats["last_dispatch"] = None


def _is_floating(t: torch.Tensor) -> bool:
    return isinstance(t, torch.Tensor) and torch.is_floating_point(t) and not getattr(t, "is_quantized", False)


def _validate_softcap(softcap) -> Optional[float]:
    if softcap is None:
        return None
    if isinstance(softcap, bool) or not isinstance(softcap, (int, float)) or not math.isfinite(float(softcap)) or float(softcap) <= 0:
        raise OutputScoringError(f"softcap must be a positive finite number or None, got {softcap!r}")
    return float(softcap)


def _resolve_dtypes(hidden, weight, compute_dtype, output_dtype):
    if compute_dtype is None:
        compute_dtype = torch.promote_types(hidden.dtype, weight.dtype)
    if compute_dtype not in _PRECISION:
        raise OutputScoringError(f"compute_dtype={compute_dtype} is not a supported floating precision")
    if output_dtype is None:
        output_dtype = torch.float32
    if output_dtype not in _PRECISION:
        raise OutputScoringError(f"output_dtype={output_dtype} is not a supported floating precision")
    if _PRECISION[output_dtype] < _PRECISION[compute_dtype]:
        raise OutputScoringError(
            f"output_dtype {output_dtype} is lower precision than compute_dtype "
            f"{compute_dtype}; loss-downcast mixed precision is not supported"
        )
    return compute_dtype, output_dtype


def build_candidate_pairs(
    state_of_question: Sequence[int] | torch.Tensor,
    choice_counts: Sequence[int] | torch.Tensor,
    targets: Sequence[int] | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map per-question variable choice counts to flat (state, target) pairs.

    ``state_of_question`` is ``(Q,)`` — the unique hidden-row index of each
    question's shared predictor state; ``choice_counts`` is ``(Q,)`` — the
    (variable) number of candidate choices of each question; ``targets`` is
    the flat ``(sum(counts),)`` concatenation of the per-question candidate
    target ids in question order.  Returns ``(states, targets)`` of shape
    ``(E,)`` with ``states = repeat_interleave(state_of_question, counts)`` —
    the repeat counts are passed as a *tensor* to ``repeat_interleave``.
    """
    soq = torch.as_tensor(state_of_question, dtype=torch.long)
    counts = torch.as_tensor(choice_counts, dtype=torch.long)  # repeat counts as a tensor
    tgt = torch.as_tensor(targets, dtype=torch.long)
    if soq.dim() != 1 or counts.dim() != 1 or soq.shape[0] != counts.shape[0]:
        raise OutputScoringError(
            f"state_of_question and choice_counts must be 1D with equal length, got "
            f"{tuple(soq.shape)} and {tuple(counts.shape)}"
        )
    if tgt.dim() != 1:
        raise OutputScoringError(f"targets must be a 1D flat tensor, got {tuple(tgt.shape)}")
    if counts.numel() > 0 and bool((counts < 0).any()):
        raise OutputScoringError(f"choice_counts must be non-negative, got {counts.tolist()}")
    if int(counts.sum()) != tgt.numel():
        raise OutputScoringError(
            f"sum(choice_counts)={int(counts.sum())} must equal len(targets)={tgt.numel()}"
        )
    states = torch.repeat_interleave(soq, counts)  # repeats given as a tensor
    return states.reshape(-1), tgt.reshape(-1)


def check_pair_bounds(
    states: torch.Tensor,
    targets: torch.Tensor,
    n_states: int,
    valid_vocab: int,
) -> None:
    """Host-side bounds check of flat pairs (used on CPU tensors / in tests;
    the CUDA path enforces the same bounds in-kernel via one error flag).

    ``states`` must be in ``[0, n_states)`` and ``targets`` in
    ``[0, valid_vocab)`` — padded rows ``[valid_vocab, V_pad)`` are rejected.
    """
    s = torch.as_tensor(states, dtype=torch.long)
    t = torch.as_tensor(targets, dtype=torch.long)
    if s.dim() != 1 or t.dim() != 1 or s.numel() != t.numel():
        raise OutputScoringError(f"states/targets must be 1D with equal numel, got {tuple(s.shape)}/{tuple(t.shape)}")
    if s.numel() > 0:
        if int(s.min()) < 0 or int(s.max()) >= n_states:
            raise CandidateBoundsError(
                f"state indices must be in [0, {n_states}), got [{int(s.min())}, {int(s.max())}]"
            )
        if int(t.min()) < 0 or int(t.max()) >= valid_vocab:
            raise CandidateBoundsError(
                f"target ids must be in [0, {valid_vocab}) (trimmed valid vocab; padded rows "
                f"are never projected), got [{int(t.min())}, {int(t.max())}]"
            )


def plan_candidate_scores(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    states: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    valid_vocab: Optional[int] = None,
    compute_dtype: Optional[torch.dtype] = None,
    output_dtype: Optional[torch.dtype] = torch.float32,
    softcap: Optional[float] = None,
) -> CandidateBatchPlan:
    """Validate the C4/C6 head contract and build the metadata-only plan.

    Performs shape/dtype/device validation without reading tensor *data*
    (bounds are enforced kernel-side on the CUDA path), so planning never
    causes a device sync.  ``backend`` is ``"cuda"`` iff ``hidden`` is a CUDA
    tensor; :func:`candidate_scores` rejects anything else.
    """
    if not isinstance(hidden, torch.Tensor) or hidden.dim() != 2 or not _is_floating(hidden):
        raise OutputScoringError(f"hidden must be a 2D floating tensor (U, d), got {type(hidden).__name__}")
    if not isinstance(weight, torch.Tensor) or weight.dim() != 2 or not _is_floating(weight):
        raise OutputScoringError(f"weight must be a 2D floating tensor (V_pad, d), got {type(weight).__name__}")
    if hidden.shape[1] != weight.shape[1]:
        raise OutputScoringError(f"hidden dim {hidden.shape[1]} != weight dim {weight.shape[1]}")
    u, d = int(hidden.shape[0]), int(hidden.shape[1])
    v_pad = int(weight.shape[0])
    if d < 1:
        raise OutputScoringError(f"head dim must be >= 1, got {d}")
    if bias is not None:
        if not isinstance(bias, torch.Tensor) or bias.dim() != 1 or bias.shape[0] != v_pad or not _is_floating(bias):
            raise OutputScoringError(f"bias must be a 1D floating tensor of length {v_pad}")
    if valid_vocab is None:
        valid_vocab = v_pad
    if isinstance(valid_vocab, bool) or not isinstance(valid_vocab, int) or not 1 <= valid_vocab <= v_pad:
        raise OutputScoringError(f"valid_vocab must be an int in [1, {v_pad}] (padded weight rows), got {valid_vocab!r}")
    compute_dtype, output_dtype = _resolve_dtypes(hidden, weight, compute_dtype, output_dtype)
    sc = _validate_softcap(softcap)
    s = torch.as_tensor(states)
    t = torch.as_tensor(targets)
    if s.dim() != 1 or t.dim() != 1 or s.numel() != t.numel():
        raise OutputScoringError(
            f"states/targets must be 1D with equal numel, got {tuple(s.shape)} and {tuple(t.shape)}"
        )
    if not (s.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
        raise OutputScoringError(f"states must be an integer tensor, got {s.dtype}")
    if not (t.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
        raise OutputScoringError(f"targets must be an integer tensor, got {t.dtype}")
    dev = hidden.device
    if weight.device != dev or (bias is not None and bias.device != dev) or s.device != dev or t.device != dev:
        raise OutputScoringError("hidden, weight, bias, states and targets must be on the same device")
    e = int(s.numel())
    return CandidateBatchPlan(
        backend="cuda" if dev.type == "cuda" else "unsupported",
        n_states=u,
        hidden_dim=d,
        n_pairs=e,
        valid_vocab=valid_vocab,
        compute_dtype=compute_dtype,
        output_dtype=output_dtype,
        softcap=sc,
        has_bias=bias is not None,
        n_lse=0,  # rank-only: no full-vocab LSE is ever computed
        n_launches=1 if e > 0 else 0,  # one launch for the whole batch
        candidate_dot_flops=2 * e * d,
        ops=("candidate_dot",),
    )


_DTYPE_NAMES = {
    torch.float32: "float32",
    torch.float64: "float64",
    torch.float16: "half",
    torch.bfloat16: "bfloat16",
}


def _dtype_name(dt: torch.dtype) -> str:
    """Portable dtype name for the C++ ABI ("float32", "float64", "half",
    "bfloat16") — avoids hardcoding at::ScalarType enum values."""
    return _DTYPE_NAMES[dt]


def _get_extension():
    """Load (and cache) the CUDA torch extension.

    ``CORE_EVAL_OUTPUT_SCORING_SO`` points at a prebuilt extension; otherwise
    the committed ``.cu`` is compiled with ``torch.utils.cpp_extension`` (dev
    loop; needs a local nvcc).  Raises a clear error when neither is possible.
    """
    global _ext, _ext_key
    so_path = os.environ.get(_SO_ENV, "")
    key = ("so", so_path) if so_path else ("build", str(_CU_SOURCE), _CU_SOURCE.stat().st_mtime_ns)
    if _ext is not None and _ext_key == key:
        return _ext
    if so_path:
        spec = importlib.util.spec_from_file_location("core_eval_output_scoring_cuda", so_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load CUDA extension from {_SO_ENV}={so_path!r}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _ext, _ext_key = mod, key
        return _ext
    try:
        from torch.utils.cpp_extension import load
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"torch.utils.cpp_extension unavailable: {exc}") from exc
    build_dir = _REPO_ROOT / ".tmp" / "codex" / "s2a" / "torch_extensions"
    try:
        build_dir.mkdir(parents=True, exist_ok=True)
        mod = load(
            name="core_eval_output_scoring_cuda",
            sources=[str(_CU_SOURCE)],
            extra_cuda_cflags=["-O3"],
            build_directory=str(build_dir),
            verbose=False,
        )
    except Exception as exc:
        raise RuntimeError(
            "failed to build/load the S2a CUDA extension from "
            f"{_CU_SOURCE.name}: {exc}. A local nvcc is required to build it "
            f"(build-only is fine — no GPU needed), or point {_SO_ENV} at a "
            "prebuilt extension .so (kernel-builder artifact, task K5)."
        ) from exc
    _ext, _ext_key = mod, key
    return _ext


def candidate_scores(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    states: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    valid_vocab: Optional[int] = None,
    compute_dtype: Optional[torch.dtype] = None,
    output_dtype: Optional[torch.dtype] = torch.float32,
    softcap: Optional[float] = None,
) -> CandidateScores:
    """Batched rank-only candidate projection — one CUDA launch (S2a).

    ``hidden`` is ``(U, d)`` unique predictor states on a CUDA device,
    ``weight`` is the possibly padded ``(V_pad, d)`` head matrix, and
    ``states``/``targets`` are the flat ``(E,)`` pairs (see
    :func:`build_candidate_pairs`).  Returns :class:`CandidateScores` with
    ``logits`` ``(E,)`` in ``output_dtype``.  Only candidate rows
    ``target < valid_vocab`` are read; no padded vocab row is projected and no
    full-vocab LSE is computed (``plan.n_lse == 0``).  Bounds are enforced
    in-kernel; the single int32 error flag is checked once per call — there is
    no per-option host sync.
    """
    plan = plan_candidate_scores(
        hidden, weight, states, targets,
        bias=bias, valid_vocab=valid_vocab, compute_dtype=compute_dtype,
        output_dtype=output_dtype, softcap=softcap,
    )
    if plan.backend != "cuda":
        raise UnsupportedBackendError(
            f"the S2a candidate op requires CUDA tensors, got device {hidden.device}; "
            "move hidden/weight/bias/states/targets to a CUDA device first (the Torch "
            "reference for the same math is core_eval.scoring.candidate_logits)"
        )
    ext = _get_extension()
    out, err = ext.candidate_scores(
        hidden,
        weight,
        bias,
        torch.as_tensor(states, dtype=torch.long, device=hidden.device),
        torch.as_tensor(targets, dtype=torch.long, device=hidden.device),
        plan.valid_vocab,
        plan.softcap if plan.softcap is not None else 0.0,
        _dtype_name(plan.compute_dtype),
        _dtype_name(plan.output_dtype),
    )
    # Single host sync for the whole batch (not per option): the kernel-side
    # bounds flag.
    if int(err.item()):
        raise CandidateBoundsError(
            f"out-of-bounds candidate pair: states must be in [0, {plan.n_states}) and targets "
            f"in [0, {plan.valid_vocab}) (trimmed valid vocab)"
        )
    _stats["kernel_calls"] += 1
    _stats["last_dispatch"] = {
        "kernel": "candidate_dot",
        "n_pairs": plan.n_pairs,
        "n_states": plan.n_states,
        "hidden_dim": plan.hidden_dim,
        "valid_vocab": plan.valid_vocab,
        "compute_dtype": str(plan.compute_dtype),
        "output_dtype": str(plan.output_dtype),
        "softcap": plan.softcap,
        "has_bias": plan.has_bias,
        "n_lse": plan.n_lse,
        "candidate_dot_flops": plan.candidate_dot_flops,
        "device": str(hidden.device),
    }
    return CandidateScores(logits=out, plan=plan)
