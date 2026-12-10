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

S2b (TODO §10, exact/streamed normalization — this task) adds the exact API on
top of the same extension source:

* :func:`exact_state_lse` — ONE full trimmed-vocab online LSE per unique
  predictor state, streamed over the vocabulary in the CUDA kernel
  (``state_lse``) without materializing full logits; on CPU tensors a portable
  Torch mirror of the same chunked online-LSE algorithm runs instead (backend
  recorded as ``"torch"`` — an explicit, reported backend, never a silent
  substitution; the dedicated CUDA path is backend ``"cuda"``).
* :func:`exact_token_nll` — exact conditional NLL per actual target at
  arbitrary predictor positions: it REUSES :func:`exact_state_lse` (one LSE per
  *unique* state, ``n_lse == n_unique_states``, never repeated per expanded
  choice) and the existing S2a candidate op for the per-pair target logits,
  then ``nll = lse[state] - logit[state, target]`` in the output (loss) dtype.
  Normalizers are never canceled across differing states.
* :func:`exact_lm_argmax` — LM argmax streamed per state from the native
  selected projection semantics (validated equivalent of the full-projection
  argmax, first index wins exact ties), consuming hidden states only — no
  repeated transformer pass.

Native semantics are preserved end to end: native bias and trimmed vocabulary
(padded rows ``[valid_vocab, V_pad)`` are never read), projection compute
dtype rounding, then native tanh softcap, then cast to the FP32 loss dtype.
The streamed-vocab reduction is a hypothesis: scalar streamed-vocab loops may
be slower than an optimized GEMM — no throughput is claimed until measured.

Every actual dispatch (kernel or mirror) is recorded in :func:`kernel_stats`
so tests can assert real invocation and the actual counts of full-vocab
reductions (``n_full_reductions``) and selected rows (``n_selected_rows``), not
just imports.
"""

from __future__ import annotations

import importlib.util
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

__all__ = [
    "OutputScoringError",
    "UnsupportedBackendError",
    "CandidateBoundsError",
    "CandidateBatchPlan",
    "CandidateScores",
    "ExactReductionPlan",
    "ExactBatchPlan",
    "StateLse",
    "LmArgmax",
    "ExactScores",
    "build_candidate_pairs",
    "plan_candidate_scores",
    "candidate_scores",
    "plan_exact_token_nll",
    "exact_state_lse",
    "exact_lm_argmax",
    "exact_token_nll",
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
# kernel_calls counts actual CUDA extension dispatches (candidate/LSE/argmax
# launches); *_calls count op executions on any backend (cuda kernel or the
# torch mirror), so n_lse instrumentation works on CPU too.
_stats: dict = {
    "kernel_calls": 0,
    "candidate_calls": 0,
    "lse_calls": 0,
    "argmax_calls": 0,
    "last_dispatch": None,
}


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
    """Invocation introspection.

    ``kernel_calls`` counts actual CUDA extension dispatches (kernel launches);
    ``candidate_calls`` / ``lse_calls`` / ``argmax_calls`` count op executions
    on any backend (CUDA kernel or torch mirror); ``last_dispatch`` describes
    the most recent dispatch including ``n_lse`` / ``n_full_reductions`` /
    ``n_selected_rows``.
    """
    return {
        "kernel_calls": _stats["kernel_calls"],
        "candidate_calls": _stats["candidate_calls"],
        "lse_calls": _stats["lse_calls"],
        "argmax_calls": _stats["argmax_calls"],
        "last_dispatch": _stats["last_dispatch"],
    }


def reset_kernel_stats() -> None:
    _stats["kernel_calls"] = 0
    _stats["candidate_calls"] = 0
    _stats["lse_calls"] = 0
    _stats["argmax_calls"] = 0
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


def _validate_head_contract(hidden, weight, bias, valid_vocab, compute_dtype, output_dtype, softcap):
    """Validate the C4/C6 head contract (shared by all ops in this module).

    Returns ``(u, d, v_pad, valid_vocab, compute_dtype, output_dtype, softcap,
    has_bias)``.  Performs shape/dtype validation without reading tensor
    *data* (bounds are enforced kernel-side on the CUDA path), so planning
    never causes a device sync.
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
    return u, d, v_pad, valid_vocab, compute_dtype, output_dtype, sc, bias is not None


def _validate_pair_tensors(states, targets, device):
    """Validate the flat (state, target) pair tensors (1D, equal numel,
    integer dtype, on ``device``).  Returns them as tensors."""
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
    if s.device != device or t.device != device:
        raise OutputScoringError("hidden, weight, bias, states and targets must be on the same device")
    return s, t


def _check_same_device(hidden, weight, bias, *extra):
    dev = hidden.device
    if weight.device != dev or (bias is not None and bias.device != dev) or any(t.device != dev for t in extra):
        raise OutputScoringError("hidden, weight, bias, states and targets must be on the same device")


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
    u, d, v_pad, valid_vocab, compute_dtype, output_dtype, sc, has_bias = _validate_head_contract(
        hidden, weight, bias, valid_vocab, compute_dtype, output_dtype, softcap
    )
    s, t = _validate_pair_tensors(states, targets, hidden.device)
    _check_same_device(hidden, weight, bias, s, t)
    e = int(s.numel())
    return CandidateBatchPlan(
        backend="cuda" if hidden.device.type == "cuda" else "unsupported",
        n_states=u,
        hidden_dim=d,
        n_pairs=e,
        valid_vocab=valid_vocab,
        compute_dtype=compute_dtype,
        output_dtype=output_dtype,
        softcap=sc,
        has_bias=has_bias,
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
            extra_cuda_cflags=["-O3", "-DCORE_EVAL_STANDALONE"],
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
    _stats["candidate_calls"] += 1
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


# ---------------------------------------------------------------------------
# S2b — exact conditional NLL / streamed normalization (TODO §10 S2b, C6)
# ---------------------------------------------------------------------------
#
# Backend routing: CUDA tensors dispatch the extension kernels (backend
# "cuda"); CPU tensors run the portable Torch mirror of the SAME streamed
# algorithm (backend "torch") so the exact math is CPU-verifiable — the
# backend is always recorded in the plan/result, never silently substituted.
# The dedicated CUDA path is what I2 will integrate; the mirror never loads
# the extension.

#: Vocabulary chunk size of the portable Torch mirror (the CUDA kernel streams
#: the whole trimmed vocab per warp; the chunk size must not change results).
_TORCH_VOCAB_CHUNK = 4096


@dataclass(frozen=True)
class ExactReductionPlan:
    """Metadata-only plan for one streamed full trimmed-vocab reduction op
    (:func:`exact_state_lse` or :func:`exact_lm_argmax`) over the rows of the
    given hidden tensor.

    ``n_full_reductions`` is the actual number of full trimmed-vocab
    reductions executed (== ``n_states``: one per state row), ``n_lse`` is the
    number of full-vocab LSE reductions (== ``n_states`` for ``state_lse``,
    0 for ``state_argmax``), ``n_launches`` counts CUDA kernel launches on the
    ``"cuda"`` backend (0 on the ``"torch"`` mirror), and ``dot_flops`` is the
    streamed projection work ``2 * n_states * valid_vocab * d``.
    """

    backend: str  # "cuda" | "torch"
    op: str  # "state_lse" | "state_argmax"
    n_states: int  # S rows of hidden reduced
    hidden_dim: int
    valid_vocab: int
    compute_dtype: torch.dtype
    output_dtype: torch.dtype
    softcap: Optional[float]
    has_bias: bool
    n_full_reductions: int  # == n_states
    n_lse: int  # == n_states for state_lse, else 0
    n_launches: int  # CUDA kernel launches (0 on the torch mirror)
    dot_flops: int  # 2 * S * valid_vocab * d
    ops: tuple[str, ...]


@dataclass(frozen=True)
class ExactBatchPlan:
    """Metadata-only plan for one :func:`exact_token_nll` call.

    ``n_unique_states`` is the number of distinct predictor states referenced
    by the pairs; ``n_lse`` == ``n_full_reductions`` == ``n_unique_states``
    (ONE full trimmed-vocab LSE per unique state, reused across all candidate
    targets of that state — never repeated per expanded choice), and
    ``n_selected_rows`` == ``n_pairs`` is the number of candidate-dot rows
    projected by the reused candidate op.  ``n_launches`` counts CUDA kernel
    launches on the ``"cuda"`` backend (one ``state_lse`` + one
    ``candidate_scores`` launch; 0 on the torch mirror).
    """

    backend: str  # "cuda" | "torch"
    n_states: int  # U rows of hidden
    n_unique_states: int  # S distinct states referenced by the pairs
    n_pairs: int  # E (state, target) events
    n_selected_rows: int  # == n_pairs candidate-dot rows projected
    n_lse: int  # == n_unique_states
    n_full_reductions: int  # == n_unique_states
    n_launches: int
    valid_vocab: int
    hidden_dim: int
    compute_dtype: torch.dtype
    output_dtype: torch.dtype
    softcap: Optional[float]
    has_bias: bool
    lse_dot_flops: int  # 2 * S * valid_vocab * d (streamed normalization work)
    candidate_dot_flops: int  # 2 * E * d
    ops: tuple[str, ...]  # ("state_lse", "candidate_dot")


@dataclass(frozen=True)
class StateLse:
    """Result of :func:`exact_state_lse`: ``lse`` is ``(S,)`` in
    ``output_dtype`` — one full trimmed-vocab LSE per unique state row."""

    lse: torch.Tensor
    plan: ExactReductionPlan

    @property
    def n_lse(self) -> int:
        return self.plan.n_lse

    @property
    def n_full_reductions(self) -> int:
        return self.plan.n_full_reductions


@dataclass(frozen=True)
class LmArgmax:
    """Result of :func:`exact_lm_argmax`: ``argmax`` is ``(S,)`` int64 token
    ids, first index wins exact ties."""

    argmax: torch.Tensor
    plan: ExactReductionPlan

    @property
    def n_full_reductions(self) -> int:
        return self.plan.n_full_reductions


@dataclass(frozen=True)
class ExactScores:
    """Result of one :func:`exact_token_nll` call.

    ``nll`` is ``(E,)`` in ``output_dtype``: exact conditional NLL
    ``lse[state] - logit[state, target]`` per actual target (arbitrary
    predictor positions; normalizers never canceled across differing
    states).  ``lse`` is ``(S,)`` — one entry per UNIQUE state, reused across
    all targets of that state.  ``logits`` is the reused candidate op's
    ``(E,)`` output-dtype logits.  ``plan`` carries the audit metadata.
    """

    nll: torch.Tensor
    lse: torch.Tensor
    logits: torch.Tensor
    plan: ExactBatchPlan

    @property
    def n_lse(self) -> int:
        """Full-vocab LSE reductions executed: one per unique state."""
        return self.plan.n_lse

    @property
    def n_unique_states(self) -> int:
        return self.plan.n_unique_states

    @property
    def n_rows(self) -> int:
        """Selected candidate rows projected in this call."""
        return self.plan.n_selected_rows

    @property
    def n_full_reductions(self) -> int:
        return self.plan.n_full_reductions


def _resolve_exact_backend(device: torch.device) -> str:
    """Backend for the exact ops: ``"cuda"`` for CUDA tensors (extension
    kernels), ``"torch"`` for CPU tensors (portable mirror of the same
    streamed algorithm).  Anything else is rejected."""
    if device.type == "cuda":
        return "cuda"
    if device.type == "cpu":
        return "torch"
    raise UnsupportedBackendError(
        f"the exact output-scoring ops support CUDA (kernel) or CPU (torch mirror) tensors, got {device}"
    )


def _plan_reduction(op: str, hidden, weight, *, bias, valid_vocab, compute_dtype, output_dtype, softcap) -> ExactReductionPlan:
    u, d, v_pad, vv, cd, od, sc, has_bias = _validate_head_contract(
        hidden, weight, bias, valid_vocab, compute_dtype, output_dtype, softcap
    )
    _check_same_device(hidden, weight, bias)
    backend = _resolve_exact_backend(hidden.device)
    n_lse = u if op == "state_lse" else 0
    return ExactReductionPlan(
        backend=backend,
        op=op,
        n_states=u,
        hidden_dim=d,
        valid_vocab=vv,
        compute_dtype=cd,
        output_dtype=od,
        softcap=sc,
        has_bias=has_bias,
        n_full_reductions=u,
        n_lse=n_lse,
        n_launches=(1 if u > 0 else 0) if backend == "cuda" else 0,
        dot_flops=2 * u * vv * d,
        ops=(op,),
    )


def plan_exact_token_nll(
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
) -> ExactBatchPlan:
    """Validate the contract and build the metadata-only plan for
    :func:`exact_token_nll`.

    Shape/dtype/device validation without reading pair *data* (bounds are
    enforced kernel-side on the CUDA path, host-side on the torch mirror), so
    planning never causes a host sync: ``n_unique_states`` comes from
    ``torch.unique(states).numel()`` (metadata only).  ``n_lse`` and
    ``n_full_reductions`` equal ``n_unique_states`` — one full trimmed-vocab
    LSE per unique state, reused across all candidate targets.
    """
    u, d, v_pad, vv, cd, od, sc, has_bias = _validate_head_contract(
        hidden, weight, bias, valid_vocab, compute_dtype, output_dtype, softcap
    )
    s, t = _validate_pair_tensors(states, targets, hidden.device)
    _check_same_device(hidden, weight, bias, s, t)
    backend = _resolve_exact_backend(hidden.device)
    e = int(s.numel())
    n_unique = int(torch.unique(s).numel()) if e > 0 else 0  # numel: no host sync
    n_launches = ((1 if n_unique > 0 else 0) + (1 if e > 0 else 0)) if backend == "cuda" else 0
    return ExactBatchPlan(
        backend=backend,
        n_states=u,
        n_unique_states=n_unique,
        n_pairs=e,
        n_selected_rows=e,
        n_lse=n_unique,  # ONE LSE per unique state, reused across its targets
        n_full_reductions=n_unique,
        n_launches=n_launches,
        valid_vocab=vv,
        hidden_dim=d,
        compute_dtype=cd,
        output_dtype=od,
        softcap=sc,
        has_bias=has_bias,
        lse_dot_flops=2 * n_unique * vv * d,
        candidate_dot_flops=2 * e * d,
        ops=("state_lse", "candidate_dot"),
    )


# --- portable Torch mirror of the streamed CUDA kernels (CPU backend) ------
#
# Same algorithm and rounding as state_lse_kernel / state_argmax_kernel /
# candidate_dot_kernel: the trimmed vocabulary is streamed in chunks (no full
# (S, V) logits matrix); each logit is the accumulation-type dot (fp32 for
# fp32/fp16/bf16 compute, fp64 for fp64 — exact products), bias added in the
# accumulator, ONE rounding to the compute dtype, then the tanh softcap
# `(x/sc).tanh()*sc` with per-op rounding to the compute dtype, then cast to
# the output (loss) dtype; the online (max, sumexp) / (best, first-best-index)
# pairs accumulate in the output dtype.


def _acc_dtype(compute_dtype: torch.dtype) -> torch.dtype:
    """CUDA accumulation type for the compute dtype (at::acc_type<_, true>)."""
    return torch.float64 if compute_dtype == torch.float64 else torch.float32


def _softcap_per_op_torch(x, softcap, compute_dtype):
    """Native tanh softcap `(x/sc).tanh()*sc` with per-op rounding to the
    compute dtype (mirror of `softcap_step`)."""
    acc = _acc_dtype(compute_dtype)
    d = (x.to(acc) / softcap).to(compute_dtype)
    t = torch.tanh(d.to(acc)).to(compute_dtype)
    return (t.to(acc) * softcap).to(compute_dtype)


def _torch_project_chunk(hidden, w_chunk, b_chunk, softcap, compute_dtype, output_dtype):
    """One vocab chunk of logits for all hidden rows, mirroring the kernel's
    per-logit rounding: acc dot + bias in the accumulator, single rounding to
    the compute dtype, per-op softcap, cast to the output dtype."""
    acc = _acc_dtype(compute_dtype)
    logits = F.linear(
        hidden.to(compute_dtype).to(acc), w_chunk.to(compute_dtype).to(acc),
        b_chunk.to(compute_dtype).to(acc) if b_chunk is not None else None
    ).to(compute_dtype)
    if softcap is not None:
        logits = _softcap_per_op_torch(logits, softcap, compute_dtype)
    return logits.to(output_dtype)


def _torch_state_lse(hidden, weight, bias, valid_vocab, softcap, compute_dtype, output_dtype, chunk=_TORCH_VOCAB_CHUNK):
    """Chunked online LSE over the trimmed vocab, one per row of ``hidden`` —
    the CPU mirror of ``state_lse_kernel``.  Returns ``(S,)`` in
    ``output_dtype``."""
    s_n = int(hidden.shape[0])
    if s_n == 0:
        return torch.empty(0, dtype=output_dtype, device=hidden.device)
    w_all = weight[:valid_vocab]
    b_all = bias[:valid_vocab] if bias is not None else None
    with torch.no_grad():
        m = torch.full((s_n,), float("-inf"), dtype=output_dtype, device=hidden.device)
        l = torch.zeros((s_n,), dtype=output_dtype, device=hidden.device)
        for v0 in range(0, valid_vocab, chunk):
            v1 = min(v0 + chunk, valid_vocab)
            b_chunk = b_all[v0:v1] if b_all is not None else None
            x = _torch_project_chunk(hidden, w_all[v0:v1], b_chunk, softcap, compute_dtype, output_dtype)  # (S, c)
            m_new = torch.maximum(m, x.max(dim=1).values)
            l = l * torch.exp(m - m_new) + torch.exp(x - m_new.unsqueeze(1)).sum(dim=1)
            m = m_new
        lse = m + torch.log(l)
    return lse.to(output_dtype)


def _torch_state_argmax(hidden, weight, bias, valid_vocab, softcap, compute_dtype, output_dtype, chunk=_TORCH_VOCAB_CHUNK):
    """Chunked argmax over the trimmed vocab, one per row of ``hidden`` — the
    CPU mirror of ``state_argmax_kernel``; exact ties keep the first (lowest)
    index.  Returns ``(S,)`` int64."""
    s_n = int(hidden.shape[0])
    if s_n == 0:
        return torch.empty(0, dtype=torch.long, device=hidden.device)
    w_all = weight[:valid_vocab]
    b_all = bias[:valid_vocab] if bias is not None else None
    with torch.no_grad():
        best = torch.full((s_n,), float("-inf"), dtype=output_dtype, device=hidden.device)
        best_idx = torch.zeros((s_n,), dtype=torch.long, device=hidden.device)
        for v0 in range(0, valid_vocab, chunk):
            v1 = min(v0 + chunk, valid_vocab)
            c = v1 - v0
            b_chunk = b_all[v0:v1] if b_all is not None else None
            x = _torch_project_chunk(hidden, w_all[v0:v1], b_chunk, softcap, compute_dtype, output_dtype)  # (S, c)
            c_max = x.max(dim=1).values  # (S,)
            # first index attaining the chunk max (explicit first-wins)
            ar = torch.arange(c, device=x.device)
            c_idx = torch.where(x == c_max.unsqueeze(1), ar, torch.full_like(ar, c)).min(dim=1).values
            take = (c_max > best) | ((c_max == best) & (v0 + c_idx < best_idx))
            best = torch.where(take, c_max, best)
            best_idx = torch.where(take, v0 + c_idx, best_idx)
    return best_idx


def _torch_candidate_logits(hidden, weight, bias, states, targets, softcap, compute_dtype, output_dtype):
    """CPU mirror of the S2a candidate kernel: per-pair accumulation-type dot
    (only candidate rows ``target < valid_vocab`` are gathered — padded rows
    are never read), bias in the accumulator, single rounding to the compute
    dtype, per-op softcap, cast to the output dtype.  Returns ``(E,)`` in
    ``output_dtype``."""
    e = int(states.numel())
    if e == 0:
        return torch.empty(0, dtype=output_dtype, device=hidden.device)
    acc = _acc_dtype(compute_dtype)
    with torch.no_grad():
        h = hidden[states].to(compute_dtype).to(acc)  # (E, d)
        w = weight[targets].to(compute_dtype).to(acc)  # (E, d) candidate rows only
        logits = (h * w).sum(dim=-1)  # acc-type dot: exact products, acc accumulation
        if bias is not None:
            logits = logits + bias[targets].to(compute_dtype).to(acc)  # bias in the accumulator
        logits = logits.to(compute_dtype)  # single rounding to the compute dtype
        if softcap is not None:
            logits = _softcap_per_op_torch(logits, softcap, compute_dtype)
        return logits.to(output_dtype)


def _record_dispatch(kind: str, plan_fields: dict, on_cuda: bool, increments: dict) -> None:
    if on_cuda:
        _stats["kernel_calls"] += increments.get("kernel", 0)
    for key in ("candidate_calls", "lse_calls", "argmax_calls"):
        _stats[key] += increments.get(key, 0)
    _stats["last_dispatch"] = {"kernel": kind, **plan_fields}


def exact_state_lse(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    valid_vocab: Optional[int] = None,
    compute_dtype: Optional[torch.dtype] = None,
    output_dtype: Optional[torch.dtype] = torch.float32,
    softcap: Optional[float] = None,
) -> StateLse:
    """ONE full trimmed-vocab LSE per row of ``hidden`` (S2b, C6).

    ``hidden`` is ``(S, d)`` — the caller passes the *unique* predictor states
    (see :func:`plan_exact_token_nll` / ``torch.unique``).  On CUDA this is a
    single ``state_lse`` kernel launch (one block per state row, streamed
    online LSE over the trimmed vocab, no full logits materialized); on CPU
    the portable Torch mirror of the same algorithm runs (backend ``"torch"``).
    Returns :class:`StateLse` with ``lse`` ``(S,)`` in ``output_dtype``;
    ``plan.n_lse == plan.n_full_reductions == S``.
    """
    plan = _plan_reduction(
        "state_lse", hidden, weight,
        bias=bias, valid_vocab=valid_vocab, compute_dtype=compute_dtype,
        output_dtype=output_dtype, softcap=softcap,
    )
    if plan.backend == "cuda":
        ext = _get_extension()
        lse = ext.state_lse(
            hidden, weight, bias, plan.valid_vocab,
            plan.softcap if plan.softcap is not None else 0.0,
            _dtype_name(plan.compute_dtype), _dtype_name(plan.output_dtype),
        )
        _record_dispatch("state_lse", {
            "backend": "cuda", "n_states": plan.n_states, "n_lse": plan.n_lse,
            "n_full_reductions": plan.n_full_reductions, "valid_vocab": plan.valid_vocab,
            "hidden_dim": plan.hidden_dim, "compute_dtype": str(plan.compute_dtype),
            "output_dtype": str(plan.output_dtype), "softcap": plan.softcap,
            "has_bias": plan.has_bias, "dot_flops": plan.dot_flops, "device": str(hidden.device),
        }, on_cuda=True, increments={"kernel": plan.n_launches, "lse_calls": 1})
    else:
        lse = _torch_state_lse(
            hidden, weight, bias, plan.valid_vocab, plan.softcap,
            plan.compute_dtype, plan.output_dtype,
        )
        _record_dispatch("state_lse", {
            "backend": "torch", "n_states": plan.n_states, "n_lse": plan.n_lse,
            "n_full_reductions": plan.n_full_reductions, "valid_vocab": plan.valid_vocab,
            "hidden_dim": plan.hidden_dim, "compute_dtype": str(plan.compute_dtype),
            "output_dtype": str(plan.output_dtype), "softcap": plan.softcap,
            "has_bias": plan.has_bias, "dot_flops": plan.dot_flops, "device": str(hidden.device),
        }, on_cuda=False, increments={"lse_calls": 1})
    return StateLse(lse=lse, plan=plan)


def exact_lm_argmax(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    valid_vocab: Optional[int] = None,
    compute_dtype: Optional[torch.dtype] = None,
    output_dtype: Optional[torch.dtype] = torch.float32,
    softcap: Optional[float] = None,
) -> LmArgmax:
    """LM vocabulary argmax per row of ``hidden`` (S2b, C6) — a validated
    equivalent of the native full-projection argmax: streamed over the trimmed
    vocab with native logit semantics (compute-dtype rounding, softcap,
    output-dtype cast), exact ties keep the first (lowest) index.  Consumes the
    selected hidden states only — no repeated transformer pass, no full logits
    matrix.  Returns :class:`LmArgmax` with ``argmax`` ``(S,)`` int64;
    ``plan.n_lse == 0`` and ``plan.n_full_reductions == S``.
    """
    plan = _plan_reduction(
        "state_argmax", hidden, weight,
        bias=bias, valid_vocab=valid_vocab, compute_dtype=compute_dtype,
        output_dtype=output_dtype, softcap=softcap,
    )
    if plan.backend == "cuda":
        ext = _get_extension()
        argmax = ext.state_argmax(
            hidden, weight, bias, plan.valid_vocab,
            plan.softcap if plan.softcap is not None else 0.0,
            _dtype_name(plan.compute_dtype), _dtype_name(plan.output_dtype),
        )
        _record_dispatch("state_argmax", {
            "backend": "cuda", "n_states": plan.n_states, "n_lse": 0,
            "n_full_reductions": plan.n_full_reductions, "valid_vocab": plan.valid_vocab,
            "hidden_dim": plan.hidden_dim, "compute_dtype": str(plan.compute_dtype),
            "output_dtype": str(plan.output_dtype), "softcap": plan.softcap,
            "has_bias": plan.has_bias, "dot_flops": plan.dot_flops, "device": str(hidden.device),
        }, on_cuda=True, increments={"kernel": plan.n_launches, "argmax_calls": 1})
    else:
        argmax = _torch_state_argmax(
            hidden, weight, bias, plan.valid_vocab, plan.softcap,
            plan.compute_dtype, plan.output_dtype,
        )
        _record_dispatch("state_argmax", {
            "backend": "torch", "n_states": plan.n_states, "n_lse": 0,
            "n_full_reductions": plan.n_full_reductions, "valid_vocab": plan.valid_vocab,
            "hidden_dim": plan.hidden_dim, "compute_dtype": str(plan.compute_dtype),
            "output_dtype": str(plan.output_dtype), "softcap": plan.softcap,
            "has_bias": plan.has_bias, "dot_flops": plan.dot_flops, "device": str(hidden.device),
        }, on_cuda=False, increments={"argmax_calls": 1})
    return LmArgmax(argmax=argmax, plan=plan)


def _candidate_pair_logits(backend, hidden, weight, bias, states, targets, plan: ExactBatchPlan) -> torch.Tensor:
    """Reuse the S2a candidate op for the per-pair target logits: the CUDA
    extension kernel on the ``"cuda"`` backend (one launch, in-kernel bounds
    flag checked once), the Torch mirror on ``"torch"`` (host-side bounds)."""
    if backend == "cuda":
        ext = _get_extension()
        out, err = ext.candidate_scores(
            hidden, weight, bias,
            torch.as_tensor(states, dtype=torch.long, device=hidden.device),
            torch.as_tensor(targets, dtype=torch.long, device=hidden.device),
            plan.valid_vocab,
            plan.softcap if plan.softcap is not None else 0.0,
            _dtype_name(plan.compute_dtype),
            _dtype_name(plan.output_dtype),
        )
        if int(err.item()):
            raise CandidateBoundsError(
                f"out-of-bounds (state, target) pair: states must be in [0, {plan.n_states}) and targets "
                f"in [0, {plan.valid_vocab}) (trimmed valid vocab)"
            )
        _record_dispatch("candidate_dot", {
            "backend": "cuda", "n_pairs": plan.n_pairs, "n_lse": 0,
            "candidate_dot_flops": plan.candidate_dot_flops, "valid_vocab": plan.valid_vocab,
            "device": str(hidden.device),
        }, on_cuda=True, increments={"kernel": 1 if plan.n_pairs > 0 else 0, "candidate_calls": 1})
        return out
    check_pair_bounds(states, targets, plan.n_states, plan.valid_vocab)
    logits = _torch_candidate_logits(
        hidden, weight, bias, states, targets, plan.softcap, plan.compute_dtype, plan.output_dtype
    )
    _record_dispatch("candidate_dot", {
        "backend": "torch", "n_pairs": plan.n_pairs, "n_lse": 0,
        "candidate_dot_flops": plan.candidate_dot_flops, "valid_vocab": plan.valid_vocab,
        "device": str(hidden.device),
    }, on_cuda=False, increments={"candidate_calls": 1})
    return logits


def exact_token_nll(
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
) -> ExactScores:
    """Exact conditional NLL per actual target at arbitrary predictor
    positions (S2b, C6) — one full trimmed-vocab LSE per UNIQUE state, reused
    across all candidate targets of that state.

    ``hidden`` is ``(U, d)`` unique predictor states; ``states``/``targets``
    are the flat ``(E,)`` ``(state, target)`` pairs (arbitrary positions, e.g.
    from the layout score map or :func:`build_candidate_pairs`).  The op
    REUSES :func:`exact_state_lse` over ``unique(states)`` (``n_lse ==
    n_unique_states``, never repeated per expanded choice) and the existing
    S2a candidate op for the per-pair target logits, then computes
    ``nll[e] = lse[state[e]] - logit[state[e], target[e]]`` in the output
    (loss) dtype.  Normalizers are never canceled across differing states.
    Returns :class:`ExactScores`.
    """
    plan = plan_exact_token_nll(
        hidden, weight, states, targets,
        bias=bias, valid_vocab=valid_vocab, compute_dtype=compute_dtype,
        output_dtype=output_dtype, softcap=softcap,
    )
    s = torch.as_tensor(states, dtype=torch.long, device=hidden.device)
    t = torch.as_tensor(targets, dtype=torch.long, device=hidden.device)
    if plan.backend == "torch":
        # host-side bounds before any indexing (CUDA path is bounds-checked
        # in-kernel by the candidate op's error flag, called first below)
        check_pair_bounds(s, t, plan.n_states, plan.valid_vocab)
    # Reused candidate op for the per-pair target logits (on CUDA this also
    # enforces the pair bounds via the single in-kernel error flag).
    logits = _candidate_pair_logits(plan.backend, hidden, weight, bias, s, t, plan)
    uniq, inv = torch.unique(s, return_inverse=True) if plan.n_pairs > 0 else (
        torch.empty(0, dtype=torch.long, device=hidden.device),
        torch.empty(0, dtype=torch.long, device=hidden.device),
    )
    # One LSE per unique state (reused across all targets of the state) ...
    lse = exact_state_lse(
        hidden[uniq], weight,
        bias=bias, valid_vocab=plan.valid_vocab, compute_dtype=plan.compute_dtype,
        output_dtype=plan.output_dtype, softcap=plan.softcap,
    ).lse
    nll = (lse[inv] - logits.to(plan.output_dtype)).to(plan.output_dtype)
    return ExactScores(nll=nll, lse=lse, logits=logits, plan=plan)
