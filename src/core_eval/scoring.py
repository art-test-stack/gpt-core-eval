"""Output scoring math — Torch/native baseline only (contract C6; TODO §7 S1, §14).

Portable Torch implementation of the frozen scoring contract C6 against the
native head contract C4.  No hardware kernels in this module.

Head contract (C4), taken from the native adapter and never guessed from
arbitrary model attributes: :class:`NativeHead` carries the *actual* valid
vocabulary size, the (possibly padded) weight matrix, the optional bias, the
projection compute dtype, the output dtype (loss precision), the optional tanh
softcap and the nonlinearity name.  Projection semantics: cast the hidden
states and the selected weight rows to ``compute_dtype``, one linear
(``F.linear``) in compute dtype with optional bias in compute dtype, softcap
``softcap * tanh(logits / softcap)`` in compute dtype, then cast the result to
``output_dtype``.  Weight rows ``[valid_vocab, V_pad)`` are trimmed padding and
are never read.  Quantized, nonlinear or loss-downcast mixed-precision heads
are rejected explicitly with :class:`UnsupportedHeadError`.

Scoring primitives (C6):

* :func:`candidate_logits` — rank-only projection of candidate weight rows.
* :func:`exact_lse` — exactly one full trimmed-vocab LSE per unique predictor
  state.
* :func:`token_nll` — exact conditional NLL at each actual target,
  ``lse[state] - logit[state, target]`` in loss precision, reusing the single
  per-state LSE across all candidate targets of that state.
* :func:`lm_argmax` / :func:`lm_match` — native vocabulary argmax reusing the
  same projection (no second trunk/head execution).
* :func:`score_questions` — batched reduction to per-question decisions across
  heterogeneous questions in one call.  All candidate rows of all questions
  are projected with one matmul; reductions happen on device and only minimal
  aggregates (per-option mean scores, winner indices) are returned as device
  tensors — there is no per-option host sync.  Result kinds are labeled
  ``"nll"`` (exact) vs ``"ranking_proxy"`` (rank-only).

Rank mode is legal *only* for shared-state single-token options: the full-vocab
normalizer cancels only across options that share one predictor state.  Any
multi-token option or per-question mixed states in rank mode raise
:class:`ScoringError`; such rows must use ``mode="exact"``.  Multi-token and
schema options are always scored as the mean normalized conditional NLL over
their actual scored tokens.  Different predictor states are never ranked by
unnormalized target logits, in either mode.

Exact and rank-only results differ by an additive constant (the per-state LSE);
they are compared via :func:`compare_results` using winner agreement and
additive-invariant gaps/margins, and near-tie flips are measured and reported,
not hidden.

I2 (TODO §11): pluggable scoring backends.  :func:`score_questions_backend`
runs the SAME flatten / rank-validation / reduction pipeline for every backend;
only the per-event score primitive differs:

* :class:`TorchScoringBackend` (``"torch"``, default) — the S1 native/reference
  path above (:func:`token_nll` exact / candidate-row projection rank /
  :func:`lm_match` LM), used on every device including CPU/MPS;
* :class:`CudaScoringBackend` (``"cuda"``) — the reviewed S2a/S2b output-scoring
  kernels (``kernels/output_scoring/cuda/``) connected to the actual selected
  hidden states: exact conditional NLL = one streamed full-vocab LSE per UNIQUE
  predictor state (:func:`exact_state_lse` reuse) plus the S2a candidate op for
  the per-pair target logits; rank mode = candidate op only, zero LSE; LM =
  :func:`exact_lm_argmax` on the selected states (no second trunk forward).  The
  CUDA kernels execute ONLY on CUDA devices and are loaded exclusively through
  the K5 contract (official ``kernels.get_local_kernel`` on
  ``CORE_EVAL_LOCAL_KERNELS`` when a built artifact exists; otherwise a clear
  unsupported error — no runtime compilation, no hand-copied ``.so``).
  :func:`get_scoring_backend` enforces STRICT selection semantics: unknown names
  are rejected, and an unavailable ``"cuda"`` backend raises
  :class:`UnsupportedBackendError` with the original error chained; only with
  ``strict=False`` does it fall back to the torch backend, with the actual used
  backend and the reason recorded in the backend's ``stats()``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

__all__ = [
    "NativeHead",
    "ScoringError",
    "UnsupportedHeadError",
    "UnsupportedBackendError",
    "ScoringAudit",
    "OptionEvents",
    "QuestionSpec",
    "ScoringResult",
    "ProxyComparison",
    "TorchScoringBackend",
    "CudaScoringBackend",
    "SCORING_BACKENDS",
    "RESULT_NLL",
    "RESULT_RANKING_PROXY",
    "candidate_logits",
    "exact_lse",
    "token_nll",
    "lm_argmax",
    "lm_match",
    "deduplicate",
    "score_questions",
    "score_questions_backend",
    "get_scoring_backend",
    "compare_results",
]

#: Result kind for exact normalized conditional NLL.
RESULT_NLL = "nll"
#: Result kind for the rank-only candidate-logit proxy.
RESULT_RANKING_PROXY = "ranking_proxy"

# Relative precision ranking used to reject loss-downcast mixed precision.
_PRECISION = {torch.float64: 3, torch.float32: 2, torch.float16: 1, torch.bfloat16: 1}


class ScoringError(ValueError):
    """Scoring inputs violate the C6 contract."""


class UnsupportedHeadError(ScoringError):
    """The native head uses a configuration this baseline does not support."""


class UnsupportedBackendError(RuntimeError):
    """A requested scoring backend cannot be loaded or is unsupported on this
    hardware/config (I2).  The original load/exec error is chained as
    ``__cause__`` (strict mode surfaces it); no silent fallback happens — only
    an explicit ``strict=False`` fallback to the torch backend records the
    actual used backend and the reason."""


@dataclass(frozen=True)
class NativeHead:
    """Head contract from the native model adapter (C4).

    ``weight`` is the (possibly padded) ``(V_pad, d)`` head matrix; only rows
    ``[0, valid_vocab)`` are valid vocabulary and are ever read — the tail is
    trimmed padding.  ``bias`` is optional with shape ``(V_pad,)``.  The
    projection runs in ``compute_dtype`` (e.g. ``torch.bfloat16``) and returns
    logits in ``output_dtype`` (the loss precision, e.g. ``torch.float32``).
    ``softcap`` is the native tanh softcap applied in compute dtype before the
    output cast.  ``nonlinearity`` must be ``"identity"``: only a linear head
    plus optional softcap is supported.
    """

    weight: torch.Tensor
    bias: Optional[torch.Tensor]
    valid_vocab: int
    compute_dtype: torch.dtype = torch.float32
    output_dtype: torch.dtype = torch.float32
    softcap: Optional[float] = None
    nonlinearity: str = "identity"

    def validate(self) -> "NativeHead":
        w = self.weight
        if not isinstance(w, torch.Tensor) or w.dim() != 2:
            raise UnsupportedHeadError(
                f"head weight must be a 2D tensor, got {type(w).__name__} "
                f"with dim {getattr(w, 'dim', lambda: None)() if isinstance(w, torch.Tensor) else 'n/a'}"
            )
        if getattr(w, "is_quantized", False) or not torch.is_floating_point(w):
            raise UnsupportedHeadError(
                f"quantized or non-floating head weight (dtype {w.dtype}) is not supported; "
                "dequantize natively in the adapter first"
            )
        if self.bias is not None:
            b = self.bias
            if not isinstance(b, torch.Tensor) or b.dim() != 1 or b.shape[0] != w.shape[0]:
                raise UnsupportedHeadError(
                    f"head bias must be a 1D tensor of length {w.shape[0]}, got {tuple(b.shape) if isinstance(b, torch.Tensor) else type(b).__name__}"
                )
            if getattr(b, "is_quantized", False) or not torch.is_floating_point(b):
                raise UnsupportedHeadError(f"quantized or non-floating head bias (dtype {b.dtype}) is not supported")
        v = int(self.valid_vocab)
        if not 1 <= v <= w.shape[0]:
            raise UnsupportedHeadError(
                f"valid_vocab must be in [1, {w.shape[0]}] (padded weight rows), got {self.valid_vocab}"
            )
        for name, dt in (("compute_dtype", self.compute_dtype), ("output_dtype", self.output_dtype)):
            if dt not in _PRECISION:
                raise UnsupportedHeadError(
                    f"{name}={dt} is not a supported floating precision; mixed/unsupported precision rejected"
                )
        if _PRECISION[self.output_dtype] < _PRECISION[self.compute_dtype]:
            raise UnsupportedHeadError(
                f"output_dtype {self.output_dtype} is lower precision than compute_dtype "
                f"{self.compute_dtype}; loss-downcast mixed precision is not supported"
            )
        if self.nonlinearity != "identity":
            raise UnsupportedHeadError(
                f"nonlinearity {self.nonlinearity!r} is not supported; only a linear head "
                "with optional tanh softcap is implemented"
            )
        if self.softcap is not None and not (isinstance(self.softcap, (int, float)) and float(self.softcap) > 0 and torch.isfinite(torch.tensor(float(self.softcap)))):
            raise UnsupportedHeadError(f"softcap must be a positive finite number or None, got {self.softcap!r}")
        return self

    @property
    def vocab_size(self) -> int:
        """Actual valid (trimmed) vocabulary size."""
        return int(self.valid_vocab)

    @property
    def head_dim(self) -> int:
        return int(self.weight.shape[1])

    def _selected_rows(self, rows: Optional[Sequence[int] | torch.Tensor]) -> Optional[torch.Tensor]:
        if rows is None:
            return None
        r = torch.as_tensor(rows, dtype=torch.long, device=self.weight.device)
        if r.dim() != 1:
            raise ScoringError(f"rows must be a 1D candidate row index tensor, got shape {tuple(r.shape)}")
        if r.numel() > 0 and (int(r.min()) < 0 or int(r.max()) >= self.valid_vocab):
            raise ScoringError(
                f"candidate rows must be in [0, {self.valid_vocab}) (trimmed valid vocab), "
                f"got [{int(r.min())}, {int(r.max())}]"
            )
        return r

    def project(self, hidden: torch.Tensor, rows: Optional[Sequence[int] | torch.Tensor] = None) -> torch.Tensor:
        """Native selected-head projection.

        ``hidden`` is ``(N, d)`` (selected predictor states only).  With
        ``rows=None`` returns ``(N, valid_vocab)`` logits over the full trimmed
        vocabulary; with ``rows`` returns ``(N, len(rows))`` candidate-row
        logits.  Compute happens in ``compute_dtype`` (linear + bias + softcap)
        and the result is cast to ``output_dtype`` (loss precision).
        """
        self.validate()
        if not isinstance(hidden, torch.Tensor) or hidden.dim() != 2 or not torch.is_floating_point(hidden):
            raise ScoringError(f"hidden must be a 2D floating tensor (N, d), got {type(hidden).__name__}")
        if hidden.shape[1] != self.head_dim:
            raise ScoringError(f"hidden dim {hidden.shape[1]} != head dim {self.head_dim}")
        r = self._selected_rows(rows)
        w = self.weight[: self.valid_vocab] if r is None else self.weight[r]
        b = None
        if self.bias is not None:
            b = self.bias[: self.valid_vocab] if r is None else self.bias[r]
        h = hidden.to(self.compute_dtype)
        logits = F.linear(h, w.to(self.compute_dtype), b.to(self.compute_dtype) if b is not None else None)
        if self.softcap is not None:
            sc = float(self.softcap)
            logits = (logits / sc).tanh() * sc
        return logits.to(self.output_dtype)


def _as_pairs(pairs: torch.Tensor, n_states: int, head: NativeHead, name: str = "pairs") -> torch.Tensor:
    p = torch.as_tensor(pairs)
    if p.dim() != 2 or p.shape[1] != 2:
        raise ScoringError(f"{name} must have shape (E, 2) (state, target), got {tuple(p.shape)}")
    p = p.to(torch.long)
    if p.numel() > 0:
        if int(p[:, 0].min()) < 0 or int(p[:, 0].max()) >= n_states:
            raise ScoringError(f"state indices in {name} must be in [0, {n_states}), got [{int(p[:, 0].min())}, {int(p[:, 0].max())}]")
        if int(p[:, 1].min()) < 0 or int(p[:, 1].max()) >= head.vocab_size:
            raise ScoringError(
                f"target ids in {name} must be in [0, {head.vocab_size}) (trimmed valid vocab), "
                f"got [{int(p[:, 1].min())}, {int(p[:, 1].max())}]"
            )
    return p


def candidate_logits(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    rows: Optional[Sequence[int] | torch.Tensor] = None,
) -> torch.Tensor:
    """Rank-only candidate projection (C6): project only candidate weight rows.

    ``hidden`` is ``(N, d)``, ``weight`` is ``(V, d)``; with ``rows`` given,
    only those weight rows are projected, returning ``(N, len(rows))``.
    This is the raw linear primitive in the promoted input dtype — head
    compute dtype / softcap / trimming semantics are applied by
    :meth:`NativeHead.project`, which rank-mode scoring uses.
    """
    if not isinstance(hidden, torch.Tensor) or hidden.dim() != 2 or not torch.is_floating_point(hidden):
        raise ScoringError("hidden must be a 2D floating tensor (N, d)")
    if not isinstance(weight, torch.Tensor) or weight.dim() != 2:
        raise ScoringError("weight must be a 2D tensor (V, d)")
    if hidden.shape[1] != weight.shape[1]:
        raise ScoringError(f"hidden dim {hidden.shape[1]} != weight dim {weight.shape[1]}")
    w = weight
    b = bias
    if rows is not None:
        r = torch.as_tensor(rows, dtype=torch.long, device=weight.device)
        if r.dim() != 1 or (r.numel() > 0 and (int(r.min()) < 0 or int(r.max()) >= weight.shape[0])):
            raise ScoringError(f"rows must be 1D indices in [0, {weight.shape[0]})")
        w = weight[r]
        if bias is not None:
            if bias.dim() != 1 or bias.shape[0] != weight.shape[0]:
                raise ScoringError("bias must be 1D with length V")
            b = bias[r]
    return F.linear(hidden, w, b)


@dataclass
class ScoringAudit:
    """Host-side counters and optional device-side detail, kept separate from
    the timed reduction path.  ``n_lse`` counts full trimmed-vocab LSE
    reductions — exactly one per unique predictor state in exact mode and
    zero in rank mode."""

    n_lse: int = 0
    n_full_projections: int = 0
    n_candidate_projections: int = 0
    n_states_projected: int = 0
    n_candidate_rows_projected: int = 0
    n_events: int = 0
    vocab_per_projection: int = 0
    event_scores: Optional[torch.Tensor] = None  # (E,) device tensor, audit detail only

    def snapshot(self) -> dict[str, int]:
        return {
            "n_lse": self.n_lse,
            "n_full_projections": self.n_full_projections,
            "n_candidate_projections": self.n_candidate_projections,
            "n_states_projected": self.n_states_projected,
            "n_candidate_rows_projected": self.n_candidate_rows_projected,
            "n_events": self.n_events,
            "vocab_per_projection": self.vocab_per_projection,
        }


def exact_lse(hidden: torch.Tensor, head: NativeHead, *, audit: Optional[ScoringAudit] = None) -> torch.Tensor:
    """One full trimmed-vocab LSE per unique predictor state (C6).

    ``hidden`` is ``(U, d)`` unique predictor states; returns ``(U,)`` in
    ``head.output_dtype``.  Exactly ``U`` LSE reductions are executed (one row
    of a single ``logsumexp`` over the ``(U, valid_vocab)`` projection).
    """
    head.validate()
    if not isinstance(hidden, torch.Tensor) or hidden.dim() != 2:
        raise ScoringError("hidden must be a 2D tensor (U, d) of unique predictor states")
    u = hidden.shape[0]
    if u == 0:
        return torch.empty(0, dtype=head.output_dtype, device=hidden.device)
    logits = head.project(hidden)
    lse = torch.logsumexp(logits, dim=-1)
    if audit is not None:
        audit.n_lse += u
        audit.n_full_projections += 1
        audit.n_states_projected += u
        audit.vocab_per_projection = head.vocab_size
    return lse


def token_nll(
    hidden: torch.Tensor,
    head: NativeHead,
    pairs: torch.Tensor,
    *,
    audit: Optional[ScoringAudit] = None,
) -> torch.Tensor:
    """Exact conditional NLL at each actual target (C6).

    ``pairs`` is ``(E, 2)`` int64 ``(state, target)``.  Returns ``(E,)`` in loss
    precision (``head.output_dtype``): ``nll = lse[state] - logit[state,
    target]``.  One full trimmed-vocab projection and one LSE per unique state
    are computed and reused across all targets of that state.
    """
    head.validate()
    u = hidden.shape[0] if isinstance(hidden, torch.Tensor) and hidden.dim() == 2 else -1
    p = _as_pairs(pairs, u, head)
    if p.shape[0] == 0:
        if audit is not None:
            audit.n_events += 0
        return torch.empty(0, dtype=head.output_dtype, device=hidden.device)
    logits = head.project(hidden)  # (U, valid_vocab), one projection
    lse = torch.logsumexp(logits, dim=-1)  # one LSE per unique state
    target_logits = logits[p[:, 0], p[:, 1]]
    nll = lse[p[:, 0]] - target_logits
    if audit is not None:
        audit.n_lse += u
        audit.n_full_projections += 1
        audit.n_states_projected += u
        audit.vocab_per_projection = head.vocab_size
        audit.n_events += p.shape[0]
        audit.event_scores = nll
    return nll.to(head.output_dtype)


def lm_argmax(hidden: torch.Tensor, head: NativeHead) -> torch.Tensor:
    """Native LM vocabulary argmax reusing the same forward/head projection.

    Returns ``(U,)`` int64 token ids; an exact tie selects the first (lowest)
    vocabulary index, matching native ``argmax``.
    """
    logits = head.project(hidden)
    return logits.argmax(dim=-1)


def lm_match(hidden: torch.Tensor, head: NativeHead, pairs: torch.Tensor) -> torch.Tensor:
    """Per scored token, whether the native greedy argmax equals the target.

    Reuses one projection for both the argmax and the targets; returns a bool
    ``(E,)`` tensor.
    """
    u = hidden.shape[0] if isinstance(hidden, torch.Tensor) and hidden.dim() == 2 else -1
    p = _as_pairs(pairs, u, head)
    if p.shape[0] == 0:
        return torch.empty(0, dtype=torch.bool, device=hidden.device)
    am = lm_argmax(hidden, head)
    return am[p[:, 0]] == p[:, 1]


def deduplicate(keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Deduplicate selected predictor positions where safe.

    ``keys`` is a 1D int64 tensor of position keys (one per selected predictor
    position).  Returns ``(unique_keys, inverse)`` such that
    ``keys == unique_keys[inverse]``; scoring then runs once per unique state.
    """
    k = torch.as_tensor(keys, dtype=torch.long)
    if k.dim() != 1:
        raise ScoringError("keys must be a 1D tensor of predictor-position keys")
    uniq, inverse = torch.unique(k, return_inverse=True)
    return uniq, inverse.reshape(-1)


@dataclass(frozen=True)
class OptionEvents:
    """One flattened option: its scored tokens as ``(M, 2)`` ``(state, target)``
    pairs into the unique predictor-state tensor.  ``M == 0`` is an empty
    (safe) span that scores nothing."""

    option: int
    events: torch.Tensor  # (M, 2) int64

    def __post_init__(self) -> None:
        e = torch.as_tensor(self.events)
        if e.dim() != 2 or e.shape[1] != 2:
            raise ScoringError(f"option events must have shape (M, 2), got {tuple(e.shape)}")
        object.__setattr__(self, "events", e.to(torch.long))


@dataclass(frozen=True)
class QuestionSpec:
    """One question: an ordered tuple of its options (original order preserved)."""

    question_id: str
    options: tuple[OptionEvents, ...]


@dataclass
class ScoringResult:
    """Reduction of one scored batch to decisions (C6).

    ``kind`` is ``"nll"`` or ``"ranking_proxy"``.  ``option_scores[q]`` is a
    ``(n_options_q,)`` device tensor of mean per-option scores (mean
    conditional NLL over the option's actual scored tokens in exact mode; the
    negated candidate logit in rank mode).  ``winners`` is a ``(Q,)`` int64
    device tensor of winning option indices — lowest score wins, first option
    wins an exact tie; ``-1`` for a question with no options.  All values stay
    on device; use :meth:`winner_list` only on the audit/convenience path.
    """

    kind: str
    question_ids: tuple[str, ...]
    option_scores: list[torch.Tensor]
    winners: torch.Tensor
    audit: ScoringAudit

    def winner_list(self) -> list[int]:
        """Host copy of the winners (audit/convenience only, not the hot path)."""
        return self.winners.tolist()


def _flatten_events(specs: Sequence[QuestionSpec], device, head: NativeHead):
    """Flatten per-question option events into batch-wide ``(E, 2)`` pairs.

    Returns ``(all_pairs, slot, qidx_of_slot, counts, n_slots)`` where ``slot``
    maps each event to its flattened option slot and ``counts`` is the per-slot
    scored-token count (in ``head.output_dtype``).
    """
    flat_pairs: list[torch.Tensor] = []
    slot_of_event: list[int] = []
    qidx_of_slot: list[int] = []
    n_slots = 0
    for qi, q in enumerate(specs):
        for opt in q.options:
            ev = opt.events
            if ev.shape[0] > 0:
                flat_pairs.append(ev)
            for _ in range(ev.shape[0]):
                slot_of_event.append(n_slots)
            qidx_of_slot.append(qi)
            n_slots += 1
    if flat_pairs:
        all_pairs = torch.cat(flat_pairs, dim=0).to(device)
    else:
        all_pairs = torch.empty(0, 2, dtype=torch.long, device=device)
    counts = torch.tensor(
        [opt.events.shape[0] for q in specs for opt in q.options],
        dtype=head.output_dtype,
        device=device,
    )
    slot = torch.tensor(slot_of_event, dtype=torch.long, device=device)
    return all_pairs, slot, qidx_of_slot, counts, n_slots


def _validate_rank_mode(specs, all_pairs, counts, slot, qidx_of_slot, n_slots, device) -> None:
    """Rank-mode validation with a constant number of scalar host reads (no
    per-option sync): every option must have exactly one event and, per
    question, all options must share one predictor state."""
    if counts.numel() > 0 and not bool((counts == 1).all()):
        for q in specs:
            for opt in q.options:
                if opt.events.shape[0] != 1:
                    raise ScoringError(
                        f"rank mode is only valid for single-token options; question {q.question_id!r} "
                        f"option {opt.option} has {opt.events.shape[0]} scored tokens — use mode='exact'"
                    )
    if n_slots > 0 and all_pairs.shape[0] > 0:
        slot_state = torch.empty(n_slots, dtype=torch.long, device=device)
        slot_state[slot] = all_pairs[:, 0]
        q_of_slot = torch.tensor(qidx_of_slot, dtype=torch.long, device=device)
        n_q = len(specs)
        big = torch.iinfo(torch.long).max
        smin = torch.full((n_q,), big, dtype=torch.long, device=device)
        smax = torch.full((n_q,), -big, dtype=torch.long, device=device)
        smin.scatter_reduce_(0, q_of_slot, slot_state, reduce="amin", include_self=True)
        smax.scatter_reduce_(0, q_of_slot, slot_state, reduce="amax", include_self=True)
        has_opts = torch.tensor([len(q.options) > 0 for q in specs], dtype=torch.bool, device=device)
        if bool(has_opts.any()) and not bool(((smin == smax) | ~has_opts).all()):
            for qi, q in enumerate(specs):
                if len(q.options) == 0:
                    continue
                st = {int(s) for s in q.options[0].events[:, 0].tolist()} if q.options[0].events.shape[0] else set()
                for opt in q.options:
                    if int(opt.events[0, 0]) not in st:
                        raise ScoringError(
                            f"rank mode requires all options of question {q.question_id!r} to share one "
                            "predictor state (the normalizer cancels only within one state) — use mode='exact'"
                        )


def _torch_event_scores(
    hidden: torch.Tensor, head: NativeHead, all_pairs: torch.Tensor, *, mode: str, audit: ScoringAudit
) -> torch.Tensor:
    """S1 Torch/native per-event scores: exact conditional NLL (one LSE per
    unique state) in ``mode="exact"``, rank-only candidate-logit proxy (zero
    LSE) in ``mode="rank"``."""
    if mode == "exact":
        if all_pairs.shape[0] == 0:
            return torch.empty(0, dtype=head.output_dtype, device=hidden.device)
        return token_nll(hidden, head, all_pairs, audit=audit)
    # Rank-only: project only candidate weight rows, once, for all questions
    # at once; zero LSE.
    states = all_pairs[:, 0]
    cands = all_pairs[:, 1]
    used_states, s_inv = torch.unique(states, return_inverse=True)
    uniq_cands, c_inv = torch.unique(cands, return_inverse=True)
    logits = head.project(hidden[used_states], rows=uniq_cands)  # (S, K) one matmul
    pair_logits = logits[s_inv, c_inv]
    event_scores = -pair_logits.to(head.output_dtype)  # ranking proxy
    audit.n_candidate_projections += 1
    audit.n_states_projected += int(used_states.numel())
    audit.n_candidate_rows_projected += int(uniq_cands.numel())
    audit.n_events += all_pairs.shape[0]
    audit.event_scores = event_scores
    return event_scores


def _reduce_events(specs, event_scores, counts, slot, n_slots, head: NativeHead, mode: str):
    """Reduce per-event scores to per-option means and on-device winners.

    Shared by every scoring backend (I2: no reduction fork).  First option wins
    an exact tie; empty spans score NaN and never win unless all are empty.
    """
    sums = torch.zeros(n_slots, dtype=head.output_dtype, device=event_scores.device)
    if n_slots > 0 and event_scores.shape[0] > 0:
        sums.index_add_(0, slot, event_scores)
    with torch.no_grad():
        means = sums / counts  # 0/0 -> NaN for empty spans (never a winner unless all empty)
    option_scores: list[torch.Tensor] = []
    winner_parts: list[torch.Tensor] = []
    offset = 0
    inf = torch.tensor(float("inf"), dtype=head.output_dtype, device=event_scores.device)
    for q in specs:
        n = len(q.options)
        s = means[offset : offset + n]
        option_scores.append(s)
        if n == 0:
            winner_parts.append(torch.tensor([-1], dtype=torch.long, device=event_scores.device))
        else:
            decision = torch.where(torch.isnan(s), inf, s)
            winner_parts.append(decision.argmin().to(torch.long).reshape(1))
        offset += n
    winners = (
        torch.cat(winner_parts)
        if winner_parts
        else torch.empty(0, dtype=torch.long, device=event_scores.device)
    )
    return option_scores, winners


def score_questions_backend(
    backend,
    hidden: torch.Tensor,
    head: NativeHead,
    questions: Sequence[QuestionSpec],
    *,
    mode: str = "exact",
    audit: Optional[ScoringAudit] = None,
) -> ScoringResult:
    """Score a batch of questions through a scoring backend, reduce to decisions.

    Same contract as :func:`score_questions`, but the per-event scores come from
    ``backend.event_scores`` (I2: :class:`TorchScoringBackend` S1 reference or
    :class:`CudaScoringBackend` S2a/S2b kernels).  Flattening, rank-mode
    validation and the reduction to decisions are shared by every backend.

    ``hidden`` is ``(U, d)`` — the unique predictor states of the batch
    (deduplicated by the caller via :func:`deduplicate` where safe).  All
    reductions happen on device; no per-option host sync occurs.  Audit
    counters (including ``n_lse``) are recorded on the optional ``audit``.
    """
    if mode not in ("exact", "rank"):
        raise ScoringError(f"mode must be 'exact' or 'rank', got {mode!r}")
    head.validate()
    if not isinstance(hidden, torch.Tensor) or hidden.dim() != 2 or not torch.is_floating_point(hidden):
        raise ScoringError("hidden must be a 2D floating tensor (U, d) of unique predictor states")
    u = hidden.shape[0]
    if audit is None:
        audit = ScoringAudit()
    specs = list(questions)
    all_pairs, slot, qidx_of_slot, counts, n_slots = _flatten_events(specs, hidden.device, head)
    all_pairs = _as_pairs(all_pairs, u, head, name="question events")
    if mode == "rank":
        _validate_rank_mode(specs, all_pairs, counts, slot, qidx_of_slot, n_slots, hidden.device)
    event_scores = backend.event_scores(hidden, head, all_pairs, mode=mode, audit=audit)
    option_scores, winners = _reduce_events(specs, event_scores, counts, slot, n_slots, head, mode)
    return ScoringResult(
        kind=RESULT_NLL if mode == "exact" else RESULT_RANKING_PROXY,
        question_ids=tuple(q.question_id for q in specs),
        option_scores=option_scores,
        winners=winners,
        audit=audit,
    )


def score_questions(
    hidden: torch.Tensor,
    head: NativeHead,
    questions: Sequence[QuestionSpec],
    *,
    mode: str = "exact",
    audit: Optional[ScoringAudit] = None,
) -> ScoringResult:
    """Score a batch of questions in one call and reduce to decisions (C6).

    ``hidden`` is ``(U, d)`` — the unique predictor states of the batch
    (deduplicated by the caller via :func:`deduplicate` where safe), and every
    event references states by index.  ``mode="exact"`` is the native reference
    (explicitly selected): one full trimmed-vocab projection, one LSE per
    unique state, exact conditional NLL per actual target, per-option mean over
    actual scored tokens.  ``mode="rank"`` is the single-token shared-state
    rank-only proxy: candidate weight rows of all questions are projected in
    one matmul and no LSE is computed; it is rejected unless every option has
    exactly one event and all options of a question share one state.

    This is the S1 Torch/native reference backend
    (:class:`TorchScoringBackend`); see :func:`score_questions_backend` for the
    backend-pluggable entry point used by the evaluator (I2).

    All reductions happen on device; no per-option host sync occurs.  Audit
    counters (including ``n_lse``) are recorded on the optional ``audit``.
    """
    return score_questions_backend(TorchScoringBackend(), hidden, head, questions, mode=mode, audit=audit)


# --------------------------------------------------------------------------- #
# I2 — scoring backend dispatch (TODO §11 I2)                                #
#                                                                          #
# ``get_scoring_backend(name, ...)` resolves the evaluator's                  #
# ``scoring_backend`` selector.  "torch" is the S1 native/reference path     #
# (every device); "cuda" is the reviewed S2a/S2b kernel backend, dispatched   #
# ONLY on CUDA devices and loaded ONLY through the K5 local-artifact loader  #
# (official ``kernels.get_local_kernel`` on ``CORE_EVAL_LOCAL_KERNELS``).     #
# Unknown names are rejected; unsupported hardware/config raises             #
# :class:`UnsupportedBackendError` with the original error chained; only an  #
# explicit ``strict=False`` falls back to the torch backend, recording the    #
# actual used backend and reason in ``stats()``.                               #
# --------------------------------------------------------------------------- #

SCORING_BACKENDS = ("torch", "cuda")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OUTPUT_SCORING_CUDA_BINDING = _REPO_ROOT / "kernels" / "output_scoring" / "cuda" / "output_scoring.py"

#: cache of the imported reviewed S2a/S2b host module, per (path, mtime)
_OS_DEV_MODULE_CACHE: dict = {}


class TorchScoringBackend:
    """S1 Torch/native scoring backend (C6) — the explicit reference path.

    Exact mode: :func:`token_nll` (one full trimmed-vocab projection, one LSE
    per unique state, exact conditional NLL per actual target).  Rank mode:
    candidate weight rows only, zero LSE.  LM: :func:`lm_match` on the same
    selected states.  Used on every device (CPU/MPS/CUDA) and as the recorded
    fallback when ``strict=False`` and the requested backend is unavailable.
    """

    name = "torch"
    impl = "s1-native-head"

    def __init__(self) -> None:
        self.fallback_reason: Optional[str] = None

    def event_scores(self, hidden, head, pairs, *, mode, audit):
        return _torch_event_scores(hidden, head, pairs, mode=mode, audit=audit)

    def lm_matches(self, hidden, head, pairs):
        return lm_match(hidden, head, pairs)

    def lm_argmax(self, hidden, head):
        return lm_argmax(hidden, head)

    def stats(self) -> dict:
        return {
            "backend": self.name,
            "impl": self.impl,
            "requested": self.name,
            "fallback_reason": self.fallback_reason,
            "kernel_calls": 0,
            "candidate_calls": 0,
            "lse_calls": 0,
            "argmax_calls": 0,
            "last_dispatch": None,
        }


def _load_reviewed_output_scoring_module():
    """Import (and cache) the reviewed S2a/S2b host module
    ``kernels/output_scoring/cuda/output_scoring.py`` (read-only input)."""
    if not _OUTPUT_SCORING_CUDA_BINDING.is_file():
        raise UnsupportedBackendError(
            f"the reviewed S2a/S2b host binding {_OUTPUT_SCORING_CUDA_BINDING} is not "
            "present in this checkout"
        )
    key = (str(_OUTPUT_SCORING_CUDA_BINDING), _OUTPUT_SCORING_CUDA_BINDING.stat().st_mtime_ns)
    if key not in _OS_DEV_MODULE_CACHE:
        import importlib.util
        import sys

        spec = importlib.util.spec_from_file_location(
            "core_eval_output_scoring_cuda_binding", _OUTPUT_SCORING_CUDA_BINDING
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod  # dataclass decorators need sys.modules[__module__]
        spec.loader.exec_module(mod)
        _OS_DEV_MODULE_CACHE[key] = mod
    return _OS_DEV_MODULE_CACHE[key]


def _artifact_ops(pkg):
    """Find the extension ops (``candidate_scores``/``state_lse``/``state_argmax``)
    on a loaded kernel-builder artifact package."""
    for cand in (pkg, getattr(pkg, "output_scoring", None), getattr(pkg, "cuda", None)):
        if cand is not None and all(
            callable(getattr(cand, f, None)) for f in ("candidate_scores", "state_lse", "state_argmax")
        ):
            return cand
    return None


def _load_k5_artifact_ops():
    """Load the BUILT output-scoring artifact through the official K5 loader.

    ``CORE_EVAL_LOCAL_KERNELS`` points at the locally built kernel-builder
    artifact (``get_local_kernel``); no runtime compilation and no hand-copied
    ``.so`` is ever used.  Returns ``(ops, artifact_path)``; raises
    :class:`UnsupportedBackendError` with the original error chained otherwise.
    """
    local = os.environ.get("CORE_EVAL_LOCAL_KERNELS", "")
    if not local:
        raise UnsupportedBackendError(
            "scoring_backend='cuda' needs a locally BUILT kernel-builder artifact of "
            "kernels/output_scoring loaded through the official kernels loader (K5): set "
            "CORE_EVAL_LOCAL_KERNELS=<built artifact path>; no artifact is bundled and no "
            "runtime compilation is performed"
        )
    try:
        from kernels import get_local_kernel  # official HF kernels loader (K5)
    except Exception as e:
        raise UnsupportedBackendError(
            f"CORE_EVAL_LOCAL_KERNELS={local!r} set but the official `kernels` loader is "
            f"not importable: {e}"
        ) from e
    candidates = [Path(local)]
    sub = Path(local) / "kernels" / "output_scoring"
    if sub.is_dir():
        candidates.append(sub)
    last: Optional[Exception] = None
    for cand in candidates:
        try:
            pkg = get_local_kernel(cand)
        except Exception as e:
            last = e
            continue
        ops = _artifact_ops(pkg)
        if ops is not None:
            return ops, str(cand)
        last = UnsupportedBackendError(
            f"artifact at {cand} does not expose candidate_scores/state_lse/state_argmax"
        )
    raise UnsupportedBackendError(
        f"official get_local_kernel failed for all candidate paths "
        f"{[str(c) for c in candidates]} (K5 build pending?): {last}"
    ) from last


class CudaScoringBackend:
    """Reviewed S2a/S2b output-scoring kernel backend (CUDA devices only).

    Connects the kernel ops to the actual selected hidden states (no full
    projection, no second trunk forward): exact conditional NLL per actual
    target via :func:`exact_state_lse` (ONE streamed full trimmed-vocab LSE per
    UNIQUE predictor state, reused across all its targets) plus the S2a
    candidate op for the per-pair target logits; rank mode = the candidate op
    only (``n_lse == 0``); LM decisions via :func:`exact_lm_argmax` on the
    selected states.  The kernel extension is the K5-built local artifact
    (``CORE_EVAL_LOCAL_KERNELS`` + ``get_local_kernel``) injected into the
    reviewed host module, whose plans/routing/stats then drive the artifact
    kernels; a tiny warmup dispatch at load separates load errors from
    per-batch exec errors and surfaces the original error chained.
    """

    name = "cuda"

    def __init__(self, *, device=None):
        dev = torch.device(device) if device is not None else torch.device("cuda")
        cuda_ok = False
        try:
            cuda_ok = bool(torch.cuda.is_available()) and torch.cuda.device_count() > 0
        except Exception:
            cuda_ok = False
        if dev.type != "cuda" or not cuda_ok:
            raise UnsupportedBackendError(
                f"scoring_backend='cuda' dispatches the reviewed S2a/S2b output-scoring CUDA "
                f"kernels, which execute ONLY on CUDA devices; got device={dev}, "
                f"torch.cuda.is_available()={cuda_ok}; use scoring_backend='torch' (the S1 "
                "native/reference path) on this hardware — no fallback is performed silently"
            )
        self.device = dev
        self.module = _load_reviewed_output_scoring_module()
        ops, self.artifact = _load_k5_artifact_ops()
        self.impl = f"k5-local-artifact({self.artifact})"
        # the K5 artifact provides the extension ops; inject it into the reviewed
        # host module so its plans/routing/stats drive the artifact kernels
        self.module._ext = ops
        self.module._get_extension = lambda: ops
        self._warmup()

    def _warmup(self) -> None:
        """One tiny dispatch per op at load: proves the artifact kernels really
        execute and surfaces original errors chained, before any batch."""
        try:
            d = 8
            h = torch.zeros(2, d, device=self.device)
            w = torch.zeros(4, d, device=self.device)
            s = torch.tensor([0, 1], dtype=torch.long, device=self.device)
            t = torch.tensor([0, 1], dtype=torch.long, device=self.device)
            self.module.candidate_scores(
                h, w, s, t, valid_vocab=4, compute_dtype=torch.float32, output_dtype=torch.float32
            )
            self.module.exact_state_lse(
                h, w, valid_vocab=4, compute_dtype=torch.float32, output_dtype=torch.float32
            )
            self.module.exact_lm_argmax(
                h, w, valid_vocab=4, compute_dtype=torch.float32, output_dtype=torch.float32
            )
        except Exception as e:
            raise UnsupportedBackendError(
                f"cuda scoring backend load/exec probe failed (artifact={self.artifact}): "
                f"{type(e).__name__}: {e}"
            ) from e
        self._warmup_calls = int(self.module.kernel_stats()["kernel_calls"])

    def _head_kwargs(self, head: NativeHead) -> dict:
        return dict(
            bias=head.bias,
            valid_vocab=head.valid_vocab,
            compute_dtype=head.compute_dtype,
            output_dtype=head.output_dtype,
            softcap=head.softcap,
        )

    def event_scores(self, hidden, head, pairs, *, mode, audit):
        """Per-event scores from the S2a/S2b kernels: exact ``nll =
        lse[state] - logit[state, target]`` (one LSE per unique state) or the
        negated candidate logit in rank mode (zero LSE)."""
        head.validate()
        mod = self.module
        s = torch.as_tensor(pairs[:, 0], dtype=torch.long, device=hidden.device)
        t = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=hidden.device)
        kw = self._head_kwargs(head)
        if mode == "exact":
            if pairs.shape[0] == 0:
                return torch.empty(0, dtype=head.output_dtype, device=hidden.device)
            res = mod.exact_token_nll(hidden, head.weight, s, t, **kw)
            audit.n_lse += int(res.plan.n_lse)  # == n_unique_states: one per unique state
            audit.n_full_projections += 1
            audit.n_states_projected += int(res.plan.n_unique_states)
            audit.vocab_per_projection = head.vocab_size
            audit.n_events += int(res.plan.n_pairs)
            audit.event_scores = res.nll
            return res.nll
        res = mod.candidate_scores(hidden, head.weight, s, t, **kw)
        n_uniq_cands = int(torch.unique(t).numel()) if t.numel() else 0
        audit.n_candidate_projections += 1
        audit.n_states_projected += int(res.plan.n_states)
        audit.n_candidate_rows_projected += n_uniq_cands
        audit.n_events += int(res.plan.n_pairs)
        event_scores = -res.logits.to(head.output_dtype)
        audit.event_scores = event_scores
        return event_scores

    def lm_argmax(self, hidden, head):
        head.validate()
        if hidden.shape[0] == 0:
            return torch.empty(0, dtype=torch.long, device=hidden.device)
        return self.module.exact_lm_argmax(hidden, head.weight, **self._head_kwargs(head)).argmax

    def lm_matches(self, hidden, head, pairs):
        """Native LM greedy argmax per unique state (streamed, first index wins
        ties), matched against the actual targets — no repeated trunk pass."""
        head.validate()
        if pairs.shape[0] == 0:
            return torch.empty(0, dtype=torch.bool, device=hidden.device)
        am = self.lm_argmax(hidden, head)
        s = torch.as_tensor(pairs[:, 0], dtype=torch.long, device=hidden.device)
        t = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=hidden.device)
        return am[s] == t

    def stats(self) -> dict:
        ks = self.module.kernel_stats()
        return {
            "backend": self.name,
            "impl": self.impl,
            "requested": self.name,
            "fallback_reason": None,
            "artifact": self.artifact,
            "kernel_calls": int(ks["kernel_calls"]),
            "candidate_calls": int(ks["candidate_calls"]),
            "lse_calls": int(ks["lse_calls"]),
            "argmax_calls": int(ks["argmax_calls"]),
            "last_dispatch": ks["last_dispatch"],
            "warmup_kernel_calls": int(getattr(self, "_warmup_calls", 0)),
        }


def get_scoring_backend(name, *, device=None, strict: bool = True):
    """Resolve a ``scoring_backend`` name to a scoring backend (I2 dispatch).

    ``"torch"`` -> :class:`TorchScoringBackend` (S1 native/reference, any
    device); ``"cuda"`` -> :class:`CudaScoringBackend` (S2a/S2b kernels, CUDA
    devices only, K5 local artifact).  Unknown names raise ``ValueError``;
    an unavailable ``"cuda"`` backend raises :class:`UnsupportedBackendError`
    with the original error chained when ``strict`` (the default); with
    ``strict=False`` it falls back to the torch backend and records the actual
    used backend + reason in ``stats()["fallback_reason"]``.
    """
    if name == "torch":
        return TorchScoringBackend()
    if name == "cuda":
        try:
            return CudaScoringBackend(device=device)
        except UnsupportedBackendError as e:
            if strict:
                raise
            b = TorchScoringBackend()
            b.fallback_reason = (
                f"requested scoring_backend='cuda' is unavailable ({e}); using the S1 "
                "torch/native reference scoring path"
            )
            return b
    raise ValueError(f"unknown scoring_backend {name!r}; supported: {list(SCORING_BACKENDS)}")


@dataclass(frozen=True)
class ProxyComparison:
    """Audit-side comparison of an exact (``nll``) result and a rank-only
    (``ranking_proxy``) result.  The two differ by an additive constant (the
    per-state LSE), so they are compared via winner agreement and
    additive-invariant gaps/margins; near-tie flips are measured, not hidden."""

    n_questions: int
    winner_agreements: int
    n_flips: int
    flips: tuple[tuple[str, int, int], ...]  # (question_id, exact winner, proxy winner)
    near_ties: tuple[tuple[str, float], ...]  # (question_id, winner margin below tol)
    max_gap_drift: float  # max |exact gap - proxy gap| over questions with >= 2 options


def compare_results(
    exact: ScoringResult,
    proxy: ScoringResult,
    *,
    near_tie_tol: float = 1e-5,
) -> ProxyComparison:
    """Compare exact vs rank-only results in an additive-invariant way.

    Host-side audit helper (transfers minimal aggregates only): per question,
    the winner margin is the gap between the two lowest option scores, which is
    invariant to the additive per-state LSE difference between the two result
    kinds.  A *flip* is a winner disagreement; a *near tie* is a margin below
    ``near_tie_tol``.  Both are reported explicitly.
    """
    if exact.kind != RESULT_NLL or proxy.kind != RESULT_RANKING_PROXY:
        raise ScoringError(
            f"compare_results expects an exact ({RESULT_NLL!r}) and a rank-only "
            f"({RESULT_RANKING_PROXY!r}) result, got {exact.kind!r} vs {proxy.kind!r}"
        )
    if exact.question_ids != proxy.question_ids:
        raise ScoringError("results cover different questions")
    flips: list[tuple[str, int, int]] = []
    near_ties: list[tuple[str, float]] = []
    agreements = 0
    max_drift = 0.0
    for qid, es, ps in zip(exact.question_ids, exact.option_scores, proxy.option_scores):
        ew = int(exact.winners[exact.question_ids.index(qid)])
        pw = int(proxy.winners[proxy.question_ids.index(qid)])
        if ew == pw:
            agreements += 1
        else:
            flips.append((qid, ew, pw))
        if es.numel() >= 2:
            e_sorted = torch.sort(es[~torch.isnan(es)] if bool(torch.isnan(es).any()) else es).values
            p_sorted = torch.sort(ps[~torch.isnan(ps)] if bool(torch.isnan(ps).any()) else ps).values
            if e_sorted.numel() >= 2 and p_sorted.numel() >= 2:
                e_gap = float(e_sorted[1] - e_sorted[0])
                p_gap = float(p_sorted[1] - p_sorted[0])
                max_drift = max(max_drift, abs(e_gap - p_gap))
                if min(e_gap, p_gap) < near_tie_tol:
                    near_ties.append((qid, min(e_gap, p_gap)))
    return ProxyComparison(
        n_questions=len(exact.question_ids),
        winner_agreements=agreements,
        n_flips=len(flips),
        flips=tuple(flips),
        near_ties=tuple(near_ties),
        max_gap_drift=max_drift,
    )
