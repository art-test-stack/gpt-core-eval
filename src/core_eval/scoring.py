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
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

__all__ = [
    "NativeHead",
    "ScoringError",
    "UnsupportedHeadError",
    "ScoringAudit",
    "OptionEvents",
    "QuestionSpec",
    "ScoringResult",
    "ProxyComparison",
    "RESULT_NLL",
    "RESULT_RANKING_PROXY",
    "candidate_logits",
    "exact_lse",
    "token_nll",
    "lm_argmax",
    "lm_match",
    "deduplicate",
    "score_questions",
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

    All reductions happen on device; no per-option host sync occurs.  Audit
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
        all_pairs = torch.cat(flat_pairs, dim=0).to(hidden.device)
    else:
        all_pairs = torch.empty(0, 2, dtype=torch.long, device=hidden.device)
    all_pairs = _as_pairs(all_pairs, u, head, name="question events")

    counts = torch.tensor(
        [opt.events.shape[0] for q in specs for opt in q.options],
        dtype=head.output_dtype,
        device=hidden.device,
    )
    slot = torch.tensor(slot_of_event, dtype=torch.long, device=hidden.device)

    if mode == "rank":
        # Device-side validation with a constant number of scalar host reads
        # (no per-option sync): every option must have exactly one event and,
        # per question, all options must share one predictor state.
        if counts.numel() > 0 and not bool((counts == 1).all()):
            for q in specs:
                for opt in q.options:
                    if opt.events.shape[0] != 1:
                        raise ScoringError(
                            f"rank mode is only valid for single-token options; question {q.question_id!r} "
                            f"option {opt.option} has {opt.events.shape[0]} scored tokens — use mode='exact'"
                        )
        if n_slots > 0 and all_pairs.shape[0] > 0:
            slot_state = torch.empty(n_slots, dtype=torch.long, device=hidden.device)
            slot_state[slot] = all_pairs[:, 0]
            q_of_slot = torch.tensor(qidx_of_slot, dtype=torch.long, device=hidden.device)
            n_q = len(specs)
            big = torch.iinfo(torch.long).max
            smin = torch.full((n_q,), big, dtype=torch.long, device=hidden.device)
            smax = torch.full((n_q,), -big, dtype=torch.long, device=hidden.device)
            smin.scatter_reduce_(0, q_of_slot, slot_state, reduce="amin", include_self=True)
            smax.scatter_reduce_(0, q_of_slot, slot_state, reduce="amax", include_self=True)
            has_opts = torch.tensor([len(q.options) > 0 for q in specs], dtype=torch.bool, device=hidden.device)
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

    if mode == "exact":
        if all_pairs.shape[0] == 0:
            event_scores = torch.empty(0, dtype=head.output_dtype, device=hidden.device)
            audit.n_events += 0
        else:
            event_scores = token_nll(hidden, head, all_pairs, audit=audit)
        sums = torch.zeros(n_slots, dtype=head.output_dtype, device=hidden.device)
        if n_slots > 0 and event_scores.shape[0] > 0:
            sums.index_add_(0, slot, event_scores)
        with torch.no_grad():
            means = sums / counts  # 0/0 -> NaN for empty spans (never a winner unless all empty)
    else:
        # Rank-only: project only candidate weight rows, once, for all
        # questions at once; zero LSE.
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
        sums = torch.zeros(n_slots, dtype=head.output_dtype, device=hidden.device)
        if n_slots > 0 and event_scores.shape[0] > 0:
            sums.index_add_(0, slot, event_scores)
        with torch.no_grad():
            means = sums / counts

    # Per-question option score tensors and on-device winners (first wins ties).
    option_scores: list[torch.Tensor] = []
    winner_parts: list[torch.Tensor] = []
    offset = 0
    inf = torch.tensor(float("inf"), dtype=head.output_dtype, device=hidden.device)
    for q in specs:
        n = len(q.options)
        s = means[offset : offset + n]
        option_scores.append(s)
        if n == 0:
            winner_parts.append(torch.tensor([-1], dtype=torch.long, device=hidden.device))
        else:
            decision = torch.where(torch.isnan(s), inf, s)
            winner_parts.append(decision.argmin().to(torch.long).reshape(1))
        offset += n
    winners = (
        torch.cat(winner_parts)
        if winner_parts
        else torch.empty(0, dtype=torch.long, device=hidden.device)
    )
    return ScoringResult(
        kind=RESULT_NLL if mode == "exact" else RESULT_RANKING_PROXY,
        question_ids=tuple(q.question_id for q in specs),
        option_scores=option_scores,
        winners=winners,
        audit=audit,
    )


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
