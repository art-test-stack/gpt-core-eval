"""E1+E2 — the functional CORE evaluator: ordinary AND packed strategies (contract C7; TODO §8, §14).

Public entry point:

    evaluate(model, tokenizer, dataset, *, device, cap=None, max_rows=4,
             max_context=258, strategy="ordinary"|"packed",
             attention_backend="torch", scoring="exact", strict=True,
             audit=False, rank_id=0, world_size=1) -> EvalResult

Pipeline (one evaluator, ONE scoring/result-assembly path for every
batching strategy and degree — single-question, cross-question ordinary and
shared-prefix packed differ only in the L1 layout planner):

1. ``dataset`` is one prepared dataset/config consumed through the D2/D3
   runtime loader (:func:`core_eval.data.load_prepared`) — a
   :class:`~core_eval.data.PreparedDataset`, an ``ArtifactRef``, a
   ``(source, config)`` pair or a bare source path (config ``"full"``, or
   ``cap16``/``cap500`` selected by ``cap``).
2. The flattened prepared rows of this rank's questions are planned into
   bounded batches: ``strategy="ordinary"`` uses L1
   :func:`core_eval.layout.plan_ordinary` (right-padded cross-question
   batches); ``strategy="packed"`` uses L1
   :func:`core_eval.layout.plan_packed` / :func:`core_eval.layout.pack_shared_prefix`
   (contiguous shared-prefix packing: the shared prompt tokens of one
   question are stored exactly once, branch-local logical positions, compact
   segments + exact score map; other questions ride along as isolated
   independent rows in the same forward).  Both respect <= ``max_rows`` rows
   per forward including expanded options, logical context <=
   ``max_context`` and <= model capacity; the packed physical width is
   bounded by ``max_width`` and recorded separately from the logical
   context.  Oversize rows/questions are cropped and recorded, never silently
   skipped.
3. Each batch is executed with ONE native trunk forward per batch through the
   A1 :class:`~core_eval.model.ModelAdapter`
   (:meth:`~core_eval.model.ModelAdapter.forward_hidden`).  Packed batches
   run as a single row ``(1, T)`` with ``segments`` + branch-local
   ``positions`` passed through the C4 capability; ordinary batches run as
   ``(B, W)``.  With ``attention_backend="torch"`` the L1 C5 oracle
   (:func:`core_eval.attention.shared_prefix_attn`) is substituted for the
   native attention call (restored on normal and exceptional exit by the
   adapter); for ordinary right-padded batches the two are mathematically
   equivalent (pads sit past every valid causal position), which the tests
   verify; ``"native"`` runs the model's own attention.  I1 (TODO §11):
   ``attention_backend="metal"`` substitutes the reviewed K4a native Metal op
   (``kernels/shared_prefix_attn/metal/``, MPS only) through
   :func:`core_eval.attention.get_attention_backend`; it consumes the original
   contiguous unique Q/K/V of the C5 contract with the batch's compact
   segments/positions transferred to the device once per batch, and the
   actual used backend plus kernel-execution counts are recorded in
   :attr:`EvalResult.attention_backend_detail`.  Unknown backend names are
   rejected; unsupported hardware/config raises
   :class:`~core_eval.attention.UnsupportedBackendError` with the original
   error chained (no silent fallback).
4. Scoring goes through ONE backend-pluggable path, identically for both
   strategies (no fork): the selected predictor positions are read from the
   batch (ordinary: row/col pairs; packed: the exact ``score_map``),
   deduplicated by :meth:`core_eval.model.ModelAdapter.select_hidden` (a
   shared predictor — e.g. the final shared-prompt token serving every
   single-token option — is projected once), then scored by
   :func:`core_eval.scoring.score_questions_backend` with the resolved
   ``scoring_backend`` (I2, TODO §11) over the native head contract
   (:class:`core_eval.scoring.NativeHead` built from the adapter
   capabilities), ``mode="exact"``: one LSE per unique predictor state,
   exact conditional NLL per actual target.  ``scoring_backend="torch"``
   (default) is the S1 native/reference path on every device;
   ``scoring_backend="cuda"`` dispatches the reviewed S2a/S2b output-scoring
   kernels (``kernels/output_scoring/cuda/``) on CUDA devices only, loaded
   through the K5 local-artifact loader (``CORE_EVAL_LOCAL_KERNELS`` +
   ``get_local_kernel``); unknown names are rejected and an unavailable
   backend raises with the original error chained (strict), or falls back to
   the torch backend with the actual used backend/reason recorded
   (``strict=False``).  LM questions are decided by the backend's
   ``lm_argmax`` (native greedy argmax over the scored span) reusing the
   same trunk forward — no repeat trunk, no full projection.  All
   reductions stay on device; the only host syncs are the final aggregate
   lists (winners/correctness), never per-token ``.item()``/``.tolist()`` in
   the timed path.  Actual scoring work is counted
   (:attr:`ExecutionCounts.scoring_lse` / ``scoring_events`` /
   ``scoring_states`` / ``scoring_candidate_rows``) and the actual used
   backend lands in :attr:`EvalResult.scoring_backend_detail`.
5. Results are assembled per ACTUAL question/task IDs (questions split across
   microbatches are reassembled through the
   :func:`core_eval.layout.question_row_index` map): mc/schema winner =
   lowest mean conditional NLL over the option's actual scored tokens, first
   option wins an exact tie; lm = every scored token matched by the greedy
   argmax.  Per-task accuracy ``a_t`` over evaluated questions, stock
   centered score ``c_t = (a_t - b_t)/(1 - b_t)`` with ``b_t`` the manifest
   random baseline (stored as a fraction), and ``CORE = mean_t(c_t)`` —
   standard equal-task aggregation.

Execution counts track actual unique vs ordinary token counts
(:attr:`ExecutionCounts.unique_tokens` vs :attr:`ExecutionCounts.logical_tokens`),
actual forwards/head calls/attention calls and the packed physical width.

Distributed: :func:`shard_question_ids` gives each rank a disjoint, stable
set of question IDs (stride over the prepared question order — exactly the
stock ``range(rank, len(data), world_size)`` dispatch); :func:`combine_results`
performs the global aggregation from the actual per-task correct/evaluated
counts (never an average of rank averages) and is correct for uneven and
empty shards.  Audit mode (opt-in) captures per-question input identity,
spans, selected logits/NLLs/winners and provenance, kept separate from the
timed path; audit records are concatenated across ranks by
:func:`combine_results` when requested.

Eval mode is set for the whole run and the previous train/eval state is
restored on normal AND exceptional exit.  The package never imports
``transformers`` or GPT-Lab — the runtime stays model-agnostic; pass a
:class:`~core_eval.model.ModelAdapter` as ``model`` for non-HF families.

R2 (opt-in stratified selection, estimators and uncertainty — TODO §12; stock
protocol is UNCHANGED unless opted in):

* ``evaluate(..., ranks=<sidecar name or path>, stratified_cap=n)`` selects, per
  task, the prepared full-population rows whose R1 rank is ``<= min(n, N_t)``
  (nested: larger caps include smaller caps), keyed by stable ``question_id``.
  Row/option/score identity is preserved (selection happens on the prepared
  full rows after the cache-first load), and rank-only changes never invalidate
  the prepared cache (the C2 fingerprint excludes them by design).  The
  selection protocol, rank artifact fingerprint (content hash + file hashes +
  dataset fingerprint), cap, seed, and actual sample/population/coverage counts
  are tracked in :attr:`EvalResult.stratified`; missing strata are reported
  explicitly and a too-small cap for full stratum coverage is exposed as an
  incomplete (not falsely unbiased) estimate, never silently filled from other
  strata.
* Estimators (computed from the same per-question results — NO extra forward):
  per task ``a_hat_t = sum_h (N_th/N_t) a_hat_th`` with full population sizes
  ``N_t``/``N_{t,h}`` from verified sidecar+manifest metadata (never sample
  counts), ``c_t = (a_hat_t - b_t)/(1 - b_t)``; standard equal-task CORE remains
  the default.  Opt-in ``alpha`` gives ``w_t(alpha)=N_t^alpha/sum_j(N_j^alpha)``
  and ``C_alpha = sum_t w_t c_t`` (alpha=0 equal-task, alpha=1
  population-weighted), labeled separately in :attr:`EvalResult.weighted`;
  :meth:`EvalResult.core_at_alpha` / :meth:`StratifiedReport.c_at_alpha`
  recompute another alpha from the same results without inference.  Weights
  normalize over the explicitly evaluated task set.
* Finite-population variance per task
  ``Var(a_hat_t) = sum_h (N_th/N_t)^2 (1 - n_th/N_th) s_th^2 / n_th`` (census
  strata contribute zero; ``s_th^2`` the binary sample variance), aggregated as
  ``Var = sum_t (w_t/(1-b_t))^2 Var(a_hat_t)``; SE and a clearly labeled
  approximate interval are reported only when estimable (n=0 or noncensus n=1
  strata lack variance info; skipped examples break the fixed-n design).  This
  SE is ESTIMATION uncertainty of the sampling design only — it does not include
  numerical kernel drift or model-to-model paired change.  Full-population
  (cap >= N_t) alpha=0 equals stock full CORE for the same inputs/demos.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import torch

from . import data as D
from .attention import UnsupportedBackendError, get_attention_backend, shared_prefix_attn  # noqa: F401
from .data import CONFIG_CAPS, LoadStats, PreparedDataset
from .layout import (
    MAX_LOGICAL_CONTEXT,
    MAX_ROWS_PER_FORWARD,
    PackedBatch,
    plan_ordinary,
    plan_packed,
    question_row_index,
)
from .model import ModelAdapter
from .scoring import (
    NativeHead,
    OptionEvents,
    QuestionSpec,
    SCORING_BACKENDS,
    ScoringAudit,
    get_scoring_backend,
    score_questions_backend,
)

__all__ = [
    "EvaluatorError",
    "TaskAggregate",
    "ExecutionCounts",
    "QuestionAudit",
    "EvalResult",
    "StratumReport",
    "StratifiedTaskReport",
    "StratifiedReport",
    "task_weights",
    "weighted_core_alpha",
    "shard_question_ids",
    "combine_results",
    "evaluate",
]


class EvaluatorError(ValueError):
    """Evaluator input violates the C7 contract."""


# At most 65,536 diagnostic scalars (256 KiB in FP32), across all ranks.
_MAX_AUDIT_LOGIT_VALUES = 65_536


# --------------------------------------------------------------------------- #
# Result types (C7)                                                           #
# --------------------------------------------------------------------------- #


@dataclass
class TaskAggregate:
    """Per-task aggregate from ACTUAL evaluated questions of this result."""

    task: str
    kind: str
    n_evaluated: int    # denominator: questions actually scored
    n_correct: int      # numerator: questions answered correctly
    a_t: float          # accuracy = n_correct / n_evaluated (nan if none)
    b_t: float          # stock random baseline from the manifest (fraction)
    c_t: float          # centered score (a_t - b_t) / (1 - b_t)
    N_t: int = 0        # full population from the manifest (informational)
    n_selected: int = 0  # config selection size from the manifest


# --------------------------------------------------------------------------- #
# R2 — stratified estimators, population weighting, finite-population        #
# variance (opt-in; stock aggregation above is unchanged)                     #
# --------------------------------------------------------------------------- #


def _validate_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not math.isfinite(alpha) or alpha < 0:
        raise EvaluatorError(f"alpha must be finite and >= 0, got {alpha}")
    return alpha


def task_weights(n_ts: Mapping[str, int], alpha: float, tasks: Sequence[str]) -> dict[str, float]:
    """``w_t(alpha) = N_t^alpha / sum_j(N_j^alpha)`` over the explicitly given
    task set (the evaluated tasks).  ``N_t`` is the FULL population size from
    verified metadata (manifest/sidecar) — never a sample count.  ``alpha=0``
    gives equal-task weights 1/|tasks|; ``alpha=1`` population-weighted."""
    alpha = _validate_alpha(alpha)
    sel = list(tasks)
    if not sel:
        raise EvaluatorError("task_weights needs a non-empty task set")
    raw = {t: (1.0 if alpha == 0.0 else float(n_ts.get(t, 0)) ** alpha) for t in sel}
    s = sum(raw.values())
    if not s > 0:
        raise EvaluatorError(f"degenerate weights: sum N_t^{alpha} == 0 over {sel}")
    return {t: raw[t] / s for t in sel}


def weighted_core_alpha(
    per_task: Mapping[str, TaskAggregate], alpha: float
) -> tuple[float, dict[str, float]]:
    """Opt-in weighted CORE ``C_alpha = sum_t w_t c_t`` over the explicitly
    EVALUATED task set (``n_evaluated > 0``), with ``w_t(alpha)`` from
    :func:`task_weights` using manifest population sizes ``N_t``.

    ``alpha=0`` reproduces the standard equal-task CORE; ``alpha=1`` is
    population-weighted centered CORE.  Pure post-processing of per-task
    results — no inference.  Returns ``(C_alpha, weights)``.
    """
    alpha = _validate_alpha(alpha)
    ev = [t for t, ta in per_task.items() if ta.n_evaluated > 0]
    if not ev:
        return float("nan"), {}
    w = task_weights({t: per_task[t].N_t for t in ev}, alpha, ev)
    c = float(sum(w[t] * per_task[t].c_t for t in ev))
    return c, w


@dataclass
class StratumReport:
    """Per-stratum counts and estimate for one task (R2)."""

    stratum: int
    N_th: int          # full stratum population (verified metadata, not sample)
    n_selected: int    # planned by the cap (ranks <= min(cap, N_t)) in this shard
    n_evaluated: int   # actually scored
    n_correct: int
    n_skipped: int     # selected but unscorable (crop) — breaks the fixed-n design
    a_hat_th: float    # stratum accuracy = n_correct / n_evaluated (nan if none)


@dataclass
class StratifiedTaskReport:
    """Per-task stratified estimate (R2 opt-in protocol)."""

    task: str
    kind: str
    N_t: int                 # full task population (manifest, verified vs sidecar)
    b_t: float               # stock random baseline
    strata: list[StratumReport]
    n_selected: int
    n_evaluated: int
    n_correct: int
    n_skipped: int
    raw_a_t: float           # plain sample accuracy n_correct/n_evaluated (provenance)
    a_hat_t: float           # stratified estimate sum_h (N_th/N_t) a_hat_th (partial if incomplete)
    c_t: float               # centered (a_hat_t - b_t)/(1 - b_t)
    coverage: float          # sum of N_th over cap-covered strata / N_t
    complete: bool           # every stratum cap-covered and evaluated
    missing_strata: list[int]    # selected but not evaluated (skipped)
    uncovered_strata: list[int]  # not entered by the cap (cap too small for full coverage)
    var_a: float             # finite-population Var(a_hat_t); nan when not estimable
    var_reason: str          # "" when estimable


@dataclass
class StratifiedReport:
    """R2 opt-in stratified protocol report (estimation uncertainty only — NOT
    numerical kernel drift, NOT model-to-model paired change).

    Tracks the selected protocol, the rank artifact fingerprint, cap, seed and
    the actual sample/population/coverage counts.  ``c_alpha`` is the aggregate
    ``C_alpha = sum_t w_t c_t`` over the evaluated task set with stratified
    ``c_t``; ``var``/``se``/``interval95`` are the finite-population sampling
    uncertainty, reported only when estimable (``estimable``)."""

    protocol: str                      # "stratified"
    ranks_name: str
    ranks_path: str
    rank_content_sha256: str           # rank artifact fingerprint (content hash)
    rank_files: tuple                  # per-file sha256 records from the sidecar
    dataset_fingerprint: str
    dataset_content_sha256: str
    seed: Optional[int]
    cap: int                           # stratified per-task cap n
    alpha: float
    per_task: dict[str, StratifiedTaskReport]
    c_alpha: float
    weights: dict[str, float]
    var: float                         # aggregate FPC estimate; nan when undefined
    se: float                          # sqrt(var)
    interval95: Optional[tuple[float, float]]  # approximate 95% interval, labeled
    estimable: bool
    warnings: list[str]
    n_selected: int                    # total selected questions (this result/shard set)
    n_population: int                  # total full population over reported tasks
    sidecar: object = None             # core_eval.data.RankSidecar (for combine_results)

    def c_at_alpha(self, alpha: float) -> float:
        """Recompute ``C_alpha`` for another alpha from the SAME stratified task
        results — no inference, no extra forward."""
        alpha = _validate_alpha(alpha)
        ev = [t for t, r in self.per_task.items() if r.n_evaluated > 0]
        if not ev:
            return float("nan")
        w = task_weights({t: self.per_task[t].N_t for t in ev}, alpha, ev)
        return float(sum(w[t] * self.per_task[t].c_t for t in ev))


@dataclass
class ExecutionCounts:
    """Actual execution counts (instrumented, not planned)."""

    batches: int = 0           # planned batches
    forwards: int = 0          # native trunk forwards executed
    head_calls: int = 0        # head projection calls executed (S1 path + audit native head)
    projected_states: int = 0  # unique predictor states projected (selected positions only)
    attention_calls: int = 0   # substituted attention calls (torch backend)
    rows: int = 0              # flattened rows executed
    questions_evaluated: int = 0
    questions_skipped: int = 0
    cropped_rows: int = 0
    logical_tokens: int = 0    # sum of real row lengths (the ORDINARY token count)
    unique_tokens: int = 0     # tokens actually fed to the trunk (packed: unique physical
                               # width per batch, prefix shared once; ordinary: == logical)
    max_width: int = 0         # max padded/physical width (separate from logical context)
    # I2: actual scoring work (from the ScoringAudit, not planned): full-vocab
    # LSE normalizations (one per unique predictor state in exact mode, 0 rank),
    # scored (state, target) events / candidate pairs, unique states projected,
    # unique candidate weight rows projected (rank mode)
    scoring_lse: int = 0
    scoring_events: int = 0
    scoring_states: int = 0
    scoring_candidate_rows: int = 0


@dataclass
class QuestionAudit:
    """Opt-in audit record for one evaluated question (kept off the timed path)."""

    question_id: str
    task: str
    kind: str
    gold: int
    n_options: int
    winner: int                  # mc/schema winning option; -1 for lm
    correct: bool
    option_scores: list[float]   # NLL means or explicitly labeled ranking proxies
    score_spans: list[tuple[int, int]]
    token_ids: list[list[int]]   # per option (effective, post-crop rows)
    cropped: list[bool]
    batch_rows: list[tuple[int, int]]  # (batch_idx, row_idx) per option
    event_nlls: list[float]      # per scored token, in span order
    greedy_tokens: list[int]     # per scored token, native argmax (lm decision trace)
    selected_logits: Optional[list[list[float]]] = None  # tiny diagnostics only, full vocab per state
    option_ids: list[int] = field(default_factory=list)  # aligned with token_ids/score_spans
    score_kind: str = "nll"                         # "nll" | "ranking_proxy"


@dataclass
class EvalResult:
    """C7 result: aggregates + execution counts; audit only when requested.

    R2 opt-in fields: ``selection`` is ``"stock"`` unless a rank sidecar was
    passed; ``stratified`` carries the stratified estimators/uncertainty report
    (None for the stock protocol); ``weighted`` carries the separately labeled
    opt-in ``C_alpha`` metric when ``alpha`` was requested (None otherwise).
    """

    core: float
    per_task: dict[str, TaskAggregate]  # task order = manifest order
    counts: ExecutionCounts
    audit: Optional[list[QuestionAudit]]
    skipped: list[dict]   # explicit skip reporting (unscorable questions)
    cropped: list[dict]   # explicit crop reporting (cropped rows)
    warnings: list[str]
    config: str
    strategy: str
    attention_backend: str
    scoring: str
    rank_id: int
    world_size: int
    load: dict            # loader provenance (fingerprint, cache hit, backend)
    attention_backend_detail: Optional[dict] = None  # I1: actual used backend +
    # execution evidence (impl, kernel_imported/kernel_executed/kernel_calls from the
    # K4a binding's kernel_stats, python_calls, metadata_transfers, batches)
    scoring_backend: str = "torch"                  # I2: ACTUAL used scoring backend
    scoring_backend_detail: Optional[dict] = None   # I2: requested backend, impl,
    # artifact, fallback_reason (strict=False fallback), kernel dispatch counts
    # (kernel_calls/candidate_calls/lse_calls/argmax_calls/last_dispatch from the
    # S2a/S2b binding's kernel_stats, warmup_kernel_calls)
    selection: str = "stock"                        # "stock" | "stratified" (R2 opt-in)
    stratified: Optional[StratifiedReport] = None   # R2 opt-in report
    weighted: Optional[dict] = None                 # {"alpha", "C_alpha", "weights", "label"}

    def core_at_alpha(self, alpha: float) -> float:
        """Recompute the opt-in weighted CORE ``C_alpha`` for another alpha from
        this result's per-task aggregates — pure post-processing, NO inference
        (no extra forward).  ``alpha=0`` == the standard equal-task ``core``."""
        c, _w = weighted_core_alpha(self.per_task, alpha)
        return c


# --------------------------------------------------------------------------- #
# Distributed sharding (disjoint stable question IDs per rank)                #
# --------------------------------------------------------------------------- #


def shard_question_ids(
    question_ids: Sequence[str], rank_id: int, world_size: int
) -> list[str]:
    """Stride-shard the prepared question order: rank ``r`` gets indices
    ``r, r+world_size, ...`` — the stock ``range(rank, len(data), world_size)``
    dispatch over stable question IDs.  Shards are disjoint and cover all IDs.
    """
    if world_size < 1 or not 0 <= rank_id < world_size:
        raise EvaluatorError(
            f"need 0 <= rank_id < world_size, got rank_id={rank_id}, world_size={world_size}"
        )
    return [q for i, q in enumerate(question_ids) if i % world_size == rank_id]


# --------------------------------------------------------------------------- #
# Dataset resolution                                                          #
# --------------------------------------------------------------------------- #


def _load_dataset(dataset, tokenizer, cap, max_context, strict, rank_id):
    """Resolve ``dataset`` to a PreparedDataset through the D2/D3 runtime loader.

    Returns ``(ds, config, warnings, load, source_root)`` where ``source_root``
    is the local artifact directory when the dataset was given as a source
    (None for a ready PreparedDataset or a Hub repo id) — used to resolve bare
    R2 rank-sidecar names as ``<root>/ranks/<name>.json``.
    """
    from pathlib import Path

    warnings: list[str] = []
    if isinstance(dataset, PreparedDataset):
        ds = dataset
        config = ds.config or "full"
        if (ds.preparation_bos_token_id is not None
                and ds.preparation_bos_token_id != D.get_bos_token_id(tokenizer)):
            raise EvaluatorError("prepared dataset BOS conflicts with the caller tokenizer BOS")
        if (ds.preparation_encoding_fingerprint is not None
                and ds.preparation_encoding_fingerprint != D.tokenizer_encoding_fingerprint(tokenizer)):
            raise EvaluatorError("prepared dataset encoding conflicts with the caller tokenizer encoding")
        if (ds.preparation_max_context is not None
                and max_context > ds.preparation_max_context and bool(ds.cropped.any())):
            raise EvaluatorError(
                f"prepared dataset was cropped at preparation context {ds.preparation_max_context}; "
                f"cannot widen to effective context {max_context}"
            )
        if cap is not None:
            want = CONFIG_CAPS.get(config)
            want = -1 if want is None else int(want)
            if int(cap) != want:
                msg = f"cap {cap} incompatible with config {config!r} (stock max_per_task={want})"
                raise EvaluatorError(msg)
        if not ds.task_table:
            msg = (
                "prepared dataset carries no manifest task table; load it via "
                "core_eval.data.load_prepared (or pass (source, config))"
            )
            if strict:
                raise EvaluatorError(msg)
            warnings.append(msg)
        load = {"source": ds.source, "fingerprint": "", "cache_hit": None, "reader_backend": "given"}
        return ds, config, warnings, load, None

    stats = LoadStats()
    if isinstance(dataset, D.ArtifactRef):
        source, config = dataset.root, dataset.config
    elif (
        isinstance(dataset, (tuple, list))
        and len(dataset) == 2
        and isinstance(dataset[0], (str, os.PathLike))
    ):
        source, config = dataset[0], str(dataset[1])
    else:
        source, config = dataset, None
    if config is None:
        # bare source: select the stock config from cap (cap16/cap500/full)
        config = {16: "cap16", 500: "cap500"}.get(int(cap), "full") if cap is not None else "full"
    source_root = Path(str(source)) if Path(str(source)).is_dir() else None
    ds = D.load_prepared(
        source, config, tokenizer=tokenizer, max_context=max_context, cap=cap,
        rank_id=rank_id, stats=stats,
    )
    load = {
        "source": str(source),
        "config": config,
        "fingerprint": stats.fingerprint,
        "cache_hit": stats.cache_hit,
        "reader_backend": stats.backend,
        "parquet_rows_read": stats.parquet_rows_read,
        "tokenize_calls": stats.tokenize_calls,
    }
    return ds, config, warnings, load, source_root


def _native_head(adapter: ModelAdapter, compute_dtype: torch.dtype) -> NativeHead:
    """Build the C6 native head contract from the C4 adapter (never guessed)."""
    lm_head = getattr(adapter.model, "lm_head", None)
    if lm_head is None or not hasattr(lm_head, "weight"):
        raise EvaluatorError("model has no lm_head.weight; the C4 adapter requires one")
    output_dtype = torch.float64 if compute_dtype == torch.float64 else torch.float32
    return NativeHead(
        weight=lm_head.weight,
        bias=getattr(lm_head, "bias", None),
        valid_vocab=adapter.vocab_size,
        compute_dtype=compute_dtype,
        output_dtype=output_dtype,
        softcap=adapter.capabilities.logits_softcap,
    ).validate()


def _question_order(ds: PreparedDataset) -> list[str]:
    """Question IDs in first-appearance (prepared = stock task/row) order."""
    seen: dict[str, None] = {}
    for q in ds.question_ids:
        seen.setdefault(q, None)
    return list(seen)


# --------------------------------------------------------------------------- #
# Batch run — ONE execution/scoring path for ordinary AND packed batches      #
# --------------------------------------------------------------------------- #


def _row_token_ids(batch, r: int) -> list[int]:
    """Effective (post-crop) token ids of flattened row ``r`` in ``batch``."""
    m = batch.row_meta[r]
    if isinstance(batch, PackedBatch):
        s, e, pl = (int(x) for x in batch.segments[m.segment])
        if pl > 0:  # sharing branch: row tokens = shared prefix + own branch
            return batch.input_ids[:pl].tolist() + batch.input_ids[s:e].tolist()
        return batch.input_ids[s:e].tolist()
    L = int(batch.attention_mask[r].sum().item())
    return batch.input_ids[r, :L].tolist()


def _run_batches(
    adapter: ModelAdapter,
    head: NativeHead,
    rows,
    *,
    device: torch.device,
    max_rows: int,
    max_context: int,
    max_width: int,
    pad_token_id: int,
    strategy: str,
    attn_backend,          # resolved by get_attention_backend (I1): .name + .op_for_batch
    sc_backend,            # resolved by get_scoring_backend (I2): .event_scores/.lm_argmax/.stats
    scoring: str,
    audit: bool,
    capture_logits: bool,
):
    """Plan, execute and score all batches of this rank (ordinary or packed).

    The layout planner and the per-batch input/selection extraction are the
    ONLY strategy-specific parts; trunk forward, predictor deduplication,
    backend scoring (I2: same scoring op for ordinary AND packed — no fork)
    and result assembly are shared by both strategies.

    Returns ``(option_records, lm_records, skipped, cropped, counts,
    audit_parts, batch_logits, qindex, batches)``.  ``option_records`` are
    ``(question_id, option, kind, score_tensor)`` and ``lm_records`` are
    ``(question_id, match_tensor, greedy_tensor)`` — everything stays on
    device until the final aggregate sync in :func:`evaluate`.
    """
    if strategy == "packed":
        batches = plan_packed(rows, max_rows=max_rows, max_context=max_context, max_width=max_width)
    else:
        batches = plan_ordinary(rows, max_rows=max_rows, max_context=max_context, pad_token_id=pad_token_id)
    for b in batches:  # never silently disable a limit
        if b.n_rows > max_rows:
            raise EvaluatorError(f"planned batch violates row bound: rows={b.n_rows}>{max_rows}")
        if isinstance(b, PackedBatch):
            if b.physical_width > max_width or b.logical_context > max_context:
                raise EvaluatorError(
                    f"planned packed batch violates bounds: physical_width={b.physical_width}>"
                    f"{max_width} or logical_context={b.logical_context}>{max_context}"
                )
        elif b.width > max_context:
            raise EvaluatorError(
                f"planned batch violates bounds: width={b.width}>{max_context}"
            )
    qindex = question_row_index(batches)

    scoring_audit = ScoringAudit()
    option_records: list[tuple[str, int, str, torch.Tensor]] = []
    lm_records: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    skipped: list[dict] = []
    cropped: list[dict] = []
    audit_parts: dict[str, dict] = {}
    batch_logits: dict[int, torch.Tensor] = {}
    counts = ExecutionCounts(batches=len(batches))
    unscorable_qids: set[str] = set()
    trunk_before = adapter.stats.trunk_calls
    attn_before = len(adapter.stats.attention_calls)

    for bi, batch in enumerate(batches):
        packed = isinstance(batch, PackedBatch)
        row_slice: dict[int, tuple[int, int]] = {}
        if packed:
            # contiguous shared-prefix batch: one (1, T) row, branch-local
            # positions, compact segments, exact per-row score map
            T = int(batch.physical_width)
            ids_flat = batch.input_ids.to(device).long()          # (T,)
            ids = ids_flat.unsqueeze(0)                            # (1, T)
            pos = batch.positions.to(device).long().unsqueeze(0)   # (1, T)
            seg = batch.segments  # compact C5 metadata; the wrapper hands it to the op on CPU
            key_parts: list[torch.Tensor] = []
            tgt_parts: list[torch.Tensor] = []
            logical = 0
            for r, m in enumerate(batch.row_meta):
                if m.cropped:
                    cropped.append({
                        "question_id": m.question_id, "option": m.option, "task": m.task,
                        "original_length": m.original_length, "batch": bi, "row": r, "padded_width": T,
                    })
                if m.score_end <= m.score_start:
                    unscorable_qids.add(m.question_id)
                    continue
                s, e, pl = (int(x) for x in batch.segments[m.segment])
                logical += (e - s) + (pl if pl > 0 else 0)  # effective row length
                a = sum(p.numel() for p in key_parts)
                sm = batch.score_map[r].to(device).long()      # (M, 2) packed (predictor, target)
                key_parts.append(sm[:, 0])
                tgt_parts.append(ids_flat[sm[:, 1]])
                row_slice[r] = (a, a + sm.shape[0])
            if not key_parts:
                continue  # nothing scorable in this batch: no forward, no head
            keys = torch.cat(key_parts)                        # (S,) packed predictor positions
            targets = torch.cat(tgt_parts)                     # (S,) actual scored target tokens
            counts.rows += batch.n_rows
            counts.logical_tokens += logical
            counts.unique_tokens += T                          # prefix stored exactly once
            counts.max_width = max(counts.max_width, T)
        else:
            B, W = batch.input_ids.shape
            sel_r: list[int] = []
            sel_c: list[int] = []
            for r, m in enumerate(batch.row_meta):
                if m.cropped:
                    cropped.append({
                        "question_id": m.question_id, "option": m.option, "task": m.task,
                        "original_length": m.original_length, "batch": bi, "row": r, "padded_width": W,
                    })
                if m.score_end <= m.score_start:
                    unscorable_qids.add(m.question_id)
                    continue
                a = len(sel_r)
                for t in range(m.score_start, m.score_end):
                    sel_r.append(r)
                    sel_c.append(t - 1)  # the predictor of token t is t-1
                row_slice[r] = (a, len(sel_r))
            if not sel_r:
                continue  # nothing scorable in this batch: no forward, no head
            counts.rows += B
            counts.logical_tokens += batch.logical_tokens
            counts.unique_tokens += batch.logical_tokens  # ordinary: no sharing
            counts.max_width = max(counts.max_width, batch.width)

            ids = batch.input_ids.to(device).long()
            pos = batch.positions.to(device).long()
            rows_t = torch.tensor(sel_r, dtype=torch.long, device=device)
            cols_t = torch.tensor(sel_c, dtype=torch.long, device=device)
            targets = ids[rows_t, cols_t + 1]  # (S,) actual scored target tokens
            keys = rows_t * W + cols_t          # (S,) flat (row, col) predictor keys
            seg = None

        # I1: resolve the attention op for THIS batch.  The torch oracle is the
        # module-level function (monkeypatchable in tests); the metal backend
        # builds its op once per batch here — its op factory validates and
        # transfers the compact segments/positions to the device exactly once
        # per batch and reuses them for every layer of this forward.
        if attn_backend.name in ("metal", "fa4-mask", "fa4-sparse"):
            if packed:
                op = attn_backend.op_for_batch(
                    segments=batch.segments, positions=batch.positions.reshape(-1),
                    n_rows=1, row_width=T, device=device)
            else:
                op = attn_backend.op_for_batch(
                    segments=None, positions=batch.positions.reshape(-1),
                    n_rows=B, row_width=W, device=device)
        else:
            op = shared_prefix_attn if attn_backend.name == "torch" else None
        out = adapter.forward_hidden(ids, positions=pos, segments=seg, attention_op=op)
        # ordinary (B, W, D); packed (1, T, D): ONE native trunk forward per batch;
        # selected predictor states deduplicated by the adapter (same op for both
        # strategies — a shared predictor is projected exactly once)
        hidden_u, inverse = adapter.select_hidden(out.hidden, keys)  # (U, D), (S,)

        # group this batch's scorable rows by question (appearance order)
        groups: dict[str, list[int]] = {}
        for r in row_slice:
            groups.setdefault(batch.row_meta[r].question_id, []).append(r)

        specs: list[QuestionSpec] = []
        mode_by_q: dict[str, str] = {}
        lm_parts: list[tuple[str, int, torch.Tensor]] = []  # (qid, row, events)
        for qid, members in groups.items():
            eligible = (
                scoring == "rank" and packed
                and batch.row_meta[members[0]].kind in ("mc", "schema")
                and len(members) >= 2
                and len(members) == len(qindex[qid])
                and all(batch.score_map[r].shape[0] == 1 for r in members)
                and len({int(batch.score_map[r][0, 0]) for r in members}) == 1
            )
            mode_by_q[qid] = "rank" if eligible else "exact"
            opts: list[OptionEvents] = []
            for r in members:
                m = batch.row_meta[r]
                a, b = row_slice[r]
                ev = torch.stack([inverse[a:b], targets[a:b]], dim=1)
                opts.append(OptionEvents(option=m.option, events=ev))
                if m.kind == "lm":
                    lm_parts.append((qid, r, ev))
            specs.append(QuestionSpec(question_id=qid, options=tuple(opts)))

        # Both modes use the existing scoring op. Exact normalization sees only
        # its referenced states when a candidate-only group shares the batch.
        has_rank = "rank" in mode_by_q.values()
        lm_pairs = torch.cat([p[2] for p in lm_parts], dim=0) if lm_parts else None
        lm_predictions = None
        nlls_by_q: dict[str, torch.Tensor] = {}
        score_kind_by_q: dict[str, str] = {}
        for mode in ("exact", "rank"):
            pass_specs = [q for q in specs if mode_by_q[q.question_id] == mode]
            if not pass_specs:
                continue
            pass_hidden = hidden_u
            if has_rank:
                states = torch.unique(torch.cat([o.events[:, 0] for q in pass_specs for o in q.options]))
                pass_hidden = hidden_u[states]
                compact = []
                for q in pass_specs:
                    options = []
                    for o in q.options:
                        pairs = torch.stack([torch.searchsorted(states, o.events[:, 0].contiguous()), o.events[:, 1]], dim=1)
                        options.append(OptionEvents(option=o.option, events=pairs))
                    compact.append(QuestionSpec(question_id=q.question_id, options=tuple(options)))
                pass_specs = compact
            scoring_audit.greedy_states = None
            if mode == "exact" and lm_pairs is not None and sc_backend.name == "torch":
                scoring_audit.greedy_states = (
                    torch.searchsorted(states, lm_pairs[:, 0].contiguous()) if has_rank else lm_pairs[:, 0]
                )
            res = score_questions_backend(sc_backend, pass_hidden, head, pass_specs,
                                          mode=mode, audit=scoring_audit)
            if mode == "exact" and scoring_audit.greedy_states is not None:
                lm_predictions = scoring_audit.greedy_tokens
            counts.head_calls += 1
            counts.projected_states += int(pass_hidden.shape[0])
            if audit:
                offset = 0
            for q, scores in zip(pass_specs, res.option_scores):
                kind = batch.row_meta[groups[q.question_id][0]].kind
                for option, score in zip(q.options, scores):
                    option_records.append((q.question_id, option.option, kind, score.reshape(1)))
                if audit:
                    score_kind_by_q[q.question_id] = res.kind
                    n = sum(o.events.shape[0] for o in q.options)
                    if res.kind == "nll":
                        nlls_by_q[q.question_id] = scoring_audit.event_scores[offset : offset + n]
                    offset += n

        if lm_pairs is not None:
            if lm_predictions is None:
                lm_states, lm_inverse = torch.unique(lm_pairs[:, 0], sorted=True, return_inverse=True)
                lm_predictions = sc_backend.lm_argmax(hidden_u[lm_states], head)[lm_inverse]
                counts.head_calls += 1
                counts.projected_states += int(lm_states.numel())
            match = lm_predictions == lm_pairs[:, 1]
            off = 0
            for qid, r, ev in lm_parts:
                lm_records.append((qid, match[off : off + ev.shape[0]], lm_predictions[off : off + ev.shape[0]]))
                off += ev.shape[0]

        if audit:
            if capture_logits:
                native_logits = adapter.head(hidden_u)  # bounded native-head diagnostics
                counts.head_calls += 1
                counts.projected_states += int(hidden_u.shape[0])
                batch_logits[bi] = native_logits
            lm_offset = 0
            for qid, members in groups.items():
                part = audit_parts.setdefault(
                    qid, {"batch_rows": [], "spans": [], "options": [], "cropped": [],
                          "nlls": [], "greedy": [], "logit_rows_by_batch": []})
                part["score_kind"] = score_kind_by_q[qid]
                for r in members:
                    m = batch.row_meta[r]
                    a, b = row_slice[r]
                    part["batch_rows"].append((bi, r))
                    part["spans"].append((m.score_start, m.score_end))
                    part["options"].append(m.option)
                    part["cropped"].append(m.cropped)
                    if capture_logits:
                        part["logit_rows_by_batch"].append((bi, sorted({int(s) for s in inverse[a:b]})))
                    if m.kind == "lm":
                        part["greedy"].extend(lm_predictions[lm_offset : lm_offset + b - a].tolist())
                        lm_offset += b - a
            for qid, nlls in nlls_by_q.items():
                audit_parts[qid]["nlls"].extend(nlls.tolist())

    counts.forwards = adapter.stats.trunk_calls - trunk_before
    counts.attention_calls = len(adapter.stats.attention_calls) - attn_before
    # I2: actual scoring work executed by the resolved backend (not planned):
    # full-vocab LSE normalizations, scored (state, target) events/candidate
    # pairs, unique states projected, unique candidate rows (rank mode)
    counts.scoring_lse = scoring_audit.n_lse
    counts.scoring_events = scoring_audit.n_events
    counts.scoring_states = scoring_audit.n_states_projected
    counts.scoring_candidate_rows = scoring_audit.n_candidate_rows_projected
    counts.cropped_rows = len(cropped)
    counts.questions_skipped = len(unscorable_qids)
    for q in sorted(unscorable_qids):
        skipped.append({"question_id": q, "reason": "unscorable: empty scored span after crop"})
    option_records = [r for r in option_records if r[0] not in unscorable_qids]
    lm_records = [r for r in lm_records if r[0] not in unscorable_qids]
    return option_records, lm_records, skipped, cropped, counts, audit_parts, batch_logits, qindex, batches


# --------------------------------------------------------------------------- #
# Aggregation                                                                 #
# --------------------------------------------------------------------------- #


def _centered(a_t: float, b_t: float) -> float:
    denom = 1.0 - b_t
    if denom == 0.0:
        return float("nan")
    return (a_t - b_t) / denom


def _aggregate(
    outcomes: dict[str, tuple[str, str, int, bool, int]],
    ds: PreparedDataset,
    warnings: list[str],
    strict: bool,
) -> dict[str, TaskAggregate]:
    """Per-task aggregates from actual per-question outcomes.

    ``outcomes``: question_id -> (task, kind, gold, correct, winner).
    Task order follows the manifest task table.
    """
    table = ds.task_table or []
    table_by_task = {str(t["task"]): t for t in table}
    row_tasks: list[str] = []
    for _q, (task, _kind, _gold, _ok, _w) in outcomes.items():
        if task not in row_tasks:
            row_tasks.append(task)
    if strict and table:
        missing = [t for t in row_tasks if t not in table_by_task]
        if missing:
            raise EvaluatorError(
                f"prepared rows reference tasks missing from the manifest task table: {missing}"
            )
    per_task: dict[str, TaskAggregate] = {}
    if table:
        ordered = [str(t["task"]) for t in table if str(t["task"]) in row_tasks]
        ordered += [t for t in row_tasks if t not in ordered]
    else:
        ordered = row_tasks
    for task in ordered:
        qs = [q for q, o in outcomes.items() if o[0] == task]
        n_eval = len(qs)
        n_correct = sum(1 for q in qs if outcomes[q][3])
        a_t = n_correct / n_eval if n_eval else float("nan")
        if table and task in table_by_task:
            entry = table_by_task[task]
            b_t = float(entry.get("random_baseline", 0.0))
            N_t = int(entry.get("N_t", 0))
            n_sel = int(entry.get("n_selected", n_eval))
            kind = str(entry.get("type", outcomes[qs[0]][1] if qs else ""))
        else:
            if strict:
                raise EvaluatorError(
                    f"task {task!r} has no manifest entry; cannot take its random baseline"
                )
            b_t, N_t, n_sel = 0.0, 0, n_eval
            kind = outcomes[qs[0]][1] if qs else ""
            warnings.append(f"task {task!r} missing from manifest task table; b_t=0 assumed")
        c_t = _centered(a_t, b_t) if n_eval else float("nan")
        per_task[task] = TaskAggregate(
            task=task, kind=kind, n_evaluated=n_eval, n_correct=n_correct,
            a_t=a_t, b_t=b_t, c_t=c_t, N_t=N_t, n_selected=n_sel,
        )
    return per_task


def _core(per_task: dict[str, TaskAggregate]) -> float:
    """Standard equal-task CORE = mean of c_t over tasks actually evaluated."""
    vals = [t.c_t for t in per_task.values() if t.n_evaluated > 0]
    if not vals:
        return float("nan")
    return sum(vals) / len(vals)


# --------------------------------------------------------------------------- #
# R2 — stratified selection bookkeeping, estimators and finite-pop variance   #
# --------------------------------------------------------------------------- #

_Z95 = 1.959963984540054  # normal quantile for the labeled approximate interval


def _stratified_counts(
    outcomes: dict[str, tuple[str, str, int, bool, int]],
    sidecar: "D.RankSidecar",
    shard_qids: Sequence[str],
) -> dict[str, dict[int, dict[str, int]]]:
    """Per task -> per stratum actual counts over this shard's SELECTED questions.

    ``n_selected`` counts selected (rank <= cap) questions of the shard;
    ``n_evaluated``/``n_correct`` come from the actual outcomes; the rest are
    ``n_skipped`` (selected but unscorable, e.g. cropped).
    """
    counts: dict[str, dict[int, dict[str, int]]] = {}
    for qid in shard_qids:
        task, h, _rank = sidecar.stratum_of(qid)
        c = counts.setdefault(task, {}).setdefault(
            h, {"n_selected": 0, "n_evaluated": 0, "n_correct": 0, "n_skipped": 0}
        )
        c["n_selected"] += 1
        if qid in outcomes:
            c["n_evaluated"] += 1
            c["n_correct"] += 1 if outcomes[qid][3] else 0
        else:
            c["n_skipped"] += 1
    return counts


def _finalize_stratified_report(
    sidecar: "D.RankSidecar",
    counts: dict[str, dict[int, dict[str, int]]],
    task_info: Mapping[str, dict],
    *,
    alpha: float,
    proto: dict,
    warnings: list[str],
) -> StratifiedReport:
    """Build the StratifiedReport from per-stratum counts.

    ``task_info``: task -> {"kind", "N_t", "b_t"} (manifest order).  Population
    sizes ``N_t``/``N_{t,h}`` come from the verified sidecar+manifest metadata,
    never from sample counts.  Estimators:
    ``a_hat_t = sum_h (N_th/N_t) a_hat_th`` over evaluated strata (missing strata
    are reported, never silently estimated from other strata);
    ``c_t = (a_hat_t - b_t)/(1-b_t)``;
    ``Var(a_hat_t) = sum_h (N_th/N_t)^2 (1 - n_th/N_th) s_th^2/n_th`` with binary
    sample variance ``s_th^2 = n p (1-p)/(n-1)``; census strata (n_th == N_th)
    contribute zero; aggregate ``Var = sum_t (w_t/(1-b_t))^2 Var(a_hat_t)``.
    """
    per_task: dict[str, StratifiedTaskReport] = {}
    rep_warnings: list[str] = []
    for task, info in task_info.items():
        strata_N = sidecar.strata_sizes.get(task, {})
        N_t = int(info.get("N_t") or sidecar.task_sizes.get(task, 0))
        b_t = float(info.get("b_t", 0.0))
        kind = str(info.get("kind", ""))
        crep: dict[int, StratumReport] = {}
        tcounts = counts.get(task, {})
        for h in sorted(strata_N):
            N_th = strata_N[h]
            c = tcounts.get(h, {"n_selected": 0, "n_evaluated": 0, "n_correct": 0, "n_skipped": 0})
            n_ev, n_cor = int(c["n_evaluated"]), int(c["n_correct"])
            a_th = (n_cor / n_ev) if n_ev else float("nan")
            crep[h] = StratumReport(
                stratum=h, N_th=N_th,
                n_selected=int(c["n_selected"]), n_evaluated=n_ev,
                n_correct=n_cor, n_skipped=int(c["n_skipped"]), a_hat_th=a_th,
            )
        n_selected = sum(s.n_selected for s in crep.values())
        n_evaluated = sum(s.n_evaluated for s in crep.values())
        n_correct = sum(s.n_correct for s in crep.values())
        n_skipped = sum(s.n_skipped for s in crep.values())
        raw_a_t = (n_correct / n_evaluated) if n_evaluated else float("nan")
        covered = [h for h in crep if crep[h].n_evaluated > 0]
        if N_t > 0 and covered:
            a_hat_t = float(sum((crep[h].N_th / N_t) * crep[h].a_hat_th for h in covered))
        else:
            a_hat_t = float("nan")
        missing = sorted(h for h in crep if crep[h].n_selected > 0 and crep[h].n_evaluated == 0)
        uncovered = sorted(h for h in crep if crep[h].n_selected == 0)
        complete = bool(strata_N) and not missing and not uncovered
        coverage = (
            sum(crep[h].N_th for h in crep if crep[h].n_selected > 0) / N_t if N_t else 0.0
        )
        # ---- finite-population variance of a_hat_t ----
        var_a = float("nan")
        reason = ""
        if not strata_N:
            reason = "task has no strata in the sidecar"
        elif not complete:
            reason = (
                f"incomplete strata coverage (uncovered={uncovered}, missing={missing}): "
                "estimate is partial, not unbiased; variance not estimable"
            )
        elif n_skipped > 0:
            reason = (
                f"{n_skipped} selected question(s) skipped (unscorable/cropped): "
                "fixed-n sampling design broken; variance not estimable"
            )
        else:
            singleton = sorted(
                h for h in crep if crep[h].n_evaluated != crep[h].N_th and crep[h].n_evaluated == 1
            )
            if singleton:
                reason = f"singleton noncensus strata {singleton} lack variance info (n=1)"
            elif b_t == 1.0:
                reason = "random baseline b_t == 1: centering undefined"
            else:
                var_a = 0.0
                for h in crep:
                    s = crep[h]
                    if s.n_evaluated == s.N_th:
                        continue  # census stratum: contributes exactly zero
                    p = s.a_hat_th
                    s2 = s.n_evaluated * p * (1.0 - p) / (s.n_evaluated - 1)  # binary sample variance
                    var_a += (s.N_th / N_t) ** 2 * (1.0 - s.n_evaluated / s.N_th) * s2 / s.n_evaluated
                reason = ""
        c_t = _centered(a_hat_t, b_t) if (a_hat_t == a_hat_t and n_evaluated) else float("nan")
        if uncovered:
            rep_warnings.append(
                f"task {task!r}: cap {proto['cap']} does not cover strata {uncovered} "
                f"(N_th={[crep[h].N_th for h in uncovered]}): stratified estimate is "
                "INCOMPLETE for this task (limitation exposed, not an unbiased metric)"
            )
        if missing:
            rep_warnings.append(
                f"task {task!r}: strata {missing} selected but not evaluated (skipped): "
                "their means are NOT estimated from other strata"
            )
        per_task[task] = StratifiedTaskReport(
            task=task, kind=kind, N_t=N_t, b_t=b_t, strata=list(crep.values()),
            n_selected=n_selected, n_evaluated=n_evaluated, n_correct=n_correct,
            n_skipped=n_skipped, raw_a_t=raw_a_t, a_hat_t=a_hat_t, c_t=c_t,
            coverage=coverage, complete=complete, missing_strata=missing,
            uncovered_strata=uncovered, var_a=var_a, var_reason=reason,
        )

    # ---- aggregate over the explicitly evaluated task set ----
    ev = [t for t, r in per_task.items() if r.n_evaluated > 0]
    weights: dict[str, float] = {}
    c_alpha = float("nan")
    if ev:
        weights = task_weights({t: per_task[t].N_t for t in ev}, alpha, ev)
        c_alpha = float(sum(weights[t] * per_task[t].c_t for t in ev))
    selected_skips = sum(task.n_skipped for task in per_task.values())
    if selected_skips:
        rep_warnings.append(f"{selected_skips} selected question(s) skipped: fixed-n uncertainty withheld")
    estimable = bool(ev) and not selected_skips and all(
        per_task[t].complete
        and per_task[t].var_a == per_task[t].var_a
        and per_task[t].c_t == per_task[t].c_t
        and per_task[t].b_t != 1.0
        for t in ev
    )
    var = float("nan")
    if estimable:
        var = 0.0
        for t in ev:
            var += (weights[t] / (1.0 - per_task[t].b_t)) ** 2 * per_task[t].var_a
    if estimable and var == 0.0 and any(
        stratum.n_evaluated < stratum.N_th
        for task in ev for stratum in per_task[task].strata
    ):
        estimable = False
        rep_warnings.append(
            "zero empirical variance with noncensus sampling does not establish certainty: interval withheld"
        )
    se = math.sqrt(var) if (estimable and var == var and var >= 0) else float("nan")
    interval95 = (
        (c_alpha - _Z95 * se, c_alpha + _Z95 * se) if (estimable and se == se) else None
    )
    if interval95 is not None:
        rep_warnings.append(
            "interval95 is an APPROXIMATE 95% normal interval for the stratified "
            "estimator under the fixed-n without-replacement design; it is estimation "
            "uncertainty only (not numerical kernel drift, not paired model change)"
        )
    n_selected = sum(r.n_selected for r in per_task.values())
    n_population = sum(r.N_t for r in per_task.values())
    return StratifiedReport(
        protocol="stratified",
        ranks_name=str(proto["ranks_name"]),
        ranks_path=str(proto["ranks_path"]),
        rank_content_sha256=str(proto["rank_content_sha256"]),
        rank_files=tuple(proto.get("rank_files") or ()),
        dataset_fingerprint=str(proto.get("dataset_fingerprint") or ""),
        dataset_content_sha256=str(proto.get("dataset_content_sha256") or ""),
        seed=proto.get("seed"),
        cap=int(proto["cap"]),
        alpha=float(alpha),
        per_task=per_task,
        c_alpha=c_alpha,
        weights=weights,
        var=var,
        se=se,
        interval95=interval95,
        estimable=estimable,
        warnings=rep_warnings,
        n_selected=n_selected,
        n_population=n_population,
        sidecar=sidecar,
    )


# --------------------------------------------------------------------------- #
# Public evaluator                                                            #
# --------------------------------------------------------------------------- #


def evaluate(
    model,
    tokenizer,
    dataset,
    *,
    device,
    cap=None,
    max_rows: int = MAX_ROWS_PER_FORWARD,
    max_context: int = MAX_LOGICAL_CONTEXT,
    strategy: str = "ordinary",
    attention_backend: str = "torch",
    scoring: str = "exact",
    scoring_backend: str = "torch",
    strict: bool = True,
    audit: bool = False,
    rank_id: int = 0,
    world_size: int = 1,
    ranks: str | None = None,
    stratified_cap: int | None = None,
    alpha: float | None = None,
    allow_metal_jit: bool | None = None,
) -> EvalResult:
    """Evaluate an in-memory causal LM on one prepared CORE dataset/config.

    See the module docstring for the full contract.  ``model`` is an
    already-in-memory model (HF-style, or a ready
    :class:`~core_eval.model.ModelAdapter` for other families);
    ``tokenizer`` uses a supported stock, HF, or native batch-encoding interface
    (see :func:`core_eval.data.load_prepared`).  ``dataset`` is consumed
    through :func:`core_eval.data.load_prepared` unless it already is a
    :class:`~core_eval.data.PreparedDataset`. Callers supplying bare corebin
    data must match its original BOS and use a context compatible with its crop.
    ``strategy="ordinary"`` plans
    right-padded cross-question batches; ``strategy="packed"`` plans
    contiguous shared-prefix batches (L1 ``plan_packed``) — both share the
    same single scoring/result-reduction path and give the same stock CORE
    within float rounding.  ``attention_backend`` selects the substituted C5
    attention op: ``"torch"`` (L1 oracle), ``"native"`` (the model's own
    attention; rejected for ``strategy="packed"``) or ``"metal"`` (I1: the
    reviewed K4a native Metal op, MPS only; ``allow_metal_jit=True`` or env
    ``CORE_EVAL_METAL_DEV_JIT=1`` enables the dev shader compile, env
    ``CORE_EVAL_LOCAL_KERNELS`` points at a locally built kernel-builder
    artifact).  Unknown names and unsupported hardware/config are rejected
    with the original error; the actual used backend and its kernel execution
    counts land in ``result.attention_backend_detail``.  ``scoring_backend``
    selects the output-scoring op (I2, TODO §11): ``"torch"`` (default) is the
    S1 native/reference path (exact: one LSE per unique deduplicated predictor
    state; LM argmax on the same selected states; no full head, no second
    trunk forward) on every device; ``"cuda"`` dispatches the reviewed S2a/S2b
    output-scoring kernels on CUDA devices only, loaded exclusively through the
    K5 local-artifact loader (env ``CORE_EVAL_LOCAL_KERNELS`` +
    ``kernels.get_local_kernel`` on a built artifact — no runtime compilation).
    Unknown names are rejected; an unavailable ``"cuda"`` backend raises
    ``core_eval.scoring.UnsupportedBackendError`` with the original error
    chained under ``strict=True`` (default), or falls back to ``"torch"`` under
    ``strict=False`` with the actual used backend and reason recorded in
    ``result.scoring_backend`` / ``result.scoring_backend_detail`` (together
    with the kernel dispatch counts).  Both strategies (ordinary and packed)
    use the SAME scoring op — no fork.

    ``scoring="rank"`` opts into candidate-only ranking for complete packed
    MC/schema questions whose single-token choices share one physical predictor
    state. Other questions use exact NLL. Audit ``score_kind`` labels each
    question, and ``event_nlls`` is empty for ranking proxies.

    R2 opt-in (stock protocol unchanged when omitted): ``ranks`` is an R1 rank
    sidecar name (``<artifact_root>/ranks/<name>.json``) or explicit path; with
    ``stratified_cap=n`` the evaluator selects, per task, the full-population
    prepared rows with rank ``<= min(n, N_t)`` (nested).  Requires the ``full``
    config with ``cap=None`` (R1 sidecars are keyed to the full rendered
    dataset).  ``alpha`` (>=0) additionally records the separately labeled
    weighted metric ``C_alpha`` over the evaluated tasks (``alpha=0`` == stock
    equal-task CORE; recompute any alpha later via :meth:`EvalResult.core_at_alpha`
    without inference).
    """
    if strategy not in ("ordinary", "packed"):
        raise EvaluatorError(f"strategy must be 'ordinary' or 'packed', got {strategy!r}")
    if attention_backend not in ("torch", "native", "metal", "fa4-mask", "fa4-sparse"):
        raise EvaluatorError(
            "attention_backend must be 'torch', 'native', 'metal', 'fa4-mask' or "
            f"'fa4-sparse', got {attention_backend!r}"
        )
    if strategy == "packed" and attention_backend == "native":
        raise EvaluatorError(
            "strategy='packed' requires a C5 segments-aware attention_backend "
            "('torch', 'metal', 'fa4-mask', 'fa4-sparse'): the model's "
            "native attention call cannot express branch isolation over a contiguous packed "
            "buffer (sibling branches would leak into each other); only a C5 "
            "segments-aware op is correct for packed batches"
        )
    if scoring not in ("exact", "rank"):
        raise EvaluatorError(f"scoring must be 'exact' or 'rank', got {scoring!r}")
    if scoring_backend not in SCORING_BACKENDS:
        raise EvaluatorError(
            f"scoring_backend must be one of {list(SCORING_BACKENDS)}, got {scoring_backend!r}"
        )
    if not isinstance(max_rows, int) or not 1 <= max_rows <= MAX_ROWS_PER_FORWARD:
        raise EvaluatorError(f"max_rows must be in [1, {MAX_ROWS_PER_FORWARD}], got {max_rows!r}")
    if not isinstance(max_context, int) or not 1 <= max_context <= MAX_LOGICAL_CONTEXT:
        raise EvaluatorError(f"max_context must be in [1, {MAX_LOGICAL_CONTEXT}], got {max_context!r}")
    if world_size < 1 or not 0 <= rank_id < world_size:
        raise EvaluatorError(
            f"need 0 <= rank_id < world_size, got rank_id={rank_id}, world_size={world_size}"
        )
    if cap is not None:
        cap = int(cap)
    # R2 opt-in parameter validation
    if alpha is not None:
        alpha = _validate_alpha(alpha)
    sidecar = None
    selected_order: list[str] | None = None
    if ranks is not None:
        if stratified_cap is None:
            raise EvaluatorError(
                "ranks=... requires stratified_cap=n (per-task cap selecting ranks "
                "<= min(n, N_t) from the full population)"
            )
        stratified_cap = int(stratified_cap)
        if stratified_cap < 1:
            raise EvaluatorError(f"stratified_cap must be >= 1, got {stratified_cap}")

    # -- adapter (already-in-memory model; no transformers/gpt-lab import) -- #
    if isinstance(model, ModelAdapter):
        adapter = model
        if tokenizer is None:
            tokenizer = adapter.tokenizer
    else:
        adapter = ModelAdapter(model, tokenizer, max_rows=max_rows)
    if tokenizer is None:
        raise EvaluatorError("a tokenizer is required")
    dev = torch.device(device)
    model_device = adapter.device
    if dev.type != model_device.type or (
        dev.type != "cpu" and dev.index is not None and dev.index != model_device.index
    ):
        raise EvaluatorError(f"requested device {dev} differs from model device {model_device}")
    dev = model_device

    # -- context bound: laptop limit and actual model capacity ---------------- #
    model_cap = int(adapter.capabilities.max_context)
    ctx = min(int(max_context), model_cap)  # crops are recorded, never silent

    # -- one prepared dataset/config through the D2/D3 runtime loader ------- #
    ds, config, warnings, load, source_root = _load_dataset(
        dataset, tokenizer, cap, ctx, strict, rank_id
    )
    load["effective_context"] = ctx

    # -- R2 opt-in: load + validate the rank sidecar and select nested ranks - #
    stratified_proto: dict | None = None
    if ranks is not None:
        if config != "full" or cap not in (None, -1):
            raise EvaluatorError(
                "stratified selection (ranks=...) requires the FULL population: config "
                f"'full' with cap=None/-1 (got config={config!r}, cap={cap!r}); R1 rank "
                "sidecars are keyed to the full rendered dataset"
            )
        rank_path = D.resolve_rank_path(ranks, source_root)
        manifest_view = {
            "config": config,
            "fingerprint": ds.manifest_fingerprint,
            "content_sha256": ds.manifest_content_sha256,
            "rank_text": {"sha256": ds.manifest_rank_text_sha256},
            "tasks": ds.task_table,
        }
        sidecar = D.load_rank_sidecar(rank_path, manifest=manifest_view, config="full")
        rank_pairs = {(task, q) for task, qmap in sidecar.by_task.items() for q in qmap}
        data_pairs = set(zip(ds.tasks, ds.question_ids))
        if data_pairs != rank_pairs:
            miss = sorted(rank_pairs - data_pairs)
            extra = sorted(data_pairs - rank_pairs)
            msg = (
                "rank sidecar task/question ID coverage != full prepared population: "
                f"{len(miss)} rank pairs missing from data (e.g. {miss[:3]}), "
                f"{len(extra)} data pairs not in ranks (e.g. {extra[:3]})"
            )
            raise EvaluatorError(msg)
        sel = sidecar.select(stratified_cap)
        task_order = [str(t["task"]) for t in ds.task_table] or sorted(sidecar.by_task)
        selected_order = [q for t in task_order for q in sel.get(t, [])]
        stratified_proto = {
            "ranks_name": sidecar.name,
            "ranks_path": str(rank_path),
            "rank_content_sha256": sidecar.content_sha256,
            "rank_files": sidecar.files,
            "dataset_fingerprint": sidecar.dataset_fingerprint or ds.manifest_fingerprint,
            "dataset_content_sha256": sidecar.dataset_content_sha256 or ds.manifest_content_sha256,
            "seed": sidecar.seed,
            "cap": stratified_cap,
        }

    # -- strict coverage checks on the full prepared dataset ----------------- #
    all_qids = _question_order(ds)
    question_tasks: dict[str, str] = {}
    question_options: set[tuple[str, int]] = set()
    for q, task, option in zip(ds.question_ids, ds.tasks, ds.options):
        if strict:
            if q in question_tasks and question_tasks[q] != task:
                raise EvaluatorError(f"question ID {q!r} belongs to multiple tasks")
            if (q, option) in question_options:
                raise EvaluatorError(f"duplicate question option {q!r}/{option}")
            question_options.add((q, option))
        question_tasks[q] = task
    if strict and ds.task_table:
        actual = Counter(question_tasks.values())
        expected = {str(t["task"]): int(t["n_selected"]) for t in ds.task_table}
        if len(expected) != len(ds.task_table):
            raise EvaluatorError("duplicate tasks in manifest task table")
        if any(actual[t] != n for t, n in expected.items()) or set(actual) - set(expected):
            raise EvaluatorError(
                f"prepared question group counts {dict(actual)} != manifest selected counts {expected}"
            )

    # -- rank shard: disjoint stable question IDs ----------------------------- #
    # R2 opt-in: shard the SELECTED (rank <= cap) questions; stock: shard all.
    shard_source = selected_order if selected_order is not None else all_qids
    shard = shard_question_ids(shard_source, rank_id, world_size)
    shard_set = set(shard)
    rows = [ds.row(i) for i in range(ds.n_rows) if ds.question_ids[i] in shard_set]
    load["task_table"] = [dict(t) for t in ds.task_table]
    load["selected_counts"] = dict(Counter(question_tasks[q] for q in shard_source))
    if world_size > 1:
        load["shard_questions"] = {q: question_tasks[q] for q in shard}
        # Hash the current encoded data, including supplied/mutable prepared inputs.
        identity = hashlib.sha256(json.dumps([
            ds.question_ids, ds.tasks, ds.options,
            [ds.kind_of(i) for i in range(ds.n_rows)],
            ds.manifest_fingerprint, ds.manifest_content_sha256,
        ], separators=(",", ":")).encode())
        for name in ("token_ids", "row_offsets", "score_start", "score_end", "gold", "cropped"):
            values = getattr(ds, name).numpy()
            identity.update(name.encode())
            identity.update(str(values.shape).encode())
            identity.update(values.astype(values.dtype.newbyteorder("<"), copy=False).tobytes())
        load["prepared_sha256"] = identity.hexdigest()

    # packed physical width budget: must fit actual model capacity (C4 check_batch
    # rejects T > max_context anyway); recorded separately from logical context
    packed_width = ctx if strategy == "packed" else 0

    pad = D.get_pad_token_id(tokenizer)
    compute_dtype = adapter.compute_dtype

    # -- I1: resolve the attention backend ONCE per evaluate() call ---------- #
    # "torch" -> L1 oracle op, "native" -> no override, "metal" -> the K4a
    # native Metal op (MPS only).  Unknown names were rejected above;
    # unsupported hardware/config raises UnsupportedBackendError here with the
    # original load error chained (strict: surfaced, never silently replaced).
    attn_backend = get_attention_backend(
        attention_backend, device=dev, allow_metal_jit=allow_metal_jit, dtype=compute_dtype
    )
    # -- I2: resolve the scoring backend ONCE per evaluate() call -------------- #
    # "torch" -> the S1 native/reference path (every device); "cuda" -> the
    # reviewed S2a/S2b output-scoring kernels, CUDA devices only, loaded through
    # the K5 local-artifact loader (CORE_EVAL_LOCAL_KERNELS + get_local_kernel).
    # Unknown names were rejected above; an unavailable "cuda" backend raises
    # UnsupportedBackendError with the original error chained (strict — surfaced,
    # never silently replaced); with strict=False it falls back to the torch
    # backend and the actual used backend + reason are recorded in the result's
    # scoring_backend_detail.
    sc_backend = get_scoring_backend(scoring_backend, device=dev, strict=strict)
    head = _native_head(adapter, compute_dtype)

    capture_logits = audit and (
        int((ds.score_end - ds.score_start).sum()) * adapter.vocab_size <= _MAX_AUDIT_LOGIT_VALUES
    )
    # -- run with eval mode set and state restored on normal/exceptional exit - #
    with adapter.eval_mode(), torch.no_grad():
        (
            option_records,
            lm_records,
            skipped,
            cropped,
            counts,
            audit_parts,
            batch_logits,
            qindex,
            batches,
        ) = _run_batches(
            adapter, head, rows,
            device=dev, max_rows=max_rows, max_context=ctx, max_width=packed_width or ctx,
            pad_token_id=pad, strategy=strategy,
            attn_backend=attn_backend, sc_backend=sc_backend, scoring=scoring,
            audit=audit, capture_logits=capture_logits,
        )
    backend_detail = attn_backend.stats()
    scoring_detail = sc_backend.stats()
    scoring_detail["requested"] = scoring_backend  # actual used backend is scoring_detail["backend"]

    # -- device-side result assembly (single aggregate sync at the end) ------ #
    q_meta = {m.question_id: m for b in batches for m in b.row_meta}
    evaluated_ids = {r[0] for r in option_records} | {r[0] for r in lm_records}
    eval_qids = [q for q in shard if q in evaluated_ids]
    if option_records and not torch.isfinite(torch.cat([r[3] for r in option_records])).all():
        raise EvaluatorError("nonfinite scored values in evaluation")
    outcomes: dict[str, tuple[str, str, int, bool, int]] = {}
    if eval_qids:
        q_index = {q: i for i, q in enumerate(eval_qids)}
        Q = len(eval_qids)
        mc_records = [r for r in option_records if r[2] in ("mc", "schema")]
        if mc_records:
            scores = torch.cat([r[3] for r in mc_records], dim=0).to(dev)
            q_of = torch.tensor([q_index[r[0]] for r in mc_records], dtype=torch.long, device=dev)
            opt_of = torch.tensor([r[1] for r in mc_records], dtype=torch.long, device=dev)
            min_s = torch.full((Q,), float("inf"), dtype=scores.dtype, device=dev).scatter_reduce_(
                0, q_of, scores, reduce="amin", include_self=True
            )
            tie = scores == min_s[q_of]
            # first option wins an exact tie: min option index among tied minima
            # (float scatter: exact for option indices < 2**24, MPS-safe)
            big = float(torch.iinfo(torch.int32).max)
            opt_minf = torch.full((Q,), big, dtype=torch.float32, device=dev).scatter_reduce_(
                0, q_of[tie], opt_of[tie].to(torch.float32), reduce="amin", include_self=True
            )
            winners = opt_minf.to(torch.long).tolist()
            for qi, q in enumerate(eval_qids):
                m = q_meta.get(q)
                if m is not None and m.kind in ("mc", "schema"):
                    outcomes[q] = (m.task, m.kind, m.gold, winners[qi] == m.gold, winners[qi])
        if lm_records:
            m_all = torch.stack([r[1].all() for r in lm_records]).to(torch.float32).to(dev)
            q_of_lm = torch.tensor([q_index[r[0]] for r in lm_records], dtype=torch.long, device=dev)
            allm = torch.ones((Q,), dtype=torch.float32, device=dev).scatter_reduce_(
                0, q_of_lm, m_all, reduce="amin", include_self=True
            )
            lm_ok = (allm == 1.0).tolist()
            for qi, q in enumerate(eval_qids):
                m = q_meta.get(q)
                if m is not None and m.kind == "lm":
                    outcomes[q] = (m.task, m.kind, m.gold, bool(lm_ok[qi]), -1)

    counts.questions_evaluated = len(outcomes)
    for entry in skipped:
        entry["task"] = question_tasks[entry["question_id"]]
    if strict:
        skipped_ids = [s["question_id"] for s in skipped]
        skipped_set = set(skipped_ids)
        outcome_ids = set(outcomes)
        if (len(skipped_set) != len(skipped_ids) or outcome_ids & skipped_set
                or outcome_ids | skipped_set != shard_set):
            raise EvaluatorError("evaluated and skipped question coverage does not match rank shard")
    per_task = _aggregate(outcomes, ds, warnings, strict)
    core = _core(per_task)

    # -- R2 opt-in: stratified estimators + uncertainty from the SAME results - #
    # (pure post-processing of per-question outcomes — NO extra forward)
    stratified_report: Optional[StratifiedReport] = None
    selection = "stock"
    if ranks is not None and sidecar is not None and stratified_proto is not None:
        selection = "stratified"
        assert selected_order is not None
        scounts = _stratified_counts(outcomes, sidecar, shard)
        task_info = {
            str(t["task"]): {
                "kind": str(t.get("type", "")),
                "N_t": int(t.get("N_t", 0) or 0),
                "b_t": float(t.get("random_baseline", 0.0)),
            }
            for t in ds.task_table
            if isinstance(t, dict)
        }
        for task, N_t in sidecar.task_sizes.items():
            task_info.setdefault(task, {"kind": "", "N_t": N_t, "b_t": 0.0})
        stratified_report = _finalize_stratified_report(
            sidecar, scounts, task_info,
            alpha=alpha if alpha is not None else 0.0,
            proto=stratified_proto, warnings=warnings,
        )
        warnings.extend(stratified_report.warnings)
    weighted: Optional[dict] = None
    if alpha is not None:
        c_alpha, w = weighted_core_alpha(per_task, alpha)
        weighted = {
            "alpha": alpha,
            "C_alpha": c_alpha,
            "weights": w,
            "label": (
                f"C_alpha(alpha={alpha}) over evaluated tasks with manifest N_t weights "
                "(opt-in weighted CORE, labeled separately from the stock equal-task "
                "result.core; alpha=0 == result.core)"
            ),
        }

    # -- optional audit records (separate from the timed path) ---------------- #
    audit_records: Optional[list[QuestionAudit]] = None
    if audit:
        score_by_q: dict[str, list[tuple[int, float]]] = {}
        for qid, opt, _kind, sc in option_records:
            score_by_q.setdefault(qid, []).append((opt, float(sc.reshape(()).item())))
        audit_records = []
        for q in eval_qids:
            m = q_meta.get(q)
            if m is None:
                continue
            part = audit_parts.get(q, {})
            opts = score_by_q.get(q, [])
            oc = outcomes.get(q, (m.task, m.kind, m.gold, False, -1))
            tok_ids: list[list[int]] = []
            spans: list[tuple[int, int]] = []
            cropped_flags: list[bool] = []
            for (bi, r) in part.get("batch_rows", []):
                b = batches[bi]
                mm = b.row_meta[r]
                tok_ids.append(_row_token_ids(b, r))
                spans.append((mm.score_start, mm.score_end))
                cropped_flags.append(mm.cropped)
            sel_logits = None
            entries = part.get("logit_rows_by_batch", [])
            if entries:
                parts = []
                for bi_l, rows_l in entries:
                    bl = batch_logits[bi_l]
                    parts.append(bl[torch.tensor(rows_l, dtype=torch.long, device=bl.device)])
                sel_logits = torch.cat(parts, dim=0).tolist()
            audit_records.append(
                QuestionAudit(
                    question_id=q, task=m.task, kind=m.kind, gold=m.gold,
                    n_options=len(opts), winner=oc[4], correct=oc[3],
                    option_scores=[s for _, s in opts],
                    score_spans=spans, token_ids=tok_ids, cropped=cropped_flags,
                    batch_rows=part.get("batch_rows", []),
                    event_nlls=list(part.get("nlls", [])),
                    greedy_tokens=list(part.get("greedy", [])),
                    selected_logits=sel_logits,
                    option_ids=list(part.get("options", [])),
                    score_kind=part.get("score_kind", "nll"),
                )
            )

    return EvalResult(
        core=core,
        per_task=per_task,
        counts=counts,
        audit=audit_records,
        skipped=skipped,
        cropped=cropped,
        warnings=warnings,
        config=config,
        strategy=strategy,
        attention_backend=attention_backend,
        scoring=scoring,
        rank_id=rank_id,
        world_size=world_size,
        load=load,
        attention_backend_detail=backend_detail,
        scoring_backend=sc_backend.name,  # ACTUAL used backend (may differ from the
        # requested name only under an explicit strict=False fallback, recorded below)
        scoring_backend_detail=scoring_detail,
        selection=selection,
        stratified=stratified_report,
        weighted=weighted,
    )


# --------------------------------------------------------------------------- #
# Distributed global aggregation (from actual counts, never rank averages)    #
# --------------------------------------------------------------------------- #


def combine_results(results: Sequence[EvalResult], *, strict: bool = True) -> EvalResult:
    """Combine per-rank :class:`EvalResult`s into the global result.

    Global per-task ``n_correct``/``n_evaluated`` are SUMMED across ranks and
    ``a_t``/``c_t``/``CORE`` recomputed from those totals — never an average of
    rank averages — so uneven and empty shards are handled correctly.  Audit
    records (when present on every rank) are concatenated across ranks.
    """
    if not results:
        raise EvaluatorError("combine_results needs at least one EvalResult")
    base = results[0]
    for r in results:
        if strict:
            if (r.weighted is None) != (base.weighted is None):
                raise EvaluatorError("cannot combine results with differing weighting presence")
            if r.weighted is not None and r.weighted["alpha"] != base.weighted["alpha"]:
                raise EvaluatorError("cannot combine results with differing weighting alpha")
        for f in ("config", "strategy", "attention_backend", "scoring", "scoring_backend", "world_size", "selection"):
            if getattr(r, f) != getattr(base, f):
                raise EvaluatorError(
                    f"cannot combine results with differing {f}: "
                    f"{getattr(r, f)!r} vs {getattr(base, f)!r}"
                )
    if strict:
        ranks = sorted(r.rank_id for r in results)
        if len(set(ranks)) != len(ranks):
            raise EvaluatorError(f"duplicate rank_id in results: {ranks}")
        if ranks != list(range(base.world_size)):
            raise EvaluatorError(f"incomplete rank set {ranks}; expected 0..{base.world_size - 1}")
        covered_ids: set[str] = set()
        shard_totals: Counter = Counter()
        table = {str(t["task"]): t for t in base.load.get("task_table", [])}
        for r in results:
            for f in ("prepared_sha256", "effective_context", "task_table", "selected_counts"):
                if r.load.get(f) != base.load.get(f):
                    raise EvaluatorError(f"cannot combine results with differing {f}")
            if base.world_size > 1 and not r.load.get("prepared_sha256"):
                raise EvaluatorError("strict distributed aggregation requires prepared identity")
            if "selected_counts" not in r.load:
                raise EvaluatorError("strict aggregation requires question coverage counts")
            shard_questions = r.load.get("shard_questions")
            if base.world_size > 1:
                if shard_questions is None:
                    raise EvaluatorError("strict distributed aggregation requires shard question coverage")
                if covered_ids.intersection(shard_questions):
                    raise EvaluatorError("overlapping rank question coverage")
                covered_ids.update(shard_questions)
            shard_counts = (Counter(shard_questions.values()) if shard_questions is not None
                            else Counter(r.load["selected_counts"]))
            skipped_ids: set[str] = set()
            skips: Counter = Counter()
            for entry in r.skipped:
                q, task = entry.get("question_id"), entry.get("task")
                if (q is None or task not in table or q in skipped_ids
                        or (shard_questions is not None and shard_questions.get(q) != task)):
                    raise EvaluatorError("invalid or duplicate skipped question coverage")
                skipped_ids.add(q)
                skips[task] += 1
            for task, ta in r.per_task.items():
                metadata = table.get(task)
                if metadata is None or (ta.task, ta.kind, ta.b_t, ta.N_t, ta.n_selected) != (
                    task, metadata["type"], float(metadata["random_baseline"]),
                    int(metadata["N_t"]), int(metadata["n_selected"]),
                ):
                    raise EvaluatorError(f"inconsistent task metadata for {task!r}")
                if not 0 <= ta.n_correct <= ta.n_evaluated:
                    raise EvaluatorError(f"invalid evaluated question counts for {task!r}")
            actual = Counter({t: ta.n_evaluated for t, ta in r.per_task.items()}) + skips
            if (actual != shard_counts
                    or sum(ta.n_evaluated for ta in r.per_task.values()) != r.counts.questions_evaluated
                    or len(r.skipped) != r.counts.questions_skipped):
                raise EvaluatorError(f"evaluated and skipped question coverage mismatch on rank {r.rank_id}")
            if r.audit is not None:
                ids = [a.question_id for a in r.audit]
                audit_ids = set(ids)
                if (len(audit_ids) != len(ids) or audit_ids & skipped_ids
                        or (shard_questions is not None and audit_ids | skipped_ids != set(shard_questions))
                        or len(ids) != r.counts.questions_evaluated):
                    raise EvaluatorError(f"audit question coverage mismatch on rank {r.rank_id}")
            shard_totals.update(shard_counts)
        if shard_totals != Counter(base.load["selected_counts"]):
            raise EvaluatorError("combined rank question coverage != selected question counts")

    counts = ExecutionCounts()
    for r in results:
        c = r.counts
        for f in ("batches", "forwards", "head_calls", "projected_states", "attention_calls",
                  "rows", "questions_evaluated", "questions_skipped", "cropped_rows",
                  "logical_tokens", "unique_tokens",
                  "scoring_lse", "scoring_events", "scoring_states", "scoring_candidate_rows"):
            setattr(counts, f, getattr(counts, f) + getattr(c, f))
        counts.max_width = max(counts.max_width, c.max_width)

    task_order = [str(t["task"]) for t in base.load.get("task_table", [])]
    totals: dict[str, dict] = {}
    for r in results:
        for task, ta in r.per_task.items():
            if task not in totals:
                totals[task] = {"task": task, "kind": ta.kind, "n_evaluated": 0, "n_correct": 0,
                                "b_t": ta.b_t, "N_t": ta.N_t, "n_selected": ta.n_selected}
                if task not in task_order:
                    task_order.append(task)
            totals[task]["n_evaluated"] += ta.n_evaluated
            totals[task]["n_correct"] += ta.n_correct
    per_task: dict[str, TaskAggregate] = {}
    for task in task_order:
        if task not in totals:
            continue
        t = totals[task]
        n_eval, n_correct = t["n_evaluated"], t["n_correct"]
        a_t = n_correct / n_eval if n_eval else float("nan")
        per_task[task] = TaskAggregate(
            task=task, kind=t["kind"], n_evaluated=n_eval, n_correct=n_correct,
            a_t=a_t, b_t=t["b_t"], c_t=_centered(a_t, t["b_t"]) if n_eval else float("nan"),
            N_t=t["N_t"], n_selected=t["n_selected"],
        )

    audit = None
    if any(r.audit is not None for r in results):
        if strict and any(r.audit is None for r in results):
            raise EvaluatorError("cannot combine: some ranks have audit records and some do not")
        audit = [rec for r in results for rec in (r.audit or [])]
        audit.sort(key=lambda rec: rec.question_id)
    skipped = [s for r in results for s in r.skipped]
    cropped = [c for r in results for c in r.cropped]
    # Stratified notices are derived from counts and regenerated globally below.
    warnings = [w for r in results for w in r.warnings
                if r.stratified is None or w not in r.stratified.warnings]

    # R2: merge per-rank stratified reports by summing per-stratum counts and
    # re-running the SAME estimator finalization (no inference involved)
    stratified: Optional[StratifiedReport] = None
    if any(r.stratified is not None for r in results):
        if strict and any(r.stratified is None for r in results):
            raise EvaluatorError(
                "cannot combine: some ranks have stratified reports and some do not"
            )
        base_s = base.stratified
        assert base_s is not None
        for r in results:
            s = r.stratified
            assert s is not None
            for f in ("protocol", "ranks_name", "rank_content_sha256", "cap", "alpha"):
                if getattr(s, f) != getattr(base_s, f):
                    raise EvaluatorError(
                        f"cannot combine stratified results with differing {f}: "
                        f"{getattr(s, f)!r} vs {getattr(base_s, f)!r}"
                    )
        merged: dict[str, dict[int, dict[str, int]]] = {}
        for r in results:
            for task, tr in (r.stratified.per_task.items()):  # type: ignore[union-attr]
                for sr in tr.strata:
                    c = merged.setdefault(task, {}).setdefault(
                        sr.stratum,
                        {"n_selected": 0, "n_evaluated": 0, "n_correct": 0, "n_skipped": 0},
                    )
                    c["n_selected"] += sr.n_selected
                    c["n_evaluated"] += sr.n_evaluated
                    c["n_correct"] += sr.n_correct
                    c["n_skipped"] += sr.n_skipped
        task_info = {
            t: {"kind": tr.kind, "N_t": tr.N_t, "b_t": tr.b_t}
            for t, tr in base_s.per_task.items()
        }
        proto = {
            "ranks_name": base_s.ranks_name,
            "ranks_path": base_s.ranks_path,
            "rank_content_sha256": base_s.rank_content_sha256,
            "rank_files": base_s.rank_files,
            "dataset_fingerprint": base_s.dataset_fingerprint,
            "dataset_content_sha256": base_s.dataset_content_sha256,
            "seed": base_s.seed,
            "cap": base_s.cap,
        }
        stratified = _finalize_stratified_report(
            base_s.sidecar, merged, task_info,
            alpha=base_s.alpha, proto=proto, warnings=warnings,
        )
        warnings.extend(stratified.warnings)
    weighted: Optional[dict] = None
    if base.weighted is not None:
        c_alpha, w = weighted_core_alpha(per_task, float(base.weighted["alpha"]))
        weighted = {
            "alpha": float(base.weighted["alpha"]),
            "C_alpha": c_alpha,
            "weights": w,
            "label": base.weighted["label"],
        }
    # I1: merge the actual-backend execution evidence across ranks (summed
    # counts; the backend name/impl must agree)
    backend_detail: Optional[dict] = None
    details = [r.attention_backend_detail for r in results]
    if any(d is not None for d in details):
        if strict and any(d is None for d in details):
            raise EvaluatorError(
                "cannot combine: some ranks have attention_backend_detail and some do not"
            )
        ds = [d for d in details if d is not None]
        if len({d.get("backend") for d in ds}) != 1 or len({d.get("impl") for d in ds}) != 1:
            raise EvaluatorError(
                f"cannot combine results with differing attention backend detail: "
                f"{[(d.get('backend'), d.get('impl')) for d in ds]}"
            )
        backend_detail = dict(ds[0])
        for k in ("kernel_calls", "python_calls", "metadata_transfers", "batches",
                  "warmup_kernel_calls"):
            if all(k in d for d in ds):
                backend_detail[k] = sum(int(d[k]) for d in ds)
    # I2: merge the actual scoring-backend evidence across ranks (summed kernel
    # dispatch counts; the ACTUAL used backend must agree)
    scoring_detail: Optional[dict] = None
    sdetails = [r.scoring_backend_detail for r in results]
    if any(d is not None for d in sdetails):
        if strict and any(d is None for d in sdetails):
            raise EvaluatorError(
                "cannot combine: some ranks have scoring_backend_detail and some do not"
            )
        sds = [d for d in sdetails if d is not None]
        if len({d.get("backend") for d in sds}) != 1:
            raise EvaluatorError(
                f"cannot combine results with differing scoring backend detail: "
                f"{[d.get('backend') for d in sds]}"
            )
        scoring_detail = dict(sds[0])
        for k in ("kernel_calls", "candidate_calls", "lse_calls", "argmax_calls",
                  "warmup_kernel_calls"):
            if all(k in d for d in sds):
                scoring_detail[k] = sum(int(d[k]) for d in sds)
    # Keep shared provenance; rank-local loading work is not a global value.
    load = {k: v for k, v in base.load.items()
            if all(k in r.load and r.load[k] == v for r in results)}
    if base.world_size > 1:
        for key in ("cache_hit", "parquet_rows_read", "tokenize_calls"):
            load.pop(key, None)
    if any("shard_questions" in r.load for r in results):
        membership = {q: task for r in results
                      for q, task in r.load.get("shard_questions", {}).items()}
        load["shard_questions"] = dict(sorted(membership.items()))
    return EvalResult(
        core=_core(per_task),
        per_task=per_task,
        counts=counts,
        audit=audit,
        skipped=skipped,
        cropped=cropped,
        warnings=warnings,
        config=base.config,
        strategy=base.strategy,
        attention_backend=base.attention_backend,
        scoring=base.scoring,
        rank_id=-1,
        world_size=base.world_size,
        load=load,
        attention_backend_detail=backend_detail,
        scoring_backend=base.scoring_backend,
        scoring_backend_detail=scoring_detail,
        selection=base.selection,
        stratified=stratified,
        weighted=weighted,
    )
