"""Independent native HF Llama reference over already prepared CORE rows."""

from contextlib import contextmanager
from types import SimpleNamespace
from time import perf_counter

import torch
import torch.nn.functional as F

from core_eval.data import get_pad_token_id
from core_eval.evaluator import (
    EvalResult, EvaluatorError, ExecutionCounts, QuestionAudit, TaskAggregate,
)
from core_eval.layout import MAX_LOGICAL_CONTEXT, MAX_ROWS_PER_FORWARD


class NativeGeometryError(EvaluatorError):
    """Observed benchmark geometry did not match the actual forward."""


def _reference_rows(rows, context):
    """Independent left crop; losing the first predictor empties the whole span."""
    result = []
    for row in rows:
        shift = max(0, len(row.token_ids) - context)
        start, end = row.score_start - shift, row.score_end - shift
        if start < 1:
            start = end = 1
        result.append(SimpleNamespace(question_id=row.question_id, option=row.option,
            kind=row.kind, gold=row.gold, task=row.task,
            token_ids=tuple(row.token_ids[shift:]), score_start=start,
            score_end=end,
            original_length=len(row.token_ids), cropped=row.cropped or bool(shift)))
    return result


def _ordinary(rows, pad, width=None):
    width = max(len(row.token_ids) for row in rows) if width is None else width
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, row in enumerate(rows):
        if len(row.token_ids) > width:
            raise EvaluatorError("native reference row exceeds observed width")
        ids[i, :len(row.token_ids)] = torch.tensor(row.token_ids)
        mask[i, :len(row.token_ids)] = True
    return SimpleNamespace(input_ids=ids, attention_mask=mask,
        positions=torch.arange(width).repeat(len(rows), 1), row_meta=rows,
        width=width, n_rows=len(rows), logical_tokens=int(mask.sum()))


@contextmanager
def observe_geometry(strategy, adapter):
    """Untimed observation: retain identities/extents, never production semantics."""
    import core_eval.evaluator as evaluator

    name = "plan_packed" if strategy == "packed" else "plan_ordinary"
    original = getattr(evaluator, name)
    geometry = []
    actual = []
    forward = adapter.forward_hidden
    had_override = "forward_hidden" in vars(adapter)

    def observe_forward(ids, **kwargs):
        segments = kwargs.get("segments")
        actual.append((tuple(ids.shape), None if segments is None else segments.tolist()))
        return forward(ids, **kwargs)

    def observe(*args, **kwargs):
        batches = original(*args, **kwargs)
        for batch in batches:
            geometry.append(dict(rows=[(m.question_id, m.option) for m in batch.row_meta],
                width=int(batch.input_ids.shape[-1]),
                segments=batch.segments.tolist() if strategy == "packed" else None,
                row_segments=[m.segment for m in batch.row_meta],
                forwarded=any(m.score_start < m.score_end for m in batch.row_meta)))
        return batches

    setattr(evaluator, name, observe)
    adapter.forward_hidden = observe_forward
    try:
        yield geometry
        expected = [((1 if strategy == "packed" else len(g["rows"]), g["width"]),
                     g["segments"]) for g in geometry if g["forwarded"]]
        if actual != expected:
            raise NativeGeometryError("observed native geometry differs from actual trunk inputs")
    finally:
        setattr(evaluator, name, original)
        if had_override:
            adapter.forward_hidden = forward
        else:
            del adapter.forward_hidden


def _matched_batches(dataset, geometry, packed, context, max_rows, pad):
    if geometry is None:
        raise EvaluatorError("missing observed native reference geometry")
    canonical = {(r.question_id, r.option): r for r in _reference_rows(dataset.rows(), context)}
    seen = []
    for shape in geometry:
        members, width = shape["rows"], shape["width"]
        if not members or len(members) > max_rows or not 1 <= width <= context:
            raise EvaluatorError("invalid observed native reference geometry")
        try:
            rows = [canonical[key] for key in members]
        except KeyError as exc:
            raise EvaluatorError("unknown observed native reference row") from exc
        seen.extend(members)
        if not packed:
            yield _ordinary(rows, pad, width)
            continue
        segments = shape["segments"]
        row_segments = shape["row_segments"]
        if len(row_segments) != len(rows) or len(set(row_segments)) != len(rows):
            raise EvaluatorError("invalid native reference row-to-branch membership")
        root_width = segments[0][1] if segments and 0 not in row_segments else 0
        ids, positions = [None] * width, [None] * width
        occupancy = set()
        for row, ordinal in zip(rows, row_segments):
            if not 0 <= ordinal < len(segments):
                raise EvaluatorError("invalid native reference branch ordinal")
            start, end, prefix = segments[ordinal]
            if (not 0 <= prefix <= start <= end <= width or
                    (prefix and prefix != root_width) or
                    end - start + prefix != len(row.token_ids)):
                raise EvaluatorError("invalid native reference branch extent")
            path = list(range(prefix)) + list(range(start, end))
            for logical, physical in enumerate(path):
                value = row.token_ids[logical]
                if ids[physical] is not None and (ids[physical], positions[physical]) != (value, logical):
                    raise EvaluatorError("incompatible native reference shared prefix")
                ids[physical], positions[physical] = value, logical
            occupancy.add(ordinal)
            row.segment = ordinal
        # Branches must partition physical storage, with at most one shared root.
        expected = 0
        for ordinal, (start, end, prefix) in enumerate(segments):
            if start != expected or not start <= end <= width:
                raise EvaluatorError("invalid native reference segment partition")
            if ordinal not in occupancy and (ordinal != 0 or start != 0 or prefix != 0):
                raise EvaluatorError("unowned native reference segment")
            expected = end
        if expected != width or any(value is None for value in ids):
            raise EvaluatorError("incomplete native reference branch occupancy")
        yield SimpleNamespace(input_ids=torch.tensor(ids), positions=torch.tensor(positions),
            segments=torch.tensor(segments), row_meta=rows)
    if len(seen) != len(set(seen)) or set(seen) != set(canonical):
        raise EvaluatorError("incomplete or duplicate native reference membership")


def native_reference(adapter, dataset, *, max_rows=4, max_context=258, audit=False, profile=False):
    """Use native full forwards and CE, retaining vocabulary logits for one batch.

    Questions retain prepared order. Options may span ordinary microbatches, and
    one unscorable option excludes its whole question from the denominator.
    CPU profiling uses host wall time; the native forward phase includes its
    full head. Other devices return no phases. Profiling adds no forwards or
    timing hooks to the default path.
    """
    model, device = adapter.model, adapter.device
    profile = profile and device.type == "cpu"
    phase_seconds = dict.fromkeys(("collation_layout", "input_lowering_transfer",
        "forward_attention_and_head", "output_scoring", "result_collection"), 0.0) if profile else None
    if getattr(model.config, "model_type", None) != "llama":
        raise EvaluatorError("native benchmark reference requires an HF Llama model")
    if not 1 <= max_rows <= MAX_ROWS_PER_FORWARD or not 1 <= max_context <= MAX_LOGICAL_CONTEXT:
        raise EvaluatorError("native reference row/context budget exceeds supported bounds")
    context = min(max_context, int(adapter.capabilities.max_context))
    max_rows = min(max_rows, adapter.max_rows or max_rows)
    if profile:
        phase_start = perf_counter()
    pad_token_id = get_pad_token_id(adapter.tokenizer)
    groups = {}
    for row in dataset.rows():
        groups.setdefault(row.question_id, []).append(row)
    counts = ExecutionCounts()
    outcomes, skipped, cropped = {}, [], []
    records = [] if audit else None
    warnings = []
    if profile:
        phase_seconds["collation_layout"] += perf_counter() - phase_start

    def count_head(_module, inputs, _output):
        counts.head_calls += 1
        hidden = inputs[0]
        counts.projected_states += hidden.numel() // hidden.shape[-1]

    hook = model.lm_head.register_forward_hook(count_head)
    try:
        with adapter.eval_mode(), torch.no_grad():
            for question_id, rows in groups.items():
                if profile:
                    phase_start = perf_counter()
                batches, pending = [], []
                for row in _reference_rows(rows, context):
                    if pending and (len(pending) == max_rows or
                                    sum(len(r.token_ids) for r in pending) + len(row.token_ids) > 1024):
                        batches.append(_ordinary(pending, pad_token_id))
                        pending = []
                    pending.append(row)
                if pending:
                    batches.append(_ordinary(pending, pad_token_id))
                offset = counts.batches
                counts.batches += len(batches)
                unscorable = False
                for bi, batch in enumerate(batches, offset):
                    for r, meta in enumerate(batch.row_meta):
                        unscorable |= meta.score_start == meta.score_end
                        if meta.cropped:
                            cropped.append(dict(question_id=question_id, option=meta.option,
                                task=meta.task, original_length=meta.original_length,
                                batch=bi, row=r, padded_width=batch.width))
                first = rows[0]
                if profile:
                    phase_seconds["collation_layout"] += perf_counter() - phase_start
                if unscorable:
                    skipped.append(dict(question_id=question_id, task=first.task,
                                        reason="unscorable: empty scored span after crop"))
                    continue
                scores, spans, tokens, flags, traces, options = [], [], [], [], [], []
                event_nlls, greedy_tokens = [], []
                lm_correct = True
                for bi, batch in enumerate(batches, offset):
                    if profile:
                        phase_start = perf_counter()
                    ids = batch.input_ids.to(device=device, dtype=torch.long)
                    mask = batch.attention_mask.to(device)
                    positions = batch.positions.to(device=device, dtype=torch.long)
                    if profile:
                        phase_seconds["input_lowering_transfer"] += perf_counter() - phase_start
                        phase_start = perf_counter()
                    logits = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                        use_cache=False, return_dict=True).logits
                    if profile:
                        phase_seconds["forward_attention_and_head"] += perf_counter() - phase_start
                    counts.forwards += 1
                    counts.rows += batch.n_rows
                    counts.physical_tokens += ids.numel()
                    counts.logical_tokens += batch.logical_tokens
                    counts.unique_tokens += batch.logical_tokens
                    counts.max_width = max(counts.max_width, batch.width)
                    for r, meta in enumerate(batch.row_meta):
                        if profile:
                            phase_start = perf_counter()
                        start, end = meta.score_start, meta.score_end
                        prediction_logits = logits[r, start - 1:end - 1].float()
                        targets = ids[r, start:end]
                        nll = F.cross_entropy(prediction_logits, targets, reduction="none")
                        if not torch.isfinite(nll).all():
                            raise EvaluatorError("nonfinite native reference token NLL")
                        scores.append(float(nll.mean()))
                        options.append(meta.option)
                        counts.scoring_lse += end - start
                        counts.scoring_events += end - start
                        counts.scoring_states += end - start
                        if meta.kind == "lm":
                            greedy = prediction_logits.argmax(dim=-1)
                            counts.scoring_argmax += prediction_logits.shape[0]
                            lm_correct &= bool((greedy == targets).all())
                            if audit:
                                greedy_tokens.extend(greedy.tolist())
                        if profile:
                            phase_seconds["output_scoring"] += perf_counter() - phase_start
                            phase_start = perf_counter()
                        if audit:
                            length = int(batch.attention_mask[r].sum())
                            tokens.append(batch.input_ids[r, :length].tolist())
                            spans.append((start, end))
                            flags.append(meta.cropped)
                            traces.append((bi, r))
                            event_nlls.extend(nll.tolist())
                        del prediction_logits, nll
                        if profile:
                            phase_seconds["result_collection"] += perf_counter() - phase_start
                    del logits
                if profile:
                    phase_start = perf_counter()
                winner = -1 if first.kind == "lm" else min(zip(scores, options))[1]
                correct = lm_correct if first.kind == "lm" else winner == first.gold
                outcomes[question_id] = (first.task, first.kind, first.gold, correct, winner)
                if audit:
                    records.append(QuestionAudit(
                        question_id=question_id, task=first.task, kind=first.kind,
                        gold=first.gold, n_options=len(options), winner=winner, correct=correct,
                        option_scores=scores,
                        score_spans=spans, token_ids=tokens, cropped=flags,
                        batch_rows=traces, event_nlls=event_nlls, greedy_tokens=greedy_tokens,
                        option_ids=options))
                if profile:
                    phase_seconds["result_collection"] += perf_counter() - phase_start
    finally:
        hook.remove()
    if profile:
        phase_start = perf_counter()
    counts.questions_evaluated = len(outcomes)
    counts.questions_skipped = len(skipped)
    counts.cropped_rows = len(cropped)
    per_task = {}
    remaining = {outcome[0] for outcome in outcomes.values()}
    for entry in dataset.task_table or []:
        task = str(entry["task"])
        selected = [outcome for outcome in outcomes.values() if outcome[0] == task]
        if not selected:
            continue
        remaining.discard(task)
        correct = sum(bool(outcome[3]) for outcome in selected)
        accuracy, baseline = correct / len(selected), float(entry.get("random_baseline", 0.0))
        centered = (accuracy - baseline) / (1 - baseline) if baseline != 1 else float("nan")
        per_task[task] = TaskAggregate(task, str(entry.get("type", selected[0][1])),
            len(selected), correct, accuracy, baseline, centered,
            int(entry.get("N_t", 0)), int(entry.get("n_selected", len(selected))))
    if remaining:
        if dataset.task_table:
            raise EvaluatorError(
                f"prepared rows reference tasks missing from the manifest task table: {sorted(remaining)}")
        task = next(iter(remaining))
        raise EvaluatorError(f"task {task!r} has no manifest entry; cannot take its random baseline")
    core = sum(task.c_t for task in per_task.values()) / len(per_task) if per_task else float("nan")
    result = EvalResult(core=core, per_task=per_task, counts=counts,
        audit=records, skipped=skipped, cropped=cropped, warnings=warnings,
        config=dataset.config or "full", strategy="ordinary", attention_backend="native",
        scoring="exact", rank_id=0, world_size=1,
        load={"source": dataset.source, "reader_backend": "given", "effective_context": context},
        scoring_backend_detail={"backend": "torch", "impl": "native-full-head-ce"},
        phase_seconds=phase_seconds)
    if profile:
        phase_seconds["result_collection"] += perf_counter() - phase_start
    return result


def shape_matched_native_nll(adapter, dataset, result, *, max_rows, max_context, pad_token_id, geometry):
    """Audit-only native full forwards at an evaluator arm's actual tensor shapes."""
    packed = result.strategy == "packed"
    flattened_oracle = not packed and result.attention_backend == "torch"
    batches = _matched_batches(dataset, geometry, packed, max_context,
                               min(max_rows, adapter.max_rows or max_rows), pad_token_id)
    if packed and adapter.capabilities.sliding_window:
        raise EvaluatorError("shape-matched native packed reference does not support sliding-window visibility")
    evaluated = {record.question_id for record in result.audit or []}
    records = {}
    with adapter.eval_mode(), torch.no_grad():
        for batch in batches:
            if not any(meta.question_id in evaluated for meta in batch.row_meta):
                continue
            ids = batch.input_ids.to(device=adapter.device, dtype=torch.long)
            positions = batch.positions.to(device=adapter.device, dtype=torch.long)
            if packed:
                # Independently encode each branch's own causal path and shared prefix.
                width = int(batch.input_ids.numel())
                visibility = torch.zeros((width, width), dtype=torch.bool)
                for start, end, prefix in batch.segments.tolist():
                    visibility[start:end, start:end] = torch.ones(
                        (end - start, end - start), dtype=torch.bool).tril()
                    visibility[start:end, :prefix] = True
                mask = torch.zeros(visibility.shape, dtype=adapter.compute_dtype,
                                   device=adapter.device).masked_fill(~visibility.to(adapter.device), float("-inf"))
                mask = mask.unsqueeze(0).unsqueeze(0)
                ids, positions = ids.unsqueeze(0), positions.unsqueeze(0)
            else:
                mask = batch.attention_mask.to(adapter.device)
            if flattened_oracle:
                from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

                if adapter.capabilities.attn_impl != "sdpa":
                    raise EvaluatorError("flattened oracle native reference requires SDPA")
                row_count, row_width = ids.shape
                block = torch.ones((row_width, row_width), dtype=torch.bool, device=ids.device).tril()
                visibility = torch.block_diag(*([block] * row_count))
                calls = []

                def native_row_attention(module, query, key, value, attention_mask=None,
                                         dropout=0.0, scaling=None, **kwargs):
                    # Only attention is flattened. Native trunk/head retain bounded B x W.
                    B, heads, W, dim = query.shape
                    if (B, W) != (row_count, row_width):
                        raise EvaluatorError("native oracle attention geometry differs from planned rows")
                    q = query.transpose(1, 2).reshape(B * W, heads, dim).transpose(0, 1).unsqueeze(0)
                    k = key.transpose(1, 2).reshape(B * W, key.shape[1], dim).transpose(0, 1).unsqueeze(0)
                    v = value.transpose(1, 2).reshape(B * W, value.shape[1], dim).transpose(0, 1).unsqueeze(0)
                    layer_mask = visibility
                    window = adapter.backend._window_for(module)
                    if window is not None:
                        local_positions = positions.flatten()
                        layer_mask = visibility & (local_positions[:, None] - local_positions[None, :] < window)
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=layer_mask,
                        dropout_p=dropout, scale=scaling, enable_gqa=heads != key.shape[1])
                    calls.append(module)
                    return out.squeeze(0).transpose(0, 1).reshape(B, W, heads, dim), None

                registry = ALL_ATTENTION_FUNCTIONS._local_mapping
                had_local, previous = "sdpa" in registry, registry.get("sdpa")
                try:
                    registry["sdpa"] = native_row_attention
                    logits = adapter.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                           use_cache=False, return_dict=True).logits
                    if calls != [layer.self_attn for layer in adapter.model.model.layers]:
                        raise EvaluatorError("native oracle reference did not intercept every attention layer")
                finally:
                    if had_local:
                        registry["sdpa"] = previous
                    else:
                        registry.pop("sdpa", None)
            else:
                logits = adapter.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                       use_cache=False, return_dict=True).logits
            for row, meta in enumerate(batch.row_meta):
                if meta.question_id not in evaluated:
                    continue
                if packed:
                    start, _, prefix = batch.segments[meta.segment].tolist()
                    targets = [j if j < prefix else start + j - prefix
                               for j in range(meta.score_start, meta.score_end)]
                    predictors = [j if j < prefix else start + j - prefix
                                  for j in range(meta.score_start - 1, meta.score_end - 1)]
                    prediction = logits[0, predictors].float()
                    target = ids[0, targets]
                else:
                    prediction = logits[row, meta.score_start - 1:meta.score_end - 1].float()
                    target = ids[row, meta.score_start:meta.score_end]
                nll = F.cross_entropy(prediction, target, reduction="none")
                if nll.numel() == 0 or not torch.isfinite(nll).all():
                    raise EvaluatorError("empty or nonfinite shape-matched native token NLL")
                record = records.setdefault(meta.question_id, {"option_ids": [], "scores": [], "events": [],
                    "token_ids": [], "positions": [], "score_spans": []})
                if packed:
                    start, end, prefix = batch.segments[meta.segment].tolist()
                    path = list(range(prefix)) + list(range(start, end))
                    record["token_ids"].append(ids[0, path].tolist())
                    record["positions"].append(positions[0, path].tolist())
                else:
                    length = int(batch.attention_mask[row].sum())
                    record["token_ids"].append(ids[row, :length].tolist())
                    record["positions"].append(positions[row, :length].tolist())
                record["score_spans"].append((meta.score_start, meta.score_end))
                record["option_ids"].append(meta.option)
                record["scores"].append(float(nll.mean()))
                record["events"].extend(nll.tolist())
            del logits
    return records
