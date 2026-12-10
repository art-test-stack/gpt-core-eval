"""Independent native HF Llama reference over already prepared CORE rows."""

import torch
import torch.nn.functional as F

from core_eval.data import get_bos_token_id
from core_eval.evaluator import (
    EvalResult, EvaluatorError, ExecutionCounts, QuestionAudit, _aggregate, _core,
)
from core_eval.layout import MAX_LOGICAL_CONTEXT, MAX_ROWS_PER_FORWARD, plan_ordinary


def native_reference(adapter, dataset, *, max_rows=4, max_context=258, audit=False):
    """Use native full forwards and CE, retaining vocabulary logits for one batch.

    Questions retain prepared order. Options may span ordinary microbatches, and
    one unscorable option excludes its whole question from the denominator.
    """
    model, device = adapter.model, adapter.device
    if getattr(model.config, "model_type", None) != "llama":
        raise EvaluatorError("native benchmark reference requires an HF Llama model")
    if not 1 <= max_rows <= MAX_ROWS_PER_FORWARD or not 1 <= max_context <= MAX_LOGICAL_CONTEXT:
        raise EvaluatorError("native reference row/context budget exceeds supported bounds")
    context = min(max_context, int(adapter.capabilities.max_context))
    max_rows = min(max_rows, adapter.max_rows or max_rows)
    bos = get_bos_token_id(adapter.tokenizer)
    groups = {}
    for row in dataset.rows():
        groups.setdefault(row.question_id, []).append(row)
    counts = ExecutionCounts()
    outcomes, skipped, cropped = {}, [], []
    records = [] if audit else None
    warnings = []

    def count_head(_module, inputs, _output):
        counts.head_calls += 1
        hidden = inputs[0]
        counts.projected_states += hidden.numel() // hidden.shape[-1]

    hook = model.lm_head.register_forward_hook(count_head)
    try:
        with adapter.eval_mode(), torch.no_grad():
            for question_id, rows in groups.items():
                batches = plan_ordinary(rows, max_rows=max_rows, max_context=context,
                                        pad_token_id=bos)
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
                if unscorable:
                    skipped.append(dict(question_id=question_id, task=first.task,
                                        reason="unscorable: empty scored span after crop"))
                    continue
                scores, spans, tokens, flags, traces, options = [], [], [], [], [], []
                event_nlls, greedy_tokens = [], []
                lm_correct = True
                for bi, batch in enumerate(batches, offset):
                    ids = batch.input_ids.to(device=device, dtype=torch.long)
                    logits = model(input_ids=ids,
                        attention_mask=batch.attention_mask.to(device),
                        position_ids=batch.positions.to(device=device, dtype=torch.long),
                        use_cache=False, return_dict=True).logits
                    counts.forwards += 1
                    counts.rows += batch.n_rows
                    counts.logical_tokens += batch.logical_tokens
                    counts.unique_tokens += batch.logical_tokens
                    counts.max_width = max(counts.max_width, batch.width)
                    for r, meta in enumerate(batch.row_meta):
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
                            lm_correct &= bool((greedy == targets).all())
                            if audit:
                                greedy_tokens.extend(greedy.tolist())
                        if audit:
                            length = int(batch.attention_mask[r].sum())
                            tokens.append(batch.input_ids[r, :length].tolist())
                            spans.append((start, end))
                            flags.append(meta.cropped)
                            traces.append((bi, r))
                            event_nlls.extend(nll.tolist())
                        del prediction_logits, nll
                    del logits
                winner = -1 if first.kind == "lm" else min(zip(scores, options))[1]
                correct = lm_correct if first.kind == "lm" else winner == first.gold
                outcomes[question_id] = (first.task, first.kind, first.gold, correct, winner)
                if audit:
                    records.append(QuestionAudit(
                        question_id=question_id, task=first.task, kind=first.kind,
                        gold=first.gold, n_options=len(options), winner=winner, correct=correct,
                        option_scores=[score for _, score in sorted(zip(options, scores))],
                        score_spans=spans, token_ids=tokens, cropped=flags,
                        batch_rows=traces, event_nlls=event_nlls, greedy_tokens=greedy_tokens,
                        option_ids=options))
    finally:
        hook.remove()
    counts.questions_evaluated = len(outcomes)
    counts.questions_skipped = len(skipped)
    counts.cropped_rows = len(cropped)
    per_task = _aggregate(outcomes, dataset, warnings, strict=True)
    return EvalResult(core=_core(per_task), per_task=per_task, counts=counts,
        audit=records, skipped=skipped, cropped=cropped, warnings=warnings,
        config=dataset.config or "full", strategy="ordinary", attention_backend="native",
        scoring="exact", rank_id=0, world_size=1,
        load={"source": dataset.source, "reader_backend": "given", "effective_context": context},
        scoring_backend_detail={"backend": "torch", "impl": "native-full-head-ce"})
