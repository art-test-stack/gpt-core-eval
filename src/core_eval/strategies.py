"""
Scoring strategies: the pinned reference, multi-question batching, and
selected-position vocabulary-head scoring (incl. the single-token shortcut).
(core_eval.strategies)
"""

import time

import torch

from .data import PreparedExample, stack_sequences, shared_prompt_single_token


def first_argmin(values):
    """Index of the minimum, first occurrence on exact ties (stock semantics)."""
    if isinstance(values, torch.Tensor):
        return int(torch.argmin(values).item())
    return values.index(min(values))


def option_mean_nll(losses_row, start, end):
    """Mean NLL over predictor positions [start-1, end-1] of one row (device tensor)."""
    return losses_row[start - 1 : end - 1].mean()


def decide_mc_schema(mean_losses):
    """mean_losses: 1-D tensor of per-option mean NLLs -> (winner, margins)."""
    winner = first_argmin(mean_losses)
    return winner


def lm_exact_match(predictions_row, input_ids_row, start, end):
    """predictions[i] predicts input_ids[i+1]; all scored targets must match."""
    predicted = predictions_row[start - 1 : end - 1]
    actual = input_ids_row[start:end]
    return bool(torch.all(predicted == actual).item())


def centered_result(accuracy, random_baseline):
    return (accuracy - 0.01 * random_baseline) / (1.0 - 0.01 * random_baseline)


def aggregate(task_results):
    """task_results: {label: {accuracy, num_examples, random_baseline, centered_result, elapsed_time}}.

    Returns the stock-shaped log dict.
    """
    accuracy = sum(r["accuracy"] for r in task_results.values()) / len(task_results)
    time_elapsed = sum(r["elapsed_time"] for r in task_results.values())
    log_dict = {
        "core/accuracy": accuracy,
        "core/core": sum(r["centered_result"] for r in task_results.values()) / len(task_results),
        "all_core_results": task_results,
        "core/step_time_ms": time_elapsed * 1000,
    }
    return log_dict


class TaskTimer:
    def __init__(self):
        self.start = time.time()

    def elapsed(self):
        return time.time() - self.start


# -----------------------------------------------------------------------------


def score_question_reference(adapter, prepared, pad_token_id, device, padded_width=None):
    """Stock per-question scoring: one forward per option row (reference path).

    padded_width only right-pads the stacked rows to a fixed width (causally
    identical, used to bound the number of kernel shapes on MPS); the scored
    spans never touch padding.

    Returns (is_correct, per-option mean NLLs as python floats, winner).
    """
    input_ids = stack_sequences(prepared.tokens, pad_token_id)
    if padded_width is not None and padded_width > input_ids.size(1):
        input_ids = torch.nn.functional.pad(
            input_ids, (0, padded_width - input_ids.size(1)), value=pad_token_id)
    input_ids = input_ids.to(device)
    losses, predictions = adapter.forward_full(input_ids)

    if prepared.task_type == "language_modeling":
        s, e = prepared.starts[0], prepared.ends[0]
        is_correct = lm_exact_match(predictions[0], input_ids[0], s, e)
        mean_losses = [float(option_mean_nll(losses[0], s, e).item())]
        return is_correct, mean_losses, 0

    mean_losses = [
        losses[i, s - 1 : e - 1].mean().item()
        for i, (s, e) in enumerate(zip(prepared.starts, prepared.ends))
    ]
    winner = first_argmin(mean_losses)
    return winner == prepared.gold, mean_losses, winner


@torch.no_grad()
def evaluate_task_reference(adapter, prepared_list, pad_token_id, device, rank=0, world_size=1,
                            padded_width=None):
    """Stock evaluate_task: stride examples over ranks, return (accuracy, per-example)."""
    correct = torch.zeros(len(prepared_list), dtype=torch.float32)
    details = []
    for pos in range(rank, len(prepared_list), world_size):
        is_correct, mean_losses, winner = score_question_reference(
            adapter, prepared_list[pos], pad_token_id, device, padded_width=padded_width
        )
        correct[pos] = float(is_correct)
        details.append({"idx": prepared_list[pos].idx, "correct": is_correct,
                        "mean_nll": mean_losses, "winner": winner, "gold": prepared_list[pos].gold})
    accuracy = correct.mean().item() if len(correct) else 0.0
    return accuracy, details


# -----------------------------------------------------------------------------


def plan_batches_for(prepared_list, max_questions=None, token_budget=None, padded_width=None):
    """Greedy multi-question batch planning.

    Cost model of a batch = (number of rows) * (batch width), where width is
    the max row length in the batch, or the forced padded_width. A question
    joins the current batch if the resulting cost stays within token_budget
    and the question count stays within max_questions; otherwise a new batch
    starts (a single oversized question forms its own batch). With neither
    constraint given, batches of one question reproduce stock behavior.
    """
    if max_questions is None and token_budget is None:
        max_questions = 1
    rows_per_item = [p.num_options for p in prepared_list]
    max_len_per_item = [max(p.row_lengths()) for p in prepared_list]
    batches, current = [], []

    def cost(qs):
        rows = sum(rows_per_item[q] for q in qs)
        width = max(max_len_per_item[q] for q in qs)
        if padded_width is not None:
            width = max(width, padded_width)
        return rows * width

    for q in range(len(prepared_list)):
        candidate = current + [q]
        ok = True
        if max_questions is not None and len(candidate) > max_questions:
            ok = False
        if ok and token_budget is not None and current and cost(candidate) > token_budget:
            ok = False
        if ok and token_budget is not None and not current and cost(candidate) > token_budget:
            # single oversized question: still emit it alone
            ok = True
        if ok:
            current = candidate
        else:
            if current:
                batches.append(current)
            current = [q]
    if current:
        batches.append(current)
    return batches


@torch.no_grad()
def score_batch_batched(adapter, prepared_batch, pad_token_id, device, padded_width=None):
    """One forward for all rows of all questions in the batch.

    prepared_batch: list of PreparedExample.
    Returns list of per-question dicts: {correct, mean_nll (list of floats),
    winner, gold}. Reductions stay on device until the final per-question
    .item() calls (one per option mean), matching stock's granularity here.
    """
    all_rows = []          # token rows
    row_of = {}            # (question position in batch, option index) -> row
    for qi, p in enumerate(prepared_batch):
        for oi, row in enumerate(p.tokens):
            row_of[(qi, oi)] = len(all_rows)
            all_rows.append(row)

    input_ids = stack_sequences(all_rows, pad_token_id)
    if padded_width is not None and padded_width > input_ids.size(1):
        input_ids = torch.nn.functional.pad(
            input_ids, (0, padded_width - input_ids.size(1)), value=pad_token_id
        )
    input_ids = input_ids.to(device)

    losses, predictions = adapter.forward_full(input_ids)

    results = [None] * len(prepared_batch)
    for qi, p in enumerate(prepared_batch):
        if p.task_type == "language_modeling":
            row = row_of[(qi, 0)]
            s, e = p.starts[0], p.ends[0]
            correct = lm_exact_match(predictions[row], input_ids[row], s, e)
            results[qi] = {"correct": correct, "mean_nll": [float(option_mean_nll(losses[row], s, e))],
                           "winner": 0, "gold": p.gold}
        else:
            mean_losses = []
            for oi in range(p.num_options):
                row = row_of[(qi, oi)]
                s, e = p.starts[oi], p.ends[oi]
                mean_losses.append(option_mean_nll(losses[row], s, e))
            mean_t = torch.stack(mean_losses)
            winner = first_argmin(mean_t)
            results[qi] = {
                "correct": winner == p.gold,
                "mean_nll": [float(m) for m in mean_t],
                "winner": winner,
                "gold": p.gold,
            }
    return results


@torch.no_grad()
def evaluate_task_batched(adapter, prepared_list, pad_token_id, device, *,
                          max_questions=None, token_budget=None, padded_width=None,
                          rank=0, world_size=1):
    """Batched evaluation of one task; returns (accuracy, details)."""
    local = prepared_list[rank::world_size]
    batches = plan_batches_for(local, max_questions=max_questions,
                               token_budget=token_budget, padded_width=padded_width)
    correct = torch.zeros(len(prepared_list), dtype=torch.float32)
    details = []
    for batch_indices in batches:
        batch = [local[i] for i in batch_indices]
        results = score_batch_batched(adapter, batch, pad_token_id, device,
                                      padded_width=padded_width)
        for qi, res in zip(batch_indices, results):
            pos = rank + qi * world_size
            correct[pos] = float(res["correct"])
            details.append({"idx": local[qi].idx, **res})
    accuracy = correct.mean().item() if len(correct) else 0.0
    return accuracy, details


# -----------------------------------------------------------------------------


def predictor_positions(prepared, option_index):
    """Predictor positions [s-1, e-1) scored for one option (stock's span)."""
    s, e = prepared.starts[option_index], prepared.ends[option_index]
    return range(s - 1, e - 1)


def build_batch(prepared_batch, pad_token_id, padded_width=None, rows_filter=None):
    """Stack the rows of a batch of prepared questions.

    rows_filter: optional set of (qi, oi) pairs to include (used to forward
    only prompt rows in the single-token path). Returns (input_ids, row_of, width).
    """
    all_rows = []
    row_of = {}
    for qi, p in enumerate(prepared_batch):
        for oi, row in enumerate(p.tokens):
            if rows_filter is not None and (qi, oi) not in rows_filter:
                continue
            row_of[(qi, oi)] = len(all_rows)
            all_rows.append(row)
    input_ids = stack_sequences(all_rows, pad_token_id)
    if padded_width is not None and padded_width > input_ids.size(1):
        input_ids = torch.nn.functional.pad(
            input_ids, (0, padded_width - input_ids.size(1)), value=pad_token_id
        )
    return input_ids, row_of, input_ids.size(1)


def flat_predictors(prepared_batch, row_of, width):
    """Flat indices into the (R, W) batch tensor for every option's predictors.

    Returns (flat, slices) with slices = list of (qi, oi, begin, stop).
    """
    flat = []
    slices = []
    for qi, p in enumerate(prepared_batch):
        for oi in range(p.num_options):
            if (qi, oi) not in row_of:
                continue
            row = row_of[(qi, oi)]
            begin = len(flat)
            flat.extend(row * width + c for c in predictor_positions(p, oi))
            slices.append((qi, oi, begin, len(flat)))
    return torch.tensor(flat, dtype=torch.long), slices


@torch.no_grad()
def score_batch_selected(adapter, prepared_batch, pad_token_id, device, padded_width=None):
    """One trunk forward + one selected-position projection for the whole batch.

    Returns per-question dicts {correct, mean_nll (list of floats), winner, gold}.
    """
    input_ids, row_of, width = build_batch(prepared_batch, pad_token_id, padded_width)
    input_ids = input_ids.to(device)

    flat, slices = flat_predictors(prepared_batch, row_of, width)
    flat = flat.to(device)
    if flat.numel():
        losses_flat, preds_flat = adapter.forward_selected(input_ids, flat)
    else:
        losses_flat = torch.zeros(0, device=device)
        preds_flat = torch.zeros(0, dtype=torch.long, device=device)

    by_question = {}
    for qi, oi, begin, stop in slices:
        by_question.setdefault(qi, []).append((oi, begin, stop))

    results = [None] * len(prepared_batch)
    for qi, p in enumerate(prepared_batch):
        if p.task_type == "language_modeling":
            _, begin, stop = by_question[qi][0]
            s, e = p.starts[0], p.ends[0]
            targets = input_ids[row_of[(qi, 0)]][s:e]
            correct = bool(torch.all(preds_flat[begin:stop] == targets).item())
            mean = losses_flat[begin:stop].mean()
            results[qi] = {"correct": correct, "mean_nll": [float(mean)], "winner": 0, "gold": p.gold}
        else:
            means = torch.stack([losses_flat[b:st].mean() for _, b, st in sorted(by_question[qi])])
            winner = first_argmin(means)
            results[qi] = {
                "correct": winner == p.gold,
                "mean_nll": [float(m) for m in means],
                "winner": winner,
                "gold": p.gold,
            }
    return results


@torch.no_grad()
def score_batch_single_token(adapter, prepared_batch, pad_token_id, device, padded_width=None):
    """PR #62's single-token shortcut, batched across questions.

    Eligible MC questions (shared cropped prompt, one scored token per option)
    contribute ONE prompt row each; the prompt's last position is projected
    once per option and cross-entropy'd against that option's target in a
    single batched loss call. Ineligible questions fall back to
    score_batch_selected on their own rows. Returns per-question dicts.
    """
    results = [None] * len(prepared_batch)
    eligible = []  # (qi, prompt, targets)
    for qi, p in enumerate(prepared_batch):
        if p.task_type == "multiple_choice":
            st = shared_prompt_single_token(p)
            if st is not None:
                eligible.append((qi, st[0], st[1]))
                continue
        results[qi] = score_batch_selected(adapter, [p], pad_token_id, device,
                                           padded_width=padded_width)[0]
    if not eligible:
        return results

    prompts = [prompt for _, prompt, _ in eligible]
    ids = stack_sequences(prompts, pad_token_id)
    if padded_width is not None and padded_width > ids.size(1):
        ids = torch.nn.functional.pad(ids, (0, padded_width - ids.size(1)), value=pad_token_id)
    ids = ids.to(device)
    width = ids.size(1)
    last = torch.tensor([len(p) - 1 for p in prompts], dtype=torch.long, device=device)
    base_flat = torch.arange(len(prompts), device=device) * width + last

    rep_flat = []
    all_targets = []
    spans = []
    for qi, _, targets in eligible:
        begin = len(rep_flat)
        for t in targets:
            rep_flat.append(int(base_flat[qi]))
            all_targets.append(int(t))
        spans.append((qi, begin, len(rep_flat)))

    rep_flat = torch.tensor(rep_flat, dtype=torch.long, device=device)
    targets_t = torch.tensor(all_targets, dtype=torch.long, device=device)
    logits = adapter.project_logits(ids, rep_flat)      # (N, V) through the native head
    nll = adapter.loss_from_logits(logits, targets_t)    # (N,) float32, on device
    for qi, begin, stop in spans:
        opt_nll = nll[begin:stop]
        winner = first_argmin(opt_nll)
        results[qi] = {"correct": winner == prepared_batch[qi].gold,
                       "mean_nll": [float(x) for x in opt_nll],
                       "winner": winner, "gold": prepared_batch[qi].gold}
    return results
