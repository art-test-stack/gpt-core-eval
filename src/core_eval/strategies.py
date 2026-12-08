"""
Scoring strategies: the pinned reference, multi-question batching, and
selected-position vocabulary-head scoring (incl. the single-token shortcut).
(core_eval.strategies)
"""

import time

import torch

from .data import PreparedExample, stack_sequences, shared_prompt_single_token


# -----------------------------------------------------------------------------
# Distributed helpers: discover ranks, shard once, reduce globally
# -----------------------------------------------------------------------------

def discover_rank_world(rank=0, world_size=1):
    """Discover distributed ranks from torch.distributed when initialized
    (stock behavior), else use the passed-in values."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return rank, world_size


def shard_indices(n, rank, world_size):
    """The stock stride shard: range(rank, n, world_size)."""
    return list(range(rank, n, world_size))


def reduce_correct_total(correct, device=None):
    """Globally reduce correct counts and totals across ranks (stock all_reduce).

    Returns (correct_reduced, total). No-op when not distributed.
    """
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return correct, float(correct.numel())
    dev = torch.device("cuda") if (device is not None and getattr(device, "type", "") == "cuda") \
        else torch.device("cpu")
    buf = torch.cat([correct.to(dev).reshape(-1).float(),
                     torch.tensor([float(correct.numel())], device=dev)])
    torch.distributed.all_reduce(buf, op=torch.distributed.ReduceOp.SUM)
    return buf[:-1].reshape(correct.shape).cpu(), float(buf[-1].item())


class LayoutStats:
    """Executed-layout accounting: rows and tokens actually forwarded after
    cropping (padded and real), used to derive token savings per strategy."""

    def __init__(self):
        self.forwards = 0
        self.rows = 0
        self.tokens_padded = 0
        self.tokens_real = 0

    def add(self, rows, width, real_tokens):
        self.forwards += 1
        self.rows += rows
        self.tokens_padded += rows * width
        self.tokens_real += real_tokens

    def as_dict(self):
        return {"forwards": self.forwards, "rows": self.rows,
                "tokens_padded": self.tokens_padded, "tokens_real": self.tokens_real}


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


def score_question_reference(adapter, prepared, pad_token_id, device, padded_width=None,
                             stats=None):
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
    if stats is not None:
        stats.add(input_ids.size(0), input_ids.size(1), sum(len(t) for t in prepared.tokens))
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
                            padded_width=None, stats=None):
    """Stock evaluate_task: stride examples over ranks, return (accuracy, per-example).

    The caller is expected to have sharded once (shard_indices) and to reduce
    correct/total globally (reduce_correct_total) when distributed.
    """
    correct = torch.zeros(len(prepared_list), dtype=torch.float32)
    details = []
    for pos in range(rank, len(prepared_list), world_size):
        is_correct, mean_losses, winner = score_question_reference(
            adapter, prepared_list[pos], pad_token_id, device, padded_width=padded_width, stats=stats
        )
        correct[pos] = float(is_correct)
        details.append({"idx": prepared_list[pos].idx, "correct": is_correct,
                        "mean_nll": mean_losses, "winner": winner, "gold": prepared_list[pos].gold})
    accuracy = correct.mean().item() if len(correct) else 0.0
    return accuracy, details


# -----------------------------------------------------------------------------


def plan_batches_for(prepared_list, max_questions=None, token_budget=None, padded_width=None,
                     max_rows=None):
    """Greedy multi-question batch planning.

    Cost model of a batch = (number of rows) * (batch width), where width is
    the max row length in the batch, or the forced padded_width. A question
    joins the current batch if the resulting cost stays within token_budget,
    the question count stays within max_questions, and the row count stays
    within max_rows (a hard cap on input rows per forward, including expanded
    choices); otherwise a new batch starts (a single oversized question forms
    its own batch, microbatched later by the scorer if needed). With neither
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
        if ok and max_rows is not None and sum(rows_per_item[i] for i in candidate) > max_rows:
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


def _microbatch_rows(rows, max_rows):
    """Split a list of rows into chunks of at most max_rows rows."""
    if max_rows is None or len(rows) <= max_rows:
        return [rows]
    return [rows[i:i + max_rows] for i in range(0, len(rows), max_rows)]


@torch.no_grad()
def score_batch_batched(adapter, prepared_batch, pad_token_id, device, padded_width=None,
                        stats=None, max_rows=None):
    """One forward for all rows of all questions in the batch.

    prepared_batch: list of PreparedExample. With max_rows, a question with
    more option rows than max_rows is forwarded in row microbatches and the
    per-question scores are reassembled afterwards (rows are independent in
    this layout).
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

    if max_rows is not None and len(all_rows) > max_rows:
        # microbatch: forward row chunks, reassemble per question afterwards
        per_row_losses, per_row_preds = {}, {}
        for chunk in _microbatch_rows(list(range(len(all_rows))), max_rows):
            rows = [all_rows[i] for i in chunk]
            input_ids = stack_sequences(rows, pad_token_id)
            if padded_width is not None and padded_width > input_ids.size(1):
                input_ids = torch.nn.functional.pad(
                    input_ids, (0, padded_width - input_ids.size(1)), value=pad_token_id)
            if stats is not None:
                stats.add(input_ids.size(0), input_ids.size(1), sum(len(r) for r in rows))
            input_ids = input_ids.to(device)
            losses, predictions = adapter.forward_full(input_ids)
            for j, i in enumerate(chunk):
                per_row_losses[i] = losses[j]
                per_row_preds[i] = predictions[j]
        results = [None] * len(prepared_batch)
        for qi, p in enumerate(prepared_batch):
            if p.task_type == "language_modeling":
                row = row_of[(qi, 0)]
                s, e = p.starts[0], p.ends[0]
                actual = torch.tensor(p.tokens[0], device=per_row_preds[row].device)
                correct = lm_exact_match(per_row_preds[row], actual, s, e)
                results[qi] = {"correct": correct,
                               "mean_nll": [float(option_mean_nll(per_row_losses[row], s, e))],
                               "winner": 0, "gold": p.gold}
            else:
                mean_losses = [option_mean_nll(per_row_losses[row_of[(qi, oi)]], p.starts[oi], p.ends[oi])
                               for oi in range(p.num_options)]
                mean_t = torch.stack(mean_losses)
                winner = first_argmin(mean_t)
                results[qi] = {"correct": winner == p.gold,
                               "mean_nll": [float(m) for m in mean_t],
                               "winner": winner, "gold": p.gold}
        return results

    input_ids = stack_sequences(all_rows, pad_token_id)
    if padded_width is not None and padded_width > input_ids.size(1):
        input_ids = torch.nn.functional.pad(
            input_ids, (0, padded_width - input_ids.size(1)), value=pad_token_id
        )
    if stats is not None:
        stats.add(input_ids.size(0), input_ids.size(1), sum(len(r) for r in all_rows))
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
                          rank=0, world_size=1, stats=None, max_rows=None):
    """Batched evaluation of one task; returns (accuracy, details)."""
    local = prepared_list[rank::world_size]
    batches = plan_batches_for(local, max_questions=max_questions,
                               token_budget=token_budget, padded_width=padded_width,
                               max_rows=max_rows)
    correct = torch.zeros(len(prepared_list), dtype=torch.float32)
    details = []
    for batch_indices in batches:
        batch = [local[i] for i in batch_indices]
        results = score_batch_batched(adapter, batch, pad_token_id, device,
                                      padded_width=padded_width, stats=stats, max_rows=max_rows)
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
def score_batch_selected(adapter, prepared_batch, pad_token_id, device, padded_width=None,
                         stats=None, max_rows=None):
    """One trunk forward + one selected-position projection for the whole batch.

    With max_rows, questions with more option rows than max_rows are forwarded
    in row microbatches; per-question scores are reassembled by question.
    Returns per-question dicts {correct, mean_nll (list of floats), winner, gold}.
    """
    if max_rows is not None and any(p.num_options > max_rows for p in prepared_batch):
        results = [None] * len(prepared_batch)
        for qi, p in enumerate(prepared_batch):
            if p.num_options <= max_rows:
                continue
            single = score_batch_selected(adapter, [p], pad_token_id, device,
                                          padded_width=padded_width, stats=stats, max_rows=None)
            results[qi] = single[0]
        todo = [qi for qi, p in enumerate(prepared_batch) if p.num_options <= max_rows]
        if todo:
            sub = score_batch_selected(adapter, [prepared_batch[qi] for qi in todo], pad_token_id,
                                       device, padded_width=padded_width, stats=stats,
                                       max_rows=max_rows)
            for qi, r in zip(todo, sub):
                results[qi] = r
        return results

    input_ids, row_of, width = build_batch(prepared_batch, pad_token_id, padded_width)
    if stats is not None:
        stats.add(input_ids.size(0), input_ids.size(1),
                  sum(len(r) for p in prepared_batch for r in p.tokens))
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
def score_batch_single_token(adapter, prepared_batch, pad_token_id, device, padded_width=None,
                             stats=None, max_rows=None):
    """Single-token shortcut, batched across questions.

    Eligible MC questions (shared cropped prompt, one scored token per option)
    contribute ONE prompt row each; the prompt's last position is projected
    once per option and cross-entropy'd against that option's target in a
    single batched loss call. Ineligible questions fall back to
    score_batch_selected on their own rows. Mixed eligible/ineligible batches
    preserve prompt indices (by eligible-list position) and option order.
    Returns per-question dicts.
    """
    results = [None] * len(prepared_batch)
    eligible = []  # (qi, prompt, targets) in batch order
    for qi, p in enumerate(prepared_batch):
        if p.task_type == "multiple_choice":
            st = shared_prompt_single_token(p)
            if st is not None:
                eligible.append((qi, st[0], st[1]))
                continue
        results[qi] = score_batch_selected(adapter, [p], pad_token_id, device,
                                           padded_width=padded_width, stats=stats,
                                           max_rows=max_rows)[0]
    if not eligible:
        return results

    prompts = [prompt for _, prompt, _ in eligible]
    ids = stack_sequences(prompts, pad_token_id)
    if padded_width is not None and padded_width > ids.size(1):
        ids = torch.nn.functional.pad(ids, (0, padded_width - ids.size(1)), value=pad_token_id)
    if stats is not None:
        stats.add(ids.size(0), ids.size(1), sum(len(p) for p in prompts))
    ids = ids.to(device)
    width = ids.size(1)
    last = torch.tensor([len(p) - 1 for p in prompts], dtype=torch.long, device=device)
    base_flat = torch.arange(len(prompts), device=device) * width + last

    rep_flat = []
    all_targets = []
    spans = []
    for ei, (qi, _, targets) in enumerate(eligible):
        begin = len(rep_flat)
        for t in targets:  # option order preserved
            rep_flat.append(int(base_flat[ei]))  # eligible-list position, not batch qi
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
