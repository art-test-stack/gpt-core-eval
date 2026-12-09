"""Benchmark-only prefix-prefill comparator (NOT part of core_eval).

prefix_prefill_score_hf is the KV-cache comparator for the packed strategy:
prefill the shared prompt once, then score all branch tails in one batched
forward against a batch-replicated copy of the prefix K/V. It lives here
(benchmarks/), not in src/, because it is an experimental comparator wired to
the HF cache API, not a production scorer. Used by tests/test_core_eval.py.
"""

import torch

# ---------------------------------------------------------------------------
# Prefix prefill + genuinely batched suffix scoring (KV-cache comparator)
# ---------------------------------------------------------------------------

def _cache_kv_layers(cache):
    """[(keys, values)] per layer for transformers v4 (key_cache/value_cache)
    and v5 (cache.layers[i].keys/.values) DynamicCache alike."""
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def _replicate_prefix_cache(cache, batch_size):
    """Fresh cache of the same type with the prefix K/V replicated across the
    batch dim (duck-typed: built from the cache's own class, no import).

    `.repeat` allocates new tensors, so the pristine prefix cache is never
    mutated (some cache implementations mutate a passed cache in place even
    with use_cache=False) and each suffix chunk gets its own temporary cache —
    no per-answer deepcopy, no persistent generation cache.
    """
    kvs = _cache_kv_layers(cache)
    out = type(cache)()
    for i, (k, v) in enumerate(kvs):
        out.update(k.repeat(batch_size, 1, 1, 1), v.repeat(batch_size, 1, 1, 1), i)
    return out


@torch.no_grad()
def prefix_prefill_score_hf(adapter, prepared_batch, pad_token_id, device, max_rows=None,
                            stats=None):
    """Prefix prefill + genuinely batched teacher-forced suffix scoring.

    For each MC question whose cropped option rows share a prompt prefix:
      1. ONE prefill forward of the prompt (use_cache=True) -> temporary prefix K/V.
      2. ONE batched forward of ALL branch tails (stacked, right-padded to the
         longest tail) against a batch-replicated copy of the prefix K/V, with
         logical RoPE positions continuing at the prefix length and an attention
         mask for unequal tail lengths. Causality keeps real positions immune to
         right padding; rows are batch-independent, so siblings are isolated and
         share the prefix K/V without seeing each other's suffix tokens.
    The prefix cache is discarded after the question (no persistent cache).
    With max_rows, branches are scored in chunks of at most max_rows rows per
    suffix forward, each chunk reusing the same pristine prefix K/V.
    Non-shared questions (schema/LM/non-shared MC) fall back to
    score_batch_selected. Works on any device.
    """
    from core_eval.data import common_prefix_length
    from core_eval.strategies import first_argmin, score_batch_selected

    hf = adapter.model
    results = [None] * len(prepared_batch)
    for qi, p in enumerate(prepared_batch):
        if p.task_type != "multiple_choice":
            results[qi] = score_batch_selected(adapter, [p], pad_token_id, device,
                                               stats=stats, max_rows=max_rows)[0]
            continue
        prefix = common_prefix_length(p)
        if prefix <= 0 or set(p.starts) != {prefix}:
            results[qi] = score_batch_selected(adapter, [p], pad_token_id, device,
                                               stats=stats, max_rows=max_rows)[0]
            continue

        with torch.inference_mode():
            # 1) prefill: one forward of the shared prompt
            prompt = torch.tensor([p.tokens[0][:prefix]], dtype=torch.long, device=device)
            pos0 = torch.arange(prefix, device=device).unsqueeze(0)
            out = hf(input_ids=prompt, position_ids=pos0, use_cache=True)
            prefix_cache = out.past_key_values          # temporary; dropped after this question
            last_logits = out.logits[0, -1]             # (V,) predicts the first tail token of every branch
            if stats is not None:
                stats.add(1, prefix, prefix)

            # 2) batched suffix scoring: all branch tails in one forward per chunk
            tails = [row[prefix:] for row in p.tokens]
            max_tail = max(len(t) for t in tails)
            chunk_size = max_rows if max_rows else p.num_options
            branch_nll = [None] * p.num_options
            for c0 in range(0, p.num_options, chunk_size):
                chunk = list(range(c0, min(c0 + chunk_size, p.num_options)))
                B = len(chunk)
                tail_ids = torch.full((B, max_tail), pad_token_id, dtype=torch.long, device=device)
                for j, oi in enumerate(chunk):
                    t = tails[oi]
                    tail_ids[j, : len(t)] = torch.tensor(t, dtype=torch.long, device=device)
                mask = torch.zeros(B, prefix + max_tail, dtype=torch.long, device=device)
                mask[:, :prefix] = 1
                for j, oi in enumerate(chunk):
                    mask[j, prefix: prefix + len(tails[oi])] = 1
                pos = torch.arange(prefix, prefix + max_tail, device=device).unsqueeze(0).repeat(B, 1)
                batched_cache = _replicate_prefix_cache(prefix_cache, B)
                if stats is not None:
                    stats.add(B, max_tail, sum(len(tails[oi]) for oi in chunk))
                o = hf(input_ids=tail_ids, attention_mask=mask, position_ids=pos,
                       past_key_values=batched_cache, use_cache=False)
                tail_logits = o.logits                      # (B, max_tail, V)
                del batched_cache                           # temporary; no persistent cache

                for j, oi in enumerate(chunk):
                    s, e = p.starts[oi], p.ends[oi]
                    n_ans = e - s
                    # predictors: shared last prompt logit, then tail rows 0..n_ans-2
                    rows = [last_logits.unsqueeze(0)]
                    if n_ans > 1:
                        rows.append(tail_logits[j, : n_ans - 1])
                    logits = torch.cat(rows, dim=0)         # (n_ans, V)
                    tgts = torch.tensor(p.tokens[oi][s:e], dtype=torch.long, device=device)
                    nll = adapter.loss_from_logits(logits, tgts)
                    branch_nll[oi] = nll.mean()

        mean_t = torch.stack(branch_nll)
        winner = first_argmin(mean_t)
        results[qi] = {"correct": winner == p.gold, "mean_nll": [float(m) for m in mean_t],
                       "winner": winner, "gold": p.gold}
    return results
