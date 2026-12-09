"""Step 1: reference replay inputs + workload measurement on the CORE slice.

Runs the workload measurement (measure_slice, kept in this benchmark) over the capped slice (default cap=16 -> the
352-question slice used in GPT-Lab PRs #61/#62) and writes the distribution
report: prompt lengths, answer lengths, choices per question, stock padding,
single-token choices, shareable prefix tokens after cropping, eligible
question fraction and shareable-token fraction.

Command:
  .venv-style python benchmarks/step1_workload.py --cap 16 --model smollm2 \
      --out results/step1_workload_cap16.json
"""

import argparse
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (default_out, apply_max_seq_len, add_common_args, env_report, load_model, model_kwargs_from_args,
                    resolve_device, save_result, tokenizer_fp)


# -----------------------------------------------------------------------------
# workload measurement (benchmark-only; lives here, not in src/)
# -----------------------------------------------------------------------------

from core_eval.data import (ensure_bundle, fingerprint, load_task_data, load_tasks,
                            prepare_task, shared_prompt_single_token, task_meta_of)
from core_eval.data import common_prefix_length  # noqa: E402  (moved with measure_slice)

def _dist(values):
    if not values:
        return {}
    vs = sorted(values)
    n = len(vs)
    return {
        "count": n, "min": vs[0],
        "p05": vs[max(0, int(0.05 * n) - 1)], "p25": vs[max(0, int(0.25 * n) - 1)],
        "median": vs[n // 2], "p75": vs[min(n - 1, int(0.75 * n))],
        "p95": vs[min(n - 1, int(0.95 * n) - 1)], "max": vs[-1],
        "mean": statistics.fmean(values), "total": sum(values),
    }


def measure_slice(tokenizer, data_dir, cap=16, max_seq_len=None, tokenizer_fp=None,
                  cache=None, verbose=False, clamp_crop=False):
    """Workload distributions over a capped CORE slice (default cap=16 -> the
    352-question slice): prompt/answer lengths, choices, stock padding,
    single-token choices, shareable prefix tokens, eligible-question and
    shareable-token fractions."""
    bundle_dir = ensure_bundle(data_dir)
    tasks = load_tasks(bundle_dir)

    report = {"cap": cap, "max_seq_len": max_seq_len, "tokenizer_fp": tokenizer_fp,
              "tasks": {}, "aggregate": {}}
    agg = {"questions": 0, "rows": 0, "prompt_len": [], "answer_len": [], "row_len": [],
           "choices": [], "padding_stock": [], "single_token_options": 0, "total_options": 0,
           "eligible_questions": 0, "mc_questions": 0, "mc_rows": 0, "mc_tokens_stock": 0,
           "mc_tokens_shared": 0}

    for task in tasks:
        meta = task_meta_of(task)
        label = meta["label"]
        data, full_len = load_task_data(bundle_dir, meta, cap)
        if cache is not None:
            fp = fingerprint(bundle_dir, meta, cap, tokenizer_fp, max_seq_len, clamp_crop)
            prepared = cache.load(fp)  # cache first; prepare only on a miss
            if prepared is None:
                prepared = prepare_task(tokenizer, data, meta, max_seq_len, clamp_crop=clamp_crop)
                cache.save(fp, meta["task_type"], prepared)
        else:
            prepared = prepare_task(tokenizer, data, meta, max_seq_len, clamp_crop=clamp_crop)

        t = {"task_type": meta["task_type"], "num_examples": len(data), "full_length": full_len,
             "num_fewshot": meta["num_fewshot"], "prompt_len": [], "answer_len": [],
             "row_len": [], "choices": [], "padding_stock": [], "single_token_options": 0,
             "total_options": 0, "eligible_single_token": 0, "shared_prefix_tokens": [],
             "cropped_rows": 0, "mc_tokens_stock": 0, "mc_tokens_shared": 0}
        for p in prepared:
            width = max(p.row_lengths())
            eligible = shared_prompt_single_token(p) is not None
            prefix = common_prefix_length(p)
            for oi in range(p.num_options):
                alen = p.ends[oi] - p.starts[oi]
                rlen = len(p.tokens[oi])
                t["answer_len"].append(alen)
                t["row_len"].append(rlen)
                t["padding_stock"].append(width - rlen)
                t["prompt_len"].append(p.starts[oi])
                t["total_options"] += 1
                if alen == 1:
                    t["single_token_options"] += 1
                if max_seq_len is not None and rlen == max_seq_len:
                    t["cropped_rows"] += 1
            t["choices"].append(p.num_options)
            t["shared_prefix_tokens"].append(prefix)
            if eligible:
                t["eligible_single_token"] += 1
            if p.task_type == "multiple_choice":
                t["mc_tokens_stock"] += sum(p.row_lengths())
                t["mc_tokens_shared"] += prefix + sum(p.ends[oi] - p.starts[oi]
                                                      for oi in range(p.num_options))
            agg["questions"] += 1
            agg["rows"] += p.num_options
            agg["prompt_len"] += [p.starts[oi] for oi in range(p.num_options)]
            agg["answer_len"] += [p.ends[oi] - p.starts[oi] for oi in range(p.num_options)]
            agg["row_len"] += p.row_lengths()
            agg["choices"].append(p.num_options)
            agg["padding_stock"] += [width - len(r) for r in p.tokens]
            agg["single_token_options"] += sum(1 for oi in range(p.num_options)
                                               if p.ends[oi] - p.starts[oi] == 1)
            agg["total_options"] += p.num_options
            if eligible:
                agg["eligible_questions"] += 1
            if p.task_type == "multiple_choice":
                agg["mc_questions"] += 1
                agg["mc_rows"] += p.num_options
                agg["mc_tokens_stock"] += sum(p.row_lengths())
                agg["mc_tokens_shared"] += prefix + sum(
                    p.ends[oi] - p.starts[oi] for oi in range(p.num_options))

        t_out = {k: v for k, v in t.items() if k not in (
            "prompt_len", "answer_len", "row_len", "choices", "padding_stock",
            "shared_prefix_tokens")}
        for key in ("prompt_len", "answer_len", "row_len", "choices", "padding_stock",
                    "shared_prefix_tokens"):
            t_out[key] = _dist(t[key])
        report["tasks"][label] = t_out
        if verbose:
            print(f"{label}: {t_out['num_examples']} examples, type={meta['task_type']}")

    report["aggregate"] = {
        "questions": agg["questions"], "rows": agg["rows"],
        "choices_per_question": _dist(agg["choices"]),
        "prompt_len": _dist(agg["prompt_len"]), "answer_len": _dist(agg["answer_len"]),
        "row_len": _dist(agg["row_len"]), "padding_stock": _dist(agg["padding_stock"]),
        "single_token_option_fraction": agg["single_token_options"] / max(1, agg["total_options"]),
        "eligible_single_token_question_fraction": agg["eligible_questions"] / max(1, agg["questions"]),
        "eligible_single_token_questions": agg["eligible_questions"],
        "mc_questions": agg["mc_questions"], "mc_rows": agg["mc_rows"],
        "mc_token_sharing_saved_fraction": (
            (agg["mc_tokens_stock"] - agg["mc_tokens_shared"]) / agg["mc_tokens_stock"]
            if agg["mc_tokens_stock"] else 0.0),
        "mc_tokens_stock": agg["mc_tokens_stock"], "mc_tokens_shared": agg["mc_tokens_shared"],
        "mc_tokens_saved": agg["mc_tokens_stock"] - agg["mc_tokens_shared"],
        "all_tokens_stock": sum(agg["row_len"]),
    }
    return report


def main():
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--name", default="step1_workload")
    args = p.parse_args()

    from core_eval.data import PreparedCache

    device = resolve_device(args.device)
    adapter, tok, model_info = load_model(args.model, device, seed=args.seed, **model_kwargs_from_args(args))
    adapter, laptop_limits = apply_max_seq_len(adapter, args, device, model_info)
    max_seq_len = adapter.max_seq_len

    cache_dir = os.path.join(args.data_dir, "prepared-cache")
    cache = PreparedCache(cache_dir)
    fp = tokenizer_fp(args.model)

    import time
    t0 = time.perf_counter()
    report = measure_slice(tok, args.data_dir, cap=(args.cap if args.cap > 0 else None),
                           max_seq_len=max_seq_len, tokenizer_fp=fp, cache=cache,
                           clamp_crop=getattr(args, "clamp_crop", False))
    report["wall_s"] = time.perf_counter() - t0
    report["env"] = env_report(device)
    report["model"] = model_info

    out = args.out or default_out(args, device, f"{args.name}_cap{args.cap}.json")
    save_result(out, report)

    agg = report["aggregate"]
    print(f"slice: {agg['questions']} questions, {agg['rows']} rows")
    print(f"choices/question: median {agg['choices_per_question']['median']}, "
          f"mean {agg['choices_per_question']['mean']:.2f}")
    print(f"prompt len: median {agg['prompt_len']['median']}, p95 {agg['prompt_len']['p95']}, "
          f"max {agg['prompt_len']['max']}")
    print(f"answer len: median {agg['answer_len']['median']}, p95 {agg['answer_len']['p95']}, "
          f"max {agg['answer_len']['max']}")
    print(f"single-token options: {agg['single_token_option_fraction']:.4f}")
    print(f"eligible single-token questions: {agg['eligible_single_token_questions']} "
          f"({agg['eligible_single_token_question_fraction']:.4f})")
    print(f"MC token sharing saves: {agg['mc_tokens_saved']} / {agg['mc_tokens_stock']} "
          f"= {agg['mc_token_sharing_saved_fraction']:.4f} of MC tokens")


if __name__ == "__main__":
    main()
