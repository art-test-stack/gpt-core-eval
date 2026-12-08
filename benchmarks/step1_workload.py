"""Step 1: reference replay inputs + workload measurement on the CORE slice.

Runs core_eval.measure_slice over the capped slice (default cap=16 -> the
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
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (default_out, apply_max_seq_len, add_common_args, env_report, load_model, model_kwargs_from_args,
                    resolve_device, save_result, tokenizer_fp, DEFAULT_DATA_DIR, RESULTS_DIR)


def main():
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--name", default="step1_workload")
    args = p.parse_args()

    from core_eval import measure_slice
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
