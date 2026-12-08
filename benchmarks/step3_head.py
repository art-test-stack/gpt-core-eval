"""Step 3: selected-position vocabulary-head scoring vs reference and batched.

Benchmarks:
  - reference: stock full-projection forward per question
  - batched:   multi-question batching, still full projection (B,T,V)
  - selected:  one trunk forward per batch + lm_head pre-hook projecting only
               the predictor positions [s-1, e-1) of each option row
  - single_token: PR #62 shortcut batched across questions (one prompt row per
               eligible question, last-position logits score all options)

Reports warm e2e time, per-task accuracy, core metrics, NLL drift / bitwise
equality / winner flips vs the reference, and selected-projection-only
timing (trunk vs head) where measurable.

Commands:
  python benchmarks/step3_head.py --model gptlab-tiny --device mps --cap 16
  python benchmarks/step3_head.py --model smollm2 --device mps --cap 16 --tasks 2
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (default_out, apply_max_seq_len, RESULTS_DIR, Timer, add_common_args, env_report, load_model,
                    model_kwargs_from_args, peak_memory, resolve_device, save_result, tokenizer_fp)
from step2_batching import compare_details


def run_strategy(ev_kwargs, adapter, tok, device, cap, fp, tasks_limit=None, data_dir=None):
    from core_eval import CoreEvaluator
    ev_kwargs = dict(ev_kwargs)
    ev_kwargs.setdefault("max_rows", getattr(args, "max_rows", None))
    ev = CoreEvaluator(data_dir, cache_dir=os.path.join(data_dir, "prepared-cache"),
                       max_example_len=getattr(args, "max_example_len", None), clamp_crop=getattr(args, "clamp_crop", False), **ev_kwargs)
    if tasks_limit:
        import core_eval.data as b
        orig = b.load_tasks
        b.load_tasks = lambda bundle_dir: orig(bundle_dir)[:tasks_limit]
    try:
        with Timer(device) as t:
            results = ev.evaluate(adapter, tok, device, max_per_task=cap, tokenizer_fp=fp)
    finally:
        if tasks_limit:
            b.load_tasks = orig
    return results, t.elapsed


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--name", default="step3_head")
    p.add_argument("--tasks", type=int, default=None)
    p.add_argument("--max-questions", type=int, nargs="+", default=[4, 8, 16])
    p.add_argument("--padded-width", type=int, nargs="+", default=None)
    p.add_argument("--only", default=None, help="comma-separated arm names to run")
    args = p.parse_args()

    device = resolve_device(args.device)
    adapter, tok, model_info = load_model(args.model, device, seed=args.seed,
                                          ckpt_dir=os.path.join(args.data_dir, "ckpt"),
                                          **model_kwargs_from_args(args))
    adapter, laptop_limits = apply_max_seq_len(adapter, args, device, model_info)
    fp = tokenizer_fp(args.model)
    cap = args.cap

    arms = {
        "reference": {"strategy": "reference"},
        "selected_q1": {"strategy": "selected", "max_questions": 1},
    }
    for mq in args.max_questions:
        arms[f"selected_q{mq}"] = {"strategy": "selected", "max_questions": mq}
        arms[f"single_token_q{mq}"] = {"strategy": "single_token", "max_questions": mq}
    arms["batched_q8"] = {"strategy": "batched", "max_questions": 8}

    _pw = args.padded_width[0] if getattr(args, "padded_width", None) else None
    for _kw in arms.values():
        _kw.setdefault("padded_width", _pw)
    if args.only:
        keep = set(args.only.split(","))
        arms = {k: v for k, v in arms.items() if k in keep or k == "reference"}
    out = {"env": env_report(device), "model": model_info, "laptop_limits": laptop_limits, "cap": cap, "arms": {}}
    ref = None
    for name, kw in arms.items():
        results, elapsed = run_strategy(kw, adapter, tok, device, cap, fp,
                                        tasks_limit=args.tasks, data_dir=args.data_dir)
        entry = {
            "warm_e2e_s": elapsed,
            "core_accuracy": results["core/accuracy"],
            "core_core": results["core/core"],
            "prep_cold_s": results["core/prep_cold_s"],
            "prep_warm_s": results["core/prep_warm_s"],
            "task_accuracies": {k: v["accuracy"] for k, v in results["all_core_results"].items()},
            "peak_mem_bytes": peak_memory(device),
        }
        if name == "reference":
            ref = results
            entry["details"] = [d for v in results["all_core_results"].values() for d in v.get("details", [])]
        else:
            cand = [d for v in results["all_core_results"].values() for d in v.get("details", [])]
            refd = [d for v in ref["all_core_results"].values() for d in v.get("details", [])]
            entry["vs_reference"] = compare_details(refd, cand)
        out["arms"][name] = entry
        print(f"{name}: warm {elapsed:.2f}s core={results['core/core']:.6f}", flush=True)
        from common import reset_memory
        reset_memory(device)

    out_path = args.out or default_out(args, device, f"{args.name}_{args.model}_cap{cap}.json")
    save_result(out_path, out)
