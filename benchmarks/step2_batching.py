"""Step 2: reference vs multi-question batching on the CORE slice.

Runs the reference (stock per-question) scorer and the batched candidate
(greedily packed under a token budget, question/choice identity preserved)
on identical prepared inputs, then compares:
  - warm end-to-end wall time (trainer's evaluation call -> returned scores)
  - per-task accuracy, core/accuracy, core/core
  - per-option mean-NLL drift (max abs), bitwise-equal option count,
    winner flips, LM exact-match changes

Commands (from repo root, with the benchmark venv active):
  python benchmarks/step2_batching.py --model gptlab-tiny --device mps --cap 16
  python benchmarks/step2_batching.py --model smollm2 --device mps --cap 16
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (apply_max_seq_len, DEFAULT_DATA_DIR, RESULTS_DIR, Timer, add_common_args,
                    env_report, load_model, model_kwargs_from_args, peak_memory,
                    resolve_device, save_result, tokenizer_fp)


def compare_details(ref_details, cand_details):
    by_idx_ref = {(d.get("task"), d["idx"]): d for d in ref_details}
    nll_abs_max = 0.0
    bitwise_equal = 0
    total_options = 0
    winner_flips = 0
    lm_changes = 0
    import struct
    missing = 0
    for d in cand_details:
        r = by_idx_ref.get((d.get("task"), d["idx"]))
        if r is None:
            missing += 1
            continue
        total_options += len(d["mean_nll"])
        for a, b in zip(r["mean_nll"], d["mean_nll"]):
            if struct.pack("!d", a) == struct.pack("!d", b):
                bitwise_equal += 1
            nll_abs_max = max(nll_abs_max, abs(a - b))
        if d["winner"] != r["winner"]:
            winner_flips += 1
        if bool(d["correct"]) != bool(r["correct"]):
            lm_changes += 1  # decision changes (LM exact-match or MC/schema winner)
    return {
        "options_compared": total_options,
        "bitwise_equal_options": bitwise_equal,
        "max_abs_mean_nll_drift": nll_abs_max,
        "winner_flips": winner_flips,
        "decision_changes": lm_changes,
        "missing_ref": missing,
    }


def run_strategy(ev_kwargs, adapter, tok, device, cap, fp, tasks_limit=None):
    from core_eval import CoreEvaluator
    ev = CoreEvaluator(args_data_dir, cache_dir=os.path.join(args_data_dir, "prepared-cache"),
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
    p.add_argument("--name", default="step2_batching")
    p.add_argument("--tasks", type=int, default=None, help="limit to first N tasks (smoke tests)")
    p.add_argument("--max-questions", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--token-budget", type=int, nargs="+", default=[4096, 8192, 16384])
    p.add_argument("--padded-width", type=int, nargs="+", default=[None])
    p.add_argument("--max-batch-tokens", type=int, default=8192,
                   help="hard cap on rows*width per forward for full-projection arms (memory)")
    p.add_argument("--only", default=None, help="comma-separated arm names to run")
    args = p.parse_args()
    args_data_dir = args.data_dir

    device = resolve_device(args.device)
    adapter, tok, model_info = load_model(args.model, device, seed=args.seed,
                                          ckpt_dir=os.path.join(args_data_dir, "ckpt"),
                                          **model_kwargs_from_args(args))
    apply_max_seq_len(adapter, args)
    fp = tokenizer_fp(args.model)
    cap = args.cap

    arms = {"reference": {"strategy": "reference"}}
    for mq in args.max_questions:
        if mq == 1:
            continue
        arms[f"batched_q{mq}"] = {"strategy": "batched", "max_questions": mq,
                                  "token_budget": args.max_batch_tokens}
    for tb in args.token_budget:
        if tb:
            arms[f"batched_b{tb}"] = {"strategy": "batched", "token_budget": tb}
    for pw in args.padded_width:
        if pw:
            arms[f"batched_q4_w{pw}"] = {"strategy": "batched", "max_questions": 4,
                                         "padded_width": pw, "token_budget": args.max_batch_tokens}

    _pw = args.padded_width[0] if getattr(args, "padded_width", None) else None
    for _kw in arms.values():
        _kw.setdefault("padded_width", _pw)
    if args.only:
        keep = set(args.only.split(","))
        arms = {k: v for k, v in arms.items() if k in keep or k == "reference"}
    out = {"env": env_report(device), "model": model_info, "cap": cap, "arms": {}}
    ref = None
    for name, kw in arms.items():
        results, elapsed = run_strategy(kw, adapter, tok, device, cap, fp, tasks_limit=args.tasks)
        entry = {
            "warm_e2e_s": elapsed,
            "core_accuracy": results["core/accuracy"],
            "core_core": results["core/core"],
            "prep_cold_s": results["core/prep_cold_s"],
            "prep_warm_s": results["core/prep_warm_s"],
            "step_time_ms": results["core/step_time_ms"],
            "task_accuracies": {k: v["accuracy"] for k, v in results["all_core_results"].items()},
            "peak_mem_bytes": peak_memory(device),
        }
        if name == "reference":
            ref = results
            entry["details"] = [d for v in results["all_core_results"].values() for d in v.get("details", [])]
        else:
            cand_details = [d for v in results["all_core_results"].values() for d in v.get("details", [])]
            ref_details = [d for v in ref["all_core_results"].values() for d in v.get("details", [])]
            entry["vs_reference"] = compare_details(ref_details, cand_details)
            entry["core_core_drift"] = results["core/core"] - ref["core/core"]
        out["arms"][name] = entry
        print(f"{name}: warm {elapsed:.2f}s core={results['core/core']:.6f} acc={results['core/accuracy']:.6f}",
              flush=True)
        from common import reset_memory
        reset_memory(device)

    out_path = args.out or os.path.join(RESULTS_DIR, f"{args.name}_{args.model}_cap{cap}.json")
    save_result(out_path, out)
