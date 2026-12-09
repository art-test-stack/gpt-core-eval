"""Step 5: verify speed and numerical behavior together.

For one model + cap, runs each strategy on identical prepared inputs and
reports, per strategy:
  - warm end-to-end time (evaluation call -> returned scores), cold/warm prep
  - questions/s, peak memory, forwarded tokens
  - forward-only MFU (convention: 2 FLOPs per projection param per token +
    4*H*D*eff_window per layer per token for attention; no causal discount)
  - vs the stock reference AND vs the strongest preceding strategy:
    max |mean-NLL| drift, bitwise-equal options, winner flips, LM exact-match
    changes, per-task accuracy, centered CORE, aggregate core drift
  - option margins (min gap between best and runner-up mean NLL per question)

Sweeps: batch size at fixed padded width, and padded width at fixed batch size.

Command:
  python benchmarks/step5_verify.py --model gptlab-tiny --device mps --cap 16
"""

import argparse
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare import compare_details as _compare_details_guard, token_savings
from common import (default_out, apply_max_seq_len, RESULTS_DIR, Timer, add_common_args, env_report, load_model,
                    measure_peak_flops, model_kwargs_from_args, peak_memory, reset_memory,
                    resolve_device, save_result, tokenizer_fp)

import torch

from core_eval import data as bundle_mod
from core_eval.data import prepare_task
from step2_batching import compare_details


def forward_flops_per_token(model_info, adapter):
    """Forward-only trunk FLOPs per PADDED token, nanochat-style accounting
    halved (no backward).

    Convention: 2 FLOPs per projection parameter per token (matmul only) +
    4*H*D*min(window, max_context) per layer per token for attention (Q@K and
    attn@V), no causal discount. The trunk computes padded positions, so this
    is multiplied by tokens_padded; the vocab head is counted separately from
    the executed projected-row count.
    """
    model = adapter.model
    if hasattr(model, "n_params_per_layer"):  # gpt-lab DenseTransformer
        cfg = model.config
        npl = model.n_params_per_layer()
        matmul = npl["blocks"] + model.lm_head.weight.numel()
        h, q = cfg.n_heads, cfg.d_head
        attn = 0
        for ws in model.window_sizes:
            w = ws[0]
            eff = cfg.max_context if w < 0 else min(w, cfg.max_context)
            attn += 4 * h * q * eff
        return 2 * matmul + attn
    # HuggingFace causal LM
    c = model.config
    blocks = sum(p.numel() for n, p in model.named_parameters()
                 if ("self_attn" in n or "mlp" in n) and "lm_head" not in n)
    head = model.lm_head.weight.numel()
    h, dh = c.num_attention_heads, c.hidden_size // c.num_attention_heads
    eff = getattr(c, "sliding_window", None) or c.max_position_embeddings
    attn = sum(4 * h * dh * min(eff, c.max_position_embeddings) for _ in range(c.num_hidden_layers))
    return 2 * (blocks + head) + attn


def head_flops_per_projected_row(adapter):
    """2 FLOPs per lm_head parameter per projected row (the (N, V) head work)."""
    w = adapter.model.lm_head.weight
    return 2.0 * w.numel()


def margins(details):
    """Per-question min gap between best and runner-up mean NLL (MC/schema)."""
    out = []
    for d in details:
        nll = d["mean_nll"]
        if len(nll) > 1:
            s = sorted(nll)
            out.append(s[1] - s[0])
    return out


def summarize(name, results, elapsed, ref, prev, flops_per_token, peak_tflops, head_flops):
    """Per-arm summary. Token/FLOP accounting uses the arm's EXECUTED layout
    (tokens_padded for trunk work — the forward computes padded positions —
    projected_rows for head work), NOT the stock token count. `forward_mfu` is
    achieved FLOPs / (elapsed * measured hardware peak); the raw achieved rate
    is reported separately as `achieved_tflops` (it is NOT itself an MFU)."""
    layout = results.get("core/executed_layout", {})
    tokens_padded = layout.get("tokens_padded", 0)
    tokens_real = layout.get("tokens_real", 0)
    projected = layout.get("projected_rows", 0)
    flops = flops_per_token * tokens_padded + head_flops * projected
    achieved_tflops = (flops / elapsed / 1e12) if elapsed > 0 else None
    entry = {
        "warm_e2e_s": elapsed,
        "questions": sum(v["num_examples"] for v in results["all_core_results"].values()),
        "questions_per_s": sum(v["num_examples"] for v in results["all_core_results"].values()) / elapsed,
        "core_accuracy": results["core/accuracy"],
        "core_core": results["core/core"],
        "prep_cold_s": results["core/prep_cold_s"],
        "prep_warm_s": results["core/prep_warm_s"],
        "task_accuracies": {k: v["accuracy"] for k, v in results["all_core_results"].items()},
        "peak_mem_bytes": peak_memory(results.get("_device")),
        "executed_layout": layout,
        "forwarded_tokens_padded": tokens_padded,
        "forwarded_tokens_real": tokens_real,
        "projected_rows": projected,
        "arm_flops": flops,
        "achieved_tflops": achieved_tflops,
        "forward_mfu": (achieved_tflops / peak_tflops) if (achieved_tflops and peak_tflops) else None,
    }
    if entry["forward_mfu"] is not None and entry["forward_mfu"] > 1.0:
        entry["mfu_note"] = ("MFU > 1 means the FLOPs convention (attention counted at the full "
                             "window, no causal discount) overcounts work relative to the "
                             "measured GEMM peak on this device; MFU is meaningful on Hopper")
    cand = [d for v in results["all_core_results"].values() for d in v.get("details", [])]
    if ref is not None:
        refd = [d for v in ref["all_core_results"].values() for d in v.get("details", [])]
        entry["vs_reference"] = compare_details(refd, cand)
        entry["core_core_drift_vs_reference"] = results["core/core"] - ref["core/core"]
    if prev is not None:
        prevd = [d for v in prev["all_core_results"].values() for d in v.get("details", [])]
        entry["vs_previous"] = compare_details(prevd, cand)
    entry["min_option_margin"] = min(margins(cand)) if margins(cand) else None
    return entry


def run(ev_kwargs, adapter, tok, device, cap, fp, data_dir, tasks_limit=None, ev_extra=None,
        max_rows=None):
    from core_eval import CoreEvaluator
    ev_kwargs = dict(ev_kwargs)
    ev_kwargs.setdefault("max_rows", max_rows)
    ev = CoreEvaluator(data_dir, cache_dir=os.path.join(data_dir, "prepared-cache"),
                       **(ev_extra or {}), **ev_kwargs)
    if tasks_limit:
        orig = bundle_mod.load_tasks
        bundle_mod.load_tasks = lambda bd: orig(bd)[:tasks_limit]
    try:
        with Timer(device) as t:
            results = ev.evaluate(adapter, tok, device, max_per_task=cap, tokenizer_fp=fp)
    finally:
        if tasks_limit:
            bundle_mod.load_tasks = orig
    results["_device"] = device
    return results, t.elapsed


def main():
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--name", default="step5_verify")
    p.add_argument("--tasks", type=int, default=None)
    p.add_argument("--sweep-widths", type=int, nargs="+", default=[512, 1024, 2048])
    p.add_argument("--sweep-questions", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--repeats", type=int, default=3,
                   help="warm repeats per arm (matched, median reported; memory reset per repeat)")
    p.add_argument("--only", default=None, help="comma-separated arm names to run")
    args = p.parse_args()

    device = resolve_device(args.device)
    adapter, tok, model_info = load_model(args.model, device, seed=args.seed,
                                          ckpt_dir=os.path.join(args.data_dir, "ckpt"),
                                          **model_kwargs_from_args(args))
    adapter, laptop_limits = apply_max_seq_len(adapter, args, device, model_info)
    fp = tokenizer_fp(args.model)
    cap = args.cap
    flops = forward_flops_per_token(model_info, adapter)
    head_flops = head_flops_per_projected_row(adapter)
    peak = measure_peak_flops(device, dtype=next(adapter.model.parameters()).dtype)

    out = {"env": env_report(device), "model": model_info, "laptop_limits": laptop_limits, "cap": cap,
           "forward_flops_per_token_convention": "trunk: 2*proj_params + 4*H*D*min(window,max_context) per layer per PADDED token (forward-only, no causal discount); head: 2*lm_head_params per projected row",
           "forward_flops_per_token": flops,
           "head_flops_per_projected_row": head_flops,
           "measured_peak_tflops": peak,
           "mfu_note": "forward_mfu = achieved FLOPs / (elapsed * measured peak); achieved_tflops is the raw rate, not an MFU",
           "repeats": args.repeats, "strategies": {}}

    # token accounting: stock forwards all rows; selected forwards all rows too
    # (trunk), single_token forwards prompts only for eligible questions.
    bundle_dir = bundle_mod.ensure_bundle(args.data_dir)
    tasks = bundle_mod.load_tasks(bundle_dir)
    if args.tasks:
        tasks = tasks[: args.tasks]
    total_rows_tokens = 0
    single_token_forwarded = 0
    eligible_questions = 0
    from core_eval.data import shared_prompt_single_token
    from compare import require_identical_examples
    _cache = bundle_mod.PreparedCache(os.path.join(args.data_dir, "prepared-cache"))
    for task in tasks:
        meta = bundle_mod.task_meta_of(task)
        data, _ = bundle_mod.load_task_data(bundle_dir, meta, cap)
        prepared = prepare_task(tok, data, meta, adapter.max_seq_len, clamp_crop=getattr(args, "clamp_crop", False))
        # identical-slices guard: a cache hit must reproduce identical question
        # IDs, options, targets and spans before any arm outputs are compared
        _fp = bundle_mod.fingerprint(bundle_dir, meta, cap, fp, adapter.max_seq_len, getattr(args, "clamp_crop", False))
        _cache.save(_fp, meta["task_type"], prepared)
        _cached = _cache.load(_fp)
        require_identical_examples(meta["label"], _cached, prepared)
        for ex in prepared:
            rows_tokens = sum(len(r) for r in ex.tokens)
            total_rows_tokens += rows_tokens
            st = shared_prompt_single_token(ex) if ex.task_type == "multiple_choice" else None
            if st:
                eligible_questions += 1
                single_token_forwarded += len(st[0])  # one prompt row instead of all rows
            else:
                single_token_forwarded += rows_tokens
    out["token_accounting"] = {
        "stock_forwarded_tokens": total_rows_tokens,
        "single_token_forwarded_tokens": single_token_forwarded,
        "eligible_single_token_questions": eligible_questions,
    }

    arms = [("reference", {"strategy": "reference"})]
    for w in args.sweep_widths:
        arms.append((f"batched_q4_w{w}", {"strategy": "batched", "max_questions": 4,
                                          "padded_width": w, "token_budget": 8192}))
    for q in args.sweep_questions:
        arms.append((f"batched_q{q}_w1024", {"strategy": "batched", "max_questions": q,
                                             "padded_width": 1024, "token_budget": 8192}))
    arms.append(("selected_q1", {"strategy": "selected", "max_questions": 1}))
    for q in args.sweep_questions:
        arms.append((f"selected_q{q}", {"strategy": "selected", "max_questions": q}))
    for q in args.sweep_questions:
        arms.append((f"single_token_q{q}", {"strategy": "single_token", "max_questions": q}))
    # output-scoring (fused candidate, projection skipped) and packed arms
    arms.append(("selected_q4_fused", {"strategy": "selected", "max_questions": 4,
                                       "score_mode": "candidate_exact"}))
    arms.append(("single_token_q4_fused", {"strategy": "single_token", "max_questions": 4,
                                           "score_mode": "candidate_exact"}))
    arms.append(("single_token_q4_rank", {"strategy": "single_token", "max_questions": 4,
                                          "score_mode": "candidate_rank"}))
    arms.append(("packed_torch", {"strategy": "packed", "backend": "torch"}))

    if args.only:
        keep = set(args.only.split(","))
        arms = [(k, v) for k, v in arms if k in keep or k == "reference"]
    for _n, _kw in arms:
        _kw.setdefault("padded_width", getattr(args, "max_seq_len", None) or 2048)

    # warm-load timing incl. collation for the prepared cache (python vs rust)
    from core_eval import rust_loader
    try:
        bundle_dir = bundle_mod.ensure_bundle(args.data_dir)
        tasks0 = bundle_mod.load_tasks(bundle_dir)[: max(1, min(4, len(bundle_mod.load_tasks(bundle_dir))))]
        _cache = bundle_mod.PreparedCache(os.path.join(args.data_dir, "prepared-cache"))
        fps = []
        for task in tasks0:
            meta = bundle_mod.task_meta_of(task)
            fps.append(bundle_mod.fingerprint(bundle_dir, meta, cap, fp, adapter.max_seq_len,
                                              getattr(args, "clamp_crop", False)))
        import time as _time
        warm = {}
        for name, prefer in (("python", False), ("rust", True)):
            if name == "rust" and not rust_loader.available():
                warm[name] = None
                continue
            _cache.load(fps[0], prefer_rust=prefer)
            t0 = _time.perf_counter()
            for _ in range(10):
                for f in fps:
                    _cache.load(f, prefer_rust=prefer)
            warm[name] = (_time.perf_counter() - t0) / (10 * len(fps))
        # collation of planned batches
        _all = []
        for task in tasks0:
            meta = bundle_mod.task_meta_of(task)
            data, _ = bundle_mod.load_task_data(bundle_dir, meta, cap)
            _all += prepare_task(tok, data, meta, adapter.max_seq_len,
                                 clamp_crop=getattr(args, "clamp_crop", False))
        from core_eval.strategies import plan_batches_for
        _batches = plan_batches_for(_all, token_budget=4096, max_rows=getattr(args, "max_rows", None))
        pad = tok.get_bos_token_id()
        t0 = _time.perf_counter()
        for _ in range(10):
            for b in _batches:
                rows = [r for q in b for r in _all[q].tokens]
                bundle_mod.stack_sequences(rows, pad)
        warm["collation_s"] = (_time.perf_counter() - t0) / 10
        out["warm_loading_incl_collation"] = warm
    except Exception as e:  # warm-load timing is diagnostic only
        out["warm_loading_incl_collation"] = {"error": str(e)}

    ref = None
    prev = None
    for name, kw in arms:
        times = []
        results = None
        for rep in range(max(1, args.repeats)):
            reset_memory(device)  # reset memory per arm/repeat
            results, elapsed = run(kw, adapter, tok, device, cap, fp, args.data_dir, args.tasks,
                                   ev_extra={"max_example_len": getattr(args, "max_example_len", None),
                                             "clamp_crop": getattr(args, "clamp_crop", False)},
                                   max_rows=getattr(args, "max_rows", None))
            times.append(elapsed)
        elapsed = sorted(times)[len(times) // 2]  # matched warm median
        entry = summarize(name, results, elapsed, ref, prev, flops, peak, head_flops)
        entry["warm_e2e_all_s"] = times
        entry["warm_e2e_median_s"] = elapsed
        out["strategies"][name] = entry
        print(f"{name}: median {elapsed:.2f}s (all {[round(t,2) for t in times]}) "
              f"core={results['core/core']:.6f} q/s={entry['questions_per_s']:.1f} "
              f"tflops={entry['achieved_tflops']:.4f} mfu={entry['forward_mfu']:.4f}"
              if entry["forward_mfu"] else name, flush=True)
        if name == "reference":
            ref = results
        prev = results
        reset_memory(device)

    out_path = args.out or default_out(args, device, f"{args.name}_{args.model}_cap{cap}.json")
    save_result(out_path, out)


if __name__ == "__main__":
    main()
