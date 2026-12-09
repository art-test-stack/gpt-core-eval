"""Step 4: shared-prefix attention strategies.

On this machine (Apple MPS, no CUDA) this benchmark:
  - validates the packed shared-prefix layout + torch varlen oracle against the
    reference scorer (decisions, NLL drift, sibling isolation)
  - runs the prefix-prefill + batched-suffix comparator (HF KV cache)
  - records which tokens/work each strategy removes
  - reports fa3_varlen / paged FA3 (#63) / branch-masked FA4 as PENDING
    Hopper hardware, with the capability probe result

Commands:
  python benchmarks/step4_hopper.py --model gptlab-tiny --device mps --cap 16 --tasks 6
  python benchmarks/step4_hopper.py --model smollm2 --device mps --cap 16 --tasks 2
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (default_out, apply_max_seq_len, Timer, add_common_args, env_report, load_model,
                    model_kwargs_from_args, peak_memory, resolve_device, save_result)

import torch

from core_eval import data as bundle_mod
from core_eval.data import PreparedExample, prepare_task
from core_eval import hopper as hopper_mod
from core_eval.hopper import (build_layout, hopper_capabilities,
                              score_packed, check_rope_scaling, resolve_backend,
                              classify_fallback)
from prefix_prefill import prefix_prefill_score_hf  # benchmark-only comparator
from gptlab_packed import score_packed_gptlab
from core_eval.strategies import score_batch_batched
from step2_batching import compare_details


def plan_packed_batches(prepared_list, token_budget):
    """Greedily pack questions so the packed layout's total unique tokens fit the budget."""
    batches, current, current_tokens = [], [], 0
    for qi, p in enumerate(prepared_list):
        lay = build_layout([p])
        cost = lay.width
        if current and current_tokens + cost > token_budget:
            batches.append(current)
            current, current_tokens = [], 0
        current.append(qi)
        current_tokens += cost
    if current:
        batches.append(current)
    return batches


def run_packed(model_kind, adapter, prepared_list, pad, device, token_budget, backend="torch"):
    """Run the packed strategy with the REQUESTED backend. Returns
    (details, forwarded_tokens, stock_tokens, n_batches, dispatch_record)."""
    batches = plan_packed_batches(prepared_list, token_budget)
    details = []
    forwarded_tokens = 0
    rec = None
    if backend != "torch":
        _fn, rec = resolve_backend(backend, device)
        if rec["status"] == "fallback":
            return None, 0, sum(len(r) for p in prepared_list for r in p.tokens), 0, rec
    with torch.inference_mode():
        for idxs in batches:
            batch = [prepared_list[i] for i in idxs]
            layout = build_layout(batch)
            forwarded_tokens += layout.width
            try:
                if model_kind == "hf":
                    results = score_packed(adapter, batch, layout, pad, device, backend=backend)
                else:
                    results = score_packed_gptlab(adapter, batch, layout, pad, device,
                                                   backend=backend)
            except RuntimeError as e:
                rec = {"backend": backend, "status": "runtime_fallback", "reason": str(e)}
                return None, forwarded_tokens, 0, len(batches), rec
            for qi, res in zip(idxs, results):
                details.append({"idx": prepared_list[qi].idx, **res})
    stock_tokens = sum(len(r) for p in prepared_list for r in p.tokens)
    return details, forwarded_tokens, stock_tokens, len(batches), rec


def main():
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--name", default="step4_hopper")
    p.add_argument("--tasks", type=int, default=6)
    p.add_argument("--per-task", type=int, default=8)
    p.add_argument("--budget", type=int, default=2048, help="max packed tokens per forward")
    p.add_argument("--backends", default="torch",
                   help="comma-separated attention backends to actually run (torch is always "
                        "run); others run when they dispatch on this device and otherwise "
                        "record the fallback reason + classification")
    args = p.parse_args()

    device = resolve_device(args.device)
    adapter, tok, model_info = load_model(args.model, device, seed=args.seed,
                                          ckpt_dir=os.path.join(args.data_dir, "ckpt"),
                                          **model_kwargs_from_args(args))
    adapter, laptop_limits = apply_max_seq_len(adapter, args, device, model_info)
    if laptop_limits.get("enforced"):
        from common import LAPTOP_MAX_SEQ_LEN, LAPTOP_MAX_ROWS
        max_packed = LAPTOP_MAX_SEQ_LEN * LAPTOP_MAX_ROWS  # bound packed input size on laptop
        if args.budget > max_packed:
            args.budget = max_packed
        laptop_limits["max_packed_tokens"] = max_packed
    model_kind = "hf" if args.model in ("smollm2", "hf-nano") else "gptlab"
    pad = tok.get_bos_token_id()
    cap = args.cap

    bundle_dir = bundle_mod.ensure_bundle(args.data_dir)
    tasks = bundle_mod.load_tasks(bundle_dir)[: args.tasks]

    out = {"env": env_report(device), "model": model_info, "laptop_limits": laptop_limits, "cap": cap,
           "hopper_capabilities": hopper_capabilities(device), "strategies": {}}
    if model_kind == "hf":
        out["rope_scaling_warning"] = check_rope_scaling(adapter.model.config)

    # reference on the same subset
    ref_details = []
    ref_by_task = {}
    for task in tasks:
        meta = bundle_mod.task_meta_of(task)
        data, _ = bundle_mod.load_task_data(bundle_dir, meta, cap)
        prepared = prepare_task(tok, data, meta, adapter.max_seq_len, clamp_crop=getattr(args, "clamp_crop", False))[: args.per_task]
        if getattr(args, "max_example_len", None):
            prepared = [p for p in prepared if max(p.row_lengths()) <= args.max_example_len]
        with torch.inference_mode():
            for ex in prepared:
                r = score_batch_batched(adapter, [ex], pad, device)[0]
                ref_details.append({"task": meta["label"], "idx": ex.idx, "correct": r["correct"],
                                    "mean_nll": r["mean_nll"], "winner": r["winner"],
                                    "gold": ex.gold, "token_nlls": r["token_nlls"]})
        ref_by_task[meta["label"]] = prepared

    # packed varlen with each REQUESTED backend (torch always runs; the others
    # run when they dispatch on this device, else record fallback+classification)
    requested = ["torch"] + [b.strip() for b in args.backends.split(",")
                             if b.strip() and b.strip() != "torch"]
    for backend in requested:
        hopper_mod.DISPATCH_LOG.clear()
        fwd_tokens = stock_tokens = 0
        cand_details = []
        dispatch_rec = None
        with Timer(device) as t:
            for label, prepared in ref_by_task.items():
                d, fwd, stock, nb, rec = run_packed(model_kind, adapter, prepared, pad, device,
                                                    args.budget, backend=backend)
                dispatch_rec = rec or dispatch_rec
                if d is None:
                    break
                fwd_tokens += fwd
                stock_tokens += stock
                for x in d:
                    x["task"] = label
                cand_details.extend(d)
        packed_time = t.elapsed
        entry = {
            "backend": backend,
            "warm_e2e_s": packed_time,
            "forwarded_tokens": fwd_tokens,
            "stock_tokens": stock_tokens,
            "peak_mem_bytes": peak_memory(device),
            "dispatch_record": dispatch_rec,
            "dispatch_log": [e for e in hopper_mod.DISPATCH_LOG if e["backend"] == backend],
        }
        if cand_details:
            entry["duplicate_prompt_tokens_eliminated"] = stock_tokens - fwd_tokens
            entry["vs_reference"] = compare_details(ref_details, cand_details)
            out["strategies"][f"packed_varlen_{backend}"] = entry
        else:
            entry["ran"] = False
            entry["fallback"] = (dispatch_rec or {}).get("reason", "not run")
            entry["classification"] = (dispatch_rec or {}).get(
                "classification",
                classify_fallback(device, entry["fallback"]))
            out["strategies"][f"packed_varlen_{backend}"] = entry
        print(f"packed_varlen_{backend}: " +
              ("ran" if cand_details else f"fallback ({entry['classification']})"), flush=True)

    # sibling isolation: score one MC question alone vs packed with unrelated questions
    iso = {"alone": None, "mixed": None}
    mc_label = next(l for l in ref_by_task if ref_by_task[l] and ref_by_task[l][0].task_type == "multiple_choice")
    prepared = ref_by_task[mc_label]
    target = min(prepared, key=lambda p: build_layout([p]).width)  # smallest MC question
    alone = build_layout([target])
    others = [p for p in prepared if p is not target][:2]
    mixed = build_layout([target] + others)
    with torch.inference_mode():
        if model_kind == "hf":
            r_alone = score_packed(adapter, [target], alone, pad, device)[0]
            r_mixed = score_packed(adapter, [target] + others, mixed, pad, device)[0]
        else:
            r_alone = score_packed_gptlab(adapter, [target], alone, pad, device)[0]
            r_mixed = score_packed_gptlab(adapter, [target] + others, mixed, pad, device)[0]
    iso = {"alone_mean_nll": r_alone["mean_nll"], "mixed_mean_nll": r_mixed["mean_nll"],
           "bitwise_equal": all(a == b for a, b in zip(r_alone["mean_nll"], r_mixed["mean_nll"])),
           "winner_equal": r_alone["winner"] == r_mixed["winner"]}
    out["sibling_isolation"] = iso

    # prefix prefill + batched suffix comparator (HF only): one prefill + one
    # batched suffix forward per max_rows chunk per question (no per-answer
    # forwards, no cache deep copies, no persistent cache)
    if model_kind == "hf":
        from core_eval.strategies import LayoutStats
        pf_stats = LayoutStats()
        with Timer(device) as t:
            pf_details = []
            for label, prepared in ref_by_task.items():
                results = prefix_prefill_score_hf(adapter, prepared, pad, device,
                                                   max_rows=args.max_rows, stats=pf_stats)
                for ex, res in zip(prepared, results):
                    pf_details.append({"task": label, "idx": ex.idx, **res})
        out["strategies"]["prefix_prefill_batched_suffix"] = {
            "warm_e2e_s": t.elapsed,
            "vs_reference": compare_details(ref_details, pf_details),
            "executed_layout": pf_stats.as_dict(),
            "note": "1 prefill + ceil(options/max_rows) batched suffix forwards per question; "
                    "temporary batch-replicated prefix K/V, discarded after each question",
        }
        # perturbation: change one answer's tail token -> only that option's NLL moves
        mc_label2 = next(l for l in ref_by_task if ref_by_task[l]
                         and ref_by_task[l][0].task_type == "multiple_choice")
        target = min(ref_by_task[mc_label2], key=lambda p: build_layout([p]).width)
        perturbed = PreparedExample(
            target.task_type, [r[:-1] + [r[-1] % 97 + 2] if i == 0 else r
                               for i, r in enumerate(target.tokens)],
            target.starts, target.ends, target.gold, target.idx)
        with torch.inference_mode():
            r0 = prefix_prefill_score_hf(adapter, [target], pad, device, max_rows=args.max_rows)[0]
            r1 = prefix_prefill_score_hf(adapter, [perturbed], pad, device, max_rows=args.max_rows)[0]
        changed = [i for i, (a, b) in enumerate(zip(r0["mean_nll"], r1["mean_nll"])) if a != b]
        out["prefix_prefill_perturbation"] = {
            "changed_options": changed,
            "only_option0_changed": changed == [0],
            "mean_nll_before": r0["mean_nll"], "mean_nll_after": r1["mean_nll"],
        }

    # Hopper-only strategies: probe and record pending status
    out["pending_hopper"] = {
        "fa3_varlen": "pending Hopper (sm90) hardware + flash-attn 3 (or the pinned artifact); "
                      "bf16, head dims 64/128, MHA/GQA, varlen batch sizes",
        "paged_fa3_pr63": "not a src/ backend: the pinned artifact's ABI is the 6-arg square "
                          "paged d=64 kernel, which does not fit the packed varlen layout; the "
                          "true per-question paged wiring (PR #63) is benchmark-side only: benchmarks/shared_fa3_prototype/, Hopper-only, unqualified",
        "fa4_varlen": "pending Hopper + flash-attn>=4; gathered-K/V varlen (FA4 varlen has no "
                      "branch-mask argument, so there is no branch-masked FA4 arm)",
    }

    out_path = args.out or default_out(args, device, f"{args.name}_{args.model}_cap{cap}.json")
    save_result(out_path, out)
    print(json.dumps(out["strategies"], indent=2, default=str)[:2000])
    print("sibling isolation:", iso)


if __name__ == "__main__":
    main()
