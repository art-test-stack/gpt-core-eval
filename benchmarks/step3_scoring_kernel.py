"""Step 3: dedicated output-scoring kernel benchmark.

Single-token MC questions (variable choice counts; four-option shared prompts
included): forward the prompt ONCE, then compare
  - native               : project only the last REAL prompt row per question
                           through the native head, gather candidate columns,
                           exact NLL with ONE shared logsumexp per question
  - candidate_rank       : candidate-target logits only (ranking proxy; the
                           full-vocab normalizer is shared across options)
  - candidate_exact      : candidate logits + streamed full-vocab LSE (exact)
Multi-token / schema answers: native selected-position CE vs fused projection
+ loss vs streaming full-vocab log-sum-exp at scored predictor positions only.
Also measures batched readback vs per-item readback, and overlap of scoring
with the next forward. Near ties (|margin| <= tol) are flagged.

Commands (repo root, benchmark venv):
  python benchmarks/step3_scoring_kernel.py --model hf-nano --device mps --cap 16 --clamp-crop
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (Timer, add_common_args, apply_max_seq_len, default_out, env_report,
                    load_model, model_kwargs_from_args, resolve_device, save_result, sync)

import torch

import core_eval.data as D
from core_eval import scoring
from core_eval.strategies import score_batch_batched


def main():
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--name", default="step3_scoring_kernel")
    p.add_argument("--tasks", type=int, default=8)
    p.add_argument("--per-task", type=int, default=16)
    p.add_argument("--near-tie-tol", type=float, default=1e-6)
    p.add_argument("--backend", default="auto", choices=["auto", "torch", "cuda"],
                   help="cuda = strict forward-only CUDA output kernel (kernels/output_scoring.cu); "
                        "requires the published kernel: kernels.get_kernel('core-eval/output-scoring', revision=<pinned>) after kernel-builder build+upload on a GPU host")
    args = p.parse_args()

    device = resolve_device(args.device)
    adapter, tok, model_info = load_model(args.model, device, seed=args.seed,
                                          ckpt_dir=os.path.join(args.data_dir, "ckpt"),
                                          **model_kwargs_from_args(args))
    adapter, laptop_limits = apply_max_seq_len(adapter, args, device, model_info)
    pad = tok.get_bos_token_id()
    bundle_dir = D.ensure_bundle(args.data_dir)
    tasks = D.load_tasks(bundle_dir)[: args.tasks]

    report = {"env": env_report(device), "model": model_info, "laptop_limits": laptop_limits,
              "cap": args.cap, "backend_requested": args.backend,
              "cuda_output_kernel_available": scoring.cuda_output_kernel_available(),
              "cuda_vs_torch_note": ("fused_cuda_nll (one launch, LSE streamed in-kernel) is benchmarked "
                                     "against the best torch composition (streaming_lse); the scalar "
                                     "full-vocab loop has NO demonstrated speedup until measured on "
                                     "Hopper — no performance is claimed here"),
              "single_token": {}, "multi_token": {}}
    if args.backend == "cuda" and not scoring.cuda_output_kernel_available():
        report["pending"] = ("forward-only CUDA output kernel not built on this host "
                             "(needs nvcc + CUDA torch; run "
                             "`kernel-builder build` in kernels/output_scoring/ + get_kernel at a pinned revision)")

    single_qs = []   # (label, prepared, prompt, targets)
    multi_qs = []    # (label, prepared)
    for task in tasks:
        meta = D.task_meta_of(task)
        data, _ = D.load_task_data(bundle_dir, meta, args.cap)
        prepared = D.prepare_task(tok, data, meta, adapter.max_seq_len,
                                  clamp_crop=args.clamp_crop, track_crop=True)
        for ex in prepared[: args.per_task]:
            st = D.shared_prompt_single_token(ex) if ex.task_type == "multiple_choice" else None
            if st is not None:
                single_qs.append((meta["label"], ex, st[0], st[1]))
            elif ex.task_type in ("multiple_choice", "schema"):
                multi_qs.append((meta["label"], ex))
    report["single_token"]["questions"] = len(single_qs)
    report["single_token"]["choice_counts"] = sorted({len(t) for _, _, _, t in single_qs})
    report["multi_token"]["questions"] = len(multi_qs)

    modes = ("native", "candidate_rank", "candidate_exact")
    # reference winners + NLLs
    ref = {}
    for label, ex, prompt, targets in single_qs:
        r = score_batch_batched(adapter, [ex], pad, device)[0]
        ref[(label, ex.idx)] = (r["mean_nll"], r["winner"])

    with torch.inference_mode():
        for mode in modes:
            t0 = time.perf_counter()
            winners, nlls_all, be_used = [], [], set()
            for label, ex, prompt, targets in single_qs:
                r = scoring.score_single_token_batch(adapter, [prompt], [targets], pad, device,
                                                     mode=mode, backend=args.backend)[0]
                winners.append(r["winner"])
                nlls_all.append(r["mean_nll"])
                be_used.add(r.get("backend_used", "torch"))
            elapsed = time.perf_counter() - t0
            flips = sum(1 for (label, ex, _, _), w in zip(single_qs, winners)
                        if w != ref[(label, ex.idx)][1])
            near = sum(1 for (label, ex, _, _), ns in zip(single_qs, nlls_all)
                       if scoring.near_ties(ns, args.near_tie_tol) and len(ns) > 1
                       and min(m for _, m in scoring.near_ties(ns, args.near_tie_tol)) <= args.near_tie_tol
                       and len(scoring.near_ties(ns, args.near_tie_tol)) > 1)
            if mode == "candidate_rank":
                # ranking proxy (-logit), NOT an NLL: no absolute NLL drift vs
                # the reference — judge by winner agreement and the relative
                # margin between best and runner-up proxy score
                margins = []
                for ns in nlls_all:
                    srt = sorted(ns)
                    if len(srt) > 1:
                        margins.append((srt[1] - srt[0]) / max(abs(srt[0]), 1e-9))
                report["single_token"][mode] = {
                    "s": elapsed, "winner_flips_vs_reference": flips,
                    "min_rank_margin_rel": min(margins) if margins else None,
                    "questions_with_near_ties": near, "backend_used": sorted(be_used),
                    "note": "ranking proxy (-logit), not an NLL: no NLL drift reported"}
            else:
                drift = max((abs(a - b) for (label, ex, _, _), ns in zip(single_qs, nlls_all)
                             for a, b in zip(ns, ref[(label, ex.idx)][0])), default=0.0)
                report["single_token"][mode] = {"s": elapsed, "winner_flips_vs_reference": flips,
                                                "max_abs_nll_drift_vs_reference": drift,
                                                "questions_with_near_ties": near,
                                                "backend_used": sorted(be_used)}

        # ---- multi-token / schema: selected CE vs fused proj+loss vs streamed LSE
        #      vs the ACTUAL fused CUDA NLL kernel (one launch, LSE in-kernel) ----
        def multi_arm(arm):
            t0 = time.perf_counter()
            out = []
            for label, ex in multi_qs:
                rows = ex.tokens
                ids = D.stack_sequences(rows, pad).to(device)
                width = ids.size(1)
                flat = torch.tensor([r * width + c for r in range(len(rows))
                                     for c in range(ex.starts[r] - 1, ex.ends[r] - 1)],
                                    dtype=torch.long, device=device)
                tgts = ids.view(-1)[flat + 1].contiguous()
                if arm == "selected_ce":
                    losses, _ = adapter.forward_selected(ids, flat)
                elif arm == "fused_proj_loss":
                    logits = adapter.project_logits(ids, flat)
                    losses = adapter.loss_from_logits(logits, tgts)
                elif arm == "streaming_lse":
                    hidden = adapter.hidden_at(ids, flat)
                    cand = scoring.fused_candidate_logits(adapter, hidden, tgts)
                    lse = scoring.streaming_lse(adapter, hidden)
                    losses = scoring.exact_nll_from(cand, lse)
                elif arm == "fused_cuda_nll":
                    # the actual fused CUDA kernel: ONE launch streams the full-vocab
                    # LSE in-kernel (not project_logits+CE, not separate cand/LSE calls)
                    losses, kind, proj = scoring.score_positions(
                        adapter, ids, flat, tgts, backend="cuda")
                    assert kind == "nll" and proj
                means = []
                i = 0
                for r in range(len(rows)):
                    n = ex.ends[r] - ex.starts[r]
                    means.append(float(losses[i:i + n].mean()))
                    i += n
                out.append((means, int(torch.tensor(means).argmin())))
            return time.perf_counter() - t0, out

        ref_multi = []
        for label, ex in multi_qs:
            r = score_batch_batched(adapter, [ex], pad, device)[0]
            ref_multi.append((r["mean_nll"], r["winner"]))
        multi_arms = ["selected_ce", "fused_proj_loss", "streaming_lse"]
        if args.backend in ("auto", "cuda") and scoring.cuda_output_kernel_available():
            multi_arms.append("fused_cuda_nll")
        for arm in multi_arms:
            elapsed, out = multi_arm(arm)
            drift = max((abs(a - b) for (means, _), (rn, _) in zip(out, ref_multi)
                         for a, b in zip(means, rn)), default=0.0)
            flips = sum(1 for (_, w), (_, rw) in zip(out, ref_multi) if w != rw)
            report["multi_token"][arm] = {"s": elapsed, "max_abs_nll_drift": drift,
                                          "winner_flips": flips}

        # ---- batched single-token: one prompt row + one head row per question ----
        if single_qs:
            chunk = max(1, args.max_rows or 4)
            groups = [single_qs[i:i + chunk] for i in range(0, len(single_qs), chunk)]
            for mode in ("native", "candidate_exact", "candidate_rank"):
                t0 = time.perf_counter()
                winners, nlls_all, kinds = [], [], set()
                for g in groups:
                    res = scoring.score_single_token_batch(
                        adapter, [p for _, _, p, _ in g], [t for _, _, _, t in g], pad,
                        device, padded_width=getattr(args, "max_seq_len", None),
                        mode=mode, backend=args.backend)
                    for (_, ex, _, _), r in zip(g, res):
                        winners.append(r["winner"])
                        nlls_all.append(r["mean_nll"])
                        kinds.add(r["kind"])
                elapsed = time.perf_counter() - t0
                flips = sum(1 for (label, ex, _, _), w in zip(single_qs, winners)
                            if w != ref[(label, ex.idx)][1])
                entry = {"s": elapsed, "winner_flips_vs_reference": flips,
                         "kinds": sorted(kinds), "forwards": len(groups),
                         "note": "one prompt row and ONE head row per question per group "
                                 f"(<= {chunk} questions per forward)"}
                if mode == "candidate_rank":
                    # ranking proxy: winner agreement + relative margin, no NLL drift
                    margins = []
                    for ns in nlls_all:
                        srt = sorted(ns)
                        if len(srt) > 1:
                            margins.append((srt[1] - srt[0]) / max(abs(srt[0]), 1e-9))
                    entry["min_rank_margin_rel"] = min(margins) if margins else None
                    entry["note"] = "ranking proxy (-logit), not an NLL: no NLL drift reported"
                else:
                    entry["max_abs_nll_drift_vs_reference"] = max(
                        (abs(a - b) for (label, ex, _, _), ns in zip(single_qs, nlls_all)
                         for a, b in zip(ns, ref[(label, ex.idx)][0])), default=0.0)
                report["single_token"][f"batched_{mode}"] = entry

        # ---- batched readback vs per-item, and overlap with the next forward ----
        qs = [e for _, e, _, _ in single_qs]
        prompts = [D.shared_prompt_single_token(e)[0] for e in qs]
        ids_list = [torch.tensor([p], dtype=torch.long) for p in prompts]
        if not ids_list:
            report["readback"] = {"skipped": "no single-token questions in this slice"}
            report["overlap"] = {"skipped": "no single-token questions in this slice"}
        else:
            with Timer(device) as t_batched:
                dev = [x.to(device) for x in ids_list]
                sync(device)
                scores = []
                for x in dev:
                    flat = torch.tensor([x.size(1) - 1], device=device)
                    scores.append(adapter.project_logits(x, flat)[0])
                sync(device)
                torch.stack([s.max() for s in scores]).tolist()  # single readback
            t_batched_s = t_batched.elapsed
            with Timer(device) as t_peritem:
                for x in ids_list:
                    xd = x.to(device)
                    flat = torch.tensor([xd.size(1) - 1], device=device)
                    adapter.project_logits(xd, flat)[0].max().item()  # per-item readback
                sync(device)
            t_peritem_s = t_peritem.elapsed
            report["readback"] = {"batched_s": t_batched_s, "per_item_s": t_peritem_s,
                                  "questions": len(qs)}

            # overlap: score batch i while forwarding batch i+1
            batches = [ids_list[i:i + 4] for i in range(0, len(ids_list), 4)]
            with Timer(device) as t_sync:
                for b in batches:
                    for x in b:
                        xd = x.to(device)
                        adapter.project_logits(xd, torch.tensor([xd.size(1) - 1], device=device))
                sync(device)
            with Timer(device) as t_over:
                nxt = None
                for i, b in enumerate(batches):
                    cur = nxt if nxt is not None else [x.to(device) for x in b]
                    nxt = [x.to(device) for x in batches[i + 1]] if i + 1 < len(batches) else None
                    for x in cur:
                        adapter.project_logits(x, torch.tensor([x.size(1) - 1], device=device))
                sync(device)
            report["overlap"] = {"sync_s": t_sync.elapsed, "overlap_s": t_over.elapsed,
                                 "speedup": t_sync.elapsed / t_over.elapsed if t_over.elapsed else None}

    out_path = default_out(args, device, f"{args.name}_{args.model}_cap{args.cap}.json")
    save_result(out_path, report)
    print("single:", {k: v for k, v in report["single_token"].items() if k != "questions"})
    print("multi:", report["multi_token"])
    print("readback:", report["readback"], "overlap:", report["overlap"])


if __name__ == "__main__":
    main()
