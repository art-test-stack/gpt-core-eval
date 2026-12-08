"""Step 2 audit: isolate the 1.54s -> 0.32s sync->overlap gain.

Question: how much of the overlap speedup is genuinely transfer-during-forward
overlap, vs caching, batching, synchronization or host (enqueue) overhead?

Method: ONE prepared slice (same cap/tokenizer/max_seq_len/cache state as
step2_dataloading), batches planned ONCE and collated ONCE into identical CPU
tensors; every component is timed with matched synchronization boundaries
(sync(device) before and after each timed region) and repeated R times,
reporting median/min. Components:

  warm_load_rust / warm_load_python   cache.load per task (prepared cache hit)
  collation                           re-stack planned batches (CPU)
  transfer_sync                       all batch .to(device), then sync
  transfer_enqueue                    same .to(device) calls, NO sync (host overhead only)
  forward_only                        forwards on pre-transferred tensors, sync at end
  sync_e2e                            per batch: .to(device) + forward, sync at end
  overlap_e2e                         prefetch batch i+1 device copy during forward i
  overlap_no_transfer                 pre-transferred tensors, forwards back-to-back
                                      (isolates any batching effect from transfer hiding)
  cold_prepare_once                   prepare_task + cache.save (once, not repeated)

Attribution: sync_e2e ~ forward_only + transfer_sync; overlap_e2e ~
max(forward_only, transfer_sync) + enqueue overhead. If overlap_no_transfer
~ forward_only, all of the gain is transfer hiding, not batching.

Commands (repo root, benchmark venv):
  python benchmarks/step2_dataloading_audit.py --model hf-nano --device mps --cap 16
"""

import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (Timer, add_common_args, apply_max_seq_len, default_out, env_report,
                    load_model, model_kwargs_from_args, resolve_device, save_result,
                    sync, tokenizer_fp)

import torch

import core_eval.data as D
from core_eval import rust_loader
from core_eval.strategies import plan_batches_for


def timed(fn, device, repeats):
    """Run fn() `repeats` times with sync before/after each run; return
    (median_s, min_s, all_s)."""
    all_t = []
    for _ in range(repeats):
        sync(device)
        t0 = time.perf_counter()
        fn()
        sync(device)
        all_t.append(time.perf_counter() - t0)
    return statistics.median(all_t), min(all_t), all_t


def main():
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--name", default="step2_dataloading_audit")
    p.add_argument("--tasks", type=int, default=4)
    p.add_argument("--repeats", type=int, default=15)
    args = p.parse_args()

    device = resolve_device(args.device)
    adapter, tok, model_info = load_model(args.model, device, seed=args.seed,
                                          ckpt_dir=os.path.join(args.data_dir, "ckpt"),
                                          **model_kwargs_from_args(args))
    adapter, laptop_limits = apply_max_seq_len(adapter, args, device, model_info)
    pad = tok.get_bos_token_id()
    fp_tok = tokenizer_fp(args.model)
    bundle_dir = D.ensure_bundle(args.data_dir)
    tasks = D.load_tasks(bundle_dir)[: args.tasks]
    cache = D.PreparedCache(os.path.join(args.data_dir, "prepared-cache"))
    max_seq_len = adapter.max_seq_len

    report = {"env": env_report(device), "model": model_info, "laptop_limits": laptop_limits,
              "cap": args.cap, "repeats": args.repeats, "rust_available": rust_loader.available(),
              "components": {}}

    # ---- one shared prepared slice + warm cache + planned/collated batches ----
    fps, prepared_by_task = [], {}
    t0 = time.perf_counter()
    for task in tasks:
        meta = D.task_meta_of(task)
        data, _ = D.load_task_data(bundle_dir, meta, args.cap)
        fp = D.fingerprint(bundle_dir, meta, args.cap, fp_tok, max_seq_len, args.clamp_crop)
        fps.append(fp)
        prepared = cache.load(fp)
        if prepared is None:
            prepared = D.prepare_task(tok, data, meta, max_seq_len, clamp_crop=args.clamp_crop,
                                      track_crop=True)
            t1 = time.perf_counter()
            cache.save(fp, meta["task_type"], prepared)
            report["components"].setdefault("cold_prepare_once", {})[meta["label"]] = {
                "prepare_s": None, "save_s": time.perf_counter() - t1, "examples": len(prepared)}
        prepared_by_task[meta["label"]] = prepared
    report["components"]["cold_prepare_once_total_s"] = time.perf_counter() - t0

    all_prepared = [p for ps in prepared_by_task.values() for p in ps]
    batches = plan_batches_for(all_prepared, token_budget=4096, max_rows=getattr(args, "max_rows", None))
    collated = []
    for b in batches:
        rows = [r for q in b for r in all_prepared[q].tokens]
        collated.append(D.stack_sequences(rows, pad))
    dev_collated = [x.to(device) for x in collated]
    sync(device)
    report["slice"] = {"batches": len(batches), "tasks": len(tasks),
                       "examples": len(all_prepared),
                       "rows_total": sum(x.size(0) for x in collated),
                       "padded_tokens": sum(x.numel() for x in collated)}

    R = args.repeats

    def f_warm(name, prefer):
        def run():
            for fp in fps:
                cache.load(fp, prefer_rust=prefer)
        return run

    if rust_loader.available():
        m, mn, all_t = timed(f_warm("rust", True), device, R)
        report["components"]["warm_load_rust_s"] = {"median": m, "min": mn}
    m, mn, all_t = timed(f_warm("python", False), device, R)
    report["components"]["warm_load_python_s"] = {"median": m, "min": mn}

    def f_collate():
        for b in batches:
            rows = [r for q in b for r in all_prepared[q].tokens]
            D.stack_sequences(rows, pad)
    m, mn, _ = timed(f_collate, device, R)
    report["components"]["collation_s"] = {"median": m, "min": mn}

    m, mn, _ = timed(lambda: [x.to(device) for x in collated], device, R)
    report["components"]["transfer_sync_s"] = {"median": m, "min": mn}

    # host overhead only: enqueue transfers without waiting for the device
    enq = []
    for _ in range(R):
        t0 = time.perf_counter()
        for x in collated:
            x.to(device)
        enq.append(time.perf_counter() - t0)
    sync(device)
    report["components"]["transfer_enqueue_only_s"] = {"median": statistics.median(enq),
                                                       "min": min(enq)}

    with torch.inference_mode():
        def f_forward_only():
            for x in dev_collated:
                adapter.forward_full(x)

        def f_sync_e2e():
            for x in collated:
                adapter.forward_full(x.to(device))

        def f_overlap_e2e():
            nxt = collated[0].to(device) if collated else None
            for i, x in enumerate(collated):
                cur = nxt if nxt is not None else x.to(device)
                nxt = collated[i + 1].to(device) if i + 1 < len(collated) else None
                adapter.forward_full(cur)

        def f_overlap_no_transfer():
            for x in dev_collated:
                adapter.forward_full(x)

        # cold first-touch (MPS kernel compilation lands in whichever arm runs
        # first): record each arm's very first run separately, then interleave
        # warm repeats so both arms see identical warm state.
        sync(device); t0 = time.perf_counter(); f_sync_e2e(); sync(device)
        cold_sync = time.perf_counter() - t0
        sync(device); t0 = time.perf_counter(); f_overlap_e2e(); sync(device)
        cold_overlap = time.perf_counter() - t0
        sync_times, over_times = [], []
        for _ in range(R):
            sync(device); t0 = time.perf_counter(); f_sync_e2e(); sync(device)
            sync_times.append(time.perf_counter() - t0)
            sync(device); t0 = time.perf_counter(); f_overlap_e2e(); sync(device)
            over_times.append(time.perf_counter() - t0)
        report["components"]["sync_e2e_cold_first_s"] = cold_sync
        report["components"]["overlap_e2e_cold_first_s"] = cold_overlap
        report["components"]["sync_e2e_s"] = {"median": statistics.median(sync_times),
                                              "min": min(sync_times), "all": sync_times}
        report["components"]["overlap_e2e_s"] = {"median": statistics.median(over_times),
                                                 "min": min(over_times), "all": over_times}
        m, mn, _ = timed(f_forward_only, device, R)
        report["components"]["forward_only_s"] = {"median": m, "min": mn}
        m, mn, _ = timed(f_overlap_no_transfer, device, R)
        report["components"]["overlap_no_transfer_s"] = {"median": m, "min": mn}

    c = report["components"]
    fwd = c["forward_only_s"]["median"]
    xfer = c["transfer_sync_s"]["median"]
    sync_e = c["sync_e2e_s"]["median"]
    over_e = c["overlap_e2e_s"]["median"]
    no_xfer = c["overlap_no_transfer_s"]["median"]
    cold_sync = c["sync_e2e_cold_first_s"]
    cold_overlap = c["overlap_e2e_cold_first_s"]
    c["attribution"] = {
        "cold_first_sync_vs_cold_first_overlap": cold_sync / cold_overlap if cold_overlap else None,
        "sync_e2e_vs_sum_forward_plus_transfer": sync_e / (fwd + xfer) if fwd + xfer else None,
        "overlap_e2e_vs_max_forward_transfer": over_e / max(fwd, xfer) if max(fwd, xfer) else None,
        "overlap_no_transfer_vs_forward_only": no_xfer / fwd if fwd else None,
        "overlap_speedup_median_warm": sync_e / over_e if over_e else None,
        "interpretation": (
            "cold_first_* shows the one-time device kernel compilation that lands in whichever "
            "arm runs first; the interleaved warm medians are the real comparison. If "
            "overlap_no_transfer ~ forward_only and warm overlap ~ warm sync, the earlier "
            "1.54s->0.32s was a cold-vs-warm artifact, not transfer hiding; if warm overlap < "
            "warm sync by ~max(forward,transfer), the gain is genuine transfer hiding."),
    }

    out_path = default_out(args, device, f"{args.name}_{args.model}_cap{args.cap}.json")
    save_result(out_path, report)
    for k, v in c.items():
        if isinstance(v, dict) and "median" in v:
            print(f"{k}: median={v['median']:.4f}s min={v['min']:.4f}s")
    print("attribution:", {k: (round(v, 3) if isinstance(v, float) else v)
                           for k, v in c["attribution"].items() if k != "interpretation"})


if __name__ == "__main__":
    main()
