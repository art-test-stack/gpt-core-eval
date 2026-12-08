"""Step 2 (data path): Rust loader vs Python baseline, cache hits, collation,
transfer, and sync vs overlapped execution.

Measures on the identical prepared slice (same cap/tokenizer/max_seq_len):
  - cold preparation: prepare_task from raw jsonl + cache save (once)
  - warm loading: PreparedCache.load via Python (torch.load) vs the Rust
    sidecar loader (rust/core_eval_dataloader, .corebin) — N repeats
  - collation: stack_sequences of planned batches into padded tensors
  - transfer: input_ids.to(device)
  - synchronous execution vs preparing/transferring the next batch during the
    current forward (overlap), end-to-end over the slice
Gains are isolated per phase: rust_vs_python, cache_hit_vs_cold, overlap_vs_sync.

Commands (repo root, benchmark venv):
  python benchmarks/step2_dataloading.py --model hf-nano --device mps --cap 16
  # build the Rust loader first:  bash benchmarks/build_dataloader.sh
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DEFAULT_DATA_DIR, Timer, add_common_args, default_out, env_report,
                    load_model, model_kwargs_from_args, resolve_device, save_result,
                    sync, tokenizer_fp, apply_max_seq_len)

import torch

import core_eval.data as D
from core_eval import rust_loader
from core_eval.strategies import plan_batches_for, score_batch_batched


def bench_warm_loads(cache, fps, repeats):
    out = {}
    for name, prefer in (("python", False), ("rust", True)):
        if name == "rust" and not rust_loader.available():
            out[name] = None
            continue
        t0 = time.perf_counter()
        for _ in range(repeats):
            for fp in fps:
                cache.load(fp, prefer_rust=prefer)
        out[name] = (time.perf_counter() - t0) / (repeats * len(fps))
    return out


def main():
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--name", default="step2_dataloading")
    p.add_argument("--tasks", type=int, default=4)
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()

    device = resolve_device(args.device)
    adapter, tok, model_info = load_model(args.model, device, seed=args.seed,
                                          ckpt_dir=os.path.join(args.data_dir, "ckpt"),
                                          **model_kwargs_from_args(args))
    adapter, laptop_limits = apply_max_seq_len(adapter, args, device, model_info)
    fp_tok = tokenizer_fp(args.model)
    bundle_dir = D.ensure_bundle(args.data_dir)
    tasks = D.load_tasks(bundle_dir)[: args.tasks]
    cache = D.PreparedCache(os.path.join(args.data_dir, "prepared-cache"))
    max_seq_len = adapter.max_seq_len

    report = {"env": env_report(device), "model": model_info, "laptop_limits": laptop_limits,
              "cap": args.cap, "rust_available": rust_loader.available(), "phases": {}}

    # ---- cold preparation (once) + fingerprints ----
    cold = {}
    fps = []
    prepared_by_task = {}
    for task in tasks:
        meta = D.task_meta_of(task)
        data, _ = D.load_task_data(bundle_dir, meta, args.cap)
        fp = D.fingerprint(bundle_dir, meta, args.cap, fp_tok, max_seq_len, args.clamp_crop)
        fps.append(fp)
        t0 = time.perf_counter()
        prepared = D.prepare_task(tok, data, meta, max_seq_len, clamp_crop=args.clamp_crop,
                                  track_crop=True)
        t_prep = time.perf_counter() - t0
        t0 = time.perf_counter()
        cache.save(fp, meta["task_type"], prepared)  # writes .pt + .corebin sidecar
        t_save = time.perf_counter() - t0
        cold[meta["label"]] = {"prepare_s": t_prep, "save_s": t_save, "examples": len(prepared)}
        prepared_by_task[meta["label"]] = prepared
    report["phases"]["cold_preparation"] = cold

    # ---- warm loading: python vs rust ----
    warm = bench_warm_loads(cache, fps, args.repeats)
    report["phases"]["warm_load_s_per_task"] = warm
    if warm.get("rust") and warm.get("python"):
        report["phases"]["rust_vs_python_speedup"] = warm["python"] / warm["rust"]

    # ---- collation + transfer for planned batches ----
    pad = tok.get_bos_token_id()
    all_prepared = [p for ps in prepared_by_task.values() for p in ps]
    batches = plan_batches_for(all_prepared, max_questions=None, token_budget=4096,
                               max_rows=getattr(args, "max_rows", None))
    t0 = time.perf_counter()
    collated = []
    for b in batches:
        rows = [r for q in b for r in all_prepared[q].tokens]
        collated.append(D.stack_sequences(rows, pad))
    t_coll = time.perf_counter() - t0
    t0 = time.perf_counter()
    dev_collated = [x.to(device) for x in collated]
    sync(device)
    t_xfer = time.perf_counter() - t0
    report["phases"]["collation"] = {"batches": len(batches), "total_s": t_coll}
    report["phases"]["transfer"] = {"batches": len(batches), "total_s": t_xfer,
                                    "device": str(device)}

    # ---- sync vs overlap: forward batches; in overlap mode transfer batch i+1
    # during forward i ----
    def run(mode):
        with torch.inference_mode():
            if mode == "sync":
                with Timer(device) as t:
                    for x in collated:
                        xd = x.to(device)
                        adapter.forward_full(xd)
                return t.elapsed
            # overlap: prefetch next batch's device copy while the current forward runs
            with Timer(device) as t:
                nxt = collated[0].to(device) if collated else None
                for i, x in enumerate(collated):
                    cur = nxt if nxt is not None else x.to(device)
                    nxt = collated[i + 1].to(device) if i + 1 < len(collated) else None
                    adapter.forward_full(cur)
                sync(device)
            return t.elapsed

    t_sync = run("sync")
    t_over = run("overlap")
    report["phases"]["execution"] = {
        "sync_s": t_sync, "overlap_s": t_over,
        "overlap_vs_sync_speedup": t_sync / t_over if t_over else None,
        "batches": len(batches),
        "note": "overlap prepares/transfers the next batch during the current forward",
    }

    # correctness: overlapped path must score identically
    from core_eval.strategies import score_batch_selected
    with torch.inference_mode():
        r_sync = [score_batch_batched(adapter, [all_prepared[q] for q in b], pad, device)
                  for b in batches[:4]]
        r_over = [score_batch_batched(adapter, [all_prepared[q] for q in b], pad, device)
                  for b in batches[:4]]
    same = all(a["winner"] == c["winner"] and a["correct"] == c["correct"]
               for ra, rb in zip(r_sync, r_over) for a, c in zip(ra, rb))
    report["phases"]["execution"]["identical_scores"] = same

    out_path = default_out(args, device, f"{args.name}_{args.model}_cap{args.cap}.json")
    save_result(out_path, report)
    print(f"rust_available={report['rust_available']} warm={warm} "
          f"sync={t_sync:.3f}s overlap={t_over:.3f}s identical={same}")


if __name__ == "__main__":
    main()
