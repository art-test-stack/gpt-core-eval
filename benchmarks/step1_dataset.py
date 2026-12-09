"""Step 1b: versioned HF dataset of tokenizer-independent CORE preprocessing.

Builds the dataset (cap16 / cap500 / full configs) into .tmp (never committed),
runs stock rendering parity checks against the raw bundle, measures warm loads
via the Rust CETX loader vs pyarrow parquet vs the stock JSONL+render path,
verifies that preparation from dataset rows is identical to stock preparation
and that the prepared cache pins dataset revision/config, and records the
redistribution status (publish only if the bundle license permits and the hub
is authenticated; otherwise staged + blocker reported).

Commands (repo root, benchmark venv):
  python benchmarks/step1_dataset.py --data-dir .tmp/codex/data
  python benchmarks/step1_dataset.py --configs cap16            # build/check one config
  python benchmarks/step1_dataset.py --skip-build --dataset-dir .tmp/codex/data/core_eval_dataset
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (dataset/)
from common import (M2_RESULTS_DIR, add_common_args, env_report, resolve_device,
                    save_result)

import torch  # noqa: F401  (env parity with the other benchmarks)

import core_eval.data as D
import core_eval.dataset as DS
from core_eval import rust_loader
from dataset.build import (CONFIGS, build_hf_dataset, rows_for_task,
                           stock_parity_check, redistribution_status)


def main():
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--name", default="step1_dataset")
    p.add_argument("--configs", default="cap16,cap500,full")
    p.add_argument("--dataset-dir", default=None,
                   help="default: <data-dir>/core_eval_dataset (local, out of Git)")
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--parity-per-task", type=int, default=0,
                   help="limit parity rows per task (0 = all)")
    p.add_argument("--tasks", type=int, default=4, help="tasks for prepare-parity + warm-load timing")
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()

    device = resolve_device(args.device)
    bundle_dir = D.ensure_bundle(args.data_dir)
    out_dir = args.dataset_dir or os.path.join(args.data_dir, "core_eval_dataset")
    configs = {c: CONFIGS[c] for c in args.configs.split(",") if c in CONFIGS}

    report = {"env": env_report(device), "dataset_dir": out_dir, "rust_available": rust_loader.available(),
              "configs": {}, "redistribution": None}

    if not args.skip_build:
        t0 = time.perf_counter()
        man = build_hf_dataset(bundle_dir, out_dir, configs=configs)
        report["build_s"] = time.perf_counter() - t0
        report["manifest_revision"] = man["revision"]
        for name, info in man["configs"].items():
            report["configs"][name] = {"cap": info["cap"], "num_rows": info["num_rows"],
                                       "num_tasks": info["num_tasks"], "revision": info["revision"],
                                       "parquet_files": len(info["parquet_files"])}
    else:
        man = DS.load_manifest(out_dir)
        report["manifest_revision"] = man["revision"]
        for name in configs:
            info = man["configs"][name]
            report["configs"][name] = {"cap": info["cap"], "num_rows": info["num_rows"],
                                       "num_tasks": info["num_tasks"], "revision": info["revision"]}

    # stock rendering parity (exact string equality incl. whitespace)
    for name in configs:
        t0 = time.perf_counter()
        rep = stock_parity_check(bundle_dir, out_dir, name,
                                    per_task_limit=args.parity_per_task or None)
        report["configs"][name]["stock_parity"] = rep
        report["configs"][name]["parity_s"] = time.perf_counter() - t0

    # warm row loading: rust CETX vs python CETX vs parquet vs stock JSONL+render
    tasks = D.load_tasks(bundle_dir)[: args.tasks]
    labels = [D.task_meta_of(t)["label"] for t in tasks]

    def timeit(fn, repeats):
        fn()
        t0 = time.perf_counter()
        for _ in range(repeats):
            fn()
        return (time.perf_counter() - t0) / repeats

    warm = {}
    for label in labels:
        cfg = next(iter(configs))
        warm[label] = {
            "rust_cetz_s": timeit(lambda: DS.load_dataset_rows(out_dir, cfg, task_label=label, prefer_rust=True), args.repeats) if rust_loader.available() else None,
            "python_cetz_s": timeit(lambda: DS.load_dataset_rows(out_dir, cfg, task_label=label, prefer_rust=False), args.repeats),
            "stock_jsonl_render_s": None,
        }
        task = next(t for t in tasks if D.task_meta_of(t)["label"] == label)
        meta = D.task_meta_of(task)

        def stock():
            data, _ = D.load_task_data(bundle_dir, meta, configs[cfg])
            rows = rows_for_task(bundle_dir, task, configs[cfg])
            return data, rows
        warm[label]["stock_jsonl_render_s"] = timeit(stock, max(3, args.repeats // 4))
    report["warm_load_s_per_task"] = warm

    # prepare parity: dataset rows -> prepared == stock prepare, identical slices
    from core_eval.data import load_task_data, prepare_task, task_meta_of

    class _Tok:
        def get_bos_token_id(self):
            return 1

        def __call__(self, texts, *, prepend=None):
            rows = [[ord(c) % 100 + 2 for c in t] for t in texts]
            return [[prepend] + r for r in rows] if prepend is not None else rows

    tok = _Tok()
    cfg = next(iter(configs))
    prep_parity = {}
    for task in tasks:
        meta = task_meta_of(task)
        label = meta["label"]
        data, _ = load_task_data(bundle_dir, meta, configs[cfg])
        rows = DS.load_dataset_rows(out_dir, cfg, task_label=label, prefer_rust=rust_loader.available())
        p_stock = prepare_task(tok, data, meta, 258, clamp_crop=True, track_crop=True)
        p_ds = DS.prepare_from_rows(tok, rows, 258, clamp_crop=True, track_crop=True)
        same = len(p_stock) == len(p_ds) and all(
            a.tokens == b.tokens and a.starts == b.starts and a.ends == b.ends
            and a.gold == b.gold and a.idx == b.idx for a, b in zip(p_stock, p_ds))
        prep_parity[label] = {"examples": len(p_stock), "identical_to_stock": same}
    report["prepare_parity"] = prep_parity

    # cache-key pinning: fingerprint changes with dataset revision/config
    meta = task_meta_of(tasks[0])
    fp_plain = D.fingerprint(bundle_dir, meta, configs[cfg], "tok@x", 258, True)
    fp_ds = D.fingerprint(bundle_dir, meta, configs[cfg], "tok@x", 258, True,
                          dataset_revision=report["manifest_revision"], dataset_config=cfg)
    report["cache_key_pins_dataset"] = fp_plain != fp_ds

    report["redistribution"] = redistribution_status(bundle_dir, out_dir)

    out_path = args.out or os.path.join(M2_RESULTS_DIR, f"{args.name}.json")
    save_result(out_path, report)
    print("revision:", report["manifest_revision"][:16])
    for name, info in report["configs"].items():
        print(name, "rows:", info["num_rows"], "parity:", info["stock_parity"]["parity"],
              "checked:", info["stock_parity"]["rows_checked"])
    print("prepare parity:", {k: v["identical_to_stock"] for k, v in prep_parity.items()})
    print("redistribution:", report["redistribution"]["action"])


if __name__ == "__main__":
    main()
