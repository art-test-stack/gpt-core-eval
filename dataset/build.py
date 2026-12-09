"""Standalone builder for the tokenizer-independent CORE preprocessing dataset.

This is the dataset-rendering workflow (dataset/): it runs ONCE per dataset
revision against the raw eval bundle and writes manifest.json + CETX blobs
(Rust loader format) + parquet into an output dir. It is NOT part of the
core_eval package; it imports the runtime package only for the shared CETX
format constants and stock rendering helpers. Publish to HF Datasets only when
redistribution rights are established (see redistribution_status).

Commands (repo root):
  python dataset/build.py --bundle .tmp/codex/data/eval_bundle --out .tmp/codex/data/core_eval_dataset
  python dataset/build.py --bundle ... --out ... --configs cap16 --no-parquet
"""

import argparse
import json
import os
import random
import struct

from core_eval.data import (EVAL_BUNDLE_SHA256, FEWSHOT_SEED_OFFSET, bundle_sha256,
                            load_random_baselines, load_task_data, load_tasks,
                            render_prompts_lm, render_prompts_mc, render_prompts_schema,
                            sample_fewshot, task_meta_of, sha256_bytes, sha256_file)
from core_eval.dataset import (CETX_MAGIC, CETX_VERSION, _ROW_FIELDS,
                               text_blob_path, load_manifest, load_dataset_rows)

DATASET_BUILDER_VERSION = "2"  # v2: manifest carries per-config task metadata (order, meta, cap, baselines)


CONFIGS = {"cap16": 16, "cap500": 500, "full": -1}


def render_options(item, task_meta, fewshot_examples):
    """Rendered option prompts in stock order for one item (exact stock strings)."""
    tt = task_meta["task_type"]
    cd = task_meta["continuation_delimiter"]
    if tt == "multiple_choice":
        return render_prompts_mc(item, cd, fewshot_examples)
    if tt == "schema":
        return render_prompts_schema(item, cd, fewshot_examples)
    if tt == "language_modeling":
        return render_prompts_lm(item, cd, fewshot_examples)  # [prompt-only, full]
    raise ValueError(f"Unsupported task type: {tt}")


def rows_for_task(bundle_dir, task, cap, baselines=None):
    """All question rows of one task for one config, in stock order."""
    meta = task_meta_of(task)
    data, full_length = load_task_data(bundle_dir, meta, cap)
    baselines = baselines if baselines is not None else load_random_baselines(bundle_dir)
    rows = []
    for idx, item in enumerate(data):
        demos = sample_fewshot(idx, data, meta["num_fewshot"])
        # stock few-shot pool: seed 1234 + idx over all indices except idx
        rng = random.Random(FEWSHOT_SEED_OFFSET + idx)
        remaining = [i for i in range(len(data)) if i != idx]
        demo_ids = rng.sample(remaining, meta["num_fewshot"]) if meta["num_fewshot"] > 0 else []
        rows.append({
            "task_label": meta["label"],
            "task_type": meta["task_type"],
            "dataset_uri": meta["dataset_uri"],
            "continuation_delimiter": meta["continuation_delimiter"],
            "num_fewshot": meta["num_fewshot"],
            "question_idx": idx,
            "gold": int(item["gold"]) if "gold" in item else -1,
            "random_baseline": baselines[meta["label"]],
            "demo_indices": demo_ids,
            "options": render_options(item, meta, demos),
            "full_length": full_length,
        })
    return rows


def build_config_rows(bundle_dir, cap):
    """Rows for every task in core.yaml order, tagged per task."""
    baselines = load_random_baselines(bundle_dir)
    out = []
    for task in load_tasks(bundle_dir):
        out.extend(rows_for_task(bundle_dir, task, cap, baselines))
    return out


def _pack_str(s):
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def write_text_blob(path, rows):
    """CETX v1: magic, u32 version, u64 n_rows, then per row the fixed schema
    (all little-endian): str task_label, str task_type, str dataset_uri,
    str continuation_delimiter, i32 num_fewshot, i64 question_idx, i64 gold,
    f64 random_baseline, u32 n_demos + i64 demos[], u32 n_options +
    (u32 len + utf8) options[]."""
    parts = [CETX_MAGIC, struct.pack("<I", CETX_VERSION), struct.pack("<Q", len(rows))]
    for r in rows:
        parts.append(_pack_str(r["task_label"]))
        parts.append(_pack_str(r["task_type"]))
        parts.append(_pack_str(r["dataset_uri"]))
        parts.append(_pack_str(r["continuation_delimiter"]))
        parts.append(struct.pack("<i", int(r["num_fewshot"])))
        parts.append(struct.pack("<q", int(r["question_idx"])))
        parts.append(struct.pack("<q", int(r["gold"])))
        parts.append(struct.pack("<d", float(r["random_baseline"])))
        demos = r.get("demo_indices") or []
        parts.append(struct.pack("<I", len(demos)))
        if demos:
            parts.append(struct.pack(f"<{len(demos)}q", *map(int, demos)))
        opts = r["options"]
        parts.append(struct.pack("<I", len(opts)))
        for o in opts:
            parts.append(_pack_str(o))
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b"".join(parts))
    os.replace(tmp, path)
    return sha256_bytes(b"".join(parts))




def _rows_to_table(rows):
    import pyarrow as pa
    cols = {k: [r[k] for r in rows] for k in _ROW_FIELDS}
    return pa.table({
        "task_label": pa.array(cols["task_label"], pa.string()),
        "task_type": pa.array(cols["task_type"], pa.string()),
        "dataset_uri": pa.array(cols["dataset_uri"], pa.string()),
        "continuation_delimiter": pa.array(cols["continuation_delimiter"], pa.string()),
        "num_fewshot": pa.array(cols["num_fewshot"], pa.int32()),
        "question_idx": pa.array(cols["question_idx"], pa.int64()),
        "gold": pa.array(cols["gold"], pa.int64()),
        "random_baseline": pa.array(cols["random_baseline"], pa.float64()),
        "demo_indices": pa.array(cols["demo_indices"], pa.list_(pa.int64())),
        "options": pa.array(cols["options"], pa.list_(pa.string())),
    })


def _write_parquet(out_dir, config, rows, per_task_rows):
    import pyarrow.parquet as pq
    data_dir = os.path.join(out_dir, config, "data")
    os.makedirs(data_dir, exist_ok=True)
    # split into shards of ~50k rows for hub-friendly file sizes
    shard, n = 50_000, 0
    paths = []
    for start in range(0, max(1, len(rows)), shard):
        chunk = rows[start:start + shard]
        p = os.path.join(data_dir, f"part-{n:05d}.parquet")
        pq.write_table(_rows_to_table(chunk), p)
        paths.append((p, sha256_file(p)))
        n += 1
    if not rows:
        p = os.path.join(data_dir, "part-00000.parquet")
        pq.write_table(_rows_to_table([]), p)
        paths.append((p, sha256_file(p)))
    return [os.path.relpath(p, out_dir) for p, _ in paths], [h for _, h in paths]


def _dataset_card(configs_info):
    # HF datasets >= 3.x reads `configs:` (list of config_name/data_files);
    # the legacy `dataset_info: {name: ...}` mapping is not parsed as configs.
    lines = [
        "---",
        "configs:",
    ]
    for name, info in configs_info.items():
        lines += [
            f"- config_name: {name}",
            "  data_files:",
            "  - split: train",
            f"    path: {name}/data/*.parquet",
        ]
    lines += [
        "---",
        "",
        "# core-eval CORE preprocessing dataset (tokenizer-independent)",
        "",
        "All CORE preprocessing except tokenization, frozen per config: stock",
        "shuffle (seed 1337) -> stock cap -> stock few-shot sampling (seed",
        "1234 + question index) -> stock Jinja rendering. Rows store task/",
        "question IDs, task type, demo IDs, rendered options in stock order,",
        "gold labels and random baselines, with whitespace/delimiters verbatim",
        "(LM rows keep both prompt-only and full prompt). Tokenization, spans,",
        "crops and shareable prefixes are derived afterwards by the checkpoint",
        "tokenizer. See manifest.json for builder version, bundle sha256 and",
        "per-config revisions.",
        "",
        "Redistribution note: the upstream CORE eval bundle ships without a",
        "license file; this dataset is staged for local use unless the source",
        "terms permit publication.",
        "",
    ]
    return "\n".join(lines)


def build_hf_dataset(bundle_dir, out_dir, configs=None, write_parquet=True):
    """Build the versioned dataset for each config. Returns the manifest dict."""
    configs = configs or CONFIGS
    os.makedirs(out_dir, exist_ok=True)
    baselines_all = load_random_baselines(bundle_dir)
    manifest = {
        "builder_version": DATASET_BUILDER_VERSION,
        "eval_bundle_zip_sha256": EVAL_BUNDLE_SHA256,
        "bundle_sha256": bundle_sha256(bundle_dir),
        "configs": {},
    }
    for name, cap in configs.items():
        rows = build_config_rows(bundle_dir, cap)
        cfg_dir = os.path.join(out_dir, name)
        os.makedirs(os.path.join(cfg_dir, "tasks"), exist_ok=True)
        # per-config task metadata in core.yaml order, so consumers can drive a
        # whole evaluation from manifest.json alone (no raw bundle read)
        task_order, task_meta_map = [], {}
        for task in load_tasks(bundle_dir):
            m = task_meta_of(task)
            task_order.append(m["label"])
            task_meta_map[m["label"]] = {**m, "random_baseline": baselines_all[m["label"]]}
        # per-task CETX blobs (Rust loader) + one combined blob
        per_task = {}
        for r in rows:
            per_task.setdefault(r["task_label"], []).append(r)
        cetz_hashes = {}
        for label, lrows in per_task.items():
            p = text_blob_path(out_dir, name, label)
            cetz_hashes[label] = write_text_blob(p, lrows)
        all_p = text_blob_path(out_dir, name)
        all_hash = write_text_blob(all_p, rows)
        parquet_files, parquet_hashes = ([], [])
        if write_parquet:
            parquet_files, parquet_hashes = _write_parquet(out_dir, name, rows, per_task)
        rows_sha = sha256_bytes(json.dumps(
            {"rows": [{k: r[k] for k in _ROW_FIELDS} for r in rows]}, sort_keys=True,
            ensure_ascii=False).encode("utf-8"))
        revision = sha256_bytes(json.dumps({
            "builder_version": DATASET_BUILDER_VERSION,
            "bundle_sha256": manifest["bundle_sha256"],
            "eval_bundle_zip_sha256": EVAL_BUNDLE_SHA256,
            "config": name, "cap": cap, "rows_sha256": rows_sha,
        }, sort_keys=True).encode())
        manifest["configs"][name] = {
            "cap": cap, "num_rows": len(rows), "num_tasks": len(per_task),
            "revision": revision,
            "task_labels": task_order,
            "tasks": task_meta_map,
            "all_cetz_sha256": all_hash,
            "per_task_cetz_sha256": cetz_hashes,
            "parquet_files": parquet_files, "parquet_sha256": parquet_hashes,
        }
    manifest["revision"] = sha256_bytes(json.dumps(
        {k: v for k, v in manifest.items() if k != "revision"}, sort_keys=True).encode())
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    with open(os.path.join(out_dir, "README.md"), "w") as f:
        f.write(_dataset_card(manifest["configs"]))
    return manifest


def stock_parity_check(bundle_dir, out_dir, config, per_task_limit=None):
    """Re-derive rows from the raw bundle via the stock path and require exact
    equality (strings compared verbatim, so whitespace/delimiters included)
    against the dataset rows: ids, demo ids, option order/content, gold,
    baselines."""
    manifest = load_manifest(out_dir)
    cap = manifest["configs"][config]["cap"]
    baselines = load_random_baselines(bundle_dir)
    rows = load_dataset_rows(out_dir, config, prefer_rust=False)
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task_label"], []).append(r)
    report = {"config": config, "cap": cap, "tasks_checked": 0, "rows_checked": 0,
              "mismatches": []}
    for task in load_tasks(bundle_dir):
        meta = task_meta_of(task)
        label = meta["label"]
        data, _ = load_task_data(bundle_dir, meta, cap)
        got = by_task.get(label, [])
        if per_task_limit is not None:
            got = got[:per_task_limit]
            data = data[:per_task_limit]
        report["tasks_checked"] += 1
        for idx, item in enumerate(data):
            if idx >= len(got):
                report["mismatches"].append(f"{label}: missing row idx={idx}")
                break
            demos = sample_fewshot(idx, data, meta["num_fewshot"])
            expect_options = render_options(item, meta, demos)
            g = got[idx]
            rng = random.Random(FEWSHOT_SEED_OFFSET + idx)
            remaining = [i for i in range(len(data)) if i != idx]
            expect_demos = rng.sample(remaining, meta["num_fewshot"]) if meta["num_fewshot"] > 0 else []
            ok = (g["question_idx"] == idx
                  and g["options"] == expect_options
                  and list(g["demo_indices"]) == expect_demos
                  and g["gold"] == (int(item["gold"]) if "gold" in item else -1)
                  and abs(g["random_baseline"] - baselines[label]) < 1e-12
                  and g["task_type"] == meta["task_type"])
            report["rows_checked"] += 1
            if not ok:
                report["mismatches"].append(f"{label} idx={idx}")
                if len(report["mismatches"]) > 20:
                    return report
    report["parity"] = not report["mismatches"]
    return report


def redistribution_status(bundle_dir, out_dir=None):
    """License scan of the upstream bundle + hub auth check. The CORE bundle
    ships no LICENSE; source benchmarks carry heterogeneous terms, so without
    an explicit license publication is not clearly permitted -> staged."""
    names = os.listdir(bundle_dir)
    license_files = [n for n in names if "licen" in n.lower()]
    docs = [n for n in names if n.lower().endswith((".md", ".txt"))]
    terms_hits = []
    for d in docs:
        try:
            text = open(os.path.join(bundle_dir, d), encoding="utf-8", errors="ignore").read().lower()
        except OSError:
            continue
        for kw in ("redistribut", "license", "terms of use", "do not redistribute"):
            if kw in text:
                terms_hits.append(f"{d}: mentions '{kw}'")
    auth = None
    try:
        from huggingface_hub import whoami
        auth = whoami().get("name")
    except Exception as e:
        auth = f"unauthenticated ({type(e).__name__})"
    permitted = bool(license_files) and not any("do not redistribute" in t for t in terms_hits)
    return {
        "bundle_files": len(names),
        "license_files": license_files,
        "doc_files": docs,
        "terms_mentions": terms_hits,
        "hub_authenticated_as": auth,
        "redistribution_permitted": permitted,
        "action": ("publish" if permitted and auth and not str(auth).startswith("unauth")
                   else "staged locally; publication blocked (no license in bundle / no auth)"),
        "staged_at": out_dir,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", required=True, help="raw eval bundle dir")
    p.add_argument("--out", required=True, help="output dataset dir")
    p.add_argument("--configs", default=",".join(CONFIGS),
                   help="comma-separated configs: names from cap16/cap500/full or name=cap "
                        "pairs (e.g. cap4=4)")
    p.add_argument("--no-parquet", action="store_true")
    p.add_argument("--parity", action="store_true",
                   help="also run stock_parity_check per config")
    p.add_argument("--redistribution", action="store_true",
                   help="also report redistribution_status")
    from dataset.ranks import add_rank_args, run_rank_args  # opt-in stratified ranks
    add_rank_args(p)
    args = p.parse_args()
    configs = {}
    for c in args.configs.split(","):
        c = c.strip()
        if not c:
            continue
        if "=" in c:
            name, cap = c.split("=", 1)
            configs[name] = int(cap)
        elif c in CONFIGS:
            configs[c] = CONFIGS[c]
        else:
            raise SystemExit(f"unknown config {c!r}; use cap16/cap500/full or name=cap")
    man = build_hf_dataset(args.bundle, args.out, configs=configs,
                           write_parquet=not args.no_parquet)
    print(f"built {sorted(configs)} -> {args.out} (revision {man['revision'][:16]}...)")
    if args.parity:
        for name in configs:
            rep = stock_parity_check(args.bundle, args.out, name)
            print(f"parity {name}: {'OK' if rep['parity'] else rep['mismatches'][:3]}")
    if args.redistribution:
        st = redistribution_status(args.bundle, args.out)
        print(f"redistribution: {st['action']}")
    run_rank_args(args)  # no-op unless --ranks given


if __name__ == "__main__":
    main()
