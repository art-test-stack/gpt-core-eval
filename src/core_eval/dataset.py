"""Versioned Hugging Face dataset of tokenizer-independent CORE preprocessing.

The raw CORE bundle (see core_eval.data) is JSONL + a yaml task list. This
module freezes ALL tokenizer-independent preprocessing into a versioned HF
dataset layout so that downstream runs never re-parse JSONL, re-shuffle,
re-sample few-shot demos or re-render prompts:

  out_dir/
    README.md            dataset card with `configs:` YAML (HF load_dataset)
    manifest.json        builder version, bundle hashes, per-config revisions
    <config>/
      data/*.parquet     one row per question (all tasks; column `task_label`)
      tasks/<label>.cetz per-task binary text blob (CETX v1, read by the Rust
                         loader in rust/core_eval_dataloader on warm hits)

Configs are the stock caps applied BEFORE few-shot sampling:
  cap16 (the 352-question slice), cap500, full (-1).

Each row stores: task label/type/uri, continuation delimiter, num_fewshot,
question index (within the capped shuffled task data), the stock-seeded demo
indices, the rendered options in stock order (MC: one prompt per choice;
schema: one prompt per context option; LM: [prompt-only, prompt-with-continuation]
with stock whitespace/trimming preserved verbatim), the gold label and the
task's random baseline. Tokenization is deliberately left to the checkpoint
tokenizer; score spans, crops and shareable prefixes are derived afterwards
(see prepare_from_rows, which reproduces stock batch_sequences_* exactly).

Reproducibility: the per-config `revision` is a sha256 over the builder
version, the bundle zip sha256 and the config content hash, so identical
inputs give identical revisions. stock_parity_check re-derives rows from the
raw bundle with the stock render path and requires exact string equality.

Redistribution: the bundle ships without a license file (see
redistribution_status); publishing to the Hub is only done when terms permit
and credentials are present, otherwise the dataset is staged locally.
"""

import hashlib
import json
import os
import random
import struct

from .data import (EVAL_BUNDLE_SHA256, FEWSHOT_SEED_OFFSET, bundle_sha256,
                   load_random_baselines, load_task_data, load_tasks,
                   render_prompts_lm, render_prompts_mc, render_prompts_schema,
                   sample_fewshot, task_meta_of, batch_sequences_mc,
                   batch_sequences_schema, batch_sequences_lm, crop_info_for,
                   crop_to_max_seq_len, PreparedExample)

DATASET_BUILDER_VERSION = "2"  # v2: manifest carries per-config task metadata (order, meta, cap, baselines)

# Stock caps applied before few-shot sampling: cap16 = the 352-question slice
# (22 tasks x 16), cap500, and the full tasks.
CONFIGS = {"cap16": 16, "cap500": 500, "full": -1}

CETX_MAGIC = b"CETX"
CETX_VERSION = 1

_ROW_FIELDS = ("task_label", "task_type", "dataset_uri", "continuation_delimiter",
               "num_fewshot", "question_idx", "gold", "random_baseline",
               "demo_indices", "options")


# -----------------------------------------------------------------------------
# Row building (stock order: shuffle 1337 -> cap -> few-shot 1234+idx -> render)
# -----------------------------------------------------------------------------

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


# -----------------------------------------------------------------------------
# CETX v1 binary text blob (read natively by the Rust loader)
# -----------------------------------------------------------------------------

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


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_blob_path(out_dir, config, task_label=None):
    if task_label is None:
        return os.path.join(out_dir, config, "all.cetz")
    return os.path.join(out_dir, config, "tasks", f"{task_label}.cetz")


# -----------------------------------------------------------------------------
# Parquet + dataset card (HF layout)
# -----------------------------------------------------------------------------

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


# -----------------------------------------------------------------------------
# Loading
# -----------------------------------------------------------------------------

def load_manifest(out_dir):
    with open(os.path.join(out_dir, "manifest.json")) as f:
        return json.load(f)


def dataset_revision(out_dir):
    return load_manifest(out_dir)["revision"]


def config_revision(out_dir, config):
    return load_manifest(out_dir)["configs"][config]["revision"]


def config_cap(out_dir, config):
    """The stock cap a config was built with (-1 = full), from manifest metadata."""
    return load_manifest(out_dir)["configs"][config]["cap"]


def manifest_tasks(out_dir, config):
    """Per-task meta dicts (task_type/dataset_uri/num_fewshot/
    continuation_delimiter/label/random_baseline) in core.yaml order, plus the
    ordered label list — all from manifest.json, no raw bundle read."""
    cfg = load_manifest(out_dir)["configs"][config]
    labels = cfg.get("task_labels") or sorted(cfg["tasks"])
    metas = [cfg["tasks"][l] for l in labels]
    return labels, metas


def verify_dataset_integrity(out_dir, config=None, strict=True):
    """Verify manifest content hashes: every CETX blob and parquet file is
    re-hashed and compared to manifest.json. Returns a report; with
    strict=True (default) raises RuntimeError on any mismatch."""
    manifest = load_manifest(out_dir)
    report = {"out_dir": out_dir, "configs": {}, "ok": True, "mismatches": []}
    names = [config] if config else list(manifest["configs"])
    for name in names:
        cfg = manifest["configs"][name]
        cfg_rep = {"checked": 0, "mismatches": []}
        checks = [(text_blob_path(out_dir, name), cfg["all_cetz_sha256"])]
        checks += [(text_blob_path(out_dir, name, label), h)
                   for label, h in cfg["per_task_cetz_sha256"].items()]
        checks += [(os.path.join(out_dir, rel), h)
                   for rel, h in zip(cfg["parquet_files"], cfg["parquet_sha256"])]
        for path, expect in checks:
            cfg_rep["checked"] += 1
            if not os.path.exists(path):
                cfg_rep["mismatches"].append(f"missing {path}")
                continue
            got = sha256_file(path)
            if got != expect:
                cfg_rep["mismatches"].append(f"{path}: {got} != {expect}")
        if cfg_rep["mismatches"]:
            report["ok"] = False
            report["mismatches"] += [f"[{name}] {m}" for m in cfg_rep["mismatches"]]
        report["configs"][name] = cfg_rep
    if strict and not report["ok"]:
        raise RuntimeError("dataset integrity check failed: " +
                           "; ".join(report["mismatches"][:5]))
    return report


def _verify_blob_hash(out_dir, config, path, expected):
    if expected is None:
        return
    got = sha256_file(path)
    if got != expected:
        raise RuntimeError(f"dataset content integrity failure: {path} sha256 "
                           f"{got} != manifest {expected}")


def load_dataset_rows(out_dir, config, task_label=None, prefer_rust=True, verify=True):
    """Rows for one config (optionally one task). Rust CETX first (no JSONL /
    parquet parsing), pyarrow parquet fallback. With verify=True (default) the
    blob's sha256 is checked against manifest.json before parsing. Returns
    list of row dicts."""
    manifest = None
    if verify and os.path.exists(os.path.join(out_dir, "manifest.json")):
        manifest = load_manifest(out_dir)
        cfg = manifest["configs"].get(config)
        if cfg is None:
            raise ValueError(f"unknown dataset config {config!r}; manifest has "
                             f"{sorted(manifest['configs'])}")
    if task_label is not None:
        p = text_blob_path(out_dir, config, task_label)
        if manifest is not None:
            _verify_blob_hash(out_dir, config, p,
                              manifest["configs"][config]["per_task_cetz_sha256"].get(task_label))
        if prefer_rust:
            from . import rust_loader
            if rust_loader.available() and os.path.exists(p):
                return rust_loader.load_text_blob(p)
        if os.path.exists(p):
            return _read_text_blob_python(p)
        raise FileNotFoundError(p)
    p = text_blob_path(out_dir, config)
    if manifest is not None:
        _verify_blob_hash(out_dir, config, p, manifest["configs"][config]["all_cetz_sha256"])
    if prefer_rust:
        from . import rust_loader
        if rust_loader.available() and os.path.exists(p):
            return rust_loader.load_text_blob(p)
    if os.path.exists(p):
        return _read_text_blob_python(p)
    # parquet fallback
    import pyarrow.parquet as pq
    files = sorted(os.path.join(out_dir, config, "data", f)
                   for f in os.listdir(os.path.join(out_dir, config, "data"))
                   if f.endswith(".parquet"))
    rows = []
    for fp in files:
        t = pq.read_table(fp)
        d = t.to_pydict()
        for i in range(t.num_rows):
            rows.append({k: d[k][i] for k in _ROW_FIELDS})
    return rows


def load_hf_dataset_rows(path_or_repo, config, revision=None, split="train"):
    """Load one config through HF `datasets` at a PINNED revision.

    Local dir with a manifest: `revision` defaults to the manifest pin and is
    verified against it. Hub repo: an explicit immutable revision is required
    (unpinned hub loads are rejected) and verified to resolve to that sha.
    Returns list of row dicts (same schema as load_dataset_rows)."""
    import datasets
    if os.path.isdir(path_or_repo) and os.path.exists(os.path.join(path_or_repo, "manifest.json")):
        manifest = load_manifest(path_or_repo)
        pin = manifest["revision"]
        if revision is None:
            revision = pin
        elif revision != pin:
            raise RuntimeError(f"revision {revision} != manifest pin {pin} for {path_or_repo}")
        ds = datasets.load_dataset(path_or_repo, name=config, split=split)
        cfg = manifest["configs"][config]
        if len(ds) != cfg["num_rows"]:
            raise RuntimeError(f"row count {len(ds)} != manifest {cfg['num_rows']} for {config}")
        cols = list(_ROW_FIELDS)
        return [{k: row[k] for k in cols} for row in ds]
    # hub repo: require and verify an immutable pinned revision
    if revision is None:
        raise RuntimeError(f"hub dataset {path_or_repo!r} requires an explicit pinned "
                           "revision (unpinned loads are rejected)")
    from huggingface_hub import HfApi
    info = HfApi().model_info(path_or_repo, revision=revision)
    sha = getattr(info, "sha", None)
    if sha != revision:
        raise RuntimeError(f"hub dataset {path_or_repo}@{revision} resolved to {sha}: "
                           "pinned revision mismatch")
    ds = datasets.load_dataset(path_or_repo, name=config, revision=revision, split=split)
    cols = list(_ROW_FIELDS)
    return [{k: row[k] for k in cols} for row in ds]


def _read_text_blob_python(path):
    with open(path, "rb") as f:
        buf = f.read()
    if buf[:4] != CETX_MAGIC:
        raise ValueError("not a CETX blob")
    ver = struct.unpack_from("<I", buf, 4)[0]
    if ver != CETX_VERSION:
        raise ValueError(f"unsupported CETX version {ver}")
    pos = [8]

    def take(n):
        s = buf[pos[0]:pos[0] + n]
        pos[0] += n
        return s

    def u32():
        return struct.unpack("<I", take(4))[0]

    def i32():
        return struct.unpack("<i", take(4))[0]

    def i64():
        return struct.unpack("<q", take(8))[0]

    def f64():
        return struct.unpack("<d", take(8))[0]

    def s():
        return take(u32()).decode("utf-8")

    n = struct.unpack("<Q", take(8))[0]
    rows = []
    for _ in range(n):
        r = {"task_label": s(), "task_type": s(), "dataset_uri": s(),
             "continuation_delimiter": s(), "num_fewshot": i32(),
             "question_idx": i64(), "gold": i64(), "random_baseline": f64()}
        nd = u32()
        r["demo_indices"] = [i64() for _ in range(nd)] if nd else []
        no = u32()
        r["options"] = [s() for _ in range(no)]
        rows.append(r)
    return rows


# -----------------------------------------------------------------------------
# Preparation from dataset rows (tokenizer-only step; stock-identical)
# -----------------------------------------------------------------------------

def meta_from_row(row):
    return {"task_type": row["task_type"], "dataset_uri": row["dataset_uri"],
            "num_fewshot": row["num_fewshot"],
            "continuation_delimiter": row["continuation_delimiter"],
            "label": row["task_label"]}


def prepare_from_rows(tokenizer, rows, max_seq_len=None, clamp_crop=False, track_crop=False):
    """Tokenize rendered options and derive spans/crops exactly like the stock
    prepare path (batch_sequences_* + crop_to_max_seq_len on the same strings)."""
    out = []
    for r in rows:
        tt = r["task_type"]
        prompts = r["options"]
        if tt == "multiple_choice":
            tokens, starts, ends = batch_sequences_mc(tokenizer, prompts)
        elif tt == "schema":
            tokens, starts, ends = batch_sequences_schema(tokenizer, prompts)
        elif tt == "language_modeling":
            tokens, starts, ends = batch_sequences_lm(tokenizer, prompts)
        else:
            raise ValueError(f"Unsupported task type: {tt}")
        info = crop_info_for(tokens, starts, ends, max_seq_len, clamp_crop) if track_crop else None
        tokens, starts, ends = crop_to_max_seq_len(tokens, starts, ends, max_seq_len,
                                                   clamp=clamp_crop)
        out.append(PreparedExample(task_type=tt, tokens=tokens, starts=starts, ends=ends,
                                   gold=int(r["gold"]), idx=int(r["question_idx"]), info=info))
    return out


# -----------------------------------------------------------------------------
# Parity + redistribution checks
# -----------------------------------------------------------------------------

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
