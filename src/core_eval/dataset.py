"""Runtime loading of the versioned CORE preprocessing dataset (core_eval.dataset).

The dataset itself is RENDERED once per revision by the standalone builder in
dataset/build.py (manifest.json + CETX blobs for the Rust loader + parquet,
per config cap16/cap500/full) and published only when redistribution rights
are established. This module is the runtime side: manifest metadata, integrity
verification, pinned-revision loading (local manifest pin or explicit hub
revision), CETX blob reading (Rust first, Python fallback), and tokenizer-only
preparation from rows (stock-identical).
"""

import json
import os
import struct

from .data import (batch_sequences_lm, batch_sequences_mc, batch_sequences_schema,
                   crop_info_for, crop_to_max_seq_len, PreparedExample,
                   sha256_file)

CETX_MAGIC = b"CETX"
CETX_VERSION = 1

_ROW_FIELDS = ("task_label", "task_type", "dataset_uri", "continuation_delimiter",
               "num_fewshot", "question_idx", "gold", "random_baseline",
               "demo_indices", "options")


CETX_MAGIC = b"CETX"


CETX_VERSION = 1


_ROW_FIELDS = ("task_label", "task_type", "dataset_uri", "continuation_delimiter",
               "num_fewshot", "question_idx", "gold", "random_baseline",
               "demo_indices", "options")


def text_blob_path(out_dir, config, task_label=None):
    if task_label is None:
        return os.path.join(out_dir, config, "all.cetz")
    return os.path.join(out_dir, config, "tasks", f"{task_label}.cetz")


def load_manifest(out_dir):
    with open(os.path.join(out_dir, "manifest.json")) as f:
        return json.load(f)


def dataset_revision(out_dir):
    return load_manifest(out_dir)["revision"]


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
