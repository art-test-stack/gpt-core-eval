"""One-time stratified rank generation for the versioned CORE dataset.

Runs in the DATASET workflow only (never at evaluation runtime). It embeds
the full-population question/context text of every task (no gold-answer
leakage), clusters into semantic strata, and writes ONE rank sidecar JSON
keyed by stable question IDs ("<task_label>::<question_idx>") under
<out_dir>/ranks/<name>.json.

Embedding sources (either/or):
  --embeddings FILE   supplied embedding matrix aligned by question ID
                      (JSON: {"<label>::<idx>": [floats]} or
                       {"<label>": {"<idx>": [floats]}}). No encoder is
                      loaded; unchanged text is never re-rendered or
                      retokenized.
  --embedding-model M HF model (default: the pinned
                      sentence-transformers/all-MiniLM-L12-v2), loaded
                      lazily via the optional `transformers` bench extra
                      with mean pooling; the resolved revision is recorded
                      in the sidecar provenance.

Commands (repo root):
  python dataset/build.py --bundle .tmp/codex/data/eval_bundle --out .tmp/codex/data/core_eval_dataset --ranks default
  python dataset/build.py ... --ranks alt --embeddings .tmp/codex/my_embeddings.json --num-strata 8
"""

import argparse
import json
import os

from core_eval import stratified as st
from core_eval.data import (bundle_sha256, load_task_data, load_tasks,
                            sha256_file, task_meta_of)
from core_eval.dataset import load_manifest


def task_texts_from_bundle(bundle_dir, cap=-1):
    """{task_label: {question_idx: normalized question text}} over the full
    population. question_idx matches the `full` dataset config rows because
    both come from load_task_data(bundle, meta, cap=-1) (same stock shuffle).
    Text is question/context only — no choices/continuation/gold/demos."""
    texts = {}
    for task in load_tasks(bundle_dir):
        meta = task_meta_of(task)
        data, full_length = load_task_data(bundle_dir, meta, cap)
        if cap is not None and cap > 0 and full_length != len(data):
            raise ValueError("text population must be the FULL task population")
        texts[meta["label"]] = {
            i: st.normalize_text(st.question_text(meta["task_type"], item))
            for i, item in enumerate(data)
        }
    return texts


def load_embeddings_json(path):
    """Supplied embedding matrix -> {label: {idx: [floats]}}, aligned by
    stable question ID."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out = {}
    for key, vec in raw.items():
        if isinstance(vec, dict):
            label, idxs = key, vec
        else:
            label, idx = st.parse_question_id(key)
            idxs = {idx: vec}
        out.setdefault(label, {})
        for k, v in idxs.items():
            out[label][int(k)] = [float(x) for x in v]
    return out


def embed_with_hf(texts, model=st.DEFAULT_EMBEDDING_MODEL, revision=None, batch_size=64):
    """Lazy HF mean-pooling embedder (optional `transformers` bench extra —
    NOT a runtime dependency of core_eval). Returns (embeddings, resolved
    model revision)."""
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as e:
        raise RuntimeError(
            "embedding with an HF model requires the optional `bench` extra "
            f"(transformers): {e}. Alternatively pass --embeddings with a "
            "supplied embedding matrix aligned by question ID.") from e
    resolved = revision
    if resolved is None:
        try:
            from huggingface_hub import HfApi
            resolved = HfApi().model_info(model).sha
        except Exception:
            resolved = "unresolved"
    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    mdl = AutoModel.from_pretrained(model, revision=revision).eval()
    flat = [(label, idx, text) for label, d in texts.items() for idx, text in d.items()]
    flat.sort(key=lambda t: st.question_id(t[0], t[1]))
    embs = {label: {} for label in texts}
    with torch.no_grad():
        for start in range(0, len(flat), batch_size):
            chunk = flat[start:start + batch_size]
            enc = tok([t for _, _, t in chunk], padding=True, truncation=True,
                      return_tensors="pt")
            out = mdl(**enc)
            hidden = out.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
            pooled = torch.nn.functional.normalize(pooled, dim=1)
            for (label, idx, _), vec in zip(chunk, pooled):
                embs[label][idx] = [float(x) for x in vec.tolist()]
    return embs, resolved


def generate_ranks(bundle_dir, out_dir, name="default", config="full",
                   embeddings_path=None, embedding_model=None, embedding_revision=None,
                   num_strata=st.DEFAULT_NUM_STRATA, seed=st.STRATIFIED_SEED):
    """Generate one rank sidecar for the dataset at out_dir. Returns
    (path, sha256, doc)."""
    manifest = load_manifest(out_dir)
    if config not in manifest["configs"]:
        raise ValueError(f"dataset config {config!r} not in manifest "
                         f"({sorted(manifest['configs'])})")
    if manifest["configs"][config]["cap"] != -1:
        raise ValueError(f"stratified ranks must be built on a FULL config; "
                         f"{config!r} has cap={manifest['configs'][config]['cap']}")
    texts = task_texts_from_bundle(bundle_dir, cap=-1)
    if embeddings_path:
        embeddings = load_embeddings_json(embeddings_path)
        model = "supplied-embedding-matrix"
        model_revision = sha256_file(embeddings_path)
        content_note = f"embeddings file {os.path.basename(embeddings_path)}"
    else:
        model = embedding_model or st.DEFAULT_EMBEDDING_MODEL
        embeddings, model_revision = embed_with_hf(texts, model=model,
                                                    revision=embedding_revision)
        content_note = "hf mean-pooled embeddings"
    # align check: every embedded question must exist in the texts and vice versa
    for label, d in texts.items():
        if set(d) != set(embeddings.get(label, {})):
            raise ValueError(f"embedding matrix for task {label!r} is not aligned by "
                             "question ID with the full population "
                             f"({len(d)} texts vs {len(embeddings.get(label, {}))} vectors)")
    provenance = {
        "model": model,
        "model_revision": model_revision,
        "embedding_source": content_note,
        "text_fields": "question/context only (no choices/continuation/gold/few-shot demos)",
        "num_strata": num_strata,
        "seed": seed,
        "bundle_sha256": bundle_sha256(bundle_dir),
        "eval_bundle_zip_sha256": manifest.get("eval_bundle_zip_sha256"),
        "dataset_config": config,
        "dataset_revision": manifest["configs"][config]["revision"],
        "dataset_dir_revision": manifest["revision"],
        "sampling": "without replacement; nested ranks; cap n = first min(n,N_t) ranks",
    }
    doc = st.build_ranks(embeddings, texts, num_strata=num_strata, seed=seed,
                         provenance=provenance)
    path = os.path.join(out_dir, "ranks", f"{name}.json")
    sha = st.save_ranks(path, doc)
    return path, sha, doc


def add_rank_args(p):
    p.add_argument("--ranks", default=None,
                   help="comma-separated rank set names to generate after the build "
                        "(e.g. default,default-alt); each writes <out>/ranks/<name>.json")
    p.add_argument("--rank-config", default="full",
                   help="dataset config the ranks are built on (must be a full, cap=-1 config)")
    p.add_argument("--embeddings", default=None,
                   help="JSON embedding matrix aligned by question ID "
                        "({'label::idx': [floats]} or {label: {idx: [floats]}}); "
                        "when set, no encoder is loaded")
    p.add_argument("--embedding-model", default=None,
                   help=f"HF embedding model (default: {st.DEFAULT_EMBEDDING_MODEL}); "
                        "requires the optional transformers bench extra")
    p.add_argument("--embedding-revision", default=None, help="pinned HF revision of the model")
    p.add_argument("--num-strata", type=int, default=st.DEFAULT_NUM_STRATA,
                   help="number of semantic strata per task (default 8)")
    p.add_argument("--seed", type=int, default=st.STRATIFIED_SEED,
                   help="pinned seed for clustering/shuffle (default %(default)s)")


def run_rank_args(args):
    """Called from dataset/build.py main() after the dataset build."""
    if not args.ranks:
        return []
    out = []
    for name in [n.strip() for n in args.ranks.split(",") if n.strip()]:
        path, sha, doc = generate_ranks(
            args.bundle, args.out, name=name, config=args.rank_config,
            embeddings_path=args.embeddings, embedding_model=args.embedding_model,
            embedding_revision=args.embedding_revision, num_strata=args.num_strata,
            seed=args.seed)
        n_rows = sum(t["population"] for t in doc["tasks"].values())
        print(f"ranks {name}: {path} (sha256 {sha[:16]}..., {len(doc['tasks'])} tasks, "
              f"{n_rows} questions, model={doc['provenance']['model']})")
        out.append((path, sha))
    return out
