"""Offline stratified rank generation for the versioned CORE dataset.

This module is the ONE-TIME dataset workflow side of the opt-in stratified
protocol — it never runs at evaluation time and never rebuilds rendered
prompts. It is independently executable against an EXISTING rendered dataset
(reads its manifest.json for provenance/validation) plus the raw bundle
(for the leakage-free question texts):

  python dataset/ranks.py --bundle .tmp/codex/data/eval_bundle \
      --dataset-dir .tmp/codex/data/core_eval_dataset --name default
  python dataset/ranks.py --bundle ... --dataset-dir ... --name alt \
      --embeddings my_embeddings.json        # supplied matrix, by question ID
  python dataset/ranks.py ... --embedding-model sentence-transformers/all-MiniLM-L12-v2

Changing embeddings only changes --embeddings/--embedding-model: the rendered
dataset is reused as-is and no prompt is re-rendered or retokenized. Output:
one JSON rank sidecar at <dataset-dir>/ranks/<name>.json keyed by stable
question IDs ("<task_label>::<question_idx>"), with full provenance (model +
resolved immutable revision, text preprocessing, pooling/truncation,
clustering parameters, seed, content hash, bundle + dataset revisions).

Method (agreed): embed question/context text only (MC query, schema
context_options, LM context; lowercased, whitespace-collapsed; NO choices,
continuation, gold or few-shot demos), L2-normalize, seeded k-means
(k-means++, cosine, K strata — fewer nonempty strata are supported
explicitly), seeded within-stratum shuffle, then proportional interleave
into one nested rank per question.
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys
from fractions import Fraction

try:
    import core_eval  # noqa: F401
except ImportError:  # running as a script from the repo root
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch

from core_eval.data import bundle_sha256, load_task_data, load_tasks, task_meta_of
from core_eval.dataset import load_manifest
from core_eval.stratified import RANKS_SCHEMA, question_id, sha256_file

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L12-v2"
DEFAULT_NUM_STRATA = 8
STRATIFIED_SEED = 424242  # pinned seed (distinct from stock shuffle/few-shot seeds)
TEXT_PREPROCESSING = "lowercase; collapse all whitespace runs to single spaces; strip"
TEXT_FIELDS = "question/context only (no choices/continuation/gold/few-shot demos)"


# -----------------------------------------------------------------------------
# Leakage-free question text
# -----------------------------------------------------------------------------

def question_text(task_type, item):
    """Embedding input for one raw bundle item. Question/context only —
    choices, continuation, gold and few-shot demos are NEVER included."""
    if task_type == "multiple_choice":
        return item["query"]
    if task_type == "schema":
        return "\n".join(item["context_options"])
    if task_type == "language_modeling":
        return item.get("context", "")
    raise ValueError(f"Unsupported task type: {task_type}")


def normalize_text(text):
    return " ".join(text.split()).lower()


def task_texts_from_bundle(bundle_dir, cap=-1):
    """{task_label: {question_idx: normalized text}} over the FULL population.
    question_idx matches the `full` dataset config rows because both come
    from load_task_data(bundle, meta, cap=-1) (same stock shuffle)."""
    texts = {}
    for task in load_tasks(bundle_dir):
        meta = task_meta_of(task)
        data, full_length = load_task_data(bundle_dir, meta, cap)
        if cap is not None and cap > 0 and full_length != len(data):
            raise ValueError("text population must be the FULL task population")
        texts[meta["label"]] = {
            i: normalize_text(question_text(meta["task_type"], item))
            for i, item in enumerate(data)
        }
    return texts


# -----------------------------------------------------------------------------
# Embedding inputs: supplied matrix (by question ID) or HF model (lazy)
# -----------------------------------------------------------------------------

def validate_embeddings(embeddings, texts=None):
    """Validate the embedding matrix: {label: {idx: vector}} with non-empty,
    finite, consistently-dimensioned vectors; when texts are given, the ID
    sets must match exactly (alignment by question ID)."""
    if not isinstance(embeddings, dict) or not embeddings:
        raise ValueError("embedding matrix must be a non-empty {label: {idx: vector}} dict")
    for label, d in embeddings.items():
        if not isinstance(d, dict) or not d:
            raise ValueError(f"task {label!r}: empty embedding dict")
        dim = None
        for idx, vec in d.items():
            if not isinstance(vec, (list, tuple)) or not vec:
                raise ValueError(f"task {label!r} idx {idx}: empty vector")
            if dim is None:
                dim = len(vec)
            elif len(vec) != dim:
                raise ValueError(f"task {label!r} idx {idx}: dim {len(vec)} != {dim}")
            for x in vec:
                if not isinstance(x, (int, float)) or not math.isfinite(x):
                    raise ValueError(f"task {label!r} idx {idx}: non-finite/non-numeric value")
        if texts is not None and set(d) != set(texts.get(label, {})):
            raise ValueError(f"task {label!r}: embedding IDs not aligned by question ID "
                             f"with the full population ({len(d)} vectors vs "
                             f"{len(texts.get(label, {}))} texts)")
    if texts is not None and set(embeddings) != set(texts):
        raise ValueError(f"embedding tasks {sorted(embeddings)} != text tasks {sorted(texts)}")
    return embeddings


def load_embeddings_json(path):
    """Supplied embedding matrix -> {label: {idx: [floats]}}.
    Accepts {"<label>::<idx>": [floats]} or {"<label>": {"<idx>": [floats]}}."""
    from core_eval.stratified import parse_question_id
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out = {}
    for key, vec in raw.items():
        if isinstance(vec, dict):
            label, idxs = key, vec
        else:
            label, idx = parse_question_id(key)
            idxs = {idx: vec}
        out.setdefault(label, {})
        for k, v in idxs.items():
            out[label][int(k)] = [float(x) for x in v]
    return out


def resolve_model_revision(model, revision=None):
    """Resolve the immutable HF revision BEFORE any tokenizer/model load."""
    if revision:
        return revision
    from huggingface_hub import HfApi
    return HfApi().model_info(model).sha


def embed_with_hf(texts, model=DEFAULT_EMBEDDING_MODEL, revision=None, batch_size=64):
    """Lazy HF embedder (optional `transformers` bench extra — never a
    runtime dependency). The immutable revision is resolved FIRST, then the
    tokenizer/model are loaded at exactly that revision. Mean pooling over
    the attention mask, L2-normalized, truncation at the tokenizer's
    model_max_length. Returns (embeddings, resolved_revision, embed_meta)."""
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as e:
        raise RuntimeError(
            "HF embedding requires the optional `transformers` bench extra "
            f"({e}); alternatively pass --embeddings with a supplied matrix "
            "aligned by question ID") from e
    resolved = resolve_model_revision(model, revision)
    tok = AutoTokenizer.from_pretrained(model, revision=resolved)
    mdl = AutoModel.from_pretrained(model, revision=resolved).eval()
    max_len = int(getattr(tok, "model_max_length", 0)) or None
    flat = sorted((label, idx, text) for label, d in texts.items()
                  for idx, text in d.items())
    embs = {label: {} for label in texts}
    with torch.no_grad():
        for start in range(0, len(flat), batch_size):
            chunk = flat[start:start + batch_size]
            enc = tok([t for _, _, t in chunk], padding=True, truncation=True,
                      max_length=max_len, return_tensors="pt")
            hidden = mdl(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
            pooled = torch.nn.functional.normalize(pooled, dim=1)
            for (label, idx, _), vec in zip(chunk, pooled):
                embs[label][idx] = [float(x) for x in vec.tolist()]
    embed_meta = {"pooling": "mean over attention mask", "normalization": "l2",
                  "truncation": f"truncation=True, max_length={max_len}"}
    return embs, resolved, embed_meta


# -----------------------------------------------------------------------------
# Clustering + nested ranks (offline)
# -----------------------------------------------------------------------------

def _stable_seed(seed, *parts):
    h = hashlib.sha256(":".join([str(seed), *map(str, parts)]).encode("utf-8"))
    return int.from_bytes(h.digest()[:8], "big")


def cluster_embeddings(vectors, num_strata=DEFAULT_NUM_STRATA, seed=STRATIFIED_SEED,
                       max_iters=100):
    """Seeded k-means (k-means++ init, cosine on L2-normalized rows, Lloyd
    iterations, torch CPU, fully deterministic). Empty clusters are ALLOWED:
    the returned labels are relabeled by first occurrence, so a task may end
    up with fewer than min(num_strata, n) nonempty strata — that is
    supported explicitly."""
    n = len(vectors)
    if n == 0:
        return []
    dim = len(vectors[0])
    if dim == 0 or any(len(v) != dim for v in vectors):
        raise ValueError("embedding vectors must be non-empty and same-dimensioned")
    k = max(1, min(int(num_strata), n))
    X = torch.tensor(vectors, dtype=torch.float64)
    X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    g = torch.Generator().manual_seed(_stable_seed(seed, "kmeans", n, k, dim))
    centers = [int(torch.randint(n, (1,), generator=g))]
    while len(centers) < k:
        d = (1.0 - (X @ X[centers].T).max(dim=1).values).clamp_min(0.0)
        if float(d.sum()) <= 0.0:
            idx = int(torch.randint(n, (1,), generator=g))
        else:
            idx = int(torch.multinomial(d / d.sum(), 1, generator=g))
        centers.append(idx)
    C = X[centers].clone()
    labels = None
    for _ in range(max_iters):
        new_labels = (X @ C.T).argmax(dim=1)
        if labels is not None and bool(torch.equal(new_labels, labels)):
            break
        labels = new_labels
        for c in range(k):
            mask = labels == c
            if bool(mask.any()):
                C[c] = X[mask].mean(dim=0)
        C = C / C.norm(dim=1, keepdim=True).clamp_min(1e-12)
    remap, out = {}, []
    for v in labels.tolist():
        if v not in remap:
            remap[v] = len(remap)
        out.append(remap[v])
    return out


def assign_ranks(labels, seed=STRATIFIED_SEED, task_label=""):
    """One nested sampling rank per item (rank 0 = first sampled): seeded
    within-stratum shuffle, then proportional interleave by exact rational
    key j / N_s (tie-break stratum, j). Deterministic permutation; prefixes
    are nested; first len(strata) ranks hold one item per stratum."""
    n = len(labels)
    strata = {}
    for i, s in enumerate(labels):
        strata.setdefault(s, []).append(i)
    rng = random.Random(_stable_seed(seed, "shuffle", task_label))
    keyed = []
    for s in sorted(strata):
        members = list(strata[s])
        rng.shuffle(members)
        n_s = len(members)
        for j, idx in enumerate(members):
            keyed.append((Fraction(j, n_s), s, j, idx))
    keyed.sort(key=lambda t: (t[0], t[1], t[2]))
    ranks = [0] * n
    for r, (_, _, _, idx) in enumerate(keyed):
        ranks[idx] = r
    return ranks


def content_sha256(texts):
    flat = {question_id(l, i): t for l, d in texts.items() for i, t in d.items()}
    return hashlib.sha256(json.dumps(flat, sort_keys=True,
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def build_ranks(embeddings, texts, *, num_strata=DEFAULT_NUM_STRATA, seed=STRATIFIED_SEED,
                provenance=None):
    """Build the rank sidecar document from a validated embedding matrix and
    the normalized texts (both keyed by label/question_idx)."""
    validate_embeddings(embeddings, texts)
    tasks = {}
    for label in sorted(embeddings):
        idxs = sorted(embeddings[label])
        vecs = [list(map(float, embeddings[label][i])) for i in idxs]
        labels = cluster_embeddings(vecs, num_strata=num_strata, seed=seed)
        ranks = assign_ranks(labels, seed=seed, task_label=label)
        sizes = {}
        for s in labels:
            sizes[s] = sizes.get(s, 0) + 1
        entries = sorted(
            ({"id": question_id(label, idxs[i]), "rank": int(ranks[i]),
              "stratum": int(labels[i])} for i in range(len(idxs))),
            key=lambda e: e["rank"])
        tasks[label] = {"population": len(idxs),
                        "strata": {str(s): sizes[s] for s in sorted(sizes)},
                        "entries": entries}
    prov = dict(provenance or {})
    prov.setdefault("num_strata", num_strata)
    prov.setdefault("seed", seed)
    prov.setdefault("text_preprocessing", TEXT_PREPROCESSING)
    prov.setdefault("text_fields", TEXT_FIELDS)
    prov.setdefault("clustering", {"algorithm": "kmeans", "init": "kmeans++",
                                   "distance": "cosine", "normalization": "l2",
                                   "max_iters": 100, "framework": "torch-cpu",
                                   "empty_clusters": "allowed; fewer nonempty strata "
                                                     "relabeled by first occurrence"})
    prov["content_sha256"] = content_sha256(texts)
    prov["content_kind"] = "embedded_texts"
    return {"schema": RANKS_SCHEMA, "provenance": prov, "tasks": tasks}


def save_ranks(path, doc):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + f".tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
    os.replace(tmp, path)
    return sha256_file(path)


# -----------------------------------------------------------------------------
# Generation against an EXISTING rendered dataset (no re-rendering)
# -----------------------------------------------------------------------------

def generate_ranks(bundle_dir, dataset_dir, name="default", config="full",
                   embeddings_path=None, embedding_model=None, embedding_revision=None,
                   num_strata=DEFAULT_NUM_STRATA, seed=STRATIFIED_SEED, ranks_dir=None):
    """Generate one rank sidecar for the existing rendered dataset at
    dataset_dir (its manifest is read for provenance + validation; rendered
    prompts are NOT rebuilt). Returns (path, sha256, doc)."""
    manifest = load_manifest(dataset_dir)
    if config not in manifest["configs"]:
        raise ValueError(f"dataset config {config!r} not in manifest of {dataset_dir} "
                         f"({sorted(manifest['configs'])})")
    if manifest["configs"][config]["cap"] != -1:
        raise ValueError(f"stratified ranks must be built on a FULL config; {config!r} "
                         f"has cap={manifest['configs'][config]['cap']}")
    texts = task_texts_from_bundle(bundle_dir, cap=-1)
    if sum(len(d) for d in texts.values()) != manifest["configs"][config]["num_rows"]:
        raise ValueError("bundle full population does not match the dataset full config "
                         "row count — wrong bundle for this dataset?")
    embed_meta = None
    if embeddings_path:
        embeddings = validate_embeddings(load_embeddings_json(embeddings_path), texts)
        model = "supplied-embedding-matrix"
        model_revision = sha256_file(embeddings_path)
        source = f"embeddings file {os.path.basename(embeddings_path)} (sha256 above)"
    else:
        model = embedding_model or DEFAULT_EMBEDDING_MODEL
        embeddings, model_revision, embed_meta = embed_with_hf(
            texts, model=model, revision=embedding_revision)
        embeddings = validate_embeddings(embeddings, texts)
        source = "hf mean-pooled embeddings"
    provenance = {
        "model": model,
        "model_revision": model_revision,
        "embedding_source": source,
        "num_strata": num_strata,
        "seed": seed,
        "bundle_sha256": bundle_sha256(bundle_dir),
        "eval_bundle_zip_sha256": manifest.get("eval_bundle_zip_sha256"),
        "dataset_config": config,
        "dataset_revision": manifest["revision"],
        "dataset_config_revision": manifest["configs"][config]["revision"],
        "sampling": "without replacement; nested ranks; cap n = first min(n,N_t) ranks",
    }
    if embed_meta:
        provenance["embedding"] = embed_meta
    doc = build_ranks(embeddings, texts, num_strata=num_strata, seed=seed,
                      provenance=provenance)
    path = os.path.join(ranks_dir or os.path.join(dataset_dir, "ranks"), f"{name}.json")
    sha = save_ranks(path, doc)
    return path, sha, doc


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", required=True, help="raw eval bundle dir (question texts)")
    p.add_argument("--dataset-dir", required=True,
                   help="EXISTING rendered dataset dir (manifest.json read; not rebuilt)")
    p.add_argument("--name", default="default", help="rank set name -> <dataset-dir>/ranks/<name>.json")
    p.add_argument("--config", default="full", help="dataset config to rank (must be cap=-1)")
    p.add_argument("--ranks-dir", default=None, help="override sidecar output dir")
    p.add_argument("--embeddings", default=None,
                   help="JSON embedding matrix aligned by question ID "
                        "({'label::idx': [floats]} or {label: {idx: [floats]}}); "
                        "no encoder is loaded when set")
    p.add_argument("--embedding-model", default=None,
                   help=f"HF embedding model (default: {DEFAULT_EMBEDDING_MODEL}); "
                        "requires the optional transformers bench extra")
    p.add_argument("--embedding-revision", default=None,
                   help="pin an immutable HF revision (default: resolve the model's "
                        "current revision BEFORE loading, then load exactly that)")
    p.add_argument("--num-strata", type=int, default=DEFAULT_NUM_STRATA)
    p.add_argument("--seed", type=int, default=STRATIFIED_SEED)
    args = p.parse_args()
    path, sha, doc = generate_ranks(
        args.bundle, args.dataset_dir, name=args.name, config=args.config,
        embeddings_path=args.embeddings, embedding_model=args.embedding_model,
        embedding_revision=args.embedding_revision, num_strata=args.num_strata,
        seed=args.seed, ranks_dir=args.ranks_dir)
    n_q = sum(t["population"] for t in doc["tasks"].values())
    print(f"ranks {args.name}: {path} (sha256 {sha[:16]}..., {len(doc['tasks'])} tasks, "
          f"{n_q} questions, model={doc['provenance']['model']}"
          f"@{str(doc['provenance']['model_revision'])[:12]})")


if __name__ == "__main__":
    main()
