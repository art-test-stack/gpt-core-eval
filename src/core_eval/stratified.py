"""Embedding-based stratified CORE sampling (opt-in protocol; stock CORE unchanged).

Protocol (per task t, over the FULL task population N_t, reusing the full
rendered dataset — no re-rendering per cap):

  1. Embed the question/context text of every question (NO gold-answer
     leakage: choices, continuation, gold and few-shot demos are excluded),
     with a pinned embedding model (default: sentence-transformers/
     all-MiniLM-L12-v2, loaded lazily only at rank-generation time).
  2. Cluster the L2-normalized embeddings into K semantic strata
     (K=8 default) with seeded k-means (k-means++ init, cosine distance).
  3. Shuffle within each stratum with a seeded RNG, then proportionally
     interleave strata into ONE nested sampling rank per question
     (sort key = within-stratum position j / stratum size N_s, exact
     rationals, deterministic tie-break). A cap n selects the first
     min(n, N_t) ranks. The first K ranks contain one item per stratum,
     so every stratum (incl. small ones) is covered whenever n >= K.

Ranks are generated ONCE in the dataset workflow (dataset/ranks.py, hooked
into dataset/build.py --ranks) and stored as one JSON sidecar keyed by
stable question IDs ("<task_label>::<question_idx>"):

  {"schema": "core-eval-stratified-ranks/1",
   "provenance": {model, model_revision, text_preprocessing, clustering,
                  seed, content_sha256, bundle_sha256, dataset_config,
                  dataset_revision},
   "tasks": {label: {"population": N_t, "strata": {"s": N_s},
                     "entries": [{"id", "rank", "stratum"}, ...]}}}

Alternative ranks (another embedding model, or a supplied embedding matrix
aligned by question ID) never require re-rendering or retokenizing text.

Runtime selection/aggregation is minimal and lives here:
  - RankIndex.select / select_rows: cap -> subset of full-config rows
    (stable IDs and original option order preserved; rows are untouched).
  - estimate_task: stratum-mean accuracy weighted by FULL-POPULATION
    stratum proportions, per-stratum sample/population counts, and
    finite-population (SRSWOR) uncertainty when estimable. Caps too small
    for coverage are reported explicitly (accuracy=None, se=None) — no
    imputation, no invalid confidence claims.
  - aggregate_stratified: C_alpha = sum_t w_t c_t with
    c_t = (a_t - b_t)/(1 - b_t) (stock centering convention) and
    w_t = N_t^alpha / sum_j N_j^alpha over FULL populations (never sampled
    counts). alpha=0 (default) is equal-task CORE aggregation and matches
    stock full CORE at full coverage; alpha=1 is population-weighted.
    Changing alpha requires no new inference.
"""

import hashlib
import json
import math
import os
import random
from fractions import Fraction

import torch

from .data import sha256_bytes, sha256_file
from .strategies import centered_result  # stock centering convention

RANKS_SCHEMA = "core-eval-stratified-ranks/1"

# Pinned defaults (agreed with the reviewer): embedding model + clustering.
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L12-v2"
DEFAULT_NUM_STRATA = 8
STRATIFIED_SEED = 424242  # pinned seed for shuffle/clustering (distinct from stock seeds)
TEXT_PREPROCESSING = "lowercase; collapse all whitespace runs to single spaces; strip"


# -----------------------------------------------------------------------------
# Stable IDs and leakage-free question text
# -----------------------------------------------------------------------------

def question_id(task_label, question_idx):
    """Stable question ID used as the sidecar key."""
    return f"{task_label}::{int(question_idx)}"


def parse_question_id(qid):
    label, _, idx = qid.rpartition("::")
    if not label:
        raise ValueError(f"bad question id {qid!r}")
    return label, int(idx)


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
    """Pinned preprocessing for embedding text (see TEXT_PREPROCESSING)."""
    return " ".join(text.split()).lower()


def content_sha256(texts_by_id):
    """Content hash over the exact embedded texts, keyed by stable ID."""
    return sha256_bytes(json.dumps(texts_by_id, sort_keys=True,
                                    ensure_ascii=False).encode("utf-8"))


def embeddings_sha256(embeddings):
    """Content hash over a supplied embedding matrix keyed by stable ID."""
    return sha256_bytes(json.dumps(embeddings, sort_keys=True).encode("utf-8"))


def _stable_seed(seed, *parts):
    h = hashlib.sha256(":".join([str(seed), *map(str, parts)]).encode("utf-8"))
    return int.from_bytes(h.digest()[:8], "big")


# -----------------------------------------------------------------------------
# Clustering: seeded k-means (k-means++) on L2-normalized embeddings, cosine
# -----------------------------------------------------------------------------

def cluster_embeddings(vectors, num_strata=DEFAULT_NUM_STRATA, seed=STRATIFIED_SEED,
                       max_iters=100):
    """Cluster embeddings into k = min(num_strata, n) strata.

    L2-normalize rows, k-means++ init and Lloyd iterations with a seeded
    torch.Generator (fully deterministic), cosine similarity assignment,
    empty clusters re-seeded at the farthest point. Returns labels relabeled
    by first occurrence (stable stratum IDs 0..k-1 in data order).
    """
    n = len(vectors)
    if n == 0:
        return []
    k = max(1, min(num_strata, n))
    X = torch.tensor(vectors, dtype=torch.float64)
    X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    g = torch.Generator().manual_seed(_stable_seed(seed, "kmeans", n, k))
    # k-means++ init
    centers = [int(torch.randint(n, (1,), generator=g))]
    while len(centers) < k:
        sim = (X @ X[centers].T).max(dim=1).values  # best cosine sim per point
        d = (1.0 - sim).clamp_min(0.0)               # min cosine distance
        if float(d.sum()) <= 0.0:
            idx = int(torch.randint(n, (1,), generator=g))
        else:
            idx = int(torch.multinomial(d / d.sum(), 1, generator=g))
        centers.append(idx)
    C = X[centers].clone()
    labels = None
    for _ in range(max_iters):
        sim = X @ C.T
        new_labels = sim.argmax(dim=1)
        # empty cluster -> farthest point from its best center
        for c in range(k):
            if int((new_labels == c).sum()) == 0:
                new_labels[int((1.0 - sim.max(dim=1).values).argmax())] = c
        if labels is not None and bool(torch.equal(new_labels, labels)):
            break
        labels = new_labels
        for c in range(k):
            mask = labels == c
            if bool(mask.any()):
                C[c] = X[mask].mean(dim=0)
        C = C / C.norm(dim=1, keepdim=True).clamp_min(1e-12)
    # relabel by first occurrence for stable stratum IDs
    remap, out = {}, []
    for v in labels.tolist():
        if v not in remap:
            remap[v] = len(remap)
        out.append(remap[v])
    return out


# -----------------------------------------------------------------------------
# Nested proportional rank assignment
# -----------------------------------------------------------------------------

def assign_ranks(labels, seed=STRATIFIED_SEED, task_label=""):
    """One nested sampling rank per item (rank 0 = first sampled).

    Within each stratum, shuffle with a seeded RNG; then interleave strata
    proportionally by sorting on the exact rational key j / N_s (j = shuffled
    within-stratum position, N_s = stratum size), tie-broken by (stratum, j).
    Properties: deterministic; a permutation of range(n); nested (first m
    ranks = prefix for every m); proportional (first n ranks hold ~
    n * N_s / N items of stratum s); the first len(strata) ranks hold one
    item per stratum, so small strata are covered whenever cap >= K.
    """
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


# -----------------------------------------------------------------------------
# Rank document build / save / load
# -----------------------------------------------------------------------------

def build_ranks(embeddings, texts=None, *, num_strata=DEFAULT_NUM_STRATA,
                seed=STRATIFIED_SEED, provenance=None):
    """Build the rank sidecar document.

    embeddings: {task_label: {question_idx: vector}} — the ONLY required
        input when regenerating ranks from a supplied embedding matrix
        (aligned by stable question ID; no re-rendering/retokenization).
    texts: optional {task_label: {question_idx: normalized text}}; when
        given, the provenance content hash covers the embedded texts,
        otherwise it covers the embedding matrix itself.
    provenance: dict merged into the document (model/revision, clustering
        params, seed, source revisions, ...).
    """
    tasks = {}
    for label in sorted(embeddings):
        idxs = sorted(embeddings[label])
        if any(i not in embeddings[label] for i in idxs):
            raise ValueError(f"embedding matrix missing indices for task {label!r}")
        vecs = [list(map(float, embeddings[label][i])) for i in idxs]
        labels = cluster_embeddings(vecs, num_strata=num_strata, seed=seed)
        ranks = assign_ranks(labels, seed=seed, task_label=label)
        strata_sizes = {}
        for s in labels:
            strata_sizes[s] = strata_sizes.get(s, 0) + 1
        entries = sorted(
            ({"id": question_id(label, idxs[i]), "rank": int(ranks[i]), "stratum": int(labels[i])}
             for i in range(len(idxs))),
            key=lambda e: e["rank"])
        tasks[label] = {
            "population": len(idxs),
            "strata": {str(s): strata_sizes[s] for s in sorted(strata_sizes)},
            "entries": entries,
        }
    prov = dict(provenance or {})
    prov.setdefault("num_strata", num_strata)
    prov.setdefault("seed", seed)
    prov.setdefault("clustering", {"algorithm": "kmeans", "init": "kmeans++",
                                   "distance": "cosine", "max_iters": 100,
                                   "normalization": "l2", "framework": "torch-cpu"})
    prov.setdefault("text_preprocessing", TEXT_PREPROCESSING)
    if texts is not None:
        flat = {question_id(l, i): t for l, d in texts.items() for i, t in d.items()}
        prov["content_sha256"] = content_sha256(flat)
        prov["content_kind"] = "embedded_texts"
    else:
        flat = {question_id(l, i): list(map(float, v))
                for l, d in embeddings.items() for i, v in d.items()}
        prov["content_sha256"] = sha256_bytes(json.dumps(flat, sort_keys=True).encode())
        prov["content_kind"] = "embedding_matrix"
    return {"schema": RANKS_SCHEMA, "provenance": prov, "tasks": tasks}


def save_ranks(path, doc):
    """Atomic JSON write (tmp + os.replace)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + f".tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
    os.replace(tmp, path)
    return sha256_file(path)


def load_ranks(path):
    """Load and schema-check a rank sidecar."""
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("schema") != RANKS_SCHEMA:
        raise ValueError(f"unsupported ranks schema {doc.get('schema')!r} in {path}")
    if "provenance" not in doc or "tasks" not in doc:
        raise ValueError(f"malformed rank sidecar {path}")
    return doc


class RankIndex:
    """Read-only view over a rank sidecar document."""

    def __init__(self, doc):
        self.doc = doc
        self.tasks = doc["tasks"]
        self.provenance = doc["provenance"]
        self._entries = {l: {parse_question_id(e["id"])[1]: e for e in t["entries"]}
                         for l, t in self.tasks.items()}

    @classmethod
    def from_file(cls, path):
        return cls(load_ranks(path))

    def labels(self):
        return sorted(self.tasks)

    def population(self, label):
        return int(self.tasks[label]["population"])

    def strata_sizes(self, label):
        return {int(s): int(n) for s, n in self.tasks[label]["strata"].items()}

    def select(self, label, cap):
        """First min(cap, N_t) ranks as [(question_idx, rank), ...] in rank
        order. cap None or <= 0 means full coverage."""
        n = self.population(label)
        eff = n if (cap is None or cap <= 0) else min(int(cap), n)
        entries = self._entries[label]
        sel = [(idx, e["rank"]) for idx, e in entries.items() if e["rank"] < eff]
        sel.sort(key=lambda t: t[1])
        return sel

    def stratum_of(self, label, idx):
        return int(self._entries[label][idx]["stratum"])


def select_rows(rows, index, task_label, cap):
    """Runtime cap selection over full-config dataset rows.

    Returns the selected row dicts in rank order; rows are returned
    untouched, so stable question IDs and the original option order are
    preserved. Sampling is without replacement by construction (ranks
    are a permutation)."""
    by_idx = {}
    for r in rows:
        by_idx.setdefault(int(r["question_idx"]), r)
    out = []
    for idx, _rank in index.select(task_label, cap):
        if idx not in by_idx:
            raise ValueError(f"rank sidecar selects question_idx {idx} of {task_label!r} "
                             "but the dataset rows do not contain it (config mismatch?)")
        out.append(by_idx[idx])
    return out


# -----------------------------------------------------------------------------
# Stratified estimation and aggregation
# -----------------------------------------------------------------------------

def estimate_task(correct_by_id, label, index, cap):
    """Stratified accuracy estimate for one task from per-question outcomes.

    correct_by_id: {question_idx: 0/1 (or float)} for the SCORED questions.
    The estimate is the stratum mean weighted by FULL-POPULATION stratum
    proportions w_s = N_s / N_t (never sampled proportions):
        a_t = sum_s w_s * mean(correct in stratum s among sampled).

    Returns per-stratum sample/population counts and means, a coverage
    flag, and finite-population (SRSWOR) uncertainty when estimable:
        Var(a_t) = sum_s w_s^2 (1 - n_s/N_s) s_s^2 / n_s
    requiring full coverage and n_s >= 2 in every stratum; otherwise se is
    None with an explicit reason. Caps too small for coverage yield
    accuracy=None (no silent imputation of missing strata).
    """
    n = index.population(label)
    eff = n if (cap is None or cap <= 0) else min(int(cap), n)
    sizes = index.strata_sizes(label)
    sel = index.select(label, eff)
    per_stratum = {}
    for s, n_s_pop in sizes.items():
        per_stratum[s] = {"sampled": 0, "population": n_s_pop, "correct": 0.0}
    for idx, _rank in sel:
        s = index.stratum_of(label, idx)
        c = float(correct_by_id.get(idx, 0.0))
        per_stratum[s]["sampled"] += 1
        per_stratum[s]["correct"] += c
    coverage_complete = all(v["sampled"] > 0 for v in per_stratum.values())
    accuracy = None
    variance = None
    se = None
    reason = None
    if coverage_complete:
        accuracy = 0.0
        for s, v in per_stratum.items():
            w_s = v["population"] / n
            mean_s = v["correct"] / v["sampled"]
            v["mean"] = mean_s
            accuracy += w_s * mean_s
        if all(v["sampled"] >= 2 for v in per_stratum.values()):
            var = 0.0
            for s, v in per_stratum.items():
                w_s = v["population"] / n
                n_s, n_sp = v["sampled"], v["population"]
                mean_s = v["mean"]
                ss = sum((float(correct_by_id[idx]) - mean_s) ** 2
                         for idx, _ in sel if index.stratum_of(label, idx) == s) / (n_s - 1)
                var += w_s * w_s * (1.0 - n_s / n_sp) * ss / n_s
            variance = var
            se = math.sqrt(var)
        else:
            reason = "some stratum has n_s < 2: sampling variance not estimable"
    else:
        missing = sorted(s for s, v in per_stratum.items() if v["sampled"] == 0)
        reason = f"cap {eff} < number of strata {len(sizes)}: strata {missing} unsampled"
    for v in per_stratum.values():
        if v["sampled"]:
            v.setdefault("mean", v["correct"] / v["sampled"])
        else:
            v["mean"] = None
    n_sel = len(sel)
    sampled_mean = (sum(float(correct_by_id.get(idx, 0.0)) for idx, _ in sel) / n_sel
                    if n_sel else None)
    return {
        "task": label,
        "cap_effective": eff,
        "population": n,
        "num_sampled": n_sel,
        "accuracy": accuracy,            # stratum-weighted; None if coverage incomplete
        "sampled_mean": sampled_mean,    # informational only (NOT the estimate)
        "coverage_complete": coverage_complete,
        "strata": {str(s): v for s, v in sorted(per_stratum.items())},
        "uncertainty": {"se": se, "variance": variance, "estimable": se is not None,
                        "reason": reason,
                        "kind": "finite-population SRSWOR per stratum"},
    }


def aggregate_stratified(estimates, populations, baselines, alpha=0.0):
    """C_alpha = sum_t w_t c_t over tasks.

    estimates: {label: estimate_task(...) result}; populations: {label: N_t}
        FULL task populations (never sampled counts); baselines: {label: b_t}
        original random baselines. c_t = centered_result(a_t, b_t) (stock
        convention); w_t = N_t^alpha / sum_j N_j^alpha. alpha=0 (default) is
        equal-task CORE aggregation (matches stock full CORE at full
        coverage); alpha=1 is population-weighted centered CORE. Calling
        again with a different alpha reuses the same estimates — no new
        inference.
    """
    labels = sorted(estimates)
    weights_raw = {l: float(populations[l]) ** float(alpha) for l in labels}
    w_sum = sum(weights_raw.values())
    weights = {l: (weights_raw[l] / w_sum if w_sum > 0 else 0.0) for l in labels}
    all_results = {}
    complete = True
    c_alpha = None
    acc_mean = None
    accs = []
    for l in labels:
        est = estimates[l]
        b = float(baselines[l])
        a = est["accuracy"]
        c = centered_result(a, b) if a is not None else None
        if c is None:
            complete = False
        else:
            accs.append(a)
        all_results[l] = {**est, "random_baseline": b, "centered_result": c,
                          "weight": weights[l], "population": int(populations[l])}
    if complete:
        c_alpha = sum(weights[l] * all_results[l]["centered_result"] for l in labels)
        acc_mean = sum(accs) / len(accs)
    if alpha == 0:
        weighting = "equal-task (alpha=0)"
    elif alpha == 1:
        weighting = "population-weighted (alpha=1)"
    else:
        weighting = f"N_t^{alpha} weights"
    return {
        "core/accuracy": acc_mean,
        "core/core": c_alpha,  # C_alpha; None when any task lacks coverage
        "core/alpha": alpha,
        "core/weighting": weighting,
        "core/sampling_protocol": "stratified",
        "core/coverage_complete": complete,
        "core/weights": weights,
        "all_core_results": all_results,
    }
