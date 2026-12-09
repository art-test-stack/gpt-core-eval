"""Runtime side of the opt-in embedding-based stratified CORE protocol.

Stock CORE is unchanged; this module is only used when CoreEvaluator is run
with sampling="stratified". It provides validated rank-sidecar loading,
nested rank selection, and stratified estimation/aggregation. All offline
work (text extraction, embedding, clustering, rank generation) lives in
dataset/ranks.py — this module is pure runtime (no torch, no encoder).

Rank sidecar (one JSON per rank set, keyed by stable question IDs
"<task_label>::<question_idx>"):
  {"schema": "core-eval-stratified-ranks/1",
   "provenance": {"model", "model_revision", "seed", "num_strata",
                  "clustering", "text_preprocessing", "content_sha256",
                  "bundle_sha256", "dataset_config", "dataset_revision", ...},
   "tasks": {label: {"population": N_t, "strata": {"s": N_s},
                     "entries": [{"id", "rank", "stratum"}, ...]}}}

Protocol: per task, embeddings of the question/context text (no gold leakage)
are clustered into K strata; within strata a seeded shuffle plus a
proportional interleave (exact rational key j/N_s) yields ONE nested rank
per question. Cap n selects the first min(n, N_t) ranks; the first K ranks
hold one item per stratum, so small strata are covered whenever n >= K.

Estimation: a_t = sum_s (N_s/N_t) * stratum mean over sampled items
(full-population weights, never sampled proportions). c_t uses the stock
centering with the original random baseline b_t. C_alpha = sum_t w_t c_t with
w_t = N_t^alpha / sum_j N_j^alpha over FULL populations; alpha=0 (default)
matches stock full CORE at full coverage, alpha=1 is population-weighted,
and changing alpha needs no new inference. Uncertainty is the
finite-population (SRSWOR) variance per stratum — census strata
(n_s == N_s) contribute exactly zero — combined across tasks with the alpha
weights and the baseline-correction factor 1/(1-0.01 b_t)^2; it is None
whenever genuinely unestimable. Caps too small for coverage, or any missing
prediction for a selected question, invalidate the estimate explicitly
(accuracy=None) — nothing is silently imputed or counted as incorrect.
"""

import hashlib
import json
import math
import os

from .strategies import centered_result  # stock centering convention

RANKS_SCHEMA = "core-eval-stratified-ranks/1"


def question_id(task_label, question_idx):
    """Stable question ID used as the sidecar key."""
    return f"{task_label}::{int(question_idx)}"


def parse_question_id(qid):
    label, sep, idx = qid.rpartition("::")
    if not sep or not label:
        raise ValueError(f"bad question id {qid!r}")
    return label, int(idx)


def sha256_file(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# -----------------------------------------------------------------------------
# Validated sidecar loading
# -----------------------------------------------------------------------------

def _validate_task_doc(label, t):
    """Structural validation of one task entry: unique IDs, ranks a
    permutation of range(N), population/strata counts consistent."""
    if not isinstance(t, dict) or "population" not in t or "strata" not in t \
            or "entries" not in t:
        raise ValueError(f"malformed task entry for {label!r}")
    n = int(t["population"])
    entries = t["entries"]
    if len(entries) != n:
        raise ValueError(f"task {label!r}: population {n} != {len(entries)} entries")
    seen_ids, ranks = set(), []
    stratum_counts = {}
    for e in entries:
        try:
            e_label, idx = parse_question_id(e["id"])
        except (ValueError, KeyError) as ex:
            raise ValueError(f"task {label!r}: bad entry id {e.get('id')!r}") from ex
        if e_label != label:
            raise ValueError(f"task {label!r}: entry id {e['id']!r} has another label")
        if e["id"] in seen_ids:
            raise ValueError(f"task {label!r}: duplicate id {e['id']!r}")
        seen_ids.add(e["id"])
        r, s = int(e["rank"]), int(e["stratum"])
        ranks.append(r)
        stratum_counts[s] = stratum_counts.get(s, 0) + 1
    if sorted(ranks) != list(range(n)):
        raise ValueError(f"task {label!r}: ranks are not a permutation of range({n})")
    strata = {int(s): int(v) for s, v in t["strata"].items()}
    if sum(strata.values()) != n:
        raise ValueError(f"task {label!r}: strata sizes sum to {sum(strata.values())} != {n}")
    if strata != stratum_counts:
        raise ValueError(f"task {label!r}: strata sizes {strata} != entry counts {stratum_counts}")
    return n, strata


def load_ranks(path, expect_dataset=None, expect_config=None):
    """Load and validate a rank sidecar. With expect_dataset/expect_config
    (a rendered dataset dir + config name), the sidecar provenance is checked
    against the ACTUAL dataset manifest: dataset revision, bundle hash,
    config name, and that the config is a full (cap=-1) config."""
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("schema") != RANKS_SCHEMA:
        raise ValueError(f"unsupported ranks schema {doc.get('schema')!r} in {path}")
    prov = doc.get("provenance")
    if not isinstance(prov, dict):
        raise ValueError(f"rank sidecar {path} has no provenance")
    for key in ("model", "seed", "content_sha256", "bundle_sha256",
                "dataset_config", "dataset_revision"):
        if key not in prov:
            raise ValueError(f"rank sidecar {path} provenance missing {key!r}")
    if expect_dataset is not None:
        from .dataset import load_manifest
        manifest = load_manifest(expect_dataset)
        if prov["dataset_revision"] != manifest["revision"]:
            raise ValueError(f"rank sidecar {path} dataset_revision "
                             f"{prov['dataset_revision'][:12]}... != manifest "
                             f"{manifest['revision'][:12]}... of {expect_dataset}")
        if prov["bundle_sha256"] != manifest["bundle_sha256"]:
            raise ValueError(f"rank sidecar {path} bundle_sha256 does not match "
                             f"the dataset manifest of {expect_dataset}")
        if expect_config is not None:
            if prov["dataset_config"] != expect_config:
                raise ValueError(f"rank sidecar {path} was built for config "
                                 f"{prov['dataset_config']!r}, expected {expect_config!r}")
            if manifest["configs"].get(expect_config, {}).get("cap") != -1:
                raise ValueError(f"stratified ranks require a full (cap=-1) config; "
                                 f"{expect_config!r} has cap="
                                 f"{manifest['configs'].get(expect_config, {}).get('cap')}")
    index = RankIndex(doc)
    return index


class RankIndex:
    """Validated read-only view over a rank sidecar document."""

    def __init__(self, doc):
        self.doc = doc
        self.provenance = doc["provenance"]
        self.tasks = {}
        self._entries = {}
        for label, t in doc["tasks"].items():
            n, strata = _validate_task_doc(label, t)
            self.tasks[label] = {"population": n, "strata": strata}
            self._entries[label] = {parse_question_id(e["id"])[1]: e for e in t["entries"]}

    def labels(self):
        return sorted(self.tasks)

    def population(self, label):
        return self.tasks[label]["population"]

    def strata_sizes(self, label):
        return dict(self.tasks[label]["strata"])

    def select(self, label, cap):
        """First min(cap, N_t) ranks as [(question_idx, rank), ...] in rank
        order. cap None or <= 0 means full coverage."""
        n = self.population(label)
        eff = n if (cap is None or cap <= 0) else min(int(cap), n)
        sel = [(idx, int(e["rank"])) for idx, e in self._entries[label].items()
               if int(e["rank"]) < eff]
        sel.sort(key=lambda t: t[1])
        return sel

    def stratum_of(self, label, idx):
        return int(self._entries[label][idx]["stratum"])


def select_prepared(prepared, index, label, cap):
    """Select prepared examples by nested rank cap. Examples are returned
    untouched (stable idx, original option order)."""
    by_idx = {}
    for p in prepared:
        by_idx.setdefault(int(p.idx), p)
    out = []
    for idx, _rank in index.select(label, cap):
        if idx not in by_idx:
            raise ValueError(f"rank sidecar selects question_idx {idx} of {label!r} "
                             "but the prepared task does not contain it")
        out.append(by_idx[idx])
    return out


# -----------------------------------------------------------------------------
# Stratified estimation
# -----------------------------------------------------------------------------

def estimate_task(correct_by_id, label, index, cap):
    """Stratified accuracy estimate for one task.

    correct_by_id: {question_idx: 0/1} for SCORED questions. The scored IDs
    must exactly cover the selected IDs: any missing (skipped/unscored)
    selected question, or any unexpected scored ID, invalidates the estimate
    (accuracy=None) — nothing is silently counted as incorrect.
    """
    n = index.population(label)
    eff = n if (cap is None or cap <= 0) else min(int(cap), n)
    sel = index.select(label, eff)
    sel_ids = {idx for idx, _ in sel}
    scored_ids = set(correct_by_id)
    missing = sorted(sel_ids - scored_ids)
    unexpected = sorted(scored_ids - sel_ids)
    valid = not missing and not unexpected

    per_stratum = {}
    for s, n_pop in index.strata_sizes(label).items():
        per_stratum[s] = {"sampled": 0, "population": n_pop, "correct": 0.0}
    for idx in sel_ids:
        s = index.stratum_of(label, idx)
        per_stratum[s]["sampled"] += 1
        if idx in correct_by_id:  # missing predictions never fabricate a 0
            per_stratum[s]["correct"] += float(correct_by_id[idx])

    coverage_complete = all(v["sampled"] > 0 for v in per_stratum.values())
    accuracy = None
    variance = None
    se = None
    reason = None
    if not valid:
        reason = (f"scored IDs do not cover the selected IDs: {len(missing)} missing "
                  f"(e.g. {missing[:5]}), {len(unexpected)} unexpected "
                  f"(e.g. {unexpected[:5]})")
    elif not coverage_complete:
        unsampled = sorted(s for s, v in per_stratum.items() if v["sampled"] == 0)
        reason = f"cap {eff} < number of strata {len(per_stratum)}: strata {unsampled} unsampled"
    else:
        accuracy = 0.0
        for s, v in per_stratum.items():
            w_s = v["population"] / n
            v["mean"] = v["correct"] / v["sampled"]
            accuracy += w_s * v["mean"]
        # finite-population (SRSWOR) variance; census strata (n_s == N_s)
        # contribute exactly zero, so n_s == 1 is fine there
        estimable = all(v["sampled"] == v["population"] or v["sampled"] >= 2
                        for v in per_stratum.values())
        if estimable:
            var = 0.0
            for s, v in per_stratum.items():
                w_s = v["population"] / n
                n_s, n_pop = v["sampled"], v["population"]
                if n_s == n_pop:
                    continue  # census: zero sampling variance
                xs = [float(correct_by_id[idx]) for idx in sel_ids
                      if index.stratum_of(label, idx) == s]
                mean_s = sum(xs) / n_s
                s2 = sum((x - mean_s) ** 2 for x in xs) / (n_s - 1)
                var += w_s * w_s * (1.0 - n_s / n_pop) * s2 / n_s
            variance = var
            se = math.sqrt(var)
        else:
            reason = "some sampled stratum has 1 < n_s < N_s: variance not estimable"
    for v in per_stratum.values():
        v["mean"] = (v["correct"] / v["sampled"]) if v["sampled"] else None
    return {
        "task": label,
        "cap_effective": eff,
        "population": n,
        "num_sampled": len(sel_ids),
        "valid": valid,
        "missing_ids": missing,
        "accuracy": accuracy,  # stratum-weighted; None when invalid/incomplete
        "coverage_complete": coverage_complete,
        "strata": {str(s): v for s, v in sorted(per_stratum.items())},
        "uncertainty": {"se": se, "variance": variance, "estimable": se is not None,
                        "reason": reason,
                        "kind": "finite-population SRSWOR per stratum (census strata: 0)"},
    }


# -----------------------------------------------------------------------------
# Aggregation: C_alpha with full-population weights, uncertainty overlay
# -----------------------------------------------------------------------------

def aggregate_stratified(task_results, populations, baselines, alpha=0.0, base=None):
    """Overlay the stratified protocol onto the stock results dict `base`
    (from strategies.aggregate): all stock per-task diagnostics are preserved
    untouched; stratified fields are added alongside.

    C_alpha = sum_t w_t c_t, c_t = centered_result(a_t, b_t) (stock centering
    with the original baseline), w_t = N_t^alpha / sum_j N_j^alpha over FULL
    populations (never sampled counts). alpha=0 (default) is equal-task CORE
    and matches stock full CORE at full coverage; alpha=1 is
    population-weighted; changing alpha needs no new inference.

    Aggregate uncertainty: Var(C_alpha) = sum_t w_t^2 Var(a_t)/(1-0.01 b_t)^2
    (baseline correction of the centering); None when any task estimate or
    its variance is unavailable.
    """
    labels = sorted(task_results)
    w_raw = {l: float(populations[l]) ** float(alpha) for l in labels}
    w_sum = sum(w_raw.values())
    weights = {l: (w_raw[l] / w_sum if w_sum > 0 else 0.0) for l in labels}

    out = dict(base) if base is not None else {
        "core/accuracy": None, "core/core": None, "all_core_results": task_results,
        "core/step_time_ms": 0.0}
    all_results = out["all_core_results"]
    complete = True
    accs = []
    var_core = None
    se_core = None
    for l in labels:
        entry = all_results[l]
        est = entry.get("stratified")
        b = float(baselines[l])
        entry["weight"] = weights[l]
        if est is None or est["accuracy"] is None:
            complete = False
            entry["stratified_centered_result"] = None
            continue
        a = est["accuracy"]
        accs.append(a)
        c = centered_result(a, b)
        entry["stratified_centered_result"] = c
    if complete:
        c_alpha = sum(weights[l] * all_results[l]["stratified_centered_result"]
                      for l in labels)
        out["core/core"] = c_alpha
        out["core/accuracy_stratified"] = sum(accs) / len(accs)
        # combine task variances with alpha weights and baseline correction
        if all(all_results[l]["stratified"]["uncertainty"]["estimable"] for l in labels):
            var = 0.0
            for l in labels:
                est = all_results[l]["stratified"]
                b = float(baselines[l])
                var += weights[l] ** 2 * est["uncertainty"]["variance"] / (1.0 - 0.01 * b) ** 2
            var_core = var
            se_core = math.sqrt(var)
    else:
        out["core/core"] = None
        out["core/accuracy_stratified"] = None
    if alpha == 0:
        weighting = "equal-task (alpha=0)"
    elif alpha == 1:
        weighting = "population-weighted (alpha=1)"
    else:
        weighting = f"N_t^{alpha} weights"
    out["core/alpha"] = alpha
    out["core/weighting"] = weighting
    out["core/sampling_protocol"] = "stratified"
    out["core/coverage_complete"] = complete
    out["core/core_se"] = se_core
    out["core/core_variance"] = var_core
    out["core/weights"] = weights
    return out
