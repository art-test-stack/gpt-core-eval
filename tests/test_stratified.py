"""Tests for the opt-in embedding-based stratified CORE protocol.

Runtime: core_eval.stratified (validated rank loading, selection,
estimation, C_alpha aggregation). Offline generation: dataset/ranks.py.
Deterministic small fixtures only — no encoder is loaded. Run:
  python -m pytest tests/test_stratified.py
"""

import json
import os
import random
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)  # repo root (dataset/ranks.py)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

from core_eval import stratified as st
from core_eval.strategies import aggregate as stock_aggregate, centered_result
import dataset.ranks as ranks_mod


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------

def make_embeddings(n, centers, seed=0, dim=16, noise=0.01):
    rng = random.Random(seed)
    vecs = []
    for i in range(n):
        c = centers[i % len(centers)]
        vecs.append([c[j] + rng.uniform(-noise, noise) for j in range(dim)])
    return vecs


def ortho_centers(k, dim=16):
    centers = []
    for i in range(k):
        c = [0.0] * dim
        c[i % dim] = 1.0
        centers.append(c)
    return centers


def hash_embeddings(texts, dim=32, seed=7):
    import hashlib
    out = {}
    for label, d in texts.items():
        out[label] = {}
        for idx, text in d.items():
            h = hashlib.sha256(f"{seed}:{label}::{idx}:{text}".encode()).digest()
            rng = random.Random(int.from_bytes(h[:8], "big"))
            out[label][idx] = [rng.uniform(-1, 1) for _ in range(dim)]
    return out


def _fixture(n_big=600, n_small=40, k=8, seed=0):
    centers = ortho_centers(k)
    emb = {
        "big": {i: v for i, v in enumerate(make_embeddings(n_big, centers, seed=seed))},
        "small": {i: v for i, v in enumerate(make_embeddings(n_small, centers[:3], seed=seed + 1))},
    }
    texts = {l: {i: f"question {i} of {l}" for i in d} for l, d in emb.items()}
    return emb, texts


def _build_doc(emb, texts, k=8, seed=ranks_mod.STRATIFIED_SEED, prov=None):
    base_prov = {"model": "fixture", "seed": seed, "content_sha256": "0" * 64,
                 "bundle_sha256": "1" * 64, "dataset_config": "full",
                 "dataset_revision": "2" * 64}
    base_prov.update(prov or {})
    return ranks_mod.build_ranks(emb, texts, num_strata=k, seed=seed,
                                 provenance=base_prov)


def _scored(correct, idx, label, cap):
    """Restrict a full correct map to exactly the selected IDs (strict validation)."""
    sel = {i for i, _ in idx.select(label, cap)}
    return {i: correct[i] for i in sel}


def _index_from_labels(label, labels, seed=ranks_mod.STRATIFIED_SEED):
    """RankIndex with EXACTLY the given strata (bypasses clustering)."""
    ranks = ranks_mod.assign_ranks(labels, seed=seed, task_label=label)
    sizes = {}
    for s in labels:
        sizes[s] = sizes.get(s, 0) + 1
    entries = sorted(
        ({"id": st.question_id(label, i), "rank": ranks[i], "stratum": labels[i]}
         for i in range(len(labels))),
        key=lambda e: e["rank"])
    doc = {"schema": st.RANKS_SCHEMA,
           "provenance": {"model": "fixture", "seed": seed, "content_sha256": "0" * 64,
                          "bundle_sha256": "1" * 64, "dataset_config": "full",
                          "dataset_revision": "2" * 64},
           "tasks": {label: {"population": len(labels),
                             "strata": {str(k): v for k, v in sizes.items()},
                             "entries": entries}}}
    return st.RankIndex(doc)


# -----------------------------------------------------------------------------
# Leakage-free text
# -----------------------------------------------------------------------------

def test_question_text_excludes_gold_choices_continuation():
    mc = {"query": "What is 2+2?", "choices": ["SECRET3", "SECRET4"], "gold": 1}
    assert ranks_mod.question_text("multiple_choice", mc) == "What is 2+2?"
    schema = {"context_options": ["CTX_A", "CTX_B"], "continuation": "SECRET_CONT", "gold": 0}
    t = ranks_mod.question_text("schema", schema)
    assert "CTX_A" in t and "CTX_B" in t and "SECRET_CONT" not in t
    lm = {"context": "Once upon a time", "continuation": "SECRET_LM"}
    assert ranks_mod.question_text("language_modeling", lm) == "Once upon a time"
    assert ranks_mod.normalize_text("  Hello \n World\t Foo ") == "hello world foo"


# -----------------------------------------------------------------------------
# Clustering + ranks
# -----------------------------------------------------------------------------

def test_ranks_reproducible_and_permutation():
    emb, texts = _fixture()
    d1 = _build_doc(emb, texts)
    d2 = _build_doc(emb, texts)
    assert json.dumps(d1, sort_keys=True) == json.dumps(d2, sort_keys=True)
    for label, t in d1["tasks"].items():
        assert sorted(e["rank"] for e in t["entries"]) == list(range(t["population"]))
        assert sum(t["strata"].values()) == t["population"]


def test_alternate_embeddings_same_ids():
    emb, texts = _fixture()
    base = _build_doc(emb, texts)
    emb2 = {l: {i: list(reversed(v)) for i, v in d.items()} for l, d in emb.items()}
    alt = _build_doc(emb2, texts, prov={"model": "other-model"})
    r1 = {e["id"]: e["rank"] for e in base["tasks"]["big"]["entries"]}
    r3 = {e["id"]: e["rank"] for e in alt["tasks"]["big"]["entries"]}
    assert set(r3) == set(r1)  # stable IDs; no re-render needed


def test_nested_caps_16_128_500_full():
    emb, texts = _fixture()
    idx = st.RankIndex(_build_doc(emb, texts))
    n = idx.population("big")
    prev = set()
    for cap in (16, 128, 500, 600, -1):
        sel = {i for i, _ in idx.select("big", cap)}
        assert len(sel) == min(cap if cap > 0 else n, n)
        assert prev <= sel  # nesting
        prev = sel
    assert len(prev) == n


def test_proportional_interleave_and_small_stratum_coverage():
    labels = [0] * 10 + [1]
    ranks = ranks_mod.assign_ranks(labels, seed=ranks_mod.STRATIFIED_SEED, task_label="t")
    assert sorted(ranks) == list(range(11))
    first2 = sorted(range(11), key=lambda i: ranks[i])[:2]
    assert 10 in first2  # singleton stratum covered in the first K=2 ranks
    labels = [0] * 900 + [1] * 100
    ranks = ranks_mod.assign_ranks(labels, seed=1, task_label="t")
    order = sorted(range(1000), key=lambda i: ranks[i])
    for cap in (16, 128, 500):
        picked = set(order[:cap])
        n0 = sum(1 for i in picked if labels[i] == 0)
        assert abs(n0 - cap * 0.9) <= 2 and abs(cap - n0 - cap * 0.1) <= 2


def test_cluster_recovers_clusters_and_allows_fewer_nonempty():
    centers = ortho_centers(4)
    vecs = make_embeddings(200, centers, seed=3, noise=0.005)
    labels = ranks_mod.cluster_embeddings(vecs, num_strata=4, seed=ranks_mod.STRATIFIED_SEED)
    assert len(set(labels)) == 4
    # duplicate vectors -> a single nonempty stratum is explicitly supported
    dup = [[1.0, 0.0]] * 20
    labels = ranks_mod.cluster_embeddings(dup, num_strata=8, seed=1)
    assert labels == [0] * 20


def test_validate_embeddings_rejects_bad_inputs():
    texts = {"t": {0: "a", 1: "b"}}
    for bad in (
        {"t": {0: [1.0], 1: [1.0, 2.0]}},          # ragged dims
        {"t": {0: [1.0], 1: [float("nan")]}},        # non-finite
        {"t": {0: []}},                              # empty vector
        {"t": {0: [1.0]}},                           # missing idx vs texts
        {"u": {0: [1.0], 1: [2.0]}},                 # wrong task
        {},
    ):
        try:
            ranks_mod.validate_embeddings(bad, texts)
            raise AssertionError(f"expected ValueError for {bad}")
        except ValueError:
            pass
    ranks_mod.validate_embeddings({"t": {0: [1.0], 1: [2.0]}}, texts)  # ok


# -----------------------------------------------------------------------------
# Finding 1: estimate invalidates on missing predictions (no silent zeros)
# -----------------------------------------------------------------------------

def test_estimate_missing_prediction_invalidates():
    labels = [0] * 50 + [1] * 50
    idx = _index_from_labels("t", labels)
    sel = [i for i, _ in idx.select("t", 20)]
    correct = {i: 1.0 for i in sel[:-3]}  # 3 selected questions unscored
    est = st.estimate_task(correct, "t", idx, cap=20)
    assert not est["valid"] and est["accuracy"] is None
    assert est["missing_ids"] == sorted(sel[-3:])
    assert est["uncertainty"]["se"] is None
    # unexpected scored ID also invalidates
    est2 = st.estimate_task({**correct, 999: 1.0}, "t", idx, cap=20)
    assert not est2["valid"] and est2["accuracy"] is None


def test_estimate_population_weights_and_full_coverage_plain_mean():
    labels = [0] * 90 + [1] * 10
    idx = _index_from_labels("t", labels)
    correct = {i: (1.0 if i % 2 == 0 else 0.0) for i in range(90)}
    correct.update({i: 1.0 for i in range(90, 100)})
    est = st.estimate_task(correct, "t", idx, cap=100)
    assert est["valid"] and est["coverage_complete"]
    assert abs(est["accuracy"] - (0.9 * 0.5 + 0.1 * 1.0)) < 1e-12
    est16 = st.estimate_task(_scored(correct, idx, "t", 16), "t", idx, cap=16)
    manual = sum((v["population"] / 100) * v["mean"]
                 for v in est16["strata"].values() if v["mean"] is not None)
    assert abs(est16["accuracy"] - manual) < 1e-12
    # full coverage: stratified estimate == plain mean
    rng = random.Random(0)
    correct = {i: float(rng.random() < 0.7) for i in range(100)}
    est = st.estimate_task(correct, "t", idx, cap=-1)
    assert abs(est["accuracy"] - sum(correct.values()) / 100) < 1e-12


def test_cap_too_small_for_coverage_is_explicit():
    labels = [0] * 40 + [1] * 30 + [2] * 20 + [3] * 10
    idx = _index_from_labels("t", labels)
    est = st.estimate_task(_scored({i: 1.0 for i in range(100)}, idx, "t", 2), "t", idx, cap=2)
    assert not est["coverage_complete"] and est["accuracy"] is None
    assert est["uncertainty"]["se"] is None and "unsampled" in est["uncertainty"]["reason"]
    assert est["strata"]["2"]["sampled"] == 0 and est["strata"]["2"]["mean"] is None
    assert est["strata"]["3"]["population"] == 10


# -----------------------------------------------------------------------------
# Finding 6: census strata contribute zero variance; aggregate uncertainty
# -----------------------------------------------------------------------------

def test_census_strata_zero_variance_and_singleton_census():
    labels = [0] * 99 + [1]  # stratum 1 is a singleton
    idx = _index_from_labels("t", labels)
    correct = {i: float(i % 2) for i in range(100)}
    # cap=2 covers both strata; singleton stratum is a census -> variance estimable
    # cap=2: singleton stratum is a census (contributes 0), but stratum 0 has
    # n_s=1 < N_s=99 and is not a census -> variance NOT estimable
    est = st.estimate_task(_scored(correct, idx, "t", 2), "t", idx, cap=2)
    assert est["coverage_complete"] and not est["uncertainty"]["estimable"]
    # cap=10: stratum 0 has n_s >= 2, singleton still census -> estimable
    est = st.estimate_task(_scored(correct, idx, "t", 10), "t", idx, cap=10)
    assert est["uncertainty"]["estimable"]
    # full coverage: every stratum census -> variance exactly 0
    est_full = st.estimate_task(correct, "t", idx, cap=-1)
    assert est_full["uncertainty"]["variance"] == 0.0 and est_full["uncertainty"]["se"] == 0.0


def test_srswor_variance_formula():
    import math
    labels = [0] * 50 + [1] * 50
    idx = _index_from_labels("t", labels)
    rng = random.Random(5)
    correct = {i: float(rng.random() < 0.6) for i in range(100)}
    est = st.estimate_task(_scored(correct, idx, "t", 40), "t", idx, cap=40)
    assert est["uncertainty"]["estimable"]
    sel = {i for i, _ in idx.select("t", 40)}
    var = 0.0
    for s in (0, 1):
        v = est["strata"][str(s)]
        n_s, N_s, w_s = v["sampled"], v["population"], v["population"] / 100
        xs = [correct[i] for i in sel if idx.stratum_of("t", i) == s]
        s2 = sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / (len(xs) - 1)
        var += w_s ** 2 * (1 - n_s / N_s) * s2 / n_s
    assert abs(est["uncertainty"]["se"] - math.sqrt(var)) < 1e-12


def test_aggregate_uncertainty_combines_with_alpha_and_baseline():
    import math
    # two tasks, full coverage -> zero variance -> core_se exactly 0
    idx_b = _index_from_labels("b", [0] * 60 + [1] * 40)
    idx_s = _index_from_labels("s", [0] * 30 + [1] * 10)
    rng = random.Random(2)
    ests, pops, baselines = {}, {}, {"b": 25.0, "s": 50.0}
    for label, idx, n in (("b", idx_b, 100), ("s", idx_s, 40)):
        correct = {i: float(rng.random() < 0.6) for i in range(n)}
        ests[label] = st.estimate_task(correct, label, idx, cap=-1)
        pops[label] = n
    task_results = {l: {"accuracy": 0.5, "num_examples": pops[l], "random_baseline": baselines[l],
                        "centered_result": 0.0, "elapsed_time": 0.0, "stratified": ests[l]}
                    for l in ests}
    base = stock_aggregate(task_results)  # all_core_results keeps the stratified estimates
    out = st.aggregate_stratified(task_results, pops, baselines, alpha=0.0, base=base)
    assert out["core/core_se"] == 0.0  # full coverage census -> exactly zero
    # manual: alpha=0 equal weights, centered from estimates
    manual = sum(0.5 * centered_result(ests[l]["accuracy"], baselines[l]) for l in ests)
    assert abs(out["core/core"] - manual) < 1e-12
    # alpha=1 population weights + baseline-corrected variance combination
    ests2 = {}
    for label, idx, n in (("b", idx_b, 100), ("s", idx_s, 40)):
        correct = {i: float(rng.random() < 0.6) for i in range(n)}
        ests2[label] = st.estimate_task(_scored(correct, idx, label, 20), label, idx, cap=20)
    tr2 = {l: {**task_results[l], "stratified": ests2[l]} for l in ests2}
    out1 = st.aggregate_stratified(tr2, pops, baselines, alpha=1.0,
                                   base=stock_aggregate(tr2))
    assert abs(out1["core/weights"]["b"] - 100 / 140) < 1e-12
    var = 0.0
    for l in ("b", "s"):
        var += (pops[l] / 140) ** 2 * ests2[l]["uncertainty"]["variance"] / (1 - 0.01 * baselines[l]) ** 2
    assert abs(out1["core/core_se"] - math.sqrt(var)) < 1e-12
    # cap=1 < 2 strata of task s -> coverage incomplete -> estimate and aggregate
    # uncertainty explicitly unavailable
    tr2["s"]["stratified"] = st.estimate_task(_scored({i: 1.0 for i in range(40)}, idx_s, "s", 1),
                                               "s", idx_s, cap=1)
    out2 = st.aggregate_stratified(tr2, pops, baselines, alpha=1.0, base=None)
    assert tr2["s"]["stratified"]["accuracy"] is None
    assert out2["core/core"] is None and out2["core/core_se"] is None


# -----------------------------------------------------------------------------
# Finding 2: sidecar structural + provenance validation
# -----------------------------------------------------------------------------

def _mini_bundle(d, n_questions=24):
    bundle = os.path.join(d, "eval_bundle")
    os.makedirs(os.path.join(bundle, "eval_data", "mini"), exist_ok=True)
    with open(os.path.join(bundle, "core.yaml"), "w") as f:
        f.write("icl_tasks:\n-\n  label: mini_mc\n  dataset_uri: mini/mc.jsonl\n"
                "  num_fewshot: [0]\n  icl_task_type: multiple_choice\n"
                "  continuation_delimiter: \" \"\n")
    with open(os.path.join(bundle, "eval_meta_data.csv"), "w") as f:
        f.write("Eval Task,Random baseline\nmini_mc,25.0\n")
    with open(os.path.join(bundle, "eval_data", "mini", "mc.jsonl"), "w") as f:
        for i in range(n_questions):
            f.write(json.dumps({"query": f"Question {i} about topic {i % 4}?",
                                "choices": ["alpha", "beta"], "gold": i % 2}) + "\n")
    return bundle


def _mini_dataset(d, n_questions=24):
    from core_eval.dataset import build_hf_dataset
    bundle = _mini_bundle(d, n_questions)
    out = os.path.join(d, "core_eval_dataset")
    build_hf_dataset(bundle, out, configs={"full": -1}, write_parquet=False)
    return bundle, out


def _mini_ranks(d, bundle, out, name="default", num_strata=4, seed=ranks_mod.STRATIFIED_SEED):
    texts = ranks_mod.task_texts_from_bundle(bundle, cap=-1)
    emb = hash_embeddings(texts)
    emb_path = os.path.join(d, f"emb_{name}.json")
    with open(emb_path, "w") as f:
        json.dump({st.question_id(l, i): v for l, dd in emb.items() for i, v in dd.items()}, f)
    return ranks_mod.generate_ranks(bundle, out, name=name, config="full",
                                    embeddings_path=emb_path, num_strata=num_strata, seed=seed)


def test_sidecar_provenance_validated_against_dataset():
    with tempfile.TemporaryDirectory() as d:
        bundle, out = _mini_dataset(d)
        path, sha, doc = _mini_ranks(d, bundle, out)
        # valid load against the real dataset manifest
        idx = st.load_ranks(path, expect_dataset=out, expect_config="full")
        assert idx.population("mini_mc") == 24
        p = doc["provenance"]
        assert p["dataset_revision"] and p["bundle_sha256"] and p["content_sha256"]
        assert p["model"] == "supplied-embedding-matrix"
        # tampered provenance -> rejected
        for key, val in (("dataset_revision", "0" * 64), ("bundle_sha256", "0" * 64),
                         ("dataset_config", "cap16")):
            bad = json.loads(json.dumps(doc))
            bad["provenance"][key] = val
            bp = os.path.join(d, "bad.json")
            with open(bp, "w") as f:
                json.dump(bad, f)
            try:
                st.load_ranks(bp, expect_dataset=out, expect_config="full")
                raise AssertionError(f"expected rejection for {key}")
            except ValueError:
                pass


def test_sidecar_structural_validation():
    emb, texts = _fixture(n_big=30, n_small=10, k=4)
    doc = _build_doc(emb, texts, k=4)
    good = os.path.join(tempfile.mkdtemp(), "r.json")
    with open(good, "w") as f:
        json.dump(doc, f)
    st.load_ranks(good)  # no expect -> structural checks only

    def tamper(fn):
        bad = json.loads(json.dumps(doc))
        fn(bad)
        p = os.path.join(tempfile.mkdtemp(), "bad.json")
        with open(p, "w") as f:
            json.dump(bad, f)
        try:
            st.load_ranks(p)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass

    tamper(lambda b: b["tasks"]["big"]["entries"].append(dict(b["tasks"]["big"]["entries"][0])))  # dup id
    tamper(lambda b: b["tasks"]["big"]["entries"][0].update(rank=10**6))  # rank out of range
    tamper(lambda b: b["tasks"]["big"].update(population=999))  # population mismatch
    tamper(lambda b: b["tasks"]["big"]["strata"].update({"0": 5}))  # strata sum mismatch
    tamper(lambda b: b.update(schema="nope"))


# -----------------------------------------------------------------------------
# Findings 3+4: standalone rank CLI against an existing dataset, no re-render
# -----------------------------------------------------------------------------

def test_ranks_cli_standalone_no_rerender():
    with tempfile.TemporaryDirectory() as d:
        bundle, out = _mini_dataset(d)
        before = {p: os.stat(os.path.join(out, p)).st_mtime_ns
                  for p in _walk(out)}
        texts = ranks_mod.task_texts_from_bundle(bundle, cap=-1)
        emb = hash_embeddings(texts)
        emb_path = os.path.join(d, "emb.json")
        with open(emb_path, "w") as f:
            json.dump({st.question_id(l, i): v for l, dd in emb.items() for i, v in dd.items()}, f)
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "dataset", "ranks.py"),
             "--bundle", bundle, "--dataset-dir", out, "--name", "cli",
             "--embeddings", emb_path, "--num-strata", "4"],
            capture_output=True, text=True, cwd=ROOT)
        assert r.returncode == 0, r.stderr
        sidecar = os.path.join(out, "ranks", "cli.json")
        assert os.path.exists(sidecar)
        idx = st.load_ranks(sidecar, expect_dataset=out, expect_config="full")
        assert idx.population("mini_mc") == 24
        # the rendered dataset was NOT rebuilt: all pre-existing files unchanged
        for p, mt in before.items():
            assert os.stat(os.path.join(out, p)).st_mtime_ns == mt, p
        # changing embeddings only changes the sidecar, not the dataset
        emb2 = {l: {i: list(reversed(v)) for i, v in dd.items()} for l, dd in emb.items()}
        emb_path2 = os.path.join(d, "emb2.json")
        with open(emb_path2, "w") as f:
            json.dump({st.question_id(l, i): v for l, dd in emb2.items() for i, v in dd.items()}, f)
        r2 = subprocess.run(
            [sys.executable, os.path.join(ROOT, "dataset", "ranks.py"),
             "--bundle", bundle, "--dataset-dir", out, "--name", "cli2",
             "--embeddings", emb_path2],
            capture_output=True, text=True, cwd=ROOT)
        assert r2.returncode == 0, r2.stderr
        for p, mt in before.items():
            assert os.stat(os.path.join(out, p)).st_mtime_ns == mt, p
        idx2 = st.load_ranks(os.path.join(out, "ranks", "cli2.json"),
                             expect_dataset=out, expect_config="full")
        r1 = {e["id"]: e["rank"] for e in idx.doc["tasks"]["mini_mc"]["entries"]}
        r2_ = {e["id"]: e["rank"] for e in idx2.doc["tasks"]["mini_mc"]["entries"]}
        assert set(r1) == set(r2_)


def test_resolve_model_revision_pinned_shortcircuit():
    # an explicit revision is used as-is, BEFORE any tokenizer/model load
    assert ranks_mod.resolve_model_revision("some/model", revision="abc123") == "abc123"


def _walk(d):
    for base, _, files in os.walk(d):
        for f in files:
            yield os.path.relpath(os.path.join(base, f), d)


# -----------------------------------------------------------------------------
# End-to-end on master evaluator: findings 5 (cache reuse) and 8 (diagnostics)
# -----------------------------------------------------------------------------

class DummyLM(torch.nn.Module):
    def __init__(self, vocab=128, d=32, max_seq_len=64):
        super().__init__()
        self.vocab_size = vocab
        self.max_seq_len = max_seq_len
        self.emb = torch.nn.Embedding(vocab, d)
        self.w = torch.nn.Linear(d, d)
        self.lm_head = torch.nn.Linear(d, vocab, bias=False)
        self.loss_fn = lambda logits, labels, reduction="none": F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
            ignore_index=-1, reduction=reduction)

    def forward(self, input_ids, labels=None, reduction="mean"):
        x = self.emb(input_ids)
        c = torch.cumsum(x, dim=1)
        n = torch.arange(1, x.size(1) + 1, device=x.device).view(1, -1, 1)
        h = self.w(c / n)
        logits = self.lm_head(h)[..., : self.vocab_size]
        loss = None if labels is None else self.loss_fn(logits, labels, reduction)
        from types import SimpleNamespace
        return SimpleNamespace(logits=logits, loss=loss)


class ToyTokenizer:
    def get_bos_token_id(self):
        return 1

    def __call__(self, texts, *, prepend=None):
        rows = [[ord(c) % 100 + 2 for c in t] for t in texts]
        if prepend is not None:
            rows = [[prepend] + r for r in rows]
        return rows


def test_end_to_end_stratified_master_evaluator():
    from gptlab_glue import GPTLabAdapter
    from core_eval import CoreEvaluator
    with tempfile.TemporaryDirectory() as d:
        bundle, out = _mini_dataset(d, n_questions=24)
        ranks_path, ranks_sha, doc = _mini_ranks(d, bundle, out, num_strata=4)
        cache = os.path.join(d, "cache")

        torch.manual_seed(0)
        adapter = GPTLabAdapter(DummyLM().eval())
        tok = ToyTokenizer()

        def run(cap, alpha=0.0):
            ev = CoreEvaluator(d, cache_dir=cache, strategy="reference",
                               dataset_dir=out, dataset_config="full",
                               sampling="stratified", ranks_path=ranks_path, alpha=alpha)
            return ev.evaluate(adapter, tok, "cpu", max_per_task=cap, tokenizer_fp="toy")

        res = run(16)
        assert res["core/sampling_protocol"] == "stratified"
        assert res["core/ranks_sha256"] == ranks_sha
        tr = res["all_core_results"]["mini_mc"]
        # finding 8: stock diagnostics preserved alongside the stratified estimate
        for k in ("accuracy", "num_examples", "num_examples_total", "cropping",
                  "random_baseline", "centered_result", "elapsed_time", "details"):
            assert k in tr, k
        assert tr["num_examples"] == 16 and tr["num_examples_total"] == 24
        assert tr["stratified"]["coverage_complete"] and tr["stratified"]["valid"]
        assert sum(v["sampled"] for v in tr["stratified"]["strata"].values()) == 16
        assert sum(v["population"] for v in tr["stratified"]["strata"].values()) == 24
        assert res["core/core"] is not None and "core/core_se" in res

        # finding 5: second cap reuses the SAME prepared cache entry (no re-tokenize)
        res4 = run(4)
        pt_files = [f for f in os.listdir(cache) if f.endswith(".pt")]
        assert len(pt_files) == 1, pt_files  # one full-task cache entry shared across caps
        assert res4["core/prep_cold_s"] == 0.0
        assert res4["all_core_results"]["mini_mc"]["num_examples"] == 4
        idx = st.load_ranks(ranks_path, expect_dataset=out, expect_config="full")
        sel4 = {i for i, _ in idx.select("mini_mc", 4)}
        sel16 = {i for i, _ in idx.select("mini_mc", 16)}
        assert sel4 <= sel16  # nested

        # full coverage, alpha=0 == stock full CORE
        res_full = run(-1)
        ev_stock = CoreEvaluator(d, cache_dir=cache, strategy="reference",
                                 dataset_dir=out, dataset_config="full")
        res_stock = ev_stock.evaluate(adapter, tok, "cpu", max_per_task=-1, tokenizer_fp="toy")
        assert res_stock["core/sampling_protocol"] == "stock"
        assert abs(res_full["core/core"] - res_stock["core/core"]) < 1e-12
        assert abs(res_full["core/accuracy_stratified"] - res_stock["core/accuracy"]) < 1e-12
        assert res_full["core/core_se"] == 0.0  # full coverage census -> zero variance

        # alpha=1 on the same estimates: no new inference, population weights
        res_a1 = run(-1, alpha=1.0)
        assert res_a1["core/weighting"] == "population-weighted (alpha=1)"
        assert res_a1["core/weights"]["mini_mc"] == 1.0


def test_stock_semantics_unchanged_on_master():
    from core_eval import CoreEvaluator
    with tempfile.TemporaryDirectory() as d:
        bundle, out = _mini_dataset(d, n_questions=8)
        # stratified requires full config + ranks
        try:
            CoreEvaluator(d, dataset_dir=out, dataset_config="cap4",
                          sampling="stratified", ranks_path="x.json")
            raise AssertionError("expected error")
        except (ValueError, KeyError):
            pass
        try:
            CoreEvaluator(d, sampling="stratified", ranks_path="x.json")
            raise AssertionError("expected error")
        except ValueError:
            pass


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
