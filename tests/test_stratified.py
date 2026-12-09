"""Tests for the opt-in embedding-based stratified CORE protocol
(core_eval.stratified + dataset/ranks.py + the CoreEvaluator stratified path).

Deterministic small fixtures only — no encoder is loaded. Run:
  python -m pytest tests/test_stratified.py
"""

import json
import os
import random
import sys
import tempfile

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # repo root (dataset/)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))

from core_eval import stratified as st
from core_eval.strategies import aggregate as stock_aggregate, centered_result
from core_eval.data import sha256_file


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------

def make_embeddings(n, centers, seed=0, dim=16, noise=0.01):
    """n vectors near `centers` (round-robin) with tiny seeded noise."""
    rng = random.Random(seed)
    vecs = []
    for i in range(n):
        c = centers[i % len(centers)]
        v = [c[j] + rng.uniform(-noise, noise) for j in range(dim)]
        vecs.append(v)
    return vecs


def ortho_centers(k, dim=16):
    centers = []
    for i in range(k):
        c = [0.0] * dim
        c[i % dim] = 1.0
        centers.append(c)
    return centers


def hash_embeddings(texts, dim=32, seed=7):
    """Deterministic small 'encoder' fixture: seeded hash of the normalized
    text -> vector. Used in place of a real embedding model in tests."""
    import hashlib
    out = {}
    for label, d in texts.items():
        out[label] = {}
        for idx, text in d.items():
            h = hashlib.sha256(f"{seed}:{label}::{idx}:{text}".encode()).digest()
            rng = random.Random(int.from_bytes(h[:8], "big"))
            out[label][idx] = [rng.uniform(-1, 1) for _ in range(dim)]
    return out


# -----------------------------------------------------------------------------
# Text extraction: no gold-answer leakage
# -----------------------------------------------------------------------------

def test_question_text_excludes_gold_choices_continuation():
    mc = {"query": "What is 2+2?", "choices": ["SECRET3", "SECRET4"], "gold": 1}
    assert st.question_text("multiple_choice", mc) == "What is 2+2?"
    schema = {"context_options": ["CTX_A", "CTX_B"], "continuation": "SECRET_CONT", "gold": 0}
    t = st.question_text("schema", schema)
    assert "CTX_A" in t and "CTX_B" in t and "SECRET_CONT" not in t and "gold" not in t
    lm = {"context": "Once upon a time", "continuation": "SECRET_LM"}
    t = st.question_text("language_modeling", lm)
    assert t == "Once upon a time" and "SECRET_LM" not in t


def test_normalize_text():
    assert st.normalize_text("  Hello \n World\t Foo ") == "hello world foo"


# -----------------------------------------------------------------------------
# Clustering + ranks: reproducibility, nesting, coverage, proportionality
# -----------------------------------------------------------------------------

def _fixture_tasks(n_big=600, n_small=40, k=8, seed=0):
    """Two tasks with well-separated semantic clusters."""
    centers = ortho_centers(k)
    emb = {
        "big": {i: v for i, v in enumerate(make_embeddings(n_big, centers, seed=seed))},
        "small": {i: v for i, v in enumerate(make_embeddings(n_small, centers[:3], seed=seed + 1))},
    }
    texts = {l: {i: f"question {i} of {l}" for i in d} for l, d in emb.items()}
    return emb, texts


def test_ranks_reproducible_same_seed():
    emb, texts = _fixture_tasks()
    doc1 = st.build_ranks(emb, texts, num_strata=8, seed=st.STRATIFIED_SEED,
                          provenance={"model": "fixture"})
    doc2 = st.build_ranks(emb, texts, num_strata=8, seed=st.STRATIFIED_SEED,
                          provenance={"model": "fixture"})
    assert json.dumps(doc1, sort_keys=True) == json.dumps(doc2, sort_keys=True)
    # ranks are a permutation of range(N) per task
    for label, t in doc1["tasks"].items():
        ranks = sorted(e["rank"] for e in t["entries"])
        assert ranks == list(range(t["population"]))


def test_ranks_differ_with_seed_or_embeddings():
    emb, texts = _fixture_tasks()
    base = st.build_ranks(emb, texts, num_strata=8, seed=st.STRATIFIED_SEED)
    other_seed = st.build_ranks(emb, texts, num_strata=8, seed=st.STRATIFIED_SEED + 1)
    r1 = {e["id"]: e["rank"] for e in base["tasks"]["big"]["entries"]}
    r2 = {e["id"]: e["rank"] for e in other_seed["tasks"]["big"]["entries"]}
    assert r1 != r2  # different seed -> different within-stratum order
    # alternate supplied embedding matrix (reversed vectors): same IDs, allowed to differ
    emb2 = {l: {i: list(reversed(v)) for i, v in d.items()} for l, d in emb.items()}
    alt = st.build_ranks(emb2, num_strata=8, seed=st.STRATIFIED_SEED)  # texts optional
    r3 = {e["id"]: e["rank"] for e in alt["tasks"]["big"]["entries"]}
    assert set(r3) == set(r1)  # stable IDs preserved, no re-render needed
    assert alt["provenance"]["content_kind"] == "embedding_matrix"


def test_nested_caps_16_128_500_full():
    emb, texts = _fixture_tasks()
    doc = st.build_ranks(emb, texts, num_strata=8, seed=st.STRATIFIED_SEED)
    idx = st.RankIndex(doc)
    n = idx.population("big")
    assert n == 600
    prev = []
    for cap in (16, 128, 500, 600, -1):  # -1 == full
        sel = idx.select("big", cap)
        assert len(sel) == min(cap if cap > 0 else n, n)
        ids = [i for i, _ in sel]
        assert ids == sorted(ids, key=lambda i: dict(sel)[i])  # rank order
        assert set(ids[:len(prev)]) == set(prev)  # nesting: prefix property
        prev = ids
    assert len(prev) == n  # full coverage selects everything


def test_proportional_interleave_and_small_stratum_coverage():
    # strata sizes 10 and 1: the singleton must be covered at cap = K
    labels = [0] * 10 + [1]
    ranks = st.assign_ranks(labels, seed=st.STRATIFIED_SEED, task_label="t")
    assert sorted(ranks) == list(range(11))
    first2 = sorted(range(11), key=lambda i: ranks[i])[:2]
    assert 10 in first2  # the size-1 stratum's only item is in the first K=2 ranks
    # proportionality: first n ranks hold ~ n * N_s / N per stratum
    n = 1000
    labels = [0] * 900 + [1] * 100
    ranks = st.assign_ranks(labels, seed=1, task_label="t")
    order = sorted(range(n), key=lambda i: ranks[i])
    for cap in (16, 128, 500):
        picked = set(order[:cap])
        n0 = sum(1 for i in picked if labels[i] == 0)
        n1 = cap - n0
        assert abs(n0 - cap * 0.9) <= 2 and abs(n1 - cap * 0.1) <= 2


def test_cluster_embeddings_recovers_separated_clusters():
    centers = ortho_centers(4)
    vecs = make_embeddings(200, centers, seed=3, noise=0.005)
    labels = st.cluster_embeddings(vecs, num_strata=4, seed=st.STRATIFIED_SEED)
    assert len(set(labels)) == 4
    # each true cluster maps to exactly one stratum (up to permutation)
    mapping = {}
    for i, lab in enumerate(labels):
        true = i % 4
        mapping.setdefault(true, set()).add(lab)
    assert all(len(v) == 1 for v in mapping.values())
    assert len({next(iter(v)) for v in mapping.values()}) == 4


# -----------------------------------------------------------------------------
# Sidecar I/O + provenance
# -----------------------------------------------------------------------------

def test_sidecar_roundtrip_and_provenance():
    emb, texts = _fixture_tasks()
    with tempfile.TemporaryDirectory() as d:
        prov = {"model": "fixture-encoder", "model_revision": "abc123",
                "bundle_sha256": "b" * 64, "dataset_config": "full",
                "dataset_revision": "r" * 64}
        doc = st.build_ranks(emb, texts, num_strata=8, seed=st.STRATIFIED_SEED,
                             provenance=prov)
        path = os.path.join(d, "ranks", "default.json")
        sha = st.save_ranks(path, doc)
        assert sha == sha256_file(path)
        loaded = st.load_ranks(path)
        assert loaded["schema"] == st.RANKS_SCHEMA
        p = loaded["provenance"]
        assert p["model"] == "fixture-encoder" and p["model_revision"] == "abc123"
        assert p["clustering"]["distance"] == "cosine" and p["num_strata"] == 8
        assert p["seed"] == st.STRATIFIED_SEED and p["content_kind"] == "embedded_texts"
        assert len(p["content_sha256"]) == 64 and p["text_preprocessing"]
        t = loaded["tasks"]["big"]
        assert t["population"] == 600 and sum(t["strata"].values()) == 600
        assert all(set(e) == {"id", "rank", "stratum"} for e in t["entries"])


def test_select_rows_preserves_ids_and_option_order():
    emb, texts = _fixture_tasks(n_big=50, n_small=10)
    doc = st.build_ranks(emb, texts, num_strata=4, seed=st.STRATIFIED_SEED)
    idx = st.RankIndex(doc)
    rows = [{"task_label": "big", "question_idx": i, "gold": i % 2,
             "options": [f"optA{i}", f"optB{i}"], "random_baseline": 25.0}
            for i in range(50)]
    sel = st.select_rows(rows, idx, "big", 16)
    assert len(sel) == 16
    assert [r["question_idx"] for r in sel] == [i for i, _ in idx.select("big", 16)]
    for r in sel:
        i = r["question_idx"]
        assert r["options"] == [f"optA{i}", f"optB{i}"]  # original option order, row untouched


# -----------------------------------------------------------------------------
# Estimation: weighting, coverage, uncertainty
# -----------------------------------------------------------------------------

def _ranks_from_labels(label, labels, seed=st.STRATIFIED_SEED):
    """RankIndex with EXACTLY the given strata (bypasses clustering): ranks
    come from the seeded shuffle + proportional interleave only."""
    ranks = st.assign_ranks(labels, seed=seed, task_label=label)
    strata_sizes = {}
    for s in labels:
        strata_sizes[s] = strata_sizes.get(s, 0) + 1
    entries = sorted(
        ({"id": st.question_id(label, i), "rank": ranks[i], "stratum": labels[i]}
         for i in range(len(labels))),
        key=lambda e: e["rank"])
    doc = {"schema": st.RANKS_SCHEMA,
           "provenance": {"seed": seed, "num_strata": len(strata_sizes)},
           "tasks": {label: {"population": len(labels),
                             "strata": {str(k): v for k, v in strata_sizes.items()},
                             "entries": entries}}}
    return st.RankIndex(doc)


def test_estimate_uses_population_weights_not_sampled():
    # strata: 0 has 90 items, 1 has 10. correct: stratum 0 mean 0.5, stratum 1 mean 1.0
    labels = [0] * 90 + [1] * 10
    idx = _ranks_from_labels("t", labels)
    correct = {i: (1.0 if i % 2 == 0 else 0.0) for i in range(90)}
    correct.update({i: 1.0 for i in range(90, 100)})
    est = st.estimate_task(correct, "t", idx, cap=100)  # full coverage
    assert est["coverage_complete"]
    assert abs(est["accuracy"] - (0.9 * 0.5 + 0.1 * 1.0)) < 1e-12  # population-weighted
    assert abs(est["accuracy"] - est["sampled_mean"]) < 1e-12    # equal at full coverage here
    # at a small cap the sampled mean differs from the population-weighted estimate
    est16 = st.estimate_task(correct, "t", idx, cap=16)
    assert est16["num_sampled"] == 16
    assert est16["accuracy"] is not None and est16["coverage_complete"]
    w = {int(s): v["population"] / 100 for s, v in est16["strata"].items()}
    manual = sum(w[int(s)] * v["mean"] for s, v in est16["strata"].items() if v["mean"] is not None)
    assert abs(est16["accuracy"] - manual) < 1e-12


def test_full_coverage_estimate_equals_plain_mean():
    labels = [0] * 60 + [1] * 30 + [2] * 10
    idx = _ranks_from_labels("t", labels)
    rng = random.Random(0)
    correct = {i: float(rng.random() < 0.7) for i in range(100)}
    est = st.estimate_task(correct, "t", idx, cap=-1)
    plain = sum(correct.values()) / 100
    assert abs(est["accuracy"] - plain) < 1e-12


def test_cap_too_small_for_coverage_is_explicit():
    labels = [0] * 40 + [1] * 30 + [2] * 20 + [3] * 10  # 4 strata
    idx = _ranks_from_labels("t", labels)
    correct = {i: 1.0 for i in range(100)}
    est = st.estimate_task(correct, "t", idx, cap=2)  # 2 < 4 strata
    assert not est["coverage_complete"]
    assert est["accuracy"] is None                 # no silent imputation
    assert est["uncertainty"]["se"] is None        # no invalid CI
    assert not est["uncertainty"]["estimable"]
    assert "unsampled" in est["uncertainty"]["reason"]
    assert est["num_sampled"] == 2
    assert est["strata"]["0"]["sampled"] + est["strata"]["1"]["sampled"] == 2
    assert est["strata"]["2"]["sampled"] == 0 and est["strata"]["2"]["mean"] is None
    assert est["strata"]["3"]["population"] == 10  # population counts still reported


def test_uncertainty_finite_population_formula():
    labels = [0] * 50 + [1] * 50
    idx = _ranks_from_labels("t", labels)
    rng = random.Random(5)
    correct = {i: float(rng.random() < 0.6) for i in range(100)}
    est = st.estimate_task(correct, "t", idx, cap=40)
    assert est["coverage_complete"] and est["uncertainty"]["estimable"]
    # manual SRSWOR variance: sum_s w_s^2 (1 - n_s/N_s) s_s^2 / n_s
    import math
    var = 0.0
    selected = {i for i, _ in idx.select("t", 40)}
    for s in (0, 1):
        v = est["strata"][str(s)]
        n_s, N_s, w_s = v["sampled"], v["population"], v["population"] / 100
        xs = [correct[i] for i in selected if idx.stratum_of("t", i) == s]
        s2 = sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / (len(xs) - 1)
        var += w_s ** 2 * (1 - n_s / N_s) * s2 / n_s
    assert abs(est["uncertainty"]["se"] - math.sqrt(var)) < 1e-12
    # n_s == 1 in some stratum -> not estimable
    labels = [0] * 99 + [1]
    idx2 = _ranks_from_labels("t2", labels)
    est2 = st.estimate_task({i: 1.0 for i in range(100)}, "t2", idx2, cap=2)
    assert est2["coverage_complete"]  # cap=2 covers both strata
    assert est2["uncertainty"]["se"] is None and not est2["uncertainty"]["estimable"]


# -----------------------------------------------------------------------------
# Aggregation: C_alpha, full-population weights, stock equivalence
# -----------------------------------------------------------------------------

def test_aggregate_alpha0_full_coverage_matches_stock_full_core():
    emb, texts = _fixture_tasks(n_big=120, n_small=40)
    doc = st.build_ranks(emb, texts, num_strata=4, seed=st.STRATIFIED_SEED)
    idx = st.RankIndex(doc)
    rng = random.Random(42)
    baselines = {"big": 25.0, "small": 50.0}
    estimates, populations, stock_results = {}, {}, {}
    for label in ("big", "small"):
        n = idx.population(label)
        correct = {i: float(rng.random() < 0.65) for i in range(n)}
        est = st.estimate_task(correct, label, idx, cap=-1)  # full coverage
        estimates[label] = est
        populations[label] = n
        acc = sum(correct.values()) / n
        stock_results[label] = {"accuracy": acc, "num_examples": n,
                                "random_baseline": baselines[label],
                                "centered_result": centered_result(acc, baselines[label]),
                                "elapsed_time": 0.0}
    agg = st.aggregate_stratified(estimates, populations, baselines, alpha=0.0)
    stock = stock_aggregate(stock_results)
    assert agg["core/weighting"] == "equal-task (alpha=0)"
    assert agg["core/coverage_complete"]
    assert abs(agg["core/core"] - stock["core/core"]) < 1e-12  # == stock full CORE
    assert abs(agg["core/accuracy"] - stock["core/accuracy"]) < 1e-12
    assert all(abs(w - 0.5) < 1e-12 for w in agg["core/weights"].values())  # alpha=0 equal


def test_alpha1_population_weighted_and_alpha_change_needs_no_inference():
    emb, texts = _fixture_tasks(n_big=900, n_small=100)
    doc = st.build_ranks(emb, texts, num_strata=4, seed=st.STRATIFIED_SEED)
    idx = st.RankIndex(doc)
    rng = random.Random(1)
    baselines = {"big": 25.0, "small": 40.0}
    estimates, populations = {}, {}
    for label in ("big", "small"):
        n = idx.population(label)
        correct = {i: float(rng.random() < 0.5) for i in range(n)}
        estimates[label] = st.estimate_task(correct, label, idx, cap=64)
        populations[label] = n
    a0 = st.aggregate_stratified(estimates, populations, baselines, alpha=0.0)
    a1 = st.aggregate_stratified(estimates, populations, baselines, alpha=1.0)
    assert a0["core/weighting"] == "equal-task (alpha=0)"
    assert a1["core/weighting"] == "population-weighted (alpha=1)"
    # weights depend on FULL N_t (900/1000, 100/1000), never sampled counts
    assert abs(a1["core/weights"]["big"] - 0.9) < 1e-12
    assert abs(a1["core/weights"]["small"] - 0.1) < 1e-12
    # same estimates reused -> no new inference; C changes with alpha
    assert a0["core/core"] != a1["core/core"]
    manual = sum(a1["core/weights"][l] * a1["all_core_results"][l]["centered_result"]
                 for l in ("big", "small"))
    assert abs(a1["core/core"] - manual) < 1e-12
    # weights never use sampled counts: both tasks sampled 64, weights still 0.9/0.1
    assert estimates["big"]["num_sampled"] == 64 and estimates["small"]["num_sampled"] == 64


# -----------------------------------------------------------------------------
# End-to-end: synthetic bundle -> dataset build -> fixture ranks -> evaluator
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


def _write_mini_bundle(d, n_questions=24):
    """A tiny raw eval bundle with one MC task."""
    bundle = os.path.join(d, "eval_bundle")
    os.makedirs(os.path.join(bundle, "eval_data", "mini"), exist_ok=True)
    with open(os.path.join(bundle, "core.yaml"), "w") as f:
        f.write("icl_tasks:\n-\n  label: mini_mc\n  dataset_uri: mini/mc.jsonl\n"
                "  num_fewshot: [0]\n  icl_task_type: multiple_choice\n"
                "  continuation_delimiter: \" \"\n")
    with open(os.path.join(bundle, "eval_meta_data.csv"), "w") as f:
        f.write("Eval Task,Random baseline\nmini_mc,25.0\n")
    rng = random.Random(0)
    with open(os.path.join(bundle, "eval_data", "mini", "mc.jsonl"), "w") as f:
        for i in range(n_questions):
            f.write(json.dumps({"query": f"Question number {i} about topic {i % 4}?",
                                "choices": ["alpha", "beta"], "gold": i % 2}) + "\n")
    return bundle


def test_end_to_end_stratified_evaluator(tmp_path=None):
    from gptlab_glue import GPTLabAdapter
    from core_eval import CoreEvaluator
    with tempfile.TemporaryDirectory() as d:
        import dataset.build as build
        import dataset.ranks as ranks_mod
        bundle = _write_mini_bundle(d, n_questions=24)
        out = os.path.join(d, "core_eval_dataset")
        build.build_hf_dataset(bundle, out, configs={"full": -1}, write_parquet=False)
        texts = ranks_mod.task_texts_from_bundle(bundle, cap=-1)
        emb = hash_embeddings(texts)
        emb_path = os.path.join(d, "emb.json")
        with open(emb_path, "w") as f:
            json.dump({st.question_id(l, i): v for l, dd in emb.items() for i, v in dd.items()}, f)
        ranks_path, ranks_sha, doc = ranks_mod.generate_ranks(
            bundle, out, name="default", config="full", embeddings_path=emb_path,
            num_strata=4, seed=st.STRATIFIED_SEED)
        assert doc["provenance"]["model"] == "supplied-embedding-matrix"
        assert doc["provenance"]["dataset_config"] == "full"
        idx = st.RankIndex.from_file(ranks_path)
        assert idx.population("mini_mc") == 24

        torch.manual_seed(0)
        model = DummyLM().eval()
        adapter = GPTLabAdapter(model)
        tok = ToyTokenizer()

        # stratified at a nested cap (16 of 24, K=4 -> full stratum coverage)
        ev = CoreEvaluator(d, cache_dir=os.path.join(d, "cache"), strategy="reference",
                           dataset_dir=out, dataset_config="full",
                           sampling="stratified", ranks_path=ranks_path, alpha=0.0)
        res = ev.evaluate(adapter, tok, "cpu", max_per_task=16, tokenizer_fp="toy")
        assert res["core/sampling_protocol"] == "stratified"
        assert res["core/ranks_sha256"] == ranks_sha
        tr = res["all_core_results"]["mini_mc"]
        assert tr["num_examples"] == 16 and tr["population"] == 24
        assert tr["coverage_complete"]
        assert sum(v["sampled"] for v in tr["strata"].values()) == 16
        assert sum(v["population"] for v in tr["strata"].values()) == 24
        assert res["core/core"] is not None
        # nested: cap 4 is a prefix of cap 16
        ev4 = CoreEvaluator(d, cache_dir=os.path.join(d, "cache"), strategy="reference",
                            dataset_dir=out, dataset_config="full",
                            sampling="stratified", ranks_path=ranks_path)
        res4 = ev4.evaluate(adapter, tok, "cpu", max_per_task=4, tokenizer_fp="toy")
        sel16 = {i for i, _ in idx.select("mini_mc", 16)}
        sel4 = {i for i, _ in idx.select("mini_mc", 4)}
        assert sel4 <= sel16
        assert res4["all_core_results"]["mini_mc"]["num_examples"] == 4

        # stratified at FULL coverage, alpha=0 must equal stock full CORE
        ev_full = CoreEvaluator(d, cache_dir=os.path.join(d, "cache"), strategy="reference",
                                dataset_dir=out, dataset_config="full",
                                sampling="stratified", ranks_path=ranks_path, alpha=0.0)
        res_full = ev_full.evaluate(adapter, tok, "cpu", max_per_task=-1, tokenizer_fp="toy")
        ev_stock = CoreEvaluator(d, cache_dir=os.path.join(d, "cache"), strategy="reference",
                                 dataset_dir=out, dataset_config="full")
        res_stock = ev_stock.evaluate(adapter, tok, "cpu", max_per_task=-1, tokenizer_fp="toy")
        assert res_stock["core/sampling_protocol"] == "stock"
        assert abs(res_full["core/core"] - res_stock["core/core"]) < 1e-12
        assert abs(res_full["core/accuracy"] - res_stock["core/accuracy"]) < 1e-12
        assert res_full["all_core_results"]["mini_mc"]["coverage_complete"]

        # alpha=1 on the same run needs no new inference (aggregation only)
        est = res_full["all_core_results"]["mini_mc"]  # estimate fields are flattened in
        agg1 = st.aggregate_stratified({"mini_mc": est}, {"mini_mc": 24}, {"mini_mc": 25.0},
                                       alpha=1.0)
        assert agg1["core/weights"]["mini_mc"] == 1.0
        assert abs(agg1["core/core"] - res_full["all_core_results"]["mini_mc"]["centered_result"]) < 1e-12


def test_stock_config_semantics_unchanged():
    """Stock path still rejects cap/config mismatch and needs no ranks."""
    from core_eval import CoreEvaluator
    with tempfile.TemporaryDirectory() as d:
        import dataset.build as build
        bundle = _write_mini_bundle(d, n_questions=8)
        out = os.path.join(d, "ds")
        build.build_hf_dataset(bundle, out, configs={"full": -1, "cap4": 4}, write_parquet=False)
        ev = CoreEvaluator(d, dataset_dir=out, dataset_config="cap4")
        try:
            ev._task_metas(16)
            raise AssertionError("expected cap mismatch error")
        except ValueError as e:
            assert "cap=4" in str(e)
        # stratified requires a full config
        ev2 = CoreEvaluator(d, dataset_dir=out, dataset_config="cap4",
                            sampling="stratified", ranks_path="x.json")
        try:
            ev2._task_metas(4)
            raise AssertionError("expected full-config error")
        except ValueError as e:
            assert "cap=-1" in str(e)


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
