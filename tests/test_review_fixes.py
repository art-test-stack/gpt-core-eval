"""Tests for the pre-Hopper review fixes (areas 1-4).

Run: python -m pytest tests/test_review_fixes.py
"""

import os
import sys
import tempfile

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # repo root (dataset/)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
sys.path.insert(0, os.path.dirname(__file__))

from test_core_eval import DummyLM, ToyTokenizer, _make_bundle
from gptlab_glue import GPTLabAdapter

from core_eval.data import (PreparedCache, PreparedExample,
                            derive_tokenizer_fingerprint)
from core_eval.strategies import (discover_rank_world, reduce_correct_total,
                                  score_batch_batched, shard_indices)
from core_eval import scoring


@pytest.fixture
def bundle_dir(tmp_path):
    """data_dir (the parent of eval_bundle) with the synthetic bundle built."""
    _make_bundle(str(tmp_path / "eval_bundle"))
    return str(tmp_path)


@pytest.fixture
def adapter():
    """Seeded DummyLM behind the benchmarks-side GPT-Lab adapter."""
    torch.manual_seed(0)
    a = GPTLabAdapter(DummyLM().eval())
    a.max_seq_len = 64
    return a


# -----------------------------------------------------------------------------
# Area 1: distributed reduction + compare_details + reporting
# -----------------------------------------------------------------------------

def _gloo_worker(rank, world, store, out_q):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank,
                            world_size=world)
    try:
        assert discover_rank_world() == (rank, world)
        # uneven shards: n=5 over 2 ranks -> [0,2,4] and [1,3]
        pos = shard_indices(5, rank, world)
        assert pos == ([0, 2, 4] if rank == 0 else [1, 3]), pos
        # empty shard: n=1 -> rank 1 owns nothing
        assert shard_indices(1, rank, world) == ([0] if rank == 0 else [])
        correct = torch.zeros(5)
        for p in pos:
            correct[p] = float(p % 2)  # rank0 owns 0,2,4 -> 0,0,0; rank1 -> 1,1
        c, total = reduce_correct_total(correct, torch.device("cpu"))
        # LOCAL counts are reduced; total stays the FULL task length (5), not
        # world_size * 5
        assert total == 5.0, total
        assert c.tolist() == [0.0, 1.0, 0.0, 1.0, 0.0], c.tolist()
        assert abs(c.sum().item() / total - 0.4) < 1e-9
        out_q.put((rank, "ok"))
    finally:
        dist.destroy_process_group()


def test_gloo_two_rank_reduction_real():
    """Real 2-rank CPU/Gloo all_reduce, incl. uneven and empty shards."""
    import torch.multiprocessing as mp
    with tempfile.TemporaryDirectory() as d:
        store = os.path.join(d, "store")
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = [ctx.Process(target=_gloo_worker, args=(r, 2, store, q)) for r in range(2)]
        for p in procs:
            p.start()
        results = [q.get(timeout=120) for _ in range(2)]
        for p in procs:
            p.join(timeout=120)
            assert p.exitcode == 0, f"rank exited {p.exitcode}"
        assert sorted(r for r, _ in results) == [0, 1]


def _dist_eval_worker(rank, world, store, data_dir, cache_dir, out_q):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank,
                            world_size=world)
    try:
        from core_eval import CoreEvaluator
        from gptlab_glue import GPTLabAdapter
        torch.manual_seed(0)
        model = DummyLM().eval()
        adapter = GPTLabAdapter(model)
        adapter.max_seq_len = 64
        ev = CoreEvaluator(data_dir, cache_dir=cache_dir, strategy="reference",
                           task_labels={"mc_task"})
        res = ev.evaluate(adapter, ToyTokenizer(), torch.device("cpu"), max_per_task=3,
                          tokenizer_fp="toy")
        out_q.put((rank, res["core/accuracy"], res["core/core"],
                   res["core/world_size"], res["all_core_results"]["mc_task"]["num_examples"]))
    finally:
        dist.destroy_process_group()


def test_evaluator_two_rank_matches_single_rank(bundle_dir, adapter, tmp_path):
    """End-to-end 2-rank Gloo evaluation (cap=3 -> uneven shards 2/1) must give
    the same accuracy/core as a single-rank run; also exercises concurrent
    cache creation from two processes."""
    import torch.multiprocessing as mp
    from core_eval import CoreEvaluator
    data_dir = bundle_dir
    cache_dir = str(tmp_path / "cache")
    # single-rank reference
    ev1 = CoreEvaluator(data_dir, cache_dir=str(tmp_path / "cache1"), strategy="reference",
                        task_labels={"mc_task"})
    r1 = ev1.evaluate(adapter, ToyTokenizer(), torch.device("cpu"), max_per_task=3,
                      tokenizer_fp="toy")
    # two ranks, separate processes, shared cache dir (concurrent creation)
    store = str(tmp_path / "store")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_dist_eval_worker,
                         args=(r, 2, store, data_dir, cache_dir, q)) for r in range(2)]
    for p in procs:
        p.start()
    got = [q.get(timeout=180) for _ in range(2)]
    for p in procs:
        p.join(timeout=180)
        assert p.exitcode == 0, f"rank exited {p.exitcode}"
    accs = {rank: acc for rank, acc, *_ in got}
    assert len(set(accs.values())) == 1  # both ranks agree after reduction
    assert abs(accs[0] - r1["core/accuracy"]) < 1e-12, (accs, r1["core/accuracy"])
    cores = {rank: core for rank, _, core, *_ in got}
    assert abs(cores[0] - r1["core/core"]) < 1e-12
    assert all(w == 2 for *_, w, _n in [(g[0], g[1], g[2], g[3], g[4]) for g in got])
    # num_examples is the FULL task length on every rank (not the shard size)
    assert all(n == 3 for *_, n in [(g[4],) for g in got])
    # the shared cache dir holds exactly one intact entry per fingerprint
    entries = [f for f in os.listdir(cache_dir) if f.endswith(".pt")]
    assert len(entries) == 1
    loaded = PreparedCache(cache_dir).load(entries[0][len("prepared-"):-len(".pt")])
    assert loaded is not None and len(loaded) == 3


def test_compare_details_rejects_structural_problems():
    from compare import compare_details, require_identical_examples

    def d(idx, nlls, winner=0, correct=True, task="t"):
        return {"task": task, "idx": idx, "correct": correct, "mean_nll": nlls,
                "winner": winner, "gold": 0}

    base = [d(0, [0.1, 0.2]), d(1, [0.3, 0.4], winner=1)]
    # ok path
    rep = compare_details(base, [d(0, [0.1, 0.2]), d(1, [0.3, 0.4], winner=1)])
    assert rep["questions_compared"] == 2 and rep["winner_flips"] == 0
    # missing on either side
    for a, b in ((base, [d(0, [0.1, 0.2])]), ([d(0, [0.1, 0.2])], base)):
        try:
            compare_details(a, b)
            raise AssertionError("must reject missing ids")
        except AssertionError as e:
            assert "missing" in str(e)
    # duplicate ids on either side
    for a, b in ((base + [d(0, [0.1, 0.2])], base), (base, base + [d(1, [0.3, 0.4], winner=1)])):
        try:
            compare_details(a, b)
            raise AssertionError("must reject duplicates")
        except AssertionError as e:
            assert "duplicate" in str(e)
    # different option counts
    try:
        compare_details(base, [d(0, [0.1]), d(1, [0.3, 0.4], winner=1)])
        raise AssertionError("must reject option-count mismatch")
    except AssertionError as e:
        assert "option count" in str(e)
    # nonfinite losses on either side
    for bad in (float("nan"), float("inf")):
        for a, b in ((base, [d(0, [bad, 0.2]), d(1, [0.3, 0.4], winner=1)]),
                     ([d(0, [0.1, bad]), d(1, [0.3, 0.4], winner=1)], base)):
            try:
                compare_details(a, b)
                raise AssertionError("must reject nonfinite")
            except AssertionError as e:
                assert "nonfinite" in str(e)
    # different token counts (token_nlls present)
    a = [dict(d(0, [0.1, 0.2]), token_nlls=[[0.1], [0.2, 0.3]])]
    b = [dict(d(0, [0.1, 0.2]), token_nlls=[[0.1], [0.2]])]
    try:
        compare_details(a, b)
        raise AssertionError("must reject token-count mismatch")
    except AssertionError as e:
        assert "token count" in str(e)
    # different actual inputs/spans (via inputs)
    p0 = PreparedExample("multiple_choice", [[1, 2, 3], [1, 2, 4]], [2, 2], [3, 3], 0, 0)
    p1 = PreparedExample("multiple_choice", [[1, 2, 9], [1, 2, 4]], [2, 2], [3, 3], 0, 0)
    p2 = PreparedExample("multiple_choice", [[1, 2, 3], [1, 2, 4]], [2, 2], [2, 3], 0, 0)
    det = [d(0, [0.1, 0.2])]
    for other in (p1, p2):
        try:
            compare_details(det, det, ref_inputs=[p0], cand_inputs=[other])
            raise AssertionError("must reject different inputs/spans")
        except AssertionError as e:
            assert "inputs/spans" in str(e)
    compare_details(det, det, ref_inputs=[p0], cand_inputs=[p0])  # identical ok
    assert require_identical_examples("x", [p0], [p0])


def test_details_report_token_nlls_decisions_and_per_task_core(bundle_dir, adapter, tmp_path):
    from core_eval import CoreEvaluator
    ev = CoreEvaluator(bundle_dir, cache_dir=str(tmp_path / "c"), strategy="selected",
                       task_labels={"mc_task"})
    res = ev.evaluate(adapter, ToyTokenizer(), torch.device("cpu"), max_per_task=4,
                      tokenizer_fp="toy")
    tr = res["all_core_results"]["mc_task"]
    assert "centered_result" in tr and "accuracy" in tr  # per-task CORE
    assert res["core/core"] == sum(v["centered_result"] for v in
                                   res["all_core_results"].values()) / len(res["all_core_results"])
    det = tr["details"]
    assert det and all("token_nlls" in x and "winner" in x and "correct" in x for x in det)
    for x in det:
        assert len(x["token_nlls"]) == len(x["mean_nll"])
        for row, m in zip(x["token_nlls"], x["mean_nll"]):
            assert len(row) >= 1 and abs(sum(row) / len(row) - m) < 1e-5


# -----------------------------------------------------------------------------
# Area 2: cache-first, manifest metadata, fingerprints, integrity, concurrency
# -----------------------------------------------------------------------------

def test_tokenizer_fingerprint_derive_and_reject(bundle_dir, adapter, tmp_path):
    # ToyTokenizer exposes nothing hashable -> None
    assert derive_tokenizer_fingerprint(ToyTokenizer()) is None

    class VocabTok:
        name_or_path = "toy-vocab"
        bos_token_id = 1
        eos_token_id = 2
        pad_token_id = 0
        bos_token = "<bos>"

        def get_vocab(self):
            return {"<pad>": 0, "<bos>": 1, "<eos>": 2, "a": 3}

        def get_bos_token_id(self):
            return 1

    fp1 = derive_tokenizer_fingerprint(VocabTok())
    fp2 = derive_tokenizer_fingerprint(VocabTok())
    assert fp1 == fp2 and fp1.startswith("tok-")
    # special tokens are part of the fingerprint
    class VocabTok2(VocabTok):
        eos_token_id = 99
        eos_token = "<eos2>"
    assert derive_tokenizer_fingerprint(VocabTok2()) != fp1
    # HF-style adapter wrapping (inner .tokenizer attr is unwrapped)
    from core_eval import HFTokenizerAdapter
    fp3 = derive_tokenizer_fingerprint(HFTokenizerAdapter(VocabTok()))
    assert fp3 == fp1

    # evaluator rejects an unknown fingerprint when caching
    from core_eval import CoreEvaluator
    ev = CoreEvaluator(bundle_dir, cache_dir=str(tmp_path / "c"), strategy="reference",
                       task_labels={"mc_task"})
    try:
        ev.evaluate(adapter, ToyTokenizer(), torch.device("cpu"), max_per_task=4)
        raise AssertionError("unknown tokenizer_fp + cache must be rejected")
    except ValueError as e:
        assert "unknown" in str(e)
    # without a cache, unknown is allowed but recorded
    ev2 = CoreEvaluator(bundle_dir, strategy="reference", task_labels={"mc_task"})
    r = ev2.evaluate(adapter, ToyTokenizer(), torch.device("cpu"), max_per_task=4,
                     tokenizer_fp="unknown")
    assert r["core/tokenizer_fp"] == "unknown"


def test_warm_run_never_reads_raw_jsonl_or_rows(bundle_dir, adapter, tmp_path):
    """Cache-first: a warm evaluate must not open eval_data JSONL (bundle path);
    prep_cold stays 0."""
    from core_eval import CoreEvaluator
    cache_dir = str(tmp_path / "c")
    ev = CoreEvaluator(bundle_dir, cache_dir=cache_dir, strategy="reference",
                       task_labels={"mc_task"})
    r_cold = ev.evaluate(adapter, ToyTokenizer(), torch.device("cpu"), max_per_task=4,
                         tokenizer_fp="toy")
    assert r_cold["core/prep_cold_s"] > 0
    # now make the raw JSONL unreadable; the warm run must still succeed
    jsonl = os.path.join(bundle_dir, "eval_bundle", "eval_data", "t", "mc.jsonl")
    os.rename(jsonl, jsonl + ".hidden")
    opened = []
    real_open = open

    def spy_open(file, *a, **k):
        if "eval_data" in str(file):
            opened.append(str(file))
        return real_open(file, *a, **k)

    import builtins
    builtins.open = spy_open
    try:
        r_warm = ev.evaluate(adapter, ToyTokenizer(), torch.device("cpu"), max_per_task=4,
                             tokenizer_fp="toy")
    finally:
        builtins.open = real_open
    assert opened == [], opened  # no raw JSONL opened on the warm path
    assert r_warm["core/prep_cold_s"] == 0.0 and r_warm["core/prep_warm_s"] > 0
    assert r_warm["core/accuracy"] == r_cold["core/accuracy"]
    os.rename(jsonl + ".hidden", jsonl)


def test_dataset_path_warm_run_needs_no_bundle_and_checks_cap(bundle_dir, adapter, tmp_path):
    import core_eval.dataset as DS
    import dataset.build as DB
    from core_eval import CoreEvaluator
    bundle = os.path.join(bundle_dir, "eval_bundle")
    ds_dir = str(tmp_path / "ds")
    DB.build_hf_dataset(bundle, ds_dir, configs={"cap4": 4})
    ev = CoreEvaluator(bundle_dir, cache_dir=str(tmp_path / "c"), strategy="reference",
                       dataset_dir=ds_dir, dataset_config="cap4",
                       task_labels={"mc_task"})
    r1 = ev.evaluate(adapter, ToyTokenizer(), torch.device("cpu"), max_per_task=4,
                     tokenizer_fp="toy")
    assert r1["core/prep_cold_s"] > 0
    assert r1["core/dataset"]["revision"] == DS.dataset_revision(ds_dir)
    # warm run: no bundle at all (remove it; the dataset path needs only the manifest)
    import shutil
    shutil.rmtree(bundle)
    r2 = ev.evaluate(adapter, ToyTokenizer(), torch.device("cpu"), max_per_task=4,
                     tokenizer_fp="toy")
    assert r2["core/prep_cold_s"] == 0.0 and r2["core/prep_warm_s"] > 0
    assert r2["core/accuracy"] == r1["core/accuracy"]
    # cap mismatch between config and max_per_task is rejected
    try:
        ev.evaluate(adapter, ToyTokenizer(), torch.device("cpu"), max_per_task=3,
                    tokenizer_fp="toy")
        raise AssertionError("cap mismatch must be rejected")
    except ValueError as e:
        assert "cap" in str(e)


def test_manifest_metadata_and_integrity():
    import core_eval.dataset as DS
    import dataset.build as DB
    with tempfile.TemporaryDirectory() as d:
        bundle = _make_bundle(os.path.join(d, "eval_bundle"))
        out = os.path.join(d, "ds")
        DB.build_hf_dataset(bundle, out, configs={"cap4": 4})
        labels, metas = DS.manifest_tasks(out, "cap4")
        assert labels == ["mc_task", "lm_task"]
        assert metas[0]["task_type"] == "multiple_choice" and metas[0]["label"] == "mc_task"
        assert metas[0]["random_baseline"] == 0.33
        assert DS.config_cap(out, "cap4") == 4
        rep = DS.verify_dataset_integrity(out)
        assert rep["ok"] and rep["configs"]["cap4"]["checked"] > 0
        # corrupt one blob -> integrity check fails and load rejects it
        blob = DS.text_blob_path(out, "cap4", "mc_task")
        with open(blob, "r+b") as f:
            f.seek(20)
            b = f.read(1)
            f.seek(20)
            f.write(bytes([b[0] ^ 0xFF]))
        rep = DS.verify_dataset_integrity(out, strict=False)
        assert not rep["ok"] and rep["mismatches"]
        try:
            DS.verify_dataset_integrity(out)
            raise AssertionError("strict integrity must raise")
        except RuntimeError:
            pass
        try:
            DS.load_dataset_rows(out, "cap4", task_label="mc_task", prefer_rust=False)
            raise AssertionError("load must verify the blob hash")
        except RuntimeError as e:
            assert "integrity" in str(e)


def test_pinned_revision_loading():
    import core_eval.dataset as DS
    import dataset.build as DB
    with tempfile.TemporaryDirectory() as d:
        bundle = _make_bundle(os.path.join(d, "eval_bundle"))
        out = os.path.join(d, "ds")
        man = DB.build_hf_dataset(bundle, out, configs={"cap4": 4})
        rows = DS.load_hf_dataset_rows(out, "cap4")  # local: manifest pin default
        assert len(rows) == man["configs"]["cap4"]["num_rows"]
        # wrong explicit revision is rejected
        try:
            DS.load_hf_dataset_rows(out, "cap4", revision="deadbeef")
            raise AssertionError("revision mismatch must raise")
        except RuntimeError as e:
            assert "pin" in str(e) or "revision" in str(e)
        # hub-style repo without a pin is rejected
        try:
            DS.load_hf_dataset_rows("some/hub-repo", "cap4")
            raise AssertionError("unpinned hub load must raise")
        except RuntimeError as e:
            assert "pinned" in str(e)


def _concurrent_save_worker(cache_dir, fp, barrier_q, out_q):
    cache = PreparedCache(cache_dir)
    prepared = [PreparedExample("multiple_choice", [[1, 2, 3], [1, 2, 4]], [2, 2], [3, 3], 1, 0)]
    barrier_q.get()  # released together
    for _ in range(5):
        cache.save(fp, "multiple_choice", prepared)
    loaded = cache.load(fp)
    out_q.put(loaded is not None and loaded[0].tokens == [[1, 2, 3], [1, 2, 4]])


def test_concurrent_cache_creation_is_safe():
    import torch.multiprocessing as mp
    with tempfile.TemporaryDirectory() as d:
        ctx = mp.get_context("spawn")
        bq, oq = ctx.Queue(), ctx.Queue()
        procs = [ctx.Process(target=_concurrent_save_worker, args=(d, "abc123", bq, oq))
                 for _ in range(4)]
        for p in procs:
            p.start()
        for _ in range(4):
            bq.put("go")
        oks = [oq.get(timeout=60) for _ in range(4)]
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0
        assert all(oks)
        # exactly one intact entry, loadable
        entries = [f for f in os.listdir(d) if f.endswith(".pt")]
        assert len(entries) == 1
        assert PreparedCache(d).load("abc123")[0].gold == 1


# -----------------------------------------------------------------------------
# Area 3: output scoring
# -----------------------------------------------------------------------------

def test_hidden_at_skips_full_vocab_projection():
    from core_eval import HFAdapter
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                      max_position_embeddings=64, tie_word_embeddings=False)
    m = LlamaForCausalLM(cfg).eval()
    adapter = HFAdapter(m, max_seq_len=64)
    ids = torch.randint(2, 60, (2, 10))
    flat = torch.tensor([3, 10 + 5])
    seen = {}

    orig_forward = m.lm_head.forward

    def spy(x, *a, **k):
        seen["rows"] = x.shape[0] * x.shape[1] if x.dim() == 3 else x.shape[0]
        return orig_forward(x, *a, **k)

    m.lm_head.forward = spy
    try:
        with torch.inference_mode():
            h = adapter.hidden_at(ids, flat)
    finally:
        m.lm_head.forward = orig_forward
    assert h.shape == (2, 32)
    assert seen["rows"] == 0, "lm_head must receive an EMPTY input (projection skipped)"
    assert adapter.hidden_at_skips_projection is True
    # the captured hidden rows match a direct gather from a full forward
    with torch.inference_mode():
        full = m(input_ids=ids, use_cache=False).logits  # noqa: F841 (shape check only)
        hidden_full = m.model(input_ids=ids, use_cache=False).last_hidden_state
        expect = hidden_full.reshape(-1, 32)[flat]
    assert torch.allclose(h, expect, atol=1e-6)


def test_single_token_batch_one_head_row_per_question():
    """One prompt row AND one head row per question (not per option); last REAL
    prompt position even with padding; modes agree with the reference."""
    from gptlab_glue import GPTLabAdapter
    torch.manual_seed(0)
    model = DummyLM().eval()
    adapter = GPTLabAdapter(model)
    prompts = [[1, 5, 6, 7, 8], [1, 9, 10, 11], [1, 5, 6, 7, 12, 13, 14]]
    targets_per_q = [[20, 21, 22, 23], [30, 31], [40, 41, 42]]
    seen = {}
    orig = model.lm_head.forward

    def spy(x, *a, **k):
        seen["rows"] = x.reshape(-1, x.size(-1)).shape[0]
        return orig(x, *a, **k)

    model.lm_head.forward = spy
    try:
        with torch.inference_mode():
            res = scoring.score_single_token_batch(
                adapter, prompts, targets_per_q, 1, "cpu", padded_width=32,
                mode="native", backend="auto")
    finally:
        model.lm_head.forward = orig
    assert seen["rows"] == 3, seen  # exactly one head row per question
    assert len(res) == 3
    for r in res:
        assert r["kind"] == "nll" and r["projection_skipped"] is True
    # reference per-question scoring agrees
    for prompt, tgts, r in zip(prompts, targets_per_q, res):
        rows = [prompt + [t] for t in tgts]
        starts = [len(prompt)] * len(tgts)
        ends = [len(r_) for r_ in rows]
        ex = PreparedExample("multiple_choice", rows, starts, ends, gold=0, idx=0)
        ref = score_batch_batched(adapter, [ex], 1, "cpu")[0]
        ref_nlls = ref["mean_nll"]
        assert all(abs(a - b) < 1e-5 for a, b in zip(r["mean_nll"], ref_nlls)), \
            (r["mean_nll"], ref_nlls)
    # candidate modes: rank == exact winner, exact NLLs match native
    with torch.inference_mode():
        rank = scoring.score_single_token_batch(adapter, prompts, targets_per_q, 1, "cpu",
                                                mode="candidate_rank")
        exact = scoring.score_single_token_batch(adapter, prompts, targets_per_q, 1, "cpu",
                                                 mode="candidate_exact")
    for n, r_, e_ in zip(res, rank, exact):
        assert r_["winner"] == n["winner"] == e_["winner"]
        assert r_["kind"] == "ranking_proxy" and e_["kind"] == "nll"
        assert all(abs(a - b) < 1e-4 for a, b in zip(n["mean_nll"], e_["mean_nll"]))


def test_score_positions_multi_token_matches_forward_selected():
    """Multi-token/schema positions: score_positions computes EXACT conditional
    NLL only (no ranking-proxy mode) and matches the native selected CE."""
    from gptlab_glue import GPTLabAdapter
    torch.manual_seed(1)
    model = DummyLM().eval()
    adapter = GPTLabAdapter(model)
    rows = [[1, 5, 6, 7, 20, 21, 22], [1, 5, 6, 7, 30, 31]]
    from core_eval.data import stack_sequences
    ids = stack_sequences(rows, 1)
    width = ids.size(1)
    starts, ends = [4, 4], [7, 6]
    flat = torch.tensor([r * width + c for r in range(2)
                         for c in range(starts[r] - 1, ends[r] - 1)])
    tgts = ids.view(-1)[flat + 1].contiguous()
    import inspect as _inspect
    assert "exact" not in _inspect.signature(scoring.score_positions).parameters
    with torch.inference_mode():
        ref_losses, _ = adapter.forward_selected(ids, flat)
        nll, kind, proj = scoring.score_positions(adapter, ids, flat, tgts, backend="torch")
    assert kind == "nll" and proj is True
    assert torch.allclose(nll, ref_losses, atol=1e-5), (nll, ref_losses)


def test_scoring_head_validation_and_extras():
    from gptlab_glue import GPTLabAdapter
    torch.manual_seed(2)
    model = DummyLM(vocab=64, d=16).eval()
    adapter = GPTLabAdapter(model)
    # unsupported dtype head is rejected
    model.lm_head.weight.data = model.lm_head.weight.data.to(torch.float64)
    try:
        scoring._head_parts(adapter)
        raise AssertionError("float64 head must be rejected")
    except RuntimeError as e:
        assert "dtype" in str(e)
    model.lm_head.weight.data = model.lm_head.weight.data.to(torch.float32)
    # bias + softcap preserved in the fused path: compare against the manual
    # native composition (full head row -> softcap -> float32 CE)
    with torch.no_grad():
        model.lm_head.bias = torch.nn.Parameter(torch.randn(64))
    softcap = 10.0
    ids = torch.randint(2, 60, (2, 8))
    flat = torch.tensor([0, 9])
    tg = ids.view(-1)[flat + 1]
    with torch.inference_mode():
        hidden = adapter.hidden_at(ids, flat)
        cand = scoring.fused_candidate_logits(adapter, hidden, tg, softcap=softcap)
        lse = scoring.streaming_lse(adapter, hidden, softcap=softcap)
        nll = scoring.exact_nll_from(cand, lse)
        # manual reference: full-vocab logits at the same rows, softcapped, CE
        full = hidden.float() @ model.lm_head.weight.float().t() + model.lm_head.bias.float()
        full = softcap * torch.tanh(full / softcap)
        ref_nll = torch.nn.functional.cross_entropy(
            full.reshape(-1, full.size(-1)), tg, reduction="none")
    assert torch.allclose(nll, ref_nll, atol=1e-4), (nll, ref_nll)
    # and without softcap, the fused path matches the native head exactly
    with torch.inference_mode():
        nll2 = scoring.exact_nll_from(
            scoring.fused_candidate_logits(adapter, hidden, tg),
            scoring.streaming_lse(adapter, hidden))
        full2 = adapter.project_logits(ids, flat)
        ref2 = adapter.loss_from_logits(full2, tg.view(1, -1)).view(-1)
    assert torch.allclose(nll2, ref2, atol=1e-4), (nll2, ref2)
    # out-of-bounds targets rejected
    try:
        scoring.fused_candidate_logits(adapter, hidden, torch.tensor([10 ** 6]))
        raise AssertionError("OOB target must raise")
    except ValueError:
        pass
    # batched readback: one host transfer, correct values
    ts = [torch.tensor(1.5, device="cpu"), torch.tensor([2.5, 3.5])]
    assert scoring.batched_readback(ts) == [1.5, 2.5, 3.5]
    assert scoring.batched_readback([]) == []
    # padded vocab: logits beyond model.vocab_size are trimmed before the loss
    model.vocab_size = 60  # head has 64 rows; native trims to 60
    logits = torch.randn(2, 64)
    trimmed = scoring._apply_logits_extras(logits, adapter)
    assert trimmed.size(-1) == 60
    model.vocab_size = 64


def test_evaluator_score_modes_integrated(bundle_dir, adapter, tmp_path):
    """CoreEvaluator integrates the scoring modes (not just step3)."""
    from core_eval import CoreEvaluator
    base = None
    for strategy, mode in (("reference", "native"), ("selected", "native"),
                           ("selected", "candidate_exact"), ("selected", "candidate_rank"),
                           ("single_token", "native"), ("single_token", "candidate_exact"),
                           ("single_token", "candidate_rank")):
        ev = CoreEvaluator(bundle_dir, cache_dir=str(tmp_path / "c"), strategy=strategy,
                           score_mode=mode, task_labels={"mc_task"})
        r = ev.evaluate(adapter, ToyTokenizer(), torch.device("cpu"), max_per_task=4,
                        tokenizer_fp="toy")
        assert r["core/score_mode"] == mode
        if base is None:
            base = r
        assert abs(r["core/accuracy"] - base["core/accuracy"]) < 1e-9, (strategy, mode)
        assert abs(r["core/core"] - base["core/core"]) < 1e-9


# -----------------------------------------------------------------------------
# Area 4: attention adapter capabilities, isolation, restoration
# -----------------------------------------------------------------------------

def test_attention_override_restores_and_passes_layer_params():
    from core_eval import HFAdapter, hopper
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                      max_position_embeddings=64, tie_word_embeddings=False,
                      sliding_window=8, layer_types=["sliding_attention", "full_attention"])
    m = LlamaForCausalLM(cfg).eval()
    adapter = HFAdapter(m, max_seq_len=64)
    params = adapter.layer_attention_params()
    assert len(params) == 2
    assert params[0]["window"] == (7, 0) and params[1]["window"] is None
    assert params[0]["scale"] > 0
    seen = []

    def fn(q, k, v, window_size=None, n_kv_heads=None, softcap=None, softmax_scale=None):
        seen.append((window_size, softcap, softmax_scale))
        return hopper.varlen_attention_torch(q, k, v, _LAYOUT, window_size=window_size,
                                             n_kv_heads=n_kv_heads, softcap=softcap,
                                             softmax_scale=softmax_scale)

    global _LAYOUT
    prompt = [1, 5, 6, 7, 8]
    ex = PreparedExample("multiple_choice",
                         [prompt + [20], prompt + [21], prompt + [22], prompt + [23]],
                         [5, 5, 5, 5], [6, 6, 6, 6], gold=1, idx=0)
    _LAYOUT = hopper.build_layout([ex])
    old_impl = m.config._attn_implementation
    with adapter.attention_override(params, fn):
        assert m.config._attn_implementation != old_impl
        with torch.inference_mode():
            ids = torch.tensor([_LAYOUT.tokens])
            pos = torch.tensor([_LAYOUT.positions])
            adapter.project_logits_with_positions(ids, pos, torch.tensor([0, 1]))
    assert m.config._attn_implementation == old_impl  # restored
    import transformers.modeling_utils as mu
    assert not any(n.startswith("core_eval_packed_") for n in mu.ALL_ATTENTION_FUNCTIONS)
    assert seen and seen[0][0] == (7, 0) and seen[1][0] is None  # per-layer windows passed
    # NATIVE module scaling must win over the inferred per-layer scale:
    # give layer 0 a distinct native scaling and check it is what the fn gets
    seen.clear()
    # native value differs from inferred 1/sqrt(d_head); set it on the attention module
    m.model.layers[0].self_attn.scaling = 0.123
    with adapter.attention_override(params, fn):
        with torch.inference_mode():
            adapter.project_logits_with_positions(torch.tensor([_LAYOUT.tokens]),
                                                  torch.tensor([_LAYOUT.positions]),
                                                  torch.tensor([0, 1]))
    assert seen and seen[0][2] == 0.123, seen  # native scaling, not params["scale"]


def test_score_packed_generic_matches_reference_and_restores():
    from core_eval import HFAdapter, hopper
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=257, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                      max_position_embeddings=512, tie_word_embeddings=False)
    m = LlamaForCausalLM(cfg).eval()
    adapter = HFAdapter(m, max_seq_len=512)
    prompt = [1, 10, 11, 12, 13, 14]
    rows = [prompt + [30], prompt + [31, 32], prompt + [33, 34, 35], prompt + [36]]
    starts = [len(prompt)] * 4
    ends = [len(r) for r in rows]
    ex = PreparedExample("multiple_choice", rows, starts, ends, gold=1, idx=0)
    layout = hopper.build_layout([ex])
    with torch.inference_mode():
        ref = score_batch_batched(adapter, [ex], 1, "cpu")[0]
        ref_nlls, ref_winner = ref["mean_nll"], ref["winner"]
        packed = hopper.score_packed(adapter, [ex], layout, 1, torch.device("cpu"),
                                     backend="torch")[0]
    assert packed["winner"] == ref_winner
    assert all(abs(a - b) < 1e-4 for a, b in zip(packed["mean_nll"], ref_nlls))
    assert packed["token_nlls"] and len(packed["token_nlls"]) == 4
    # actual token IDs, logical positions and score spans vs the original rows
    prefix = len(prompt)
    assert layout.tokens == prompt + [30] + [31, 32] + [33, 34, 35] + [36]
    assert layout.positions[:prefix] == list(range(prefix))  # prompt positions 0..5
    prompt_seg = layout.segments[0]
    assert prompt_seg.kind == "prompt" and prompt_seg.length == prefix
    for qi, opts in layout.score_map:
        for o, preds, tgts in opts:
            assert [layout.tokens[t] for t in tgts] == rows[o][starts[o]:ends[o]]
            assert [layout.tokens[p] for p in preds] == rows[o][starts[o] - 1:ends[o] - 1]
            # branch-local positions: the branch continues at the prompt length
            br = [s for s in layout.segments if s.kind == "branch" and s.option == o][0]
            assert layout.positions[br.start:br.start + br.length] == \
                list(range(prefix, len(rows[o])))
    # LM decision through the packed scorer matches the reference
    # (stock LM prep always yields starts >= 1 because BOS is prepended)
    lm = PreparedExample("language_modeling", [[1, 50, 51, 52]], [1], [4], gold=0, idx=1)
    with torch.inference_mode():
        ref_lm = score_batch_batched(adapter, [lm], 1, "cpu")[0]
        packed_lm = hopper.score_packed(adapter, [lm], hopper.build_layout([lm]), 1,
                                        torch.device("cpu"), backend="torch")[0]
    assert packed_lm["correct"] == ref_lm["correct"]
    assert all(abs(a - b) < 1e-4 for a, b in zip(packed_lm["mean_nll"], ref_lm["mean_nll"]))
    # sibling isolation through the generic scorer: alone vs packed with others
    other = PreparedExample("multiple_choice",
                            [[1, 40, 41] + [50], [1, 40, 41] + [51]], [3, 3], [4, 4], 0, 1)
    with torch.inference_mode():
        alone = hopper.score_packed(adapter, [ex], hopper.build_layout([ex]), 1,
                                    torch.device("cpu"), backend="torch")[0]
        mixed = hopper.score_packed(adapter, [ex, other], hopper.build_layout([ex, other]), 1,
                                    torch.device("cpu"), backend="torch")[0]
    assert alone["mean_nll"] == mixed["mean_nll"] and alone["winner"] == mixed["winner"]
    # adapter without the capability gets a clear error
    class Bare:
        model = DummyLM()
    try:
        hopper.score_packed(Bare(), [ex], layout, 1, torch.device("cpu"))
        raise AssertionError("must require the capability")
    except NotImplementedError as e:
        assert "attention_override" in str(e)


def test_core_evaluator_packed_with_gptlab_adapter(bundle_dir, tmp_path):
    """The benchmark-side GPT-Lab adapter runs through the PUBLIC evaluator
    (CoreEvaluator(strategy="packed", backend="torch")) — no separate scoring
    pipeline — and matches ordinary independent sequence evaluation on a tiny
    native DenseTransformer; patched functions are restored afterwards."""
    import os as _os
    from common import GPTLAB_REPO
    gptlab_src = _os.path.join(GPTLAB_REPO, "src")
    if not _os.path.isdir(gptlab_src):
        pytest.skip("gpt-lab checkout not available")
    if gptlab_src not in sys.path:
        sys.path.insert(0, gptlab_src)
    from common import load_gptlab_nano
    import gpt_lab.model.layers as layers_mod
    from core_eval import CoreEvaluator

    torch.manual_seed(0)
    adapter, tok, info = load_gptlab_nano(torch.device("cpu"), dtype=torch.float32,
                                           seed=0, n_layers=2, n_kv_heads=2)
    adapter.max_seq_len = 258  # laptop context limit
    model = adapter.model
    # laptop limits respected by the tiny config
    assert info["arch"]["n_layers"] <= 2 and info["arch"]["n_heads"] <= 2

    # capture the functions the packed path patches, to verify restoration
    orig_apply_rope = layers_mod.apply_rope
    orig_fa = [b.attention.flash_attn.flash_attn_func for b in model.blocks]

    ev_ref = CoreEvaluator(bundle_dir, cache_dir=str(tmp_path / "c1"), strategy="reference",
                           task_labels={"mc_task"})
    r_ref = ev_ref.evaluate(adapter, tok, torch.device("cpu"), max_per_task=3,
                            tokenizer_fp="bytes")
    ev_packed = CoreEvaluator(bundle_dir, cache_dir=str(tmp_path / "c2"), strategy="packed",
                              backend="torch", task_labels={"mc_task"}, max_rows=4)
    r_packed = ev_packed.evaluate(adapter, tok, torch.device("cpu"), max_per_task=3,
                                  tokenizer_fp="bytes")

    # packed shared-prefix == ordinary independent sequence evaluation
    assert abs(r_packed["core/accuracy"] - r_ref["core/accuracy"]) < 1e-9
    assert abs(r_packed["core/core"] - r_ref["core/core"]) < 1e-9
    assert r_packed["core/backend"] == "torch"
    # patched functions restored after the run
    assert layers_mod.apply_rope is orig_apply_rope
    assert [b.attention.flash_attn.flash_attn_func for b in model.blocks] == orig_fa
    # restoration also on exceptions inside the packed forward
    from core_eval import hopper
    ex = PreparedExample("multiple_choice",
                         [[1, 5, 6] + [20], [1, 5, 6] + [21]], [3, 3], [4, 4], gold=0, idx=0)
    layout = hopper.build_layout([ex])
    fn = hopper.make_varlen_attention_fn(layout, backend="torch")
    try:
        with adapter.attention_override(None, fn, layout):
            assert layers_mod.apply_rope is not orig_apply_rope  # patched inside
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert layers_mod.apply_rope is orig_apply_rope
    assert [b.attention.flash_attn.flash_attn_func for b in model.blocks] == orig_fa


def test_rope_scaling_rejected_when_dynamic():
    from core_eval.hopper import check_rope_scaling
    from types import SimpleNamespace
    assert check_rope_scaling(SimpleNamespace(rope_scaling=None)) is None
    assert check_rope_scaling(SimpleNamespace(rope_scaling={"type": "default"})) is None
    # any non-default (length-dependent or unknown) rope scaling is rejected
    for t in ("dynamic", "longrope", "llama3", "yarn", "linear", "some-future-type"):
        msg = check_rope_scaling(SimpleNamespace(rope_scaling={"type": t, "factor": 8}))
        assert msg and msg.startswith("unsupported"), t


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
