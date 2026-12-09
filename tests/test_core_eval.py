"""Dependency-free tests (torch only) for the core_eval pipeline.

Run: python -m pytest tests/test_core_eval.py
or:   python tests/test_core_eval.py
"""

import os
import random
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # repo root (dataset/)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))

from gptlab_glue import GPTLabAdapter  # repo-specific glue lives under benchmarks/
from core_eval.strategies import plan_batches_for, score_batch_batched
from core_eval.data import PreparedCache
from core_eval.strategies import score_batch_selected, score_batch_single_token
from core_eval.data import (PreparedExample, crop_to_max_seq_len, find_common_length,
                               prepare_example, shared_prompt_single_token)
from core_eval.strategies import first_argmin


class DummyLM(torch.nn.Module):
    """Minimal model with the pinned reference call signature for testing.

    Causal by construction (position i only sees tokens <= i via a cumulative
    mixing), with an lm_head, loss_fn and max_seq_len like the reference model.
    """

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
        # causal cumulative mix: position i sees average of tokens <= i
        c = torch.cumsum(x, dim=1)
        n = torch.arange(1, x.size(1) + 1, device=x.device).view(1, -1, 1)
        h = self.w(c / n)
        logits = self.lm_head(h)
        logits = logits[..., : self.vocab_size]
        loss = None if labels is None else self.loss_fn(logits, labels, reduction)
        return SimpleNamespace(logits=logits, loss=loss)


class ToyTokenizer:
    """Char-level tokenizer with BOS=1, matching the reference convention."""

    def get_bos_token_id(self):
        return 1

    def __call__(self, texts, *, prepend=None):
        rows = [[ord(c) % 100 + 2 for c in t] for t in texts]
        if prepend is not None:
            rows = [[prepend] + r for r in rows]
        return rows


def make_item_mc():
    return {"query": "What is 2+2?", "choices": ["3", "4", "5", "22"], "gold": 1}


def make_item_schema():
    return {"context_options": ["The cat sat", "The dog sat"], "continuation": " down.", "gold": 0}


def make_item_lm():
    return {"context": "Once upon a time", "continuation": " there was"}


META_MC = {"task_type": "multiple_choice", "num_fewshot": 0, "continuation_delimiter": " "}
META_SCHEMA = {"task_type": "schema", "num_fewshot": 0, "continuation_delimiter": " "}
META_LM = {"task_type": "language_modeling", "num_fewshot": 0, "continuation_delimiter": " "}


def test_prepare_mc_schema_lm_stock_order():
    tok = ToyTokenizer()
    data = [make_item_mc(), make_item_mc(), make_item_schema(), make_item_lm()]
    ex = prepare_example(0, tok, data, META_MC, max_seq_len=64)
    assert ex.task_type == "multiple_choice"
    assert len(ex.tokens) == 4
    # common prefix across option rows: BOS + query + delimiter
    p = find_common_length(ex.tokens, "left")
    assert ex.starts == [p] * 4 and ex.ends == [len(t) for t in ex.tokens]

    ex_s = prepare_example(2, tok, data, META_SCHEMA, max_seq_len=64)
    suffix = find_common_length(ex_s.tokens, "right")
    assert ex_s.ends == [len(t) for t in ex_s.tokens]
    assert ex_s.starts == [e - suffix for e in ex_s.ends]

    ex_l = prepare_example(3, tok, data, META_LM, max_seq_len=64)
    assert len(ex_l.tokens) == 1
    assert ex_l.starts[0] < ex_l.ends[0]


def test_cropping_shifts_spans():
    tokens = [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 9]]
    t, s, e = crop_to_max_seq_len(tokens, [3, 3], [6, 6], 4)
    assert t == [[3, 4, 5, 6], [3, 4, 5, 9]] and s == [1, 1] and e == [4, 4]


def test_fewshot_sampling_matches_stock_seed():
    data = [{"query": f"q{i}", "choices": ["a", "b"], "gold": 0} for i in range(20)]
    meta = dict(META_MC, num_fewshot=5)
    prepare_example(3, ToyTokenizer(), data, meta, None)  # exercises the path
    from core_eval.data import sample_fewshot
    rng = random.Random(1234 + 3)
    expect = rng.sample([i for i in range(20) if i != 3], 5)
    assert [d["query"] for d in sample_fewshot(3, data, 5)] == [f"q{i}" for i in expect]


def test_single_token_eligibility():
    prompt = [1, 5, 6, 7]
    ex = PreparedExample("multiple_choice", [prompt + [10], prompt + [11], prompt + [12]],
                         [4, 4, 4], [5, 5, 5], gold=0, idx=0)
    st = shared_prompt_single_token(ex)
    assert st == (prompt, [10, 11, 12])
    ex2 = PreparedExample("multiple_choice", [prompt + [10, 20], prompt + [11]],
                          [4, 4], [6, 5], gold=0, idx=0)
    assert shared_prompt_single_token(ex2) is None


def _strategies_agree(model, tok, device="cpu"):
    data = [make_item_mc(), make_item_schema(), make_item_lm(),
            {"query": "Pick one", "choices": ["x", "yy"], "gold": 0}]
    metas = [META_MC, META_SCHEMA, META_LM, META_MC]
    pad = tok.get_bos_token_id()
    adapter = GPTLabAdapter(model)
    prepared = [prepare_example(i, tok, data, m, model.max_seq_len) for i, m in enumerate(metas)]
    ref = [score_batch_batched(adapter, [ex], pad, device)[0] for ex in prepared]
    batched = score_batch_batched(adapter, prepared, pad, device)
    selected = score_batch_selected(adapter, prepared, pad, device)
    single = score_batch_single_token(adapter, prepared, pad, device)
    for r, b, s_, t in zip(ref, batched, selected, single):
        assert r["correct"] == b["correct"] == s_["correct"] == t["correct"], (r, b, s_, t)
        assert r["winner"] == b["winner"] == s_["winner"] == t["winner"]
        for a, bb, ss, tt in zip(r["mean_nll"], b["mean_nll"], s_["mean_nll"], t["mean_nll"]):
            assert a == bb == ss == tt, (r["mean_nll"], b["mean_nll"], s_["mean_nll"], t["mean_nll"])
    return ref


def test_strategies_bitwise_agree_mc_schema_lm():
    torch.manual_seed(0)
    model = DummyLM().eval()
    _strategies_agree(model, ToyTokenizer())


def test_first_argmin_tie():
    assert first_argmin([1.0, 1.0, 2.0]) == 0
    assert first_argmin(torch.tensor([2.0, 1.0, 1.0])) == 1


def test_common_length_and_spans():
    toks = [[1, 2, 3, 4], [1, 2, 3, 5], [1, 2, 9, 9]]
    assert find_common_length(toks, "left") == 2
    assert find_common_length(toks, "right") == 0
    assert find_common_length([[1, 2], [1, 2]], "left") == 2


def test_batching_plan_token_budget():
    prepared = [
        PreparedExample("multiple_choice", [[1] * 10, [1] * 12], [1, 1], [2, 2], 0, i)
        for i in range(6)
    ]
    batches = plan_batches_for(prepared, token_budget=2 * 12 + 1)  # fits one question (2 rows x 12)
    assert all(len(b) == 1 for b in batches)
    batches = plan_batches_for(prepared, max_questions=3)
    assert [len(b) for b in batches] == [3, 3]
    batches = plan_batches_for(prepared, token_budget=4 * 12, max_questions=4)
    assert [len(b) for b in batches] == [2, 2, 2]  # 2 questions fit (4 rows x 12 = 48 <= 48)
    # short final batch
    batches = plan_batches_for(prepared, max_questions=4)
    assert [len(b) for b in batches] == [4, 2]


def test_cache_roundtrip(tmp=None):
    with tempfile.TemporaryDirectory() as d:
        cache = PreparedCache(d)
        # test save/load directly (building a fingerprint via the public
        # function needs a real bundle dir)
        prepared = [PreparedExample("multiple_choice", [[1, 2, 3], [1, 2, 4]], [2, 2], [3, 3], 1, 0)]
        cache.save("deadbeef", "multiple_choice", prepared)
        loaded = cache.load("deadbeef")
        assert loaded[0].tokens == [[1, 2, 3], [1, 2, 4]]
        assert loaded[0].starts == [2, 2] and loaded[0].gold == 1
        assert cache.load("nonexistent") is None


def test_selected_head_matches_full_forward():
    torch.manual_seed(1)
    model = DummyLM().eval()
    adapter = GPTLabAdapter(model)
    ids = torch.randint(2, 100, (3, 20))
    with torch.inference_mode():
        full_l, full_p = adapter.forward_full(ids)
        flat = torch.tensor([0, 3, 19 - 1, 20 + 5, 2 * 20 + 18])
        sel_l, sel_p = adapter.forward_selected(ids, flat)
        assert torch.equal(sel_p, full_p.view(-1)[flat])
        # GEMM shape differs ((B,T,V) vs (1,N,V)) so allow tiny reduction-order drift
        assert torch.allclose(sel_l, full_l.view(-1)[flat], atol=1e-6, rtol=1e-6)


def test_single_token_mixed_batch_preserves_prompt_indices_and_option_order():
    """Regression: a mixed eligible/ineligible MC batch must score the eligible
    question against ITS OWN prompt row (eligible-list position), in option
    order. Previously base_flat[qi] used the batch question index -> IndexError
    or a wrong prompt row."""
    torch.manual_seed(0)
    model = DummyLM().eval()
    adapter = GPTLabAdapter(model)
    prompt = [1, 5, 6, 7, 8]
    q_inelig = PreparedExample("multiple_choice", [prompt + [10, 11], prompt + [12]],
                               [5, 5], [7, 6], gold=0, idx=0)  # 2-token option -> ineligible
    q_elig = PreparedExample("multiple_choice",
                             [prompt + [20], prompt + [21], prompt + [22], prompt + [23]],
                             [5, 5, 5, 5], [6, 6, 6, 6], gold=1, idx=1)
    batch = [q_inelig, q_elig]
    res = score_batch_single_token(adapter, batch, 1, "cpu")
    ref = [score_batch_batched(adapter, [ex], 1, "cpu")[0] for ex in batch]
    for r, rf in zip(res, ref):
        assert r["winner"] == rf["winner"] and r["correct"] == rf["correct"]
        assert len(r["mean_nll"]) == len(rf["mean_nll"])
        for a, b in zip(r["mean_nll"], rf["mean_nll"]):
            assert abs(a - b) < 1e-6, (r["mean_nll"], rf["mean_nll"])
    # option order preserved: per-option NLLs match the reference row order
    assert all(abs(a - b) < 1e-6 for a, b in zip(res[1]["mean_nll"], ref[1]["mean_nll"]))


def test_evaluate_restores_model_state_even_on_exception():
    """evaluate runs in eval mode under inference_mode and restores the prior
    training state afterwards — also when the evaluation raises."""
    from core_eval import CoreEvaluator
    from gptlab_glue import GPTLabAdapter
    with tempfile.TemporaryDirectory() as d:
        _make_bundle(os.path.join(d, "eval_bundle"))
        torch.manual_seed(0)
        model = DummyLM()
        model.train()  # prior state: training
        adapter = GPTLabAdapter(model)
        adapter.max_seq_len = 64
        ev = CoreEvaluator(d, cache_dir=os.path.join(d, "c"), strategy="reference",
                           task_labels={"mc_task"})
        saw_eval = {}
        orig_forward = model.forward

        def spy(*a, **k):
            saw_eval["training_during"] = model.training
            return orig_forward(*a, **k)

        model.forward = spy
        try:
            res = ev.evaluate(adapter, ToyTokenizer(), torch.device("cpu"), max_per_task=4,
                              tokenizer_fp="toy")
            assert saw_eval["training_during"] is False  # eval() during evaluation
            assert model.training is True  # restored after
            assert "core/core" in res

            class Boom(torch.nn.Module):
                def forward(self, *a, **k):
                    raise RuntimeError("boom")

            boom = Boom()
            boom.train()  # prior state: training
            bad = GPTLabAdapter(boom)
            bad.max_seq_len = 64
            try:
                ev.evaluate(bad, ToyTokenizer(), torch.device("cpu"), max_per_task=4,
                            tokenizer_fp="toy")
                raise AssertionError("must propagate")
            except RuntimeError as e:
                assert "boom" in str(e)
            assert boom.training is True  # the raising model's state restored too
        finally:
            model.forward = orig_forward


def test_distributed_helpers_single_process():
    from core_eval.strategies import discover_rank_world, shard_indices, reduce_correct_total
    assert discover_rank_world(0, 1) == (0, 1)  # no dist initialized here
    assert shard_indices(10, 0, 1) == list(range(10))
    assert shard_indices(10, 1, 3) == [1, 4, 7]
    correct = torch.tensor([1.0, 0.0, 1.0])
    c, total = reduce_correct_total(correct, torch.device("cpu"))
    assert torch.equal(c, correct) and total == 3.0  # no-op without dist


def test_plan_batches_max_rows():
    prepared = [
        PreparedExample("multiple_choice", [[1] * 10, [1] * 12], [1, 1], [2, 2], 0, i)
        for i in range(6)
    ]
    batches = plan_batches_for(prepared, max_rows=4)
    for b in batches:
        rows = sum(prepared[q].num_options for q in b)
        assert rows <= 4, (b, rows)
    assert sum(len(b) for b in batches) == 6


def test_crop_info_tracked_and_cached():
    from core_eval.data import crop_info_for, prepare_task, PreparedCache
    # clamp changes spans when the stock shift would go below 1
    info = crop_info_for([[1, 2, 3, 4, 5, 6]], [1], [6], 4, clamp=True)
    assert info == {"rows_cropped": 1, "spans_shifted": 1, "spans_clamped": 1}
    info2 = crop_info_for([[1, 2, 3, 4, 5, 6]], [3], [6], 4, clamp=False)
    assert info2 == {"rows_cropped": 1, "spans_shifted": 1, "spans_clamped": 0}
    tok = ToyTokenizer()
    data = [make_item_mc() for _ in range(3)]
    prepared = prepare_task(tok, data, META_MC, max_seq_len=8, clamp_crop=True, track_crop=True)
    assert all(p.info is not None for p in prepared)
    with tempfile.TemporaryDirectory() as d:
        cache = PreparedCache(d)
        cache.save("cafe", "multiple_choice", prepared)
        loaded = cache.load("cafe")
        assert loaded[0].info == prepared[0].info


def test_layout_stats_accounting():
    from core_eval.strategies import LayoutStats
    st = LayoutStats()
    st.add(2, 10, 18)
    st.add(4, 12, 40)
    d = st.as_dict()
    assert d == {"forwards": 2, "rows": 6, "tokens_padded": 68, "tokens_real": 58,
                 "projected_rows": 68}
    st2 = LayoutStats()
    st2.add(2, 10, 18, projected=3)
    assert st2.as_dict()["projected_rows"] == 3


def test_kernel_loader_and_backend_dispatch_records():
    from core_eval import kernel_capability_report, hopper
    rep = kernel_capability_report(torch.device("cpu"))
    assert rep["cuda"] is False and rep["hopper"] is False
    assert "fallback" in str(rep["fa3_varlen"])
    caps = hopper.hopper_capabilities(torch.device("cpu"))
    assert set(caps["backend_dispatch"]) == set(hopper.BACKENDS) == \
        {"torch", "fa3_varlen", "fa4_varlen", "paged_fa3_stock", "shared_prefix_fa3"}
    assert caps["backend_dispatch"]["torch"]["status"] == "dispatched"
    for name in ("fa3_varlen", "fa4_varlen", "paged_fa3_stock", "shared_prefix_fa3"):
        assert caps["backend_dispatch"][name]["status"] == "fallback"
        assert caps["backend_dispatch"][name]["reason"]
        # off-Hopper rejections are classified as expected, not Hopper failures
        assert caps["backend_dispatch"][name]["classification"] == \
            "expected_off_hopper_rejection"
    fn, rec = hopper.resolve_backend("fa3_varlen", torch.device("cpu"))
    assert rec["status"] == "fallback" and ("sm90" in rec["reason"] or "CUDA" in rec["reason"])
    # unknown backend: wrong_backend classification, strict raises
    _fn, rec = hopper.resolve_backend("nope", torch.device("cpu"))
    assert rec["classification"] == "wrong_backend"
    try:
        hopper.resolve_backend("nope", torch.device("cpu"), strict=True)
        raise AssertionError("strict must raise on unknown backend")
    except RuntimeError:
        pass


def test_hopper_sibling_perturbation_isolated():
    """Change one answer (branch token); siblings' attention outputs must not change."""
    from core_eval.hopper import build_layout, varlen_attention_torch
    prompt = [1, 5, 6, 7, 8]
    q = PreparedExample("multiple_choice",
                        [prompt + [20], prompt + [21], prompt + [22], prompt + [23]],
                        [5, 5, 5, 5], [6, 6, 6, 6], gold=1, idx=0)
    layout = build_layout([q])
    torch.manual_seed(0)
    T, H, D = layout.width, 2, 8
    qq = torch.randn(1, T, H, D)
    kk = torch.randn(1, T, H, D)
    vv = torch.randn(1, T, H, D)
    out = varlen_attention_torch(qq, kk, vv, layout)
    # perturb branch of option 2 only (last packed tokens)
    seg2 = [s for s in layout.segments if s.kind == "branch" and s.option == 2][0]
    qq2 = qq.clone(); kk2 = kk.clone(); vv2 = vv.clone()
    qq2[0, seg2.start] += 10.0
    kk2[0, seg2.start] += 10.0
    vv2[0, seg2.start] += 10.0
    out2 = varlen_attention_torch(qq2, kk2, vv2, layout)
    for seg in layout.segments:
        if seg.kind == "branch" and seg.option != 2 or seg.kind == "prompt":
            a = out[0, seg.start:seg.start + seg.length]
            b = out2[0, seg.start:seg.start + seg.length]
            assert torch.equal(a, b), f"segment {seg.seg_id} changed though not perturbed"


def test_packed_oracle_matches_independent_causal_sequences():
    """Mathematical contract of DIRECT CONTIGUOUS packed shared-prefix attention
    (the torch oracle over SharedPrefixLayout): for every segment, each query
    attends exactly to its own causal history plus the shared prompt — never to
    sibling branches or other questions — with branch-local positions, GQA,
    native scale, softcap and sliding window preserved. Outputs are checked
    against independent causal attention over each segment's logical sequence
    (built from the original example rows, not from layout.kv_index)."""
    import math
    from core_eval.hopper import build_layout, varlen_attention_torch
    prompt1 = [1, 5, 6, 7, 8]
    q1 = PreparedExample("multiple_choice",
                         [prompt1 + [20], prompt1 + [21, 22], prompt1 + [23, 24, 25], prompt1 + [26]],
                         [5, 5, 5, 5], [6, 7, 8, 6], gold=1, idx=0)
    prompt2 = [2, 9, 9]
    q2 = PreparedExample("multiple_choice",
                         [prompt2 + [30, 31], prompt2 + [32]],
                         [3, 3], [5, 4], gold=0, idx=1)
    q3 = PreparedExample("language_modeling", [[40, 41, 42, 43]], [1], [4], gold=0, idx=2)
    prepared = [q1, q2, q3]
    layout = build_layout(prepared)
    torch.manual_seed(0)
    T, H, Hk, D = layout.width, 4, 2, 8
    qq = torch.randn(1, T, H, D)
    kk = torch.randn(1, T, Hk, D)
    vv = torch.randn(1, T, Hk, D)

    def ref_causal(qs, ks, vs, scale, softcap, left):
        """Independent reference: standard bottom-right causal (+left window)
        attention over the FULL logical sequence, manual einsum path."""
        if ks.shape[1] != qs.shape[1]:  # GQA expand
            rep = qs.shape[1] // ks.shape[1]
            ks = ks.repeat_interleave(rep, dim=1)
            vs = vs.repeat_interleave(rep, dim=1)
        L, Lk = qs.shape[0], ks.shape[0]
        scores = torch.einsum("qhd,khd->hqk", qs.float(), ks.float()) * scale
        if softcap:
            scores = softcap * torch.tanh(scores / softcap)
        n = torch.arange(Lk)
        qabs = (Lk - L) + torch.arange(L)  # absolute position of each query
        allowed = n.unsqueeze(0) <= qabs.unsqueeze(1)
        if left is not None and left >= 0:
            allowed &= (qabs.unsqueeze(1) - n.unsqueeze(0) <= left)
        scores = scores.masked_fill(~allowed, float("-inf"))
        attn = scores.softmax(-1)
        return torch.einsum("hqk,khd->qhd", attn, vs.float())

    for scale, softcap, window in ((1.0 / math.sqrt(D), None, None),
                                   (0.5, 30.0, None),
                                   (1.0 / math.sqrt(D), 15.0, (2, 0))):
        out = varlen_attention_torch(qq, kk, vv, layout, window_size=window,
                                     n_kv_heads=Hk, softcap=softcap, softmax_scale=scale)
        left = window[0] if window else -1
        for seg in layout.segments:
            # logical sequence of this segment, built from the ORIGINAL rows
            if seg.kind == "row":
                logical = list(range(seg.start, seg.start + seg.length))
                q_rows = slice(0, seg.length)
            else:
                prompt_seg = next(s for s in layout.segments
                                  if s.question == seg.question and s.kind == "prompt")
                prefix = prompt_seg.length
                if seg.kind == "prompt":
                    logical = list(range(seg.start, seg.start + seg.length))
                    q_rows = slice(0, seg.length)
                else:  # branch: full original row = shared prompt + own suffix
                    logical = (list(range(prompt_seg.start, prompt_seg.start + prefix))
                               + list(range(seg.start, seg.start + seg.length)))
                    q_rows = slice(prefix, prefix + seg.length)
            ref = ref_causal(qq[0][logical], kk[0][logical], vv[0][logical],
                             scale, softcap, left)
            got = out[0, seg.start:seg.start + seg.length]
            assert torch.allclose(got.float(), ref[q_rows], atol=1e-5, rtol=1e-4), \
                (seg.seg_id, seg.kind, seg.option, scale, softcap, window)

    # cross-question isolation at the attention level: perturbing question 2's
    # packed tokens must not change question 1's (or the LM row's) outputs
    out = varlen_attention_torch(qq, kk, vv, layout)
    qq2, kk2, vv2 = qq.clone(), kk.clone(), vv.clone()
    for s in layout.segments:
        if s.question == 1:
            qq2[0, s.start] += 10.0
            kk2[0, s.start] += 10.0
            vv2[0, s.start] += 10.0
    out2 = varlen_attention_torch(qq2, kk2, vv2, layout)
    for seg in layout.segments:
        if seg.question != 1:
            assert torch.equal(out[0, seg.start:seg.start + seg.length],
                               out2[0, seg.start:seg.start + seg.length]), seg.seg_id


def test_fused_candidate_logits_matches_native_projection():
    from core_eval import scoring
    torch.manual_seed(2)
    model = DummyLM().eval()
    adapter = GPTLabAdapter(model)
    ids = torch.randint(2, 100, (2, 12))
    flat = torch.tensor([3, 11, 12 + 5])
    with torch.inference_mode():
        hidden = adapter.hidden_at(ids, flat)
        full = adapter.project_logits(ids, flat)          # (N, V) native projection
        targets = torch.tensor([7, 9, 11])
        cand = scoring.fused_candidate_logits(adapter, hidden, targets)
        assert torch.allclose(cand, full[torch.arange(3), targets], atol=1e-5, rtol=1e-5)
        # streaming LSE matches full-vocab logsumexp
        lse_stream = scoring.streaming_lse(adapter, hidden, chunk=16)
        lse_full = torch.logsumexp(full.float(), dim=-1)
        assert torch.allclose(lse_stream, lse_full, atol=1e-4, rtol=1e-5)
        nll = scoring.exact_nll_from(cand, lse_stream)
        nll_full = adapter.loss_from_logits(full, targets.view(1, -1))
        assert torch.allclose(nll, nll_full, atol=1e-4, rtol=1e-5)


def test_single_token_modes_agree_and_rank_matches_exact():
    from core_eval import scoring
    torch.manual_seed(3)
    model = DummyLM().eval()
    adapter = GPTLabAdapter(model)
    prompt = [1, 5, 6, 7, 8, 9]
    targets = [20, 21, 22, 23]  # four single-token answers sharing the prompt
    res = {}
    for mode in ("native", "candidate_rank", "candidate_exact"):
        res[mode] = scoring.score_single_token_batch(adapter, [prompt], [targets], 1, "cpu",
                                                     mode=mode)[0]
    winners = {m: r["winner"] for m, r in res.items()}
    assert len(set(winners.values())) == 1, winners  # rank mode == exact mode winner
    # exact NLLs match the full-projection reference on the same question
    rows = [prompt + [t] for t in targets]
    ex = PreparedExample("multiple_choice", rows, [len(prompt)] * len(targets),
                         [len(r) for r in rows], gold=0, idx=0)
    ref = score_batch_batched(adapter, [ex], 1, "cpu")[0]
    for mode in ("native", "candidate_exact"):
        for a, b in zip(res[mode]["mean_nll"], ref["mean_nll"]):
            assert abs(a - b) < 1e-4, (mode, res[mode]["mean_nll"], ref["mean_nll"])
    # near-tie detection
    nt = scoring.near_ties([1.0, 1.0 + 1e-9, 2.0])
    assert {i for i, _ in nt} == {0, 1}


if __name__ == "__main__":
    _fns = [(n, f) for n, f in sorted(globals().items())
            if n.startswith("test_") and callable(f)
            and not n.startswith("test_prefix_prefill_batched_suffix_matches")]
    for _n, _f in _fns:
        _f()
        print("ok", _n)
    print("all tests passed")


# -----------------------------------------------------------------------------
# Item 1: versioned HF dataset (synthetic bundle, hermetic)
# -----------------------------------------------------------------------------

def _make_bundle(d):
    import json as _json
    os.makedirs(os.path.join(d, "eval_data", "t"), exist_ok=True)
    rows = []
    for i in range(12):
        rows.append({"query": f"Q{i}?", "choices": ["a", "bb", "c"], "gold": i % 3})
    with open(os.path.join(d, "eval_data", "t", "mc.jsonl"), "w") as f:
        for r in rows:
            f.write(_json.dumps(r) + "\n")
    with open(os.path.join(d, "eval_data", "t", "lm.jsonl"), "w") as f:
        for i in range(12):
            f.write(_json.dumps({"context": f"ctx {i} ", "continuation": f" ans{i}"}) + "\n")
    with open(os.path.join(d, "core.yaml"), "w") as f:
        f.write("icl_tasks:\n"
                "- label: mc_task\n  dataset_uri: t/mc.jsonl\n  num_fewshot: [2]\n"
                "  icl_task_type: multiple_choice\n  continuation_delimiter: ' '\n"
                "- label: lm_task\n  dataset_uri: t/lm.jsonl\n  num_fewshot: [0]\n"
                "  icl_task_type: language_modeling\n")
    with open(os.path.join(d, "eval_meta_data.csv"), "w") as f:
        f.write("Eval Task,Random baseline\nmc_task,0.33\nlm_task,0.0\n")
    return d


def test_dataset_build_parity_and_rust_loader():
    import core_eval.dataset as DS
    import dataset.build as DB
    from core_eval import rust_loader
    with tempfile.TemporaryDirectory() as d:
        bundle = _make_bundle(os.path.join(d, "bundle"))
        out = os.path.join(d, "ds")
        man = DB.build_hf_dataset(bundle, out, configs={"cap4": 4, "full": -1})
        assert man["configs"]["cap4"]["num_rows"] == 8  # 2 tasks x 4
        assert man["configs"]["full"]["num_rows"] == 24
        assert man["revision"] and DS.dataset_revision(out) == man["revision"]
        # reproducible: rebuild -> identical revision
        man2 = DB.build_hf_dataset(bundle, out, configs={"cap4": 4, "full": -1})
        assert man2["revision"] == man["revision"]
        # stock parity (exact strings incl. whitespace/delimiters)
        rep = DB.stock_parity_check(bundle, out, "cap4")
        assert rep["parity"] and rep["rows_checked"] == 8, rep["mismatches"]
        # LM rows keep prompt-only AND full text
        rows = DS.load_dataset_rows(out, "cap4", task_label="lm_task", prefer_rust=False)
        assert all(len(r["options"]) == 2 for r in rows)
        assert rows[0]["options"][0] != rows[0]["options"][1]
        # rust loader == python loader (skip if the extension is not built)
        if rust_loader.available():
            rr = DS.load_dataset_rows(out, "cap4", task_label="mc_task", prefer_rust=True)
            rp = DS.load_dataset_rows(out, "cap4", task_label="mc_task", prefer_rust=False)
            assert rr == rp
        # prepare_from_rows == stock prepare_task on identical data
        from core_eval.data import load_task_data, load_tasks, task_meta_of, prepare_task
        task = [t for t in load_tasks(bundle) if t["label"] == "mc_task"][0]
        meta = task_meta_of(task)
        data, _ = load_task_data(bundle, meta, 4)
        p_stock = prepare_task(ToyTokenizer(), data, meta, 64, clamp_crop=True, track_crop=True)
        p_ds = DS.prepare_from_rows(ToyTokenizer(), rp if rust_loader.available() else
                                    DS.load_dataset_rows(out, "cap4", task_label="mc_task",
                                                         prefer_rust=False),
                                    64, clamp_crop=True, track_crop=True)
        assert len(p_stock) == len(p_ds)
        for a, b in zip(p_stock, p_ds):
            assert (a.tokens, a.starts, a.ends, a.gold, a.idx) == \
                   (b.tokens, b.starts, b.ends, b.gold, b.idx)
        # cache keys pin dataset revision/config
        from core_eval.data import fingerprint
        fp1 = fingerprint(bundle, meta, 4, "tok", 64, True)
        fp2 = fingerprint(bundle, meta, 4, "tok", 64, True, dataset_revision="r1",
                          dataset_config="cap4")
        fp3 = fingerprint(bundle, meta, 4, "tok", 64, True, dataset_revision="r2",
                          dataset_config="cap4")
        assert len({fp1, fp2, fp3}) == 3
        # redistribution: no license in the synthetic bundle -> staged
        st = DB.redistribution_status(bundle, out)
        assert st["redistribution_permitted"] is False
        assert "blocked" in st["action"] or "staged" in st["action"]


# -----------------------------------------------------------------------------
# Item 2: CUDA output-scoring kernel — guarded loader + reference semantics
# -----------------------------------------------------------------------------

def test_cuda_output_kernel_guarded():
    """Without a CUDA build the CUDA backend is unavailable and strict 'cuda'
    raises; the torch reference path still scores correctly."""
    from core_eval import scoring
    if not torch.cuda.is_available():
        assert scoring.cuda_output_kernel_available() is False
        assert scoring._resolve_backend("auto") == "torch"
        try:
            scoring._resolve_backend("cuda")
            raise AssertionError("strict cuda must raise without the built kernel")
        except RuntimeError:
            pass
    # torch reference path still agrees regardless of backend flag
    torch.manual_seed(4)
    model = DummyLM().eval()
    adapter = GPTLabAdapter(model)
    r = scoring.score_single_token_batch(adapter, [[1, 5, 6, 7, 8]], [[20, 21, 22, 23]],
                                         1, "cpu", mode="candidate_exact", backend="auto")[0]
    assert r["backend_used"] == ("cuda" if scoring.cuda_output_kernel_available() else "torch")
    assert len(r["mean_nll"]) == 4 and r["winner"] == int(torch.tensor(r["mean_nll"]).argmin())


# -----------------------------------------------------------------------------
# Item 3: prefix prefill + genuinely batched suffix scoring
# -----------------------------------------------------------------------------

def _tiny_hf_model():
    import sys as _sys
    _sys.modules.setdefault("kernels", None)
    from transformers import LlamaConfig, LlamaForCausalLM
    from core_eval import HFAdapter
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=257, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                      max_position_embeddings=512, tie_word_embeddings=False)
    m = LlamaForCausalLM(cfg).eval()
    return HFAdapter(m, max_seq_len=512)


def test_prefix_prefill_batched_suffix_real():
    import sys as _sys
    _sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
    from common import ByteTokenizer
    from core_eval.hopper import build_layout, score_packed
    from prefix_prefill import prefix_prefill_score_hf  # benchmark-only comparator
    from core_eval.strategies import score_batch_batched, LayoutStats

    adapter = _tiny_hf_model()
    tok = ByteTokenizer()
    pad = tok.get_bos_token_id()
    # one MC question: shared prompt, 4 options, UNEQUAL tail lengths
    prompt = [pad, 10, 11, 12, 13, 14]
    rows = [prompt + [30], prompt + [31, 32], prompt + [33, 34, 35], prompt + [36]]
    starts = [len(prompt)] * 4
    ends = [len(r) for r in rows]
    ex = PreparedExample("multiple_choice", rows, starts, ends, gold=1, idx=0)
    with torch.inference_mode():
        ref = score_batch_batched(adapter, [ex], pad, "cpu")[0]
        st = LayoutStats()
        pf = prefix_prefill_score_hf(adapter, [ex], pad, "cpu", max_rows=2, stats=st)[0]
        packed = score_packed(adapter, [ex], build_layout([ex]), pad, "cpu")[0]
    for cand in (pf, packed):
        assert cand["winner"] == ref["winner"] and cand["correct"] == ref["correct"]
        assert all(abs(a - b) < 1e-4 for a, b in zip(cand["mean_nll"], ref["mean_nll"]))
    # batched: 1 prefill + ceil(4/2)=2 suffix forwards = 3 forwards total
    assert st.as_dict()["forwards"] == 3, st.as_dict()
    assert st.as_dict()["rows"] == 1 + 2 + 2

    # perturbation: change option 0's tail token -> only option 0's NLL changes
    rows2 = [list(r) for r in rows]
    rows2[0][-1] = (rows2[0][-1] + 7) % 250 + 2
    ex2 = PreparedExample("multiple_choice", rows2, starts, ends, gold=1, idx=0)
    with torch.inference_mode():
        pf0 = prefix_prefill_score_hf(adapter, [ex], pad, "cpu")[0]
        pf1 = prefix_prefill_score_hf(adapter, [ex2], pad, "cpu")[0]
    changed = [i for i, (a, b) in enumerate(zip(pf0["mean_nll"], pf1["mean_nll"])) if a != b]
    assert changed == [0], changed


# -----------------------------------------------------------------------------
# Item 4: strict dispatch + pinned kernel revision
# -----------------------------------------------------------------------------

def test_strict_dispatch_reaches_kernel_entry():
    from core_eval import hopper
    adapter = _tiny_hf_model()
    from core_eval.data import PreparedExample as PE
    prompt = [1, 5, 6, 7]
    ex = PE("multiple_choice", [prompt + [20], prompt + [21]], [4, 4], [5, 5], 0, 0)
    layout = hopper.build_layout([ex])
    # strict: fa3_varlen kernel entry is reached and raises its own precondition
    hopper.DISPATCH_LOG.clear()
    try:
        hopper.score_packed(adapter, [ex], layout, 1, torch.device("cpu"),
                            backend="fa3_varlen", strict=True)
        raise AssertionError("strict fa3_varlen must raise off-Hopper")
    except RuntimeError as e:
        assert "fa3_varlen" in str(e)
    assert any(e["backend"] == "fa3_varlen" and e["status"] == "entered"
               for e in hopper.DISPATCH_LOG)
    # non-strict torch runs end to end and logs entries
    hopper.DISPATCH_LOG.clear()
    res = hopper.score_packed(adapter, [ex], layout, 1, torch.device("cpu"), backend="torch")
    assert res[0]["winner"] in (0, 1)
    assert any(e["backend"] == "torch" and e["status"] == "entered" for e in hopper.DISPATCH_LOG)
    # resolve_backend strict raises on fallback
    try:
        hopper.resolve_backend("fa4_varlen", torch.device("cpu"), strict=True)
        raise AssertionError("must raise")
    except RuntimeError:
        pass


def test_kernel_loader_stock_backends_and_pinned_get_kernel():
    """kernel_loader exposes only the STOCK FA3/FA4 varlen APIs (no precompiled
    artifact is loaded; the shared_fa3 prototype is a benchmark reference), and
    the output-scoring kernel is loaded via kernels.get_kernel at the pinned
    revision (OUTPUT_KERNEL_REVISION)."""
    import sys as _sys
    import types
    from core_eval import kernel_loader, scoring

    # stock FA3 varlen: non-Hopper raises with the fallback reason, no Hub load
    if not torch.cuda.is_available():
        try:
            kernel_loader.load_fa3_varlen(torch.device("cpu"))
            raise AssertionError("must raise off-Hopper")
        except RuntimeError as e:
            assert "Hopper" in str(e)
        assert not hasattr(kernel_loader, "KERNEL_ARTIFACT_REVISION")

    # output-scoring kernel: get_kernel(repo, revision=pinned) when published
    calls = {}

    class FakeKernel:
        def candidate_logits(self, *a, **k):
            return torch.zeros(1)

    fake = types.ModuleType("kernels")

    def get_kernel(repo_id, *, revision=None, **k):
        calls["repo_id"] = repo_id
        calls["revision"] = revision
        return FakeKernel()
    fake.get_kernel = get_kernel
    _sys.modules["kernels"] = fake
    old_rev, old_out = scoring.OUTPUT_KERNEL_REVISION, scoring._cuda_out
    scoring.OUTPUT_KERNEL_REVISION = "abc123"
    scoring._cuda_out = None
    try:
        assert scoring.cuda_output_kernel_available() is True
        assert calls == {"repo_id": "core-eval/output-scoring", "revision": "abc123"}, calls
        assert scoring._resolve_backend("cuda") == "cuda"
        assert scoring._resolve_backend("auto") == "cuda"
    finally:
        scoring.OUTPUT_KERNEL_REVISION, scoring._cuda_out = old_rev, old_out
        del _sys.modules["kernels"]
    # unpinned (not yet published): unavailable, strict cuda raises, auto=torch
    assert scoring.OUTPUT_KERNEL_REVISION is None
    assert scoring.cuda_output_kernel_available() is False
    assert scoring._resolve_backend("auto") == "torch"
    try:
        scoring._resolve_backend("cuda")
        raise AssertionError("strict cuda must raise when unloadable")
    except RuntimeError as e:
        assert "get_kernel" in str(e)

