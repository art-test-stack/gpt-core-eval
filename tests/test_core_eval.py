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

from core_eval.model import GPTLabAdapter
from core_eval.strategies import plan_batches_for, score_batch_batched
from core_eval.data import PreparedCache, fingerprint
from core_eval.strategies import score_batch_selected, score_batch_single_token
from core_eval.data import (PreparedExample, batch_sequences_lm, batch_sequences_mc,
                               batch_sequences_schema, crop_to_max_seq_len,
                               find_common_length, prepare_example, shared_prompt_single_token,
                               stack_sequences)
from core_eval.strategies import score_question_reference
from core_eval.strategies import first_argmin


class DummyLM(torch.nn.Module):
    """Minimal model with GPT-Lab's call signature for testing.

    Causal by construction (position i only sees tokens <= i via a cumulative
    mixing), with an lm_head, loss_fn and max_seq_len like DenseTransformer.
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


def test_common_length_and_spans():
    toks = [[1, 2, 3, 4], [1, 2, 3, 5], [1, 2, 9, 9]]
    assert find_common_length(toks, "left") == 2
    assert find_common_length(toks, "right") == 0
    assert find_common_length([[1, 2], [1, 2]], "left") == 2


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
    ref = [score_question_reference(adapter, ex, pad, device) for ex in prepared]
    batched = score_batch_batched(adapter, prepared, pad, device)
    selected = score_batch_selected(adapter, prepared, pad, device)
    single = score_batch_single_token(adapter, prepared, pad, device)
    for r, b, s, t in zip(ref, batched, selected, single):
        assert r[0] == b["correct"] == s["correct"] == t["correct"], (r, b, s, t)
        assert r[2] == b["winner"] == s["winner"] == t["winner"]
        for a, bb, ss, tt in zip(r[1], b["mean_nll"], s["mean_nll"], t["mean_nll"]):
            assert a == bb == ss == tt, (r[1], b["mean_nll"], s["mean_nll"], t["mean_nll"])
    return ref


def test_strategies_bitwise_agree_mc_schema_lm():
    torch.manual_seed(0)
    model = DummyLM().eval()
    _strategies_agree(model, ToyTokenizer())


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
    assert [len(b) for b in batches] == [2, 2, 2]  # 2 questions fit (4 rows x 12 = 48 > 48? no: 4*12=48 <= 48)
    # short final batch
    batches = plan_batches_for(prepared, max_questions=4)
    assert [len(b) for b in batches] == [4, 2]


def test_first_argmin_tie():
    assert first_argmin([1.0, 1.0, 2.0]) == 0
    assert first_argmin(torch.tensor([2.0, 1.0, 1.0])) == 1


def test_cache_roundtrip(tmp=None):
    with tempfile.TemporaryDirectory() as d:
        cache = PreparedCache(d)
        fp = fingerprint.__wrapped__ if hasattr(fingerprint, "__wrapped__") else None
        # build a fingerprint via the public function with a fake bundle dir is
        # heavy; instead test save/load directly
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


if __name__ == "__main__":
    test_common_length_and_spans()
    test_prepare_mc_schema_lm_stock_order()
    test_cropping_shifts_spans()
    test_fewshot_sampling_matches_stock_seed()
    test_single_token_eligibility()
    test_strategies_bitwise_agree_mc_schema_lm()
    test_batching_plan_token_budget()
    test_first_argmin_tie()
    test_cache_roundtrip()
    test_selected_head_matches_full_forward()
    print("all tests passed")
