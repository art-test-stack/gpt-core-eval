"""Regressions for the two output-scoring operations (core_eval.scoring).

  1. exact conditional NLL (normalized) is the ONLY op for arbitrary predictor
     positions — candidate-only ranking must never rank multi-token/schema
     options by unnormalized logits from different states;
  2. padded vocab rows are excluded from the LSE (native trimming);
  3. native projection rounding to the head dtype (bf16) before the FP32 loss;
  4. the shared full-vocab LSE is computed ONCE for exact scoring and NEVER
     for candidate-only ranking.

Run: python -m pytest tests/test_scoring_ops.py
"""

import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
sys.path.insert(0, os.path.dirname(__file__))

from test_core_eval import DummyLM, PreparedExample  # noqa: E402
from gptlab_glue import GPTLabAdapter  # noqa: E402  (benchmarks-side glue)
from core_eval import scoring  # noqa: E402
from core_eval.data import stack_sequences  # noqa: E402
from core_eval.strategies import score_batch_selected  # noqa: E402


def _adapter(model):
    a = GPTLabAdapter(model)
    a.max_seq_len = 64
    return a


def test_head_metadata_required_not_guessed():
    """Head behavior comes from the adapter's explicit head_metadata(); an
    adapter without it is rejected instead of probed by attribute names."""
    class Bare:
        model = SimpleNamespace()  # no lm_head, no vocab_size
    try:
        scoring._head_parts(Bare())
        raise AssertionError("adapter without head_metadata must be rejected")
    except AttributeError as e:
        assert "head_metadata" in str(e)


def test_candidate_rank_never_ranks_multitoken_states():
    """Find a multi-token question where unnormalized (-logit) ranking and
    exact NLL ranking DISAGREE, then assert the scorer uses exact NLL (kind
    "nll", winner == exact == native) even when candidate_rank is requested."""
    prompt = [1, 5, 6, 7]
    opt_a, opt_b = [20, 21, 22], [30, 31]  # different lengths -> different states
    rows = [prompt + opt_a, prompt + opt_b]
    found = None
    for seed in range(100):
        torch.manual_seed(seed)
        model = DummyLM(vocab=128, d=32).eval()
        adapter = _adapter(model)
        ex = PreparedExample("multiple_choice", rows, [len(prompt)] * 2,
                             [len(r) for r in rows], gold=0, idx=0)
        ids = stack_sequences(rows, 1)
        width = ids.size(1)
        flat = torch.tensor([r * width + c for r in range(2)
                             for c in range(len(prompt) - 1, len(rows[r]) - 1)])
        tgts = ids.view(-1)[flat + 1].contiguous()
        with torch.inference_mode():
            hidden = adapter.hidden_at(ids, flat)
            cand = scoring.fused_candidate_logits(adapter, hidden, tgts)
            nll, _, _ = scoring.score_positions(adapter, ids, flat, tgts)
        na = len(opt_a)
        mean_rank = [float((-cand[:na]).mean()), float((-cand[na:]).mean())]
        mean_exact = [float(nll[:na].mean()), float(nll[na:].mean())]
        if mean_rank.index(min(mean_rank)) != mean_exact.index(min(mean_exact)):
            found = (model, adapter, ex, mean_rank, mean_exact)
            break
    assert found is not None, "need a case where unnormalized and exact rankings differ"
    model, adapter, ex, mean_rank, mean_exact = found
    rank_winner = mean_rank.index(min(mean_rank))
    exact_winner = mean_exact.index(min(mean_exact))
    assert rank_winner != exact_winner  # the case really distinguishes the two ops
    with torch.inference_mode():
        r_rank = score_batch_selected(adapter, [ex], 1, "cpu", score_mode="candidate_rank")[0]
        r_exact = score_batch_selected(adapter, [ex], 1, "cpu", score_mode="candidate_exact")[0]
        r_native = score_batch_selected(adapter, [ex], 1, "cpu", score_mode="native")[0]
    assert r_rank["kind"] == "nll" and r_exact["kind"] == "nll"
    assert r_rank["winner"] == r_exact["winner"] == r_native["winner"] == exact_winner


def test_padded_vocab_rows_excluded_from_lse():
    """Head weight may have padded rows beyond the trimmed vocab; they must
    not enter the LSE (native trims logits[..., :vocab_size])."""
    torch.manual_seed(0)
    model = DummyLM(vocab=64, d=16).eval()
    model.vocab_size = 60  # native forward trims to 60
    adapter = _adapter(model)
    ids = torch.randint(2, 60, (2, 8))
    flat = torch.tensor([0, 9])
    tg = ids.view(-1)[flat + 1]
    with torch.inference_mode():
        hidden = adapter.hidden_at(ids, flat)
        # padded rows aligned with the hidden direction: they WOULD dominate
        # the LSE if the trimmed vocab were not applied
        with torch.no_grad():
            model.lm_head.weight.data[60:] = 1e3 * hidden[0].float()
        lse = scoring.streaming_lse(adapter, hidden)
        lse_ref = torch.logsumexp(hidden.float() @ model.lm_head.weight[:60].float().t(), dim=-1)
        lse_untrimmed = torch.logsumexp(
            hidden.float() @ model.lm_head.weight.float().t(), dim=-1)
        nll, kind, _ = scoring.score_positions(adapter, ids, flat, tg)
        ref_losses, _ = adapter.forward_selected(ids, flat)  # native trims in forward
    assert torch.allclose(lse, lse_ref, atol=1e-4), (lse, lse_ref)
    assert not torch.allclose(lse, lse_untrimmed, atol=1e-2)  # test really distinguishes
    assert kind == "nll"
    assert torch.allclose(nll, ref_losses, atol=1e-4), (nll, ref_losses)


def test_bf16_projection_rounding_preserved():
    """With a bf16 head, fused candidate logits must be the fp32 dot ROUNDED to
    bf16 (native projection rounding) — not the raw fp32 dot — and the exact
    NLL must track the native selected CE."""
    torch.manual_seed(0)
    model = DummyLM(vocab=64, d=32).to(torch.bfloat16).eval()
    adapter = _adapter(model)
    ids = torch.randint(2, 60, (2, 8))
    flat = torch.tensor([0, 9])
    tg = ids.view(-1)[flat + 1]
    with torch.inference_mode():
        hidden = adapter.hidden_at(ids, flat)
        assert hidden.dtype == torch.bfloat16
        cand = scoring.fused_candidate_logits(adapter, hidden, tg)
        fp32_dot = (hidden.float() * model.lm_head.weight[tg].float()).sum(-1)
        # the contract: round to the head dtype before the fp32 loss
        assert torch.equal(cand, fp32_dot.to(torch.bfloat16).float())
        assert not torch.allclose(cand, fp32_dot, atol=1e-6)  # rounding is really applied
        # same ballpark as the native bf16 head projection
        logits = adapter.project_logits(ids, flat)
        assert torch.allclose(cand, logits[torch.arange(2), tg].float(), rtol=0.05, atol=0.05)
        lse = scoring.streaming_lse(adapter, hidden)
        lse_native = torch.logsumexp(logits.float(), dim=-1)
        assert torch.allclose(lse, lse_native, rtol=0.05, atol=0.05)
        nll, _, _ = scoring.score_positions(adapter, ids, flat, tg)
        ref_losses, _ = adapter.forward_selected(ids, flat)
    assert torch.allclose(nll.float(), ref_losses.float(), rtol=0.05, atol=0.05)


def test_shared_lse_once_for_exact_and_never_for_rank():
    """Exact single-token scoring computes ONE streamed full-vocab LSE for the
    whole batch of question rows (each row's LSE shared across its options);
    candidate_rank and native never compute it."""
    torch.manual_seed(0)
    adapter = _adapter(DummyLM().eval())
    prompts = [[1, 5, 6, 7, 8], [1, 9, 10, 11], [1, 5, 6, 7, 12, 13, 14]]
    targets_per_q = [[20, 21, 22, 23], [30, 31], [40, 41, 42]]
    calls = {"n": 0}
    orig = scoring.streaming_lse

    def counting(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)

    scoring.streaming_lse = counting
    try:
        with torch.inference_mode():
            r_exact = scoring.score_single_token_batch(
                adapter, prompts, targets_per_q, 1, "cpu", mode="candidate_exact")
            n_exact = calls["n"]
            calls["n"] = 0
            r_rank = scoring.score_single_token_batch(
                adapter, prompts, targets_per_q, 1, "cpu", mode="candidate_rank")
            n_rank = calls["n"]
            calls["n"] = 0
            scoring.score_single_token_batch(
                adapter, prompts, targets_per_q, 1, "cpu", mode="native")
            n_native = calls["n"]
    finally:
        scoring.streaming_lse = orig
    assert n_exact == 1, n_exact  # one LSE pass over all E question rows, shared per row
    assert n_rank == 0, n_rank    # candidate-only ranking never computes the full-vocab LSE
    assert n_native == 0          # native mode uses the head's own logits
    assert [r["winner"] for r in r_rank] == [r["winner"] for r in r_exact]
    assert all(r["kind"] == "nll" for r in r_exact)
    assert all(r["kind"] == "ranking_proxy" for r in r_rank)
