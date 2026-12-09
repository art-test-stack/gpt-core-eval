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


def test_repeat_interleave_needs_tensor_counts():
    """Regression: repeat_interleave(repeats=...) rejects a Python list; the
    scoring helper must pass a tensor."""
    hidden = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    try:
        hidden.repeat_interleave([2, 1, 2], dim=0)
        raise AssertionError("list repeats must be rejected by torch")
    except TypeError:
        pass
    out = scoring._expand_rows_per_choice(hidden, [2, 1, 2])
    assert out.shape == (5, 2)
    assert torch.equal(out, hidden.repeat_interleave(
        torch.tensor([2, 1, 2], dtype=torch.long), dim=0))


def test_cuda_branch_routes_lse_once_per_state():
    """CPU-deterministic routing check for the CUDA branch (no GPU): inject a
    recording fake for the kernel module and bypass only the device check, so
    the real trim/validation and the real branch logic run. Exact mode must
    compute ONE full-vocab LSE over the E unique prompt states (never per
    choice); rank mode must not compute any LSE."""
    torch.manual_seed(0)
    adapter = _adapter(DummyLM().eval())
    prompts = [[1, 5, 6, 7, 8], [1, 9, 10, 11], [1, 5, 6, 7, 12, 13, 14]]
    targets_per_q = [[20, 21, 22, 23], [30, 31], [40, 41, 42]]

    class FakeCudaOut:
        def __init__(self):
            self.calls = []

        def _head(self, x, hidden_dtype, softcap):
            x = scoring._round_head(x, hidden_dtype)
            return scoring._apply_softcap_head(x, softcap, hidden_dtype)

        def candidate_logits(self, hidden, weight, targets, bias, softcap):
            self.calls.append(("candidate_logits", hidden.shape[0], targets.numel()))
            acc = (hidden.float() * weight[targets].float()).sum(-1)
            if bias.numel():
                acc = acc + bias[targets].float()
            return self._head(acc, hidden.dtype, softcap)

        def streaming_lse(self, hidden, weight, bias, softcap):
            self.calls.append(("streaming_lse", hidden.shape[0]))
            x = hidden.float() @ weight.float().t()
            if bias.numel():
                x = x + bias.float()
            x = self._head(x, hidden.dtype, softcap)
            return torch.logsumexp(x, dim=-1)

        def fused_candidate_nll(self, hidden, weight, targets, bias, softcap, exact):
            self.calls.append(("fused_candidate_nll", hidden.shape[0], bool(exact)))
            c = self.candidate_logits(hidden, weight, targets, bias, softcap)
            if not exact:
                return -c
            return self.streaming_lse(hidden, weight, bias, softcap) - c

    fake = FakeCudaOut()
    real_out, real_args = scoring._cuda_out, scoring._cuda_head_args
    scoring._cuda_out = fake
    # bypass only the GPU device check; keep the real trim/validation logic
    scoring._cuda_head_args = lambda a, h, s: scoring._head_args_trimmed(a, h, s)
    try:
        with torch.inference_mode():
            r_exact = scoring.score_single_token_batch(
                adapter, prompts, targets_per_q, 1, "cpu", mode="candidate_exact",
                backend="cuda")
            calls_exact = list(fake.calls)
            fake.calls.clear()
            r_rank = scoring.score_single_token_batch(
                adapter, prompts, targets_per_q, 1, "cpu", mode="candidate_rank",
                backend="cuda")
            calls_rank = list(fake.calls)
            # torch reference for value comparison
            t_exact = scoring.score_single_token_batch(
                adapter, prompts, targets_per_q, 1, "cpu", mode="candidate_exact",
                backend="torch")
            t_rank = scoring.score_single_token_batch(
                adapter, prompts, targets_per_q, 1, "cpu", mode="candidate_rank",
                backend="torch")
    finally:
        scoring._cuda_out, scoring._cuda_head_args = real_out, real_args

    E, total_c = 3, sum(len(t) for t in targets_per_q)
    assert ("candidate_logits", total_c, total_c) in calls_exact
    assert ("streaming_lse", E) in calls_exact            # ONE LSE pass over the E states
    assert sum(1 for c in calls_exact if c[0] == "streaming_lse") == 1
    assert not any(c[0] == "fused_candidate_nll" for c in calls_exact)
    assert all(r["backend_used"] == "cuda" and r["kind"] == "nll" for r in r_exact)
    # rank mode: candidate logits only, NO full-vocab LSE at all
    assert ("candidate_logits", total_c, total_c) in calls_rank
    assert not any(c[0] in ("streaming_lse", "fused_candidate_nll") for c in calls_rank)
    assert all(r["kind"] == "ranking_proxy" for r in r_rank)
    # values agree with the torch reference path
    for a, b in zip(r_exact, t_exact):
        assert a["winner"] == b["winner"]
        assert all(abs(x - y) < 1e-5 for x, y in zip(a["mean_nll"], b["mean_nll"]))
    for a, b in zip(r_rank, t_rank):
        assert a["winner"] == b["winner"]
        assert all(abs(x - y) < 1e-5 for x, y in zip(a["mean_nll"], b["mean_nll"]))


def test_bf16_softcap_applied_in_head_dtype():
    """Regression for the precision contract: gpt-lab@3a2b132 model/gpt.py
    applies softcap * tanh(logits / softcap) on the HEAD-DTYPE (bf16) logits
    BEFORE logits.float(); the custom scorer must reproduce that, not an fp32
    softcap."""
    torch.manual_seed(0)
    model = DummyLM(vocab=64, d=32).to(torch.bfloat16).eval()
    model.softcap = 2.0  # small cap: mid-range tanh, bf16 rounding matters
    adapter = _adapter(model)
    ids = torch.randint(2, 60, (2, 8))
    flat = torch.tensor([0, 9])
    tg = ids.view(-1)[flat + 1]
    with torch.inference_mode():
        hidden = adapter.hidden_at(ids, flat)
        assert hidden.dtype == torch.bfloat16
        # native reference: lm_head (bf16) -> trim -> softcap in bf16 -> float -> CE
        logits = model.lm_head(hidden)[:, : model.vocab_size]
        sc = model.softcap
        logits_native = (sc * torch.tanh(logits / sc)).float()  # bf16 ops, then upcast
        ref = torch.nn.functional.cross_entropy(
            logits_native.reshape(-1, logits_native.size(-1)), tg, reduction="none")
        # the WRONG contract (fp32 softcap of the bf16 logits) must differ at
        # the logit level — bf16 per-op rounding of the softcap is observable
        logits_fp32sc = (sc * torch.tanh(logits.float() / sc))
        assert (logits_native.float() - logits_fp32sc).abs().max() > 1e-3, \
            "test must distinguish head-dtype vs fp32 softcap"
        # our scorer follows the native contract
        nll, kind, _ = scoring.score_positions(adapter, ids, flat, tg, backend="torch")
        cand = scoring.fused_candidate_logits(adapter, hidden, tg)
    assert kind == "nll"
    assert torch.allclose(nll, ref, atol=1e-4), (nll, ref)
    # candidate logits equal the native bf16 softcapped columns
    assert torch.allclose(cand, logits_native[torch.arange(2), tg], atol=1e-4)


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
