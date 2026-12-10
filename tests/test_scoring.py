"""Deterministic small CPU tests for S1: output scoring math (contract C6).

Covers the S1 acceptance list: exact native parity (trimmed padded vocab,
bias, BF16 head compute dtype, softcap, first ties, LM decisions), the
deterministic unnormalized multi-token counterexample, one LSE per unique
shared state and zero LSE in rank mode, additive-invariant proxy-vs-exact
comparison with measured near-tie flips, heterogeneous choice counts, empty
safe cases, target bounds, and no per-option host sync in the reduction.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from core_eval.scoring import (
    NativeHead,
    OptionEvents,
    QuestionSpec,
    RESULT_NLL,
    RESULT_RANKING_PROXY,
    ScoringAudit,
    ScoringError,
    ScoringResult,
    UnsupportedHeadError,
    candidate_logits,
    compare_results,
    deduplicate,
    exact_lse,
    lm_argmax,
    lm_match,
    score_questions,
    token_nll,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_head(vocab_pad=9, valid=6, d=4, bias=True, compute=torch.float32,
              output=torch.float32, softcap=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(vocab_pad, d, generator=g)
    if vocab_pad > valid:
        w[valid:] = float("nan")  # trimmed padding rows must never be read
    b = torch.randn(vocab_pad, generator=g) if bias else None
    return NativeHead(weight=w, bias=b, valid_vocab=valid, compute_dtype=compute,
                      output_dtype=output, softcap=softcap)


def native_logits(hidden, head):
    """Independent native-style head computation: linear + bias in compute
    dtype, tanh softcap in compute dtype, then upcast to output (loss)
    precision."""
    h = hidden.to(head.compute_dtype)
    w = head.weight[: head.valid_vocab].to(head.compute_dtype)
    b = head.bias[: head.valid_vocab].to(head.compute_dtype) if head.bias is not None else None
    logits = F.linear(h, w, b)
    if head.softcap is not None:
        logits = (logits / head.softcap).tanh() * head.softcap
    return logits.to(head.output_dtype)


def ev(*pairs):
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)


# ---------------------------------------------------------------------------
# (d) head contract: validation and explicit rejection of unsupported configs
# ---------------------------------------------------------------------------

def test_head_validation_rejects_unsupported_configs():
    base = make_head()
    # quantized / non-floating weight
    q = make_head()
    object.__setattr__(q, "weight", torch.randint(-4, 4, (9, 4), dtype=torch.int8))
    with pytest.raises(UnsupportedHeadError, match="quantized"):
        q.validate()
    # unsupported nonlinearity
    nl = make_head()
    object.__setattr__(nl, "nonlinearity", "gelu")
    with pytest.raises(UnsupportedHeadError, match="nonlinearity"):
        nl.validate()
    # loss-downcast mixed precision (fp32 compute -> bf16 output)
    mp = make_head(compute=torch.float32, output=torch.bfloat16)
    with pytest.raises(UnsupportedHeadError, match="mixed precision"):
        mp.validate()
    # non-floating compute dtype
    nf = make_head()
    object.__setattr__(nf, "compute_dtype", torch.int32)
    with pytest.raises(UnsupportedHeadError, match="precision"):
        nf.validate()
    # valid_vocab bounds (trimmed/padded vocab must be respected)
    for bad in (0, 10, -1):
        h = make_head()
        object.__setattr__(h, "valid_vocab", bad)
        with pytest.raises(UnsupportedHeadError, match="valid_vocab"):
            h.validate()
    # bias shape
    bs = make_head()
    object.__setattr__(bs, "bias", torch.randn(3))
    with pytest.raises(UnsupportedHeadError, match="bias"):
        bs.validate()
    # softcap must be positive finite
    sc = make_head()
    object.__setattr__(sc, "softcap", -1.0)
    with pytest.raises(UnsupportedHeadError, match="softcap"):
        sc.validate()
    base.validate()  # valid head passes


def test_trimmed_padded_vocab_never_reads_pad_rows():
    head = make_head(vocab_pad=9, valid=6)  # rows 6..8 are NaN
    hidden = torch.randn(3, 4, generator=torch.Generator().manual_seed(1))
    logits = head.project(hidden)
    assert logits.shape == (3, 6)  # trimmed to valid vocab only
    assert bool(torch.isfinite(logits).all())  # NaN pad rows were not read
    with pytest.raises(ScoringError, match="trimmed"):
        head.project(hidden, rows=[6])  # candidate row beyond valid vocab


# ---------------------------------------------------------------------------
# (b) candidate_logits: rank-only candidate weight-row projection (C6)
# ---------------------------------------------------------------------------

def test_candidate_logits_projects_only_candidate_rows():
    torch.manual_seed(0)
    d, v = 4, 8
    hidden = torch.randn(2, d)
    w = torch.randn(v, d)
    b = torch.randn(v)
    rows = [0, 3, 5]
    out = candidate_logits(hidden, w, b, rows=rows)
    assert out.shape == (2, 3)
    assert torch.equal(out, F.linear(hidden, w[rows], b[rows]))
    full = candidate_logits(hidden, w, b)
    assert full.shape == (2, v)
    # same values as the row-only projection (fp32 GEMM blocking may differ by ulps)
    assert torch.allclose(full[:, rows], out, atol=1e-6, rtol=1e-6)
    with pytest.raises(ScoringError):
        candidate_logits(hidden, w, b, rows=[v])  # out of range


# ---------------------------------------------------------------------------
# (a)/(d) exact scoring parity with the native head computation
# ---------------------------------------------------------------------------

def test_exact_lse_one_per_unique_state_and_native_parity():
    head = make_head(compute=torch.bfloat16, output=torch.float32, softcap=15.0, seed=2)
    hidden = torch.randn(5, 4, generator=torch.Generator().manual_seed(3))
    audit = ScoringAudit()
    lse = exact_lse(hidden, head, audit=audit)
    assert lse.shape == (5,)
    assert lse.dtype == torch.float32
    ref = torch.logsumexp(native_logits(hidden, head), dim=-1)
    assert torch.equal(lse, ref)  # same op sequence as the native head
    assert audit.n_lse == 5  # exactly one LSE per unique predictor state
    assert audit.n_full_projections == 1
    # empty input is safe
    assert exact_lse(torch.empty(0, 4), head).shape == (0,)


def test_token_nll_matches_native_cross_entropy_bf16_softcap_bias():
    head = make_head(vocab_pad=9, valid=6, bias=True, compute=torch.bfloat16,
                     output=torch.float32, softcap=15.0, seed=4)
    hidden = torch.randn(4, 4, generator=torch.Generator().manual_seed(5))
    pairs = torch.tensor([[0, 0], [0, 3], [1, 5], [2, 2], [3, 1], [3, 4]], dtype=torch.long)
    audit = ScoringAudit()
    nll = token_nll(hidden, head, pairs, audit=audit)
    assert nll.shape == (6,) and nll.dtype == torch.float32
    assert bool(torch.isfinite(nll).all())  # NaN trimmed pad rows not read
    ref_logits = native_logits(hidden, head)  # (4, 6) fp32 after upcast
    ref = F.cross_entropy(ref_logits[pairs[:, 0]], pairs[:, 1], reduction="none")
    maxdiff = float((nll - ref).abs().max())
    assert maxdiff < 1e-5, f"max |nll - native CE| = {maxdiff}"  # fp32 ulp-level parity
    # same normalizer reused: nll == lse[state] - logit[state, target]
    lse = torch.logsumexp(ref_logits, dim=-1)
    manual = lse[pairs[:, 0]] - ref_logits[pairs[:, 0], pairs[:, 1]]
    assert float((nll - manual).abs().max()) < 1e-5
    assert audit.n_lse == 4  # one LSE per unique state, not per event
    assert audit.n_events == 6
    assert audit.event_scores is not None and audit.event_scores.shape == (6,)


def test_lm_argmax_native_parity_and_first_tie():
    head = make_head(compute=torch.bfloat16, output=torch.float32, softcap=30.0, seed=6)
    hidden = torch.randn(3, 4, generator=torch.Generator().manual_seed(7))
    am = lm_argmax(hidden, head)
    ref = native_logits(hidden, head).argmax(dim=-1)
    assert torch.equal(am, ref)
    assert am.dtype == torch.long
    # exact tie -> first (lowest) vocabulary index wins
    w = torch.zeros(6, 4)
    w[2] = torch.tensor([1.0, 0, 0, 0])
    w[4] = torch.tensor([1.0, 0, 0, 0])  # identical logits at rows 2 and 4
    tie_head = NativeHead(weight=w, bias=None, valid_vocab=6)
    h = torch.tensor([[1.0, 0, 0, 0]])
    assert int(lm_argmax(h, tie_head)[0]) == 2
    # lm_match reuses the same projection
    pairs = torch.tensor([[0, 2], [0, 3]], dtype=torch.long)
    m = lm_match(h, tie_head, pairs)
    assert m.tolist() == [True, False]


# ---------------------------------------------------------------------------
# (a) deterministic counterexample: unnormalized multi-token scores flip
# ---------------------------------------------------------------------------

def test_unnormalized_multitoken_counterexample():
    # Hand-built head (fp32, no bias/softcap, no padding) where ranking by
    # unnormalized target logits picks a different answer than exact NLL.
    c = 20.0 - math.log(4.0)
    w = torch.tensor([
        [5.0, 0.0, 0.0, 0.0],   # target of option A token 1 at state s1: logit 5
        [5.0, 0.0, 0.0, 0.0],   # target of option A token 2 at state s1: logit 5
        [c, 9.0, 0.0, 0.0],     # target of option B at state s2: logit 9
        [c, 0.0, 0.0, 0.0],
        [c, 0.0, 0.0, 0.0],
        [c, 0.0, 0.0, 0.0],
    ])
    head = NativeHead(weight=w, bias=None, valid_vocab=6)
    s1 = torch.tensor([1.0, 0, 0, 0])
    s2 = torch.tensor([0.0, 1.0, 0, 0])
    hidden = torch.stack([s1, s2])  # U = 2 unique predictor states
    # state s1 has a near-flat distribution: LSE(s1) ~= 20 -> NLL per token ~ 15
    # state s2 is concentrated: LSE(s2) ~= 9.0006 -> NLL ~ 0.0006
    opt_a = OptionEvents(0, ev((0, 0), (0, 1)))  # two scored tokens, state 0
    opt_b = OptionEvents(1, ev((1, 2)))          # one scored token, state 1
    q = QuestionSpec("counter", (opt_a, opt_b))
    audit = ScoringAudit()
    res = score_questions(hidden, head, [q], mode="exact", audit=audit)
    assert res.kind == RESULT_NLL
    assert res.winner_list() == [1]  # exact normalized NLL picks option B
    scores = res.option_scores[0]
    assert float(scores[0]) > 14.0 and float(scores[1]) < 0.01
    assert audit.n_lse == 2  # one LSE per unique state (2 states), not per event

    # The wrong baseline: rank by unnormalized (summed) target logits across
    # different predictor states -> picks option A (10 > 9).
    logits_a = candidate_logits(hidden[0:1], w, rows=[0, 1]).sum().item()
    logits_b = candidate_logits(hidden[1:2], w, rows=[2]).item()
    naive_winner = int(torch.tensor([logits_a, logits_b]).argmax())
    assert naive_winner == 0, "counterexample must flip under unnormalized ranking"
    assert naive_winner != res.winner_list()[0]


# ---------------------------------------------------------------------------
# (b) shared-state single-token options: exact vs rank-only proxy
# ---------------------------------------------------------------------------

def shared_state_questions(n_options=4, n_questions=2, seed=8):
    g = torch.Generator().manual_seed(seed)
    head = make_head(valid=6, vocab_pad=6, d=4, bias=True, compute=torch.float32, seed=9)
    hidden = torch.randn(n_questions, 4, generator=g)  # one unique state per prompt
    questions = []
    for qi in range(n_questions):
        cands = torch.randperm(6, generator=g)[:n_options].tolist()
        opts = tuple(OptionEvents(j, ev((qi, int(cands[j])))) for j in range(n_options))
        questions.append(QuestionSpec(f"q{qi}", opts))
    return head, hidden, questions


def test_shared_state_exact_vs_rank_proxy_additive_invariant():
    head, hidden, questions = shared_state_questions()
    audit_exact = ScoringAudit()
    exact = score_questions(hidden, head, questions, mode="exact", audit=audit_exact)
    audit_rank = ScoringAudit()
    rank = score_questions(hidden, head, questions, mode="rank", audit=audit_rank)

    assert exact.kind == RESULT_NLL and rank.kind == RESULT_RANKING_PROXY
    # one LSE per unique shared state (2 prompts -> 2), zero LSE in rank mode
    assert audit_exact.n_lse == 2
    assert audit_rank.n_lse == 0
    assert audit_rank.n_candidate_projections == 1  # one matmul for all questions
    assert audit_rank.n_candidate_rows_projected == 6  # unique candidate rows only

    # winner agreement and additive-invariant gaps/margins
    assert exact.winner_list() == rank.winner_list()
    cmp = compare_results(exact, rank)
    assert cmp.n_questions == 2 and cmp.winner_agreements == 2 and cmp.n_flips == 0
    assert cmp.max_gap_drift <= 1e-6  # gaps are additive-invariant (bit-equal on CPU fp32)
    for qe, qr in zip(exact.option_scores, rank.option_scores):
        # proxy and exact differ by exactly the additive per-state constant LSE
        diff = (qe - qr)
        assert float((diff - diff[0]).abs().max()) < 1e-6


def test_rank_mode_rejects_multitoken_mixed_states_and_empty():
    head, hidden, _ = shared_state_questions()
    # multi-token option in rank mode
    q_multi = QuestionSpec("multi", (OptionEvents(0, ev((0, 0), (0, 1))), OptionEvents(1, ev((0, 2)))))
    with pytest.raises(ScoringError, match="single-token"):
        score_questions(hidden, head, [q_multi], mode="rank")
    # options with different predictor states in rank mode
    q_mixed = QuestionSpec("mixed", (OptionEvents(0, ev((0, 0))), OptionEvents(1, ev((1, 1)))))
    with pytest.raises(ScoringError, match="share one"):
        score_questions(hidden, head, [q_mixed], mode="rank")
    # empty option is not a single-token option
    q_empty = QuestionSpec("empty", (OptionEvents(0, torch.empty(0, 2, dtype=torch.long)),))
    with pytest.raises(ScoringError, match="single-token"):
        score_questions(hidden, head, [q_empty], mode="rank")
    # bad mode
    with pytest.raises(ScoringError, match="mode"):
        score_questions(hidden, head, [], mode="nope")


def test_compare_results_measures_flips_and_near_ties():
    head, hidden, questions = shared_state_questions(n_options=3, n_questions=1)
    exact = score_questions(hidden, head, questions, mode="exact")
    rank = score_questions(hidden, head, questions, mode="rank")
    cmp = compare_results(exact, rank)
    assert cmp.n_flips == 0

    # hand-built proxy result with a flipped winner and a near-tie margin:
    # proxy scores [0.0, 1e-7, 9.0] -> winner 0 with margin 1e-7 (near tie),
    # while the exact winner is 1 -> a measured flip.
    exact_winner = exact.winner_list()[0]
    assert exact_winner == 1
    proxy_scores = torch.tensor([0.0, 1e-7, 9.0])
    proxy = ScoringResult(
        kind=RESULT_RANKING_PROXY,
        question_ids=exact.question_ids,
        option_scores=[proxy_scores],
        winners=torch.tensor([0]),
        audit=ScoringAudit(),
    )
    cmp2 = compare_results(exact, proxy, near_tie_tol=1e-5)
    assert cmp2.n_flips == 1 and cmp2.flips == (("q0", 1, 0),)
    assert cmp2.near_ties and cmp2.near_ties[0][0] == "q0" and cmp2.near_ties[0][1] < 1e-5
    # kind mismatch is rejected
    with pytest.raises(ScoringError, match="ranking_proxy"):
        compare_results(rank, rank)


# ---------------------------------------------------------------------------
# (e) batching, heterogeneous choice counts, empty safe cases, bounds
# ---------------------------------------------------------------------------

def test_heterogeneous_questions_empty_cases_and_bounds():
    g = torch.Generator().manual_seed(10)
    head = make_head(valid=6, vocab_pad=6, d=4, seed=11)
    hidden = torch.randn(3, 4, generator=g)  # 3 unique states
    q1 = QuestionSpec("q1", (OptionEvents(0, ev((0, 0), (0, 1))), OptionEvents(1, ev((0, 2)))))
    q2 = QuestionSpec("q2", tuple(OptionEvents(j, ev((1, j % 6))) for j in range(3)))
    q3 = QuestionSpec("q3", tuple(OptionEvents(j, ev((2, (j + 1) % 6), (2, (j + 2) % 6))) for j in range(5)))
    q4 = QuestionSpec("q4", (OptionEvents(0, torch.empty(0, 2, dtype=torch.long)), OptionEvents(1, ev((0, 3)))))
    q5 = QuestionSpec("q5", ())  # no options at all
    audit = ScoringAudit()
    res = score_questions(hidden, head, [q1, q2, q3, q4, q5], mode="exact", audit=audit)
    assert [s.shape[0] for s in res.option_scores] == [2, 3, 5, 2, 0]  # heterogeneous counts
    winners = res.winner_list()
    assert winners[4] == -1  # empty question -> no winner
    assert winners[3] == 1  # empty-span option never beats a scored option
    assert isinstance(res.winners, torch.Tensor) and res.winners.device == hidden.device
    assert audit.n_lse == 3  # one LSE per unique state in the batch
    # multi-token option score is the mean over its actual scored tokens
    nlls = token_nll(hidden, head, q1.options[0].events)
    assert abs(float(res.option_scores[0][0]) - float(nlls.mean())) < 1e-6

    # empty batch is safe
    empty = score_questions(hidden, head, [], mode="exact")
    assert empty.question_ids == () and empty.winners.shape == (0,)

    # target bounds: target ids must lie in the trimmed valid vocab
    with pytest.raises(ScoringError, match="target"):
        token_nll(hidden, head, ev((0, 6)))
    with pytest.raises(ScoringError, match="target"):
        token_nll(hidden, head, ev((0, -1)))
    # state bounds
    with pytest.raises(ScoringError, match="state"):
        token_nll(hidden, head, ev((3, 0)))
    # Bounds validation precedes rank eligibility, including multi-token options.
    bad = QuestionSpec("bad", (OptionEvents(0, ev((3, 0), (0, 0))),))
    with pytest.raises(ScoringError, match="state"):
        score_questions(hidden, head, [bad], mode="rank")


def test_first_option_wins_exact_tie():
    head = NativeHead(weight=torch.zeros(6, 4), bias=None, valid_vocab=6)
    hidden = torch.ones(1, 4)
    q = QuestionSpec("tie", tuple(OptionEvents(option, ev((0, target)))
                                  for option, target in zip((2, 0, 1), (1, 3, 5))))
    for mode in ("exact", "rank"):
        res = score_questions(hidden, head, [q], mode=mode)
        assert res.winner_list() == [0]  # standalone returns the first POSITION, not option ID 0
        assert q.options[res.winner_list()[0]].option == 2
        assert res.kind == (RESULT_NLL if mode == "exact" else RESULT_RANKING_PROXY)
        assert len(set(res.option_scores[0].tolist())) == 1
        assert res.option_scores[0].tolist() == pytest.approx([math.log(6) if mode == "exact" else 0.0] * 3)


def test_no_per_option_host_sync(monkeypatch):
    head, hidden, questions = shared_state_questions(n_options=4, n_questions=5)
    # add multi-token exact-mode events on top: 5 questions x 4 options x 3 tokens
    exact_questions = []
    for qi, q in enumerate(questions):
        opts = tuple(
            OptionEvents(j, torch.tensor([[qi, (j + k) % 6] for k in range(3)], dtype=torch.long))
            for j in range(4)
        )
        exact_questions.append(QuestionSpec(q.question_id, opts))

    calls = {"item": 0, "tolist": 0}
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist

    def counting_item(self, *a, **k):
        calls["item"] += 1
        return orig_item(self, *a, **k)

    def counting_tolist(self, *a, **k):
        calls["tolist"] += 1
        return orig_tolist(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "item", counting_item)
    monkeypatch.setattr(torch.Tensor, "tolist", counting_tolist)
    n_events = 5 * 4 * 3
    res_exact = score_questions(hidden, head, exact_questions, mode="exact")
    exact_calls = dict(calls)
    calls["item"] = calls["tolist"] = 0
    res_rank = score_questions(hidden, head, questions, mode="rank")
    rank_calls = dict(calls)
    monkeypatch.undo()

    # 60 events / 20 options / 5 questions, but only a constant number of
    # scalar host reads (validation), never per-option or per-event syncs.
    assert n_events == 60
    assert exact_calls["item"] <= 16, exact_calls
    assert rank_calls["item"] <= 16, rank_calls
    assert exact_calls["tolist"] == 0 and rank_calls["tolist"] == 0
    assert res_exact.winners.device == hidden.device and res_rank.winners.device == hidden.device
    assert res_exact.audit.n_lse == 5 and res_rank.audit.n_lse == 0
    assert res_exact.winner_list() and res_rank.winner_list()


def test_deduplicate_selected_positions():
    keys = torch.tensor([5, 5, 2, 5, 2, 9])
    uniq, inv = deduplicate(keys)
    assert uniq.tolist() == [2, 5, 9]
    assert inv.shape == keys.shape
    assert uniq[inv].tolist() == keys.tolist()


# ---------------------------------------------------------------------------
# I2 — scoring backend dispatch (TODO §11 I2): torch reference, cuda routing,
# strict selection semantics, labels, and parity with the reviewed S2a/S2b module
# ---------------------------------------------------------------------------

def test_scoring_backend_dispatch_torch_matches_s1_and_labels():
    from core_eval.scoring import (
        SCORING_BACKENDS,
        get_scoring_backend,
        score_questions_backend,
    )

    assert SCORING_BACKENDS == ("torch", "cuda")
    b = get_scoring_backend("torch")
    assert b.name == "torch" and b.impl == "s1-native-head"
    head, hidden, questions = shared_state_questions(n_options=4, n_questions=2)

    # the backend-pluggable entry point is EXACTLY the S1 path, in both modes
    for mode in ("exact", "rank"):
        a1 = ScoringAudit()
        r_direct = score_questions(hidden, head, questions, mode=mode, audit=a1)
        a2 = ScoringAudit()
        r_back = score_questions_backend(b, hidden, head, questions, mode=mode, audit=a2)
        assert r_back.kind == r_direct.kind
        assert r_back.kind == (RESULT_NLL if mode == "exact" else RESULT_RANKING_PROXY)
        assert r_back.winner_list() == r_direct.winner_list()
        assert r_back.question_ids == r_direct.question_ids
        for x, y in zip(r_back.option_scores, r_direct.option_scores):
            assert torch.equal(x, y)
        assert a2.snapshot() == a1.snapshot()  # identical audit counters

    # proxy/normalized labeling + normalizations: one LSE per unique shared
    # state in exact mode, ZERO LSE in rank mode; candidate pairs counted
    a_ex = ScoringAudit()
    r_ex = score_questions_backend(b, hidden, head, questions, mode="exact", audit=a_ex)
    assert r_ex.kind == RESULT_NLL and a_ex.n_lse == 2  # 2 unique shared states
    a_rk = ScoringAudit()
    r_rk = score_questions_backend(b, hidden, head, questions, mode="rank", audit=a_rk)
    assert r_rk.kind == RESULT_RANKING_PROXY and a_rk.n_lse == 0
    assert a_rk.n_events == 8 and a_rk.n_candidate_rows_projected > 0
    assert r_ex.winner_list() == r_rk.winner_list()  # proxy agrees on this fixture

    # unknown backend names are rejected with the supported list (original error)
    with pytest.raises(ValueError, match="unknown scoring_backend.*torch.*cuda"):
        get_scoring_backend("fa4")


def test_scoring_backend_cuda_routing_strict_and_recorded_fallback(monkeypatch):
    """Routing proof (no CUDA on this host): the cuda backend is selected ONLY
    for CUDA devices — on CPU it raises with the original reason chained under
    strict (default); strict=False falls back to the torch backend with the
    actual used backend + reason recorded.  A CUDA device without a built K5
    artifact gets a clear unsupported error; a bogus artifact path chains the
    ORIGINAL loader error."""
    from core_eval.scoring import UnsupportedBackendError as SBE
    from core_eval.scoring import get_scoring_backend

    # CPU device: never dispatched there
    with pytest.raises(SBE, match="CUDA"):
        get_scoring_backend("cuda", device=torch.device("cpu"))
    # ... even if a CUDA device were present: routing is by the actual device
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(SBE, match="CUDA"):
        get_scoring_backend("cuda", device=torch.device("cpu"))
    # explicit non-strict fallback: recorded, never silent
    b = get_scoring_backend("cuda", device=torch.device("cpu"), strict=False)
    assert b.name == "torch"  # actual used backend
    st = b.stats()
    assert st["backend"] == "torch" and st["fallback_reason"] and "cuda" in st["fallback_reason"]
    assert st["kernel_calls"] == 0  # no kernel was executed
    # CUDA device but no built artifact: clear unsupported error (K5 contract)
    monkeypatch.delenv("CORE_EVAL_LOCAL_KERNELS", raising=False)
    with pytest.raises(SBE, match="CORE_EVAL_LOCAL_KERNELS"):
        get_scoring_backend("cuda", device=torch.device("cuda"))
    # bogus artifact path: the ORIGINAL loader error is chained as __cause__
    monkeypatch.setenv("CORE_EVAL_LOCAL_KERNELS", "/nonexistent/artifact")
    with pytest.raises(SBE) as ei:
        get_scoring_backend("cuda", device=torch.device("cuda"))
    assert ei.value.__cause__ is not None


def test_reviewed_s2_module_integrated_matches_s1_on_identical_states():
    """The reviewed S2a/S2b module under kernels/output_scoring/cuda/ is the I2
    integration target; on CPU its exact ops route to the recorded torch mirror
    (backend 'torch', never silent), and its math must match S1 on identical
    selected hidden states: one LSE per unique state, exact NLL per target, LM
    argmax.  The S2a candidate op itself is CUDA-only (no CPU dispatch)."""
    from core_eval.scoring import _load_reviewed_output_scoring_module

    mod = _load_reviewed_output_scoring_module()
    head, hidden, questions = shared_state_questions(n_options=3, n_questions=2)
    pairs = torch.cat([opt.events for q in questions for opt in q.options], dim=0)
    states, targets = pairs[:, 0].long(), pairs[:, 1].long()
    kw = dict(bias=head.bias, valid_vocab=head.valid_vocab, compute_dtype=head.compute_dtype,
              output_dtype=head.output_dtype, softcap=head.softcap)

    res = mod.exact_token_nll(hidden, head.weight, states, targets, **kw)
    assert res.plan.backend == "torch"  # CPU mirror, recorded in the plan
    assert res.plan.n_lse == 2 and res.plan.n_full_reductions == 2  # one LSE per unique state
    a = ScoringAudit()
    ref = token_nll(hidden, head, pairs, audit=a)
    assert a.n_lse == 2
    maxdiff = float((res.nll - ref).abs().max())
    assert maxdiff < 1e-6, f"S2b mirror vs S1 exact NLL max diff {maxdiff}"

    am = mod.exact_lm_argmax(hidden, head.weight, **kw)
    assert am.plan.backend == "torch" and am.plan.n_lse == 0
    assert torch.equal(am.argmax, lm_argmax(hidden, head))

    # the S2a rank-only candidate op is CUDA-only: CPU tensors are rejected with
    # the reviewed module's ORIGINAL routing error (the S1 torch path is used
    # elsewhere, never a silent dispatch)
    with pytest.raises(mod.UnsupportedBackendError, match="CUDA"):
        mod.candidate_scores(hidden, head.weight, states, targets, **kw)


def test_exact_projection_returns_requested_greedy_ids_without_second_head(monkeypatch):
    hidden = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
    head = NativeHead(weight=torch.tensor([[2., 0.], [0., 3.], [1., 1.]]), bias=None, valid_vocab=3)
    expected = head.project(hidden).argmax(dim=-1)
    project = NativeHead.project
    calls = []

    def counted(self, states, **kwargs):
        calls.append(states.shape[0])
        return project(self, states, **kwargs)

    monkeypatch.setattr(NativeHead, "project", counted)
    audit = ScoringAudit(greedy_states=torch.tensor([2, 0, 2]))
    scores = token_nll(hidden, head, torch.tensor([[0, 0], [1, 1], [2, 1]]), audit=audit)
    assert torch.isfinite(scores).all()
    assert torch.equal(audit.greedy_tokens, expected[torch.tensor([2, 0, 2])])
    assert calls == [3]
    assert audit.n_full_projections == 1 and audit.n_states_projected == 3
    audit.greedy_states = None
    token_nll(hidden, head, torch.tensor([[0, 0]]), audit=audit)
    assert audit.greedy_tokens is None
