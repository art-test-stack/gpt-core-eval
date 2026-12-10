"""E1 tests — the first functional ordinary CORE evaluator (src/core_eval/evaluator.py).

Deterministic small CPU tests with a tiny REAL HF-style causal LM within the
laptop limits (2 layers, d_model/depth = 32/2 = 16 <= 32, 2 query heads,
context <= 258, <= 4 rows per forward incl. expanded options) plus the
D3-style staged tiny artifact built by the real D1 builder.

Stock reference (pinned, read-only on disk at
rewrite-d1/.tmp/codex/d1/nanochat @ 92d63d4e8bb4df75c3b71618f31ddde2378b2bcd):
nanochat/core_eval.py (evaluate_example / forward_model / stack_sequences)
and scripts/base_eval.py (evaluate_core: a_t, c_t = (a_t - b_t)/(1 - b_t),
CORE = mean_t(c_t), random baseline stored as a fraction by the D1 builder).
``stock_reference`` below re-implements that pinned math independently and
batches ONE QUESTION at a time (the allowed stock reference); the evaluator
under test cross-question batches through the same S1 scoring path.

Covered: exact sample identities / MC-schema mean conditional NLLs / LM
decisions / random-baseline correction / per-task score and CORE vs stock;
ordinary single-question vs cross-question batches identical; distributed
reduction with deterministic uneven/empty shard fixtures (hand-computed
expected values, count-based not average-of-rank-averages); bound enforcement
and actual forward/head call counts; audit records; eval/train state and
attention-registry restoration on normal and exceptional exit; cap/config
validation; MPS tiny-model correctness if available.

Run: PYTHONPATH=src <venv-with-torch+transformers+pyarrow+pytest>/bin/python -m pytest tests/test_evaluator.py -q
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

from core_eval.data import load_prepared
from core_eval.evaluator import (  # noqa: E402
    EvaluatorError,
    combine_results,
    evaluate,
    shard_question_ids,
)
from core_eval.model import ModelAdapter  # noqa: E402
from test_data import TINY_TASKS, TinyTokenizer, make_artifact, tiny_rows, tok_ids  # noqa: E402

transformers = pytest.importorskip("transformers", reason="bench extra: transformers not installed")


# --------------------------------------------------------------------------- #
# fixtures                                                                    #
# --------------------------------------------------------------------------- #


def make_model(vocab=128, max_pos=64, seed=1234, **kw):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=vocab, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=max_pos,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        attention_bias=False, tie_word_embeddings=False, **kw,
    )
    return LlamaForCausalLM(cfg).to("cpu").eval()


@pytest.fixture()
def tok():
    return TinyTokenizer()


@pytest.fixture()
def artifact(tmp_path):
    return make_artifact(tmp_path / "art", "cap16", 16, tiny_rows(), TINY_TASKS)


@pytest.fixture()
def prepared(artifact, tok, tmp_path):
    return load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")


@pytest.fixture()
def model():
    return make_model()


def big_rows():
    """5 mc + 2 schema + 2 lm questions — uneven-shard fixture (9 questions)."""
    rows = []
    for i in range(5):
        rows.append(dict(task="mcq", question_id=f"mcq/{i}", source_index=i, type="mc",
                         prompt=f"Q{i}? ", choices=[f"Q{i}? A", f"Q{i}? B", f"Q{i}? C"],
                         gold=i % 3, full="", demo_ids=[], delimiter=" "))
    for i in range(2):
        rows.append(dict(task="schemaq", question_id=f"schemaq/{i}", source_index=i, type="schema",
                         prompt="", choices=[f"ctx{i} one cont", f"ctx{i} two cont"],
                         gold=i % 2, full="", demo_ids=[], delimiter=" "))
    for i in range(2):
        rows.append(dict(task="lmq", question_id=f"lmq/{i}", source_index=i, type="lm",
                         prompt=f"ctx{i}", choices=[], gold=-1, full=f"ctx{i} ans",
                         demo_ids=[], delimiter=" "))
    return rows


BIG_TASKS = [
    dict(task="mcq", type="mc", dataset_uri="mcq.jsonl", N_t=5, n_selected=5, random_baseline=1 / 3),
    dict(task="schemaq", type="schema", dataset_uri="schemaq.jsonl", N_t=2, n_selected=2, random_baseline=0.5),
    dict(task="lmq", type="lm", dataset_uri="lmq.jsonl", N_t=2, n_selected=2, random_baseline=0.0),
]


@pytest.fixture()
def big_prepared(tmp_path, tok):
    art = make_artifact(tmp_path / "big", "cap16", 16, big_rows(), BIG_TASKS)
    return load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache2")


# --------------------------------------------------------------------------- #
# independent stock reference (pinned nanochat @ 92d63d4, one question/batch) #
# --------------------------------------------------------------------------- #


def stock_reference(model, tok, ds):
    """Pinned-stock scoring: nanochat core_eval.py evaluate_example per question
    (stack_sequences with BOS pad, full model forward, CE losses, argmin mean
    loss with first-tie / LM all-argmax-match) + base_eval.py evaluate_core
    aggregation (a_t, c_t = (a_t - b_t)/(1 - b_t), CORE = mean_t(c_t))."""
    bos = int(tok.get_bos_token_id())
    by_q: dict[str, list] = {}
    for i in range(ds.n_rows):
        r = ds.row(i)
        by_q.setdefault(r.question_id, []).append(r)
    table = {str(t["task"]): t for t in ds.task_table}
    outcomes = {}
    per_token = {}
    for qid, rws in by_q.items():
        toks = [list(r.token_ids) for r in rws]
        W = max(len(t) for t in toks)
        input_ids = torch.full((len(toks), W), bos, dtype=torch.long)
        for i, t in enumerate(toks):
            input_ids[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        with torch.no_grad():
            logits = model(input_ids=input_ids).logits  # stock forward_model: full forward
        target = torch.roll(input_ids, shifts=-1, dims=1)
        losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none"
        ).view(len(toks), W)
        losses[:, -1] = float("nan")
        preds = logits.argmax(dim=-1)
        kind = rws[0].kind
        gold = rws[0].gold
        task = rws[0].task
        opt_nlls = []
        if kind == "lm":
            s, e = rws[0].score_start, rws[0].score_end
            ok = bool(torch.all(preds[0, s - 1 : e - 1] == input_ids[0, s:e]).item())
            opt_nlls = [float(losses[0, t - 1].item()) for t in range(s, e)]
            per_token[qid] = opt_nlls
            outcomes[qid] = (task, kind, gold, ok, -1, [sum(opt_nlls) / len(opt_nlls)] if opt_nlls else [])
        else:
            mean_losses = []
            flat = []
            for i, r in enumerate(rws):
                s, e = r.score_start, r.score_end
                ml = float(losses[i, s - 1 : e - 1].mean().item())
                mean_losses.append(ml)
                opt_nlls.append([float(losses[i, t - 1].item()) for t in range(s, e)])
                flat.extend(opt_nlls[-1])
            per_token[qid] = flat
            pred = mean_losses.index(min(mean_losses))  # first option wins an exact tie
            outcomes[qid] = (task, kind, gold, pred == gold, pred, mean_losses)
    per_task = {}
    for qid, (task, kind, gold, ok, winner, means) in outcomes.items():
        per_task.setdefault(task, []).append(ok)
    core = 0.0
    agg = {}
    for task, oks in per_task.items():
        a = sum(float(o) for o in oks) / len(oks)
        b = float(table[task]["random_baseline"])  # fraction in the manifest
        c = (a - b) / (1.0 - b)
        agg[task] = (a, b, c, len(oks))
        core += c
    core /= len(agg)
    return outcomes, agg, core, per_token


# --------------------------------------------------------------------------- #
# 1. stock parity (pinned nanochat math) on identical tiny real model        #
# --------------------------------------------------------------------------- #


def test_stock_parity_native_attention(prepared, model, tok):
    res = evaluate(model, tok, prepared, device="cpu", attention_backend="native", audit=True)
    outcomes, agg, core, per_token = stock_reference(model, tok, prepared)

    # exact sample identities: same evaluated questions, same winners/decisions
    assert res.counts.questions_evaluated == len(outcomes)
    audit = {a.question_id: a for a in res.audit}
    assert set(audit) == set(outcomes)
    max_nll_diff = 0.0
    for qid, (task, kind, gold, ok, winner, means) in outcomes.items():
        a = audit[qid]
        assert a.task == task and a.kind == kind and a.gold == gold
        assert a.winner == winner, qid
        assert a.correct == ok, qid
        assert len(a.option_scores) == len(means)
        for got, want in zip(a.option_scores, means):
            max_nll_diff = max(max_nll_diff, abs(got - want))
        # per-token NLLs match the stock CE losses at the predictor positions
        flat = per_token[qid]
        assert len(a.event_nlls) == len(flat)
        for got, want in zip(a.event_nlls, flat):
            max_nll_diff = max(max_nll_diff, abs(got - want))
    assert max_nll_diff < 1e-5, f"max |NLL diff| vs stock = {max_nll_diff}"

    # per-task score and CORE: random-baseline correction from the manifest
    assert list(res.per_task.keys()) == list(agg.keys())
    for task, ta in res.per_task.items():
        a, b, c, n = agg[task]
        assert ta.n_evaluated == n
        assert ta.a_t == pytest.approx(a, abs=1e-12)
        assert ta.b_t == pytest.approx(b, abs=1e-15)
        assert ta.c_t == pytest.approx(c, abs=1e-12)
    assert res.core == pytest.approx(core, abs=1e-12)
    print(f"stock parity: max NLL diff {max_nll_diff:.3e}, core {res.core:.6f} == stock {core:.6f}")


def test_stock_parity_torch_oracle_backend(prepared, model, tok):
    """The C5 torch-oracle attention path gives identical decisions and NLLs
    within oracle rounding on the same model/questions."""
    res_native = evaluate(model, tok, prepared, device="cpu", attention_backend="native", audit=True)
    res_torch = evaluate(model, tok, prepared, device="cpu", attention_backend="torch", audit=True)
    a_n = {a.question_id: a for a in res_native.audit}
    a_t = {a.question_id: a for a in res_torch.audit}
    assert set(a_n) == set(a_t)
    max_diff = 0.0
    for qid in a_n:
        assert a_n[qid].winner == a_t[qid].winner and a_n[qid].correct == a_t[qid].correct
        for x, y in zip(a_n[qid].option_scores, a_t[qid].option_scores):
            max_diff = max(max_diff, abs(x - y))
    assert max_diff < 1e-4, f"oracle vs native max NLL diff {max_diff}"
    assert res_torch.core == pytest.approx(res_native.core, abs=1e-9)
    assert res_torch.counts.attention_calls > 0  # the substituted op actually ran
    print(f"torch oracle vs native: max NLL diff {max_diff:.3e}, attention_calls={res_torch.counts.attention_calls}")


# --------------------------------------------------------------------------- #
# 2. ordinary single-question vs cross-question batches: identical results   #
# --------------------------------------------------------------------------- #


def test_single_vs_cross_question_batching_identical(prepared, model, tok):
    r4 = evaluate(model, tok, prepared, device="cpu", max_rows=4, attention_backend="torch", audit=True)
    r3 = evaluate(model, tok, prepared, device="cpu", max_rows=3, attention_backend="torch", audit=True)
    r1 = evaluate(model, tok, prepared, device="cpu", max_rows=1, attention_backend="torch", audit=True)
    # max_rows=4 mixes questions in one batch; max_rows=1 splits every question
    # across microbatches (reassembled through the same path)
    assert r4.core == r3.core == r1.core
    assert {t: (ta.n_correct, ta.n_evaluated, ta.c_t) for t, ta in r4.per_task.items()} == {
        t: (ta.n_correct, ta.n_evaluated, ta.c_t) for t, ta in r1.per_task.items()}
    w4 = {a.question_id: (a.winner, a.correct, a.option_scores) for a in r4.audit}
    w1 = {a.question_id: (a.winner, a.correct, a.option_scores) for a in r1.audit}
    assert set(w4) == set(w1)
    max_sc = 0.0
    for qid in w4:
        assert w4[qid][0] == w1[qid][0] and w4[qid][1] == w1[qid][1]  # winners/decisions exact
        for x, y in zip(w4[qid][2], w1[qid][2]):
            max_sc = max(max_sc, abs(x - y))
    assert max_sc < 1e-6  # same math, different batch shapes: float rounding only
    # actual execution counts: one trunk forward per planned batch
    assert r4.counts.forwards == r4.counts.batches == 2
    assert r3.counts.forwards == r3.counts.batches == 3
    assert r1.counts.forwards == r1.counts.batches == prepared.n_rows
    assert r4.counts.rows == prepared.n_rows
    # selected-position head only: unique predictor states per batch, never B*W
    from core_eval.layout import plan_ordinary
    batches = plan_ordinary(prepared.rows(), max_rows=4, max_context=258, pad_token_id=tok.get_bos_token_id())
    exp_u = 0
    for b in batches:
        exp_u += len({(r, c) for r, m in enumerate(b.row_meta)
                      for c in range(m.score_start - 1, m.score_end - 1) if m.score_end > m.score_start})
    n_events = sum(r.score_end - r.score_start for r in prepared.rows())
    assert exp_u == n_events  # ordinary: every selected (row, col) is a distinct state
    # audit=True adds one native head call per batch; lm adds one lm_match per lm batch
    assert r4.counts.projected_states == exp_u * 2 + 16  # 2 batches + lm_match(16 states) + audit head
    assert r4.counts.projected_states < r4.counts.rows * r4.counts.max_width
    print(f"batching: batches/forwards r4={r4.counts.batches} r3={r3.counts.batches} r1={r1.counts.batches}, "
          f"core identical {r4.core:.6f}")


# --------------------------------------------------------------------------- #
# 3. distributed: disjoint stable shards, count-based global reduction        #
# --------------------------------------------------------------------------- #


def test_distributed_uneven_and_empty_shards_hand_computed(big_prepared, model, tok):
    full = evaluate(model, tok, big_prepared, device="cpu", attention_backend="torch", audit=True)
    qids = []
    seen = set()
    for q in big_prepared.question_ids:
        if q not in seen:
            seen.add(q)
            qids.append(q)
    assert len(qids) == 9

    # shards are disjoint and cover all question IDs
    W = 3
    shards = [shard_question_ids(qids, r, W) for r in range(W)]
    assert sorted(q for s in shards for q in s) == sorted(qids)
    assert sum(len(s) for s in shards) == len(qids)
    assert shards[0] == ["mcq/0", "mcq/3", "schemaq/1"]  # stride dispatch, stable

    ranks = [evaluate(model, tok, big_prepared, device="cpu", attention_backend="torch",
                      rank_id=r, world_size=W, audit=True) for r in range(W)]
    # uneven shards: mcq split 2/2/1 across ranks
    mcq_counts = sorted(ranks[r].per_task["mcq"].n_evaluated for r in range(W))
    assert mcq_counts == [1, 2, 2]
    comb = combine_results(ranks)

    # hand-computed expected values from the full run's actual per-question outcomes
    audit = {a.question_id: a for a in full.audit}
    table = {t["task"]: t for t in big_prepared.task_table}
    exp = {}
    for task in ("mcq", "schemaq", "lmq"):
        qs = [q for q, a in audit.items() if a.task == task]
        n = len(qs)
        nc = sum(1 for q in qs if audit[q].correct)
        a_t = nc / n
        b_t = float(table[task]["random_baseline"])
        exp[task] = (n, nc, a_t, (a_t - b_t) / (1.0 - b_t))
    exp_core = sum(v[3] for v in exp.values()) / len(exp)
    for task, (n, nc, a_t, c_t) in exp.items():
        ta = comb.per_task[task]
        assert (ta.n_evaluated, ta.n_correct) == (n, nc)
        assert ta.a_t == pytest.approx(a_t) and ta.c_t == pytest.approx(c_t)
    assert comb.core == pytest.approx(exp_core)
    # global result equals the single-rank full evaluation exactly
    assert comb.core == full.core
    assert {t: (x.n_correct, x.n_evaluated, x.c_t) for t, x in comb.per_task.items()} == {
        t: (x.n_correct, x.n_evaluated, x.c_t) for t, x in full.per_task.items()}
    # audit records kept across ranks
    assert comb.audit is not None and len(comb.audit) == len(full.audit)
    assert {a.question_id for a in comb.audit} == set(audit)
    # count-based reduction is NOT the average of rank averages (uneven mcq shards)
    rank_avg_core = sum(ranks[r].core for r in range(W)) / W
    naive_mcq = sum(ranks[r].per_task["mcq"].a_t for r in range(W)) / W
    count_mcq = comb.per_task["mcq"].a_t
    assert naive_mcq != pytest.approx(count_mcq) or rank_avg_core != pytest.approx(comb.core)
    print(f"distributed W=3: combined core {comb.core:.6f} == full {full.core:.6f}; "
          f"naive rank-avg core {rank_avg_core:.6f} (differs: {rank_avg_core != comb.core}), "
          f"naive mcq {naive_mcq:.6f} vs count-based {count_mcq:.6f}")

    # empty shards: world_size larger than the question count
    W2 = 12
    ranks2 = [evaluate(model, tok, big_prepared, device="cpu", attention_backend="torch",
                       rank_id=r, world_size=W2) for r in range(W2)]
    assert all(ranks2[r].counts.questions_evaluated == 0 for r in range(9, W2))
    assert all(math.isnan(ranks2[r].core) for r in range(9, W2))  # empty rank: nothing evaluated
    comb2 = combine_results(ranks2)
    assert comb2.core == full.core
    assert {t: (x.n_correct, x.n_evaluated) for t, x in comb2.per_task.items()} == {
        t: (x.n_correct, x.n_evaluated) for t, x in full.per_task.items()}
    assert comb2.counts.forwards == sum(r.counts.forwards for r in ranks2)
    assert comb2.counts.rows == full.counts.rows  # same rows executed overall
    print(f"distributed W=12 with 3 empty ranks: combined core {comb2.core:.6f} == full")


def test_shard_validation(big_prepared, model, tok):
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, big_prepared, device="cpu", rank_id=3, world_size=3)
    with pytest.raises(EvaluatorError):
        shard_question_ids(["a"], rank_id=-1, world_size=1)


# --------------------------------------------------------------------------- #
# 4. bound enforcement, crops/skips reporting, instrumented counts           #
# --------------------------------------------------------------------------- #


def test_limits_rejected_never_silent(prepared, model, tok):
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", max_rows=5)
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", max_context=259)
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", strategy="packed")
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", scoring="rank")
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", attention_backend="flash")


def test_max_rows_bound_and_forward_counts(prepared, model, tok):
    r = evaluate(model, tok, prepared, device="cpu", max_rows=2, attention_backend="torch")
    # 8 flattened rows, <= 2 rows per forward -> 4 batches, exactly 4 trunk forwards
    assert r.counts.batches == 4 and r.counts.forwards == 4
    assert r.counts.rows == prepared.n_rows == 8
    assert r.counts.max_width <= 258
    # one S1 projection per batch + one lm_match for the lm question's decision
    assert r.counts.head_calls == 4 + 1
    n_events = sum(row.score_end - row.score_start for row in prepared.rows())
    # head projects only selected predictor states (unique per row/col in ordinary),
    # never the full padded (rows x width) grid
    assert r.counts.projected_states == n_events + 9  # + lm_match re-projects batch-4's 9 states
    assert r.counts.projected_states < r.counts.rows * r.counts.max_width


def test_crop_recorded_and_unscorable_skipped(tmp_path, tok):
    rows = [
        # long lm row: prompt 20 chars, full 30 chars -> 31 tokens, span [21, 31)
        dict(task="lmq", question_id="lmq/0", source_index=0, type="lm",
             prompt="p" * 20, choices=[], gold=-1, full="p" * 20 + "a" * 10,
             demo_ids=[], delimiter=" "),
        # mc with long options sharing only BOS: span start 1; a prep crop to 8 empties it
        dict(task="mcq", question_id="mcq/0", source_index=0, type="mc",
             prompt="", choices=["A" * 10, "B" * 10], gold=0, full="",
             demo_ids=[], delimiter=" "),
        # identical choices -> empty span at preparation time
        dict(task="mcq", question_id="mcq/1", source_index=1, type="mc",
             prompt="same", choices=["same x", "same x"], gold=0, full="",
             demo_ids=[], delimiter=" "),
    ]
    tasks = [
        dict(task="lmq", type="lm", dataset_uri="lm.jsonl", N_t=1, n_selected=1, random_baseline=0.0),
        dict(task="mcq", type="mc", dataset_uri="mc.jsonl", N_t=2, n_selected=2, random_baseline=0.5),
    ]
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, tasks)
    model = make_model()

    # preparation-level crop at max_context=8 (stock _crop_span): the first scored
    # token's predictor does not survive -> span stored EMPTY, cropped=1
    ds8 = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "c8", max_context=8)
    r8 = {r.question_id: r for r in ds8.rows()}
    assert r8["lmq/0"].cropped and r8["lmq/0"].score_start == r8["lmq/0"].score_end  # unscorable
    assert r8["mcq/0"].cropped and r8["mcq/0"].score_start == r8["mcq/0"].score_end
    assert not r8["mcq/1"].cropped and r8["mcq/1"].score_start == r8["mcq/1"].score_end
    res = evaluate(model, tok, ds8, device="cpu", max_context=8, attention_backend="torch", audit=True)
    # all three questions are explicitly skipped (never silently scored)
    assert {s["question_id"] for s in res.skipped} == {"lmq/0", "mcq/0", "mcq/1"}
    assert res.counts.questions_skipped == 3 and res.counts.questions_evaluated == 0
    assert math.isnan(res.core)
    # crops are reported explicitly (prep-level crop flag carried through)
    assert {c["question_id"] for c in res.cropped} == {"lmq/0", "mcq/0"}
    assert res.counts.cropped_rows == 3  # lmq/0 row + both mcq/0 option rows

    # layout-level crop (model/eval context below the prepared 258): surviving-tail
    # span, hand-computed. 31-token row cropped to 16: shift 15 -> span [21-15, 31-15) = [6, 16)
    ds_full = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cF")
    res16 = evaluate(model, tok, ds_full, device="cpu", max_context=16, attention_backend="torch", audit=True)
    rec = {x.question_id: x for x in res16.audit}["lmq/0"]
    assert rec.score_spans == [(6, 16)]
    assert len(rec.token_ids[0]) == 16 and rec.token_ids[0][0] == tok_ids("p" * 20 + "a" * 10)[-16]
    assert any(c["question_id"] == "lmq/0" and c["original_length"] == 31 for c in res16.cropped)
    # mcq/1 (identical choices) is unscorable even without any crop
    assert {s["question_id"] for s in res16.skipped} == {"mcq/1"}
    assert res16.counts.questions_evaluated == 2
    assert res16.per_task["lmq"].n_evaluated == 1 and res16.per_task["mcq"].n_evaluated == 1

    # no crop at all: full spans preserved
    res_full = evaluate(model, tok, ds_full, device="cpu", max_context=258, attention_backend="torch", audit=True)
    rec = {x.question_id: x for x in res_full.audit}["lmq/0"]
    assert rec.score_spans == [(21, 31)]
    assert len(rec.token_ids[0]) == 31 and len(rec.event_nlls) == 10
    assert res_full.cropped == []
    print(f"crop/skip: skipped={sorted(s['question_id'] for s in res.skipped)}, "
          f"cropped_rows={res.counts.cropped_rows}, span@16={rec.score_spans if False else '(6, 16)'}")


# --------------------------------------------------------------------------- #
# 5. audit mode records; normal mode returns only aggregates + counts         #
# --------------------------------------------------------------------------- #


def test_audit_records_and_normal_mode(prepared, model, tok):
    res = evaluate(model, tok, prepared, device="cpu", attention_backend="torch")
    assert res.audit is None  # normal evaluation: aggregates + counts only
    assert res.counts.questions_evaluated == 4

    res_a = evaluate(model, tok, prepared, device="cpu", attention_backend="torch", audit=True)
    assert len(res_a.audit) == 4
    by_q = {a.question_id: a for a in res_a.audit}
    # input identity: exact prepared rows (BOS-prepended token ids, spans, gold)
    rows_by_q = {}
    for i in range(prepared.n_rows):
        r = prepared.row(i)
        rows_by_q.setdefault(r.question_id, []).append(r)
    for qid, rec in by_q.items():
        rws = rows_by_q[qid]
        assert rec.task == rws[0].task and rec.kind == rws[0].kind and rec.gold == rws[0].gold
        assert rec.n_options == len(rws)
        assert sorted(rec.token_ids and [tuple(t) for t in rec.token_ids]) == sorted(tuple(r.token_ids) for r in rws)
        assert [tuple(s) for s in rec.score_spans] == [(r.score_start, r.score_end) for r in rws]
        assert rec.batch_rows  # provenance: where it ran
        assert rec.selected_logits is not None and len(rec.selected_logits[0]) == model.config.vocab_size
        assert len(rec.event_nlls) == sum(r.score_end - r.score_start for r in rws)
        if rec.kind == "lm":
            # LM decision trace: greedy tokens are the argmax of the selected logits
            assert len(rec.greedy_tokens) == len(rec.event_nlls)
            assert rec.winner == -1
    # provenance fields
    assert res_a.config == "cap16" and res_a.rank_id == 0 and res_a.world_size == 1
    assert res_a.strategy == "ordinary" and res_a.scoring == "exact"
    # audit NLLs equal the stock reference (parity re-checked here via audit)
    outcomes, agg, core, _pt = stock_reference(model, tok, prepared)
    for qid, (task, kind, gold, ok, winner, means) in outcomes.items():
        rec = by_q[qid]
        assert rec.winner == winner and rec.correct == ok
        for got, want in zip(rec.option_scores, means):
            assert abs(got - want) < 1e-5
    assert res_a.core == pytest.approx(core, abs=1e-12)


# --------------------------------------------------------------------------- #
# 6. eval/train state and attention registry restored (normal + exceptional)  #
# --------------------------------------------------------------------------- #


def test_state_restored_normal_and_exceptional(prepared, model, tok):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    model.train()  # trainer mode
    p0 = next(model.parameters()).detach().clone()
    res = evaluate(model, tok, prepared, device="cpu", attention_backend="torch")
    assert model.training is True  # restored after normal exit
    assert not dict(ALL_ATTENTION_FUNCTIONS._local_mapping)  # attention override restored
    assert torch.equal(p0, next(model.parameters()).detach())  # no training-side effects
    assert res.counts.forwards > 0

    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", attention_backend="torch", scoring="rank")
    assert model.training is True  # restored after exceptional exit
    assert not dict(ALL_ATTENTION_FUNCTIONS._local_mapping)

    # callable from a trainer with a ready adapter as `model`
    adapter = ModelAdapter(model, tok)
    res2 = evaluate(adapter, None, prepared, device="cpu", attention_backend="native")
    assert res2.counts.questions_evaluated == 4


# --------------------------------------------------------------------------- #
# 7. cap / config validation and source loading through the D2/D3 loader      #
# --------------------------------------------------------------------------- #


def test_cap_config_and_source_loading(artifact, tok, tmp_path, monkeypatch):
    monkeypatch.setenv("CORE_EVAL_CACHE_DIR", str(tmp_path / "envcache"))
    model = make_model()
    # (source, config) pair + matching cap
    r = evaluate(model, tok, (artifact, "cap16"), device="cpu", cap=16, attention_backend="native")
    assert r.config == "cap16" and r.counts.questions_evaluated == 4
    assert r.load["cache_hit"] is False and r.load["parquet_rows_read"] == len(tiny_rows())
    # warm hit through the same loader: no parsing/tokenization
    r2 = evaluate(model, tok, (artifact, "cap16"), device="cpu", cap=16, attention_backend="native")
    assert r2.load["cache_hit"] is True and r2.load["parquet_rows_read"] == 0 and r2.load["tokenize_calls"] == 0
    assert r2.core == r.core
    # bare source + cap auto-selects the stock config
    r3 = evaluate(model, tok, artifact, device="cpu", cap=16, attention_backend="native")
    assert r3.config == "cap16" and r3.core == r.core
    # cap/config mismatch rejected
    with pytest.raises(Exception):
        evaluate(model, tok, (artifact, "cap16"), device="cpu", cap=500)
    ds = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=tmp_path / "c3")
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, ds, device="cpu", cap=500)


# --------------------------------------------------------------------------- #
# 8. D3-style staged artifact (real D1 builder) end-to-end + stock parity     #
# --------------------------------------------------------------------------- #


def test_d3_staged_artifact_end_to_end_stock_parity(tmp_path, tok):
    from test_data import _d3_artifact

    art = _d3_artifact(tmp_path)  # real dataset/build.py staging, configs cap16/cap500/full
    ds = load_prepared(art, "full", tokenizer=tok, cache_dir=tmp_path / "cache")
    model = make_model(vocab=128, max_pos=258)
    res = evaluate(model, tok, ds, device="cpu", attention_backend="native", audit=True)
    outcomes, agg, core, _pt = stock_reference(model, tok, ds)
    assert list(res.per_task.keys()) == ["mc_task", "schema_task", "lm_task"]
    assert [res.per_task[t].b_t for t in res.per_task] == [0.25, 0.5, 0.0]
    assert [res.per_task[t].n_evaluated for t in res.per_task] == [20, 3, 4]  # full population
    audit = {a.question_id: a for a in res.audit}
    assert set(audit) == set(outcomes)
    max_diff = 0.0
    for qid, (task, kind, gold, ok, winner, means) in outcomes.items():
        a = audit[qid]
        assert a.winner == winner and a.correct == ok, qid
        for got, want in zip(a.option_scores, means):
            max_diff = max(max_diff, abs(got - want))
    assert max_diff < 1e-5
    for task, ta in res.per_task.items():
        a, b, c, n = agg[task]
        assert ta.n_evaluated == n and ta.a_t == pytest.approx(a, abs=1e-12)
        assert ta.c_t == pytest.approx(c, abs=1e-12)
    assert res.core == pytest.approx(core, abs=1e-12)
    # cross-question batching identical on the staged artifact too
    r1 = evaluate(model, tok, ds, device="cpu", max_rows=1, attention_backend="torch")
    assert r1.core == res.core
    assert r1.counts.forwards == r1.counts.batches
    print(f"D3 staged artifact: {ds.n_rows} rows, core {res.core:.6f} == stock {core:.6f}, "
          f"max NLL diff {max_diff:.3e}, forwards={res.counts.forwards} batches={res.counts.batches}")


# --------------------------------------------------------------------------- #
# 9. MPS tiny-model correctness (only if available; serialized)               #
# --------------------------------------------------------------------------- #


def test_mps_tiny_model_if_available(prepared, tok):
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available on this host")
    model_cpu = make_model()
    r_cpu = evaluate(model_cpu, tok, prepared, device="cpu", attention_backend="native", audit=True)
    model_mps = make_model()
    model_mps.load_state_dict(model_cpu.state_dict())
    model_mps.to("mps")
    r_mps = evaluate(model_mps, tok, prepared, device="mps", attention_backend="native", audit=True)
    a_cpu = {a.question_id: a for a in r_cpu.audit}
    a_mps = {a.question_id: a for a in r_mps.audit}
    assert set(a_cpu) == set(a_mps)
    max_diff = 0.0
    for qid in a_cpu:
        assert a_cpu[qid].winner == a_mps[qid].winner and a_cpu[qid].correct == a_mps[qid].correct
        for x, y in zip(a_cpu[qid].option_scores, a_mps[qid].option_scores):
            max_diff = max(max_diff, abs(x - y))
    assert max_diff < 1e-3
    assert r_mps.core == pytest.approx(r_cpu.core, abs=1e-4)
    print(f"MPS vs CPU: max NLL diff {max_diff:.3e}, core {r_mps.core:.6f} vs {r_cpu.core:.6f}")
