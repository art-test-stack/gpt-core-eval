"""E1+E2 tests — the ordinary AND packed CORE evaluator (src/core_eval/evaluator.py).

Deterministic small CPU tests with a tiny REAL HF-style causal LM within the
laptop limits (2 layers, d_model/depth = 32/2 = 16 <= 32, 2 query heads,
context <= 258, <= 4 rows per forward incl. expanded options) plus the
D3-style staged tiny artifact built by the real D1 builder.  E2 sections also
exercise a tiny REAL GPT-Lab DenseTransformer (benchmarks/gptlab.py adapter)
when CORE_EVAL_GPTLAB_SRC points at a gpt-lab checkout.

Stock reference (pinned, read-only on disk at
rewrite-d1/.tmp/codex/d1/nanochat @ 92d63d4e8bb4df75c3b71618f31ddde2378b2bcd):
nanochat/core_eval.py (evaluate_example / forward_model / stack_sequences)
and scripts/base_eval.py (evaluate_core: a_t, c_t = (a_t - b_t)/(1 - b_t),
CORE = mean_t(c_t), random baseline stored as a fraction by the D1 builder).
``stock_reference`` below re-implements that pinned math independently and
batches ONE QUESTION at a time (the allowed stock reference); the evaluator
under test cross-question batches through the same S1 scoring path.

Covered (E1): exact sample identities / MC-schema mean conditional NLLs / LM
decisions / random-baseline correction / per-task score and CORE vs stock;
ordinary single-question vs cross-question batches identical; distributed
reduction with deterministic uneven/empty shard fixtures (hand-computed
expected values, count-based not average-of-rank-averages); bound enforcement
and actual forward/head call counts; audit records; eval/train state and
attention-registry restoration on normal and exceptional exit; cap/config
validation; MPS tiny-model correctness if available.

Covered (E2, packed strategy): packed vs ordinary vs independent native
teacher-forced rows — identical winners/LM decisions, per-token NLLs, mean
NLLs, selected logits, input identities, score spans; branch-local positions
and exact score maps of L1 plan_packed; sibling and other-question perturbation
isolation; native attention restored even when the forward throws; HF
sliding_window and GPT-Lab window_sizes (right==0) through the packed path with
the C5 left-only normalized window, right!=0 rejected with
UnsupportedModelError before forward; GQA / nondefault scale / logits softcap /
GPT-Lab logits softcap through the packed path; packed vs ordinary stock CORE
equality incl. distributed shards; unique vs ordinary token counts; actual
forward/head/attention-call instrumentation; MPS packed correctness if
available.

Covered (I1, TODO §11): ``attention_backend="metal"`` integrates the reviewed
K4a native Metal op into the packed evaluator path — unknown backend names and
non-MPS hardware/unsupported dtypes rejected before any forward (original load
error chained, no silent fallback); tiny end-to-end MPS parity packed-metal vs
torch-oracle vs native independent rows (winners/LM decisions identical, CORE
unchanged, NLL drift within tolerance); actual kernel execution counted via
the K4a binding's ``kernel_stats`` (python_calls == substituted calls,
kernel_calls == warmup + layer dispatches, metadata device transfer once per
batch); distributed combine merges the backend evidence.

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

_gptlab_src = os.environ.get("CORE_EVAL_GPTLAB_SRC")
if _gptlab_src:
    sys.path.insert(0, _gptlab_src)

from core_eval.attention import (  # noqa: E402
    UnsupportedBackendError,
    get_attention_backend,
    shared_prefix_attn,
)
from core_eval import data as D  # noqa: E402
from core_eval.data import load_prepared  # noqa: E402
from core_eval.evaluator import (  # noqa: E402
    EvaluatorError,
    combine_results,
    evaluate,
    shard_question_ids,
)
from core_eval.layout import pack_shared_prefix, plan_packed  # noqa: E402
from core_eval.model import ModelAdapter, UnsupportedModelError, normalize_window  # noqa: E402
import core_eval.evaluator as evaluator_mod  # noqa: E402
from test_data import (  # noqa: E402
    TINY_TASKS,
    TinyTokenizer,
    make_artifact,
    make_rank_sidecar,
    tiny_rows,
    tok_ids,
)

import benchmarks.gptlab as gptlab_glue  # noqa: E402

transformers = pytest.importorskip("transformers", reason="bench extra: transformers not installed")


# --------------------------------------------------------------------------- #
# fixtures                                                                    #
# --------------------------------------------------------------------------- #


def make_model(vocab=128, max_pos=64, seed=1234, **kw):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    base = dict(
        vocab_size=vocab, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=max_pos,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        attention_bias=False, tie_word_embeddings=False,
    )
    base.update(kw)
    cfg = LlamaConfig(**base)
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


def test_gptlab_explicit_native_tokenizer_preserves_wrapped_bos(tmp_path, monkeypatch):
    Tokenizer = pytest.importorskip("gpt_lab.tokenizer.tokenizer").Tokenizer
    from types import SimpleNamespace
    from test_model import make_gptlab_model

    config = SimpleNamespace(name="local-byte", pat_str=r"(?s).", vocab_size=257,
                             special_tokens=SimpleNamespace(bos="<BOS>"))
    tokenizer = Tokenizer({bytes([i]): i for i in range(256)}, ["<BOS>"], config)
    model, _ = make_gptlab_model(vocab_size=257)
    with torch.no_grad():
        model.lm_head.weight.normal_(0, 0.06)
        for block in model.blocks:
            block.attention.o_proj.weight.normal_(0, 0.10)
    adapter = gptlab_glue.gptlab_adapter(model, tokenizer)
    rows = tiny_rows()
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, TINY_TASKS)
    equivalent = Tokenizer({bytes([i]): i for i in range(256)}, ["<BOS>"], config)
    import copy
    results = []
    fingerprints = []
    for i, supplied in enumerate((None, tokenizer, copy.copy(tokenizer), equivalent, adapter.tokenizer)):
        monkeypatch.setenv("CORE_EVAL_CACHE_DIR", str(tmp_path / f"cache-{i}"))
        actual = adapter.tokenizer if supplied is None else supplied
        cold, warm = D.LoadStats(), D.LoadStats()
        ds = load_prepared(art, "cap16", tokenizer=actual, max_context=32, stats=cold)
        ready = load_prepared(art, "cap16", tokenizer=actual, max_context=32, stats=warm)
        assert not cold.cache_hit and warm.cache_hit and warm.tokenize_calls == 0
        fingerprints.append(cold.fingerprint)
        result = evaluate(adapter, supplied, (art, "cap16"), device="cpu", audit=True)
        assert result.load["cache_hit"] is True
        if i == 0:
            native_nlls = {}
            for row in ds.rows():
                ids = torch.tensor([row.token_ids])
                with torch.no_grad():
                    logits = model(input_ids=ids, labels=ids).logits[0]
                start, end = row.score_start, row.score_end
                native_nlls.setdefault(row.question_id, []).extend(F.cross_entropy(
                    logits[start-1:end-1].float(), ids[0, start:end], reduction="none").tolist())
        for record in result.audit:
            assert record.event_nlls == pytest.approx(native_nlls[record.question_id], abs=2e-6)
        for prepared in (ds, ready):
            from_prepared = evaluate(adapter, supplied, prepared, device="cpu", audit=True)
            assert from_prepared.audit == result.audit and from_prepared.core == result.core
        for record in result.audit:
            raw = next(row for row in rows if row["question_id"] == record.question_id)
            texts = raw["choices"] if raw["type"] != "lm" else [raw["full"]]
            assert record.token_ids == tokenizer.encode_batch(texts, prepend_bos=True)
            assert all(tokens[0] == 256 and tokens.count(256) == 1 for tokens in record.token_ids)
        results.append(result)
    assert fingerprints[1] == fingerprints[2] == fingerprints[3]
    for result in results[1:]:
        assert [(a.token_ids, a.score_spans) for a in result.audit] == [
            (a.token_ids, a.score_spans) for a in results[0].audit]
        assert result.core == results[0].core
        assert [(a.winner, a.correct, a.option_scores, a.event_nlls) for a in result.audit] == [
            (a.winner, a.correct, a.option_scores, a.event_nlls) for a in results[0].audit
        ]


@pytest.mark.parametrize("eos,pad", [(None, None), ("<eos>", "<pad>"), ("<eos>", "<eos>")])
def test_real_hf_special_content_padding_and_crop(tmp_path, monkeypatch, eos, pad):
    tokenizers = pytest.importorskip("tokenizers")
    vocab = {"<bos>": 0, "<eos>": 1, "<pad>": 2, "ctx": 3, "ans": 4, "[UNK]": 5}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend,
        bos_token="<bos>", eos_token=eos, pad_token=pad, unk_token="[UNK]")
    rows = [dict(task="lm", question_id=f"lm/{i}", source_index=i, type="lm",
        prompt=prompt, full=prompt + "<eos> <pad>", choices=[], gold=-1,
        demo_ids=[], delimiter=" ") for i, prompt in enumerate(("ctx ctx ctx ctx ", "ctx "))]
    art = make_artifact(tmp_path / "art", "full", None, rows,
                        [dict(task="lm", type="lm", dataset_uri="lm.jsonl", random_baseline=0.0, N_t=2, n_selected=2)])
    ds = load_prepared(art, "full", tokenizer=tokenizer, max_context=6, cache_dir=tmp_path / "cache")
    model = make_model(vocab=6, max_pos=8)
    expected = {}
    native_greedy = {}
    for row in ds.rows():
        ids = torch.tensor([row.token_ids])
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0]
        start, end = row.score_start, row.score_end
        assert list(row.token_ids[start:end]) == [1, 2]
        native_greedy[row.question_id] = logits[start-1:end-1].argmax(-1).tolist()
        expected[row.question_id] = F.cross_entropy(logits[start-1:end-1], ids[0, start:end], reduction="none").tolist()
    batches = []
    original = evaluator_mod.plan_ordinary
    def capture(*args, **kwargs):
        planned = original(*args, **kwargs)
        batches.extend(planned)
        return planned
    monkeypatch.setattr(evaluator_mod, "plan_ordinary", capture)
    results = []
    for strategy in ("ordinary", "packed"):
        result = evaluate(model, tokenizer, (art, "full"), device="cpu", strategy=strategy,
                          max_context=6, audit=True)
        for record in result.audit:
            assert record.greedy_tokens == native_greedy[record.question_id]
            assert record.correct == (record.greedy_tokens == [1, 2])
            assert record.cropped == [record.question_id == "lm/0"]
            assert record.event_nlls == pytest.approx(expected[record.question_id], abs=2e-6)
            assert record.token_ids[0][record.score_spans[0][0]:record.score_spans[0][1]] == [1, 2]
        shards = [evaluate(model, tokenizer, (art, "full"), device="cpu", strategy=strategy,
                    max_context=6, audit=True, rank_id=i, world_size=3) for i in range(3)]
        combined = combine_results(shards[::-1])
        assert combined.core == result.core and combined.counts.questions_evaluated == 2
        by_id = {a.question_id: a for a in result.audit}
        for record in combined.audit:
            assert record.event_nlls == pytest.approx(by_id[record.question_id].event_nlls, abs=2e-6)
            assert record.correct == by_id[record.question_id].correct
        results.append(result)
    assert results[0].core == results[1].core
    padding = [batch.input_ids[~batch.attention_mask.bool()] for batch in batches]
    padding = torch.cat(padding)
    assert padding.numel() > 0 and torch.all(padding == D.get_pad_token_id(tokenizer))
    if eos is None:
        import copy
        changed = copy.deepcopy(tokenizer)
        changed.bos_token = "<eos>"
        cache = tmp_path / "preloaded"
        for hit in (False, True):
            stats = D.LoadStats()
            prepared = load_prepared(art, "full", tokenizer=tokenizer, max_context=6,
                                     cache_dir=cache, stats=stats)
            assert stats.cache_hit is hit
            handle = model.model.register_forward_pre_hook(lambda *_: pytest.fail("conflict reached forward"))
            try:
                for strict in (True, False):
                    with pytest.raises(EvaluatorError, match="BOS"):
                        evaluate(model, changed, prepared, device="cpu", max_context=6, strict=strict)
                    with pytest.raises(EvaluatorError, match="prepar.*context"):
                        evaluate(model, tokenizer, prepared, device="cpu", max_context=8, strict=strict)
            finally:
                handle.remove()
            # The requested context widens, but the model's effective context does not.
            small_model = make_model(vocab=6, max_pos=6)
            assert evaluate(small_model, tokenizer, prepared, device="cpu", max_context=8).counts.questions_evaluated == 2
        uncropped = load_prepared(art, "full", tokenizer=tokenizer, max_context=7,
                                  cache_dir=tmp_path / "uncropped")
        assert not uncropped.cropped.any()
        for context in (6, 8):
            result = evaluate(model, tokenizer, uncropped, device="cpu", max_context=context)
            source = evaluate(model, tokenizer, (art, "full"), device="cpu", max_context=context)
            assert result.core == source.core and result.counts.questions_evaluated == 2
        direct = D.read_prepared(next(cache.glob("*.corebin")), task_types={"lm": "lm"})
        direct.config, direct.task_table = prepared.config, prepared.task_table
        assert evaluate(model, changed, direct, device="cpu", max_context=8).counts.questions_evaluated == 2


@pytest.mark.parametrize("strategy,max_rows,n_choices,eligible", [
    ("packed", 4, 2, True), ("ordinary", 4, 2, False),
    ("packed", 1, 2, False), ("packed", 4, 1, False),
])
def test_rank_only_for_complete_shared_single_token_choices(tmp_path, model, tok, strategy, max_rows, n_choices, eligible):
    rows = tiny_rows()
    rows[0]["choices"] = rows[0]["choices"][:n_choices]
    rows[0]["gold"] = min(rows[0]["gold"], n_choices - 1)
    rows[2]["choices"] = ["ax", "bx"]  # single token, distinct predictor states
    rows.insert(1, rows.pop())  # keep LM beside the rank-eligible question
    tasks = [dict(t) for t in TINY_TASKS]
    tasks[0]["random_baseline"] = 0.5
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, tasks)
    ds = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    if n_choices == 1:
        # A supplied one-choice prepared row can still declare a scored token.
        length = ds.row(0).length
        ds.score_start[0], ds.score_end[0] = length - 1, length
    reference, _, core, _ = stock_reference(model, tok, ds)
    exact = evaluate(model, tok, ds, device="cpu", strategy=strategy,
                     max_rows=max_rows, attention_backend="torch", audit=True)
    rank = evaluate(model, tok, ds, device="cpu", strategy=strategy,
                    max_rows=max_rows, attention_backend="torch", scoring="rank", audit=True)
    assert rank.scoring == "rank" and rank.core == exact.core == core
    assert rank.counts.scoring_lse == exact.counts.scoring_lse - int(eligible)
    assert rank.counts.scoring_candidate_rows == (2 if eligible else 0)
    exact_audit = {r.question_id: r for r in exact.audit}
    for rec in rank.audit:
        native = reference[rec.question_id]
        assert rec.winner == native[4] and rec.correct == native[3]
        if eligible and rec.question_id == "mcq/0":
            assert rec.score_kind == "ranking_proxy" and rec.event_nlls == []
            assert [x - rec.option_scores[0] for x in rec.option_scores] == pytest.approx(
                [x - native[5][0] for x in native[5]], abs=1e-5)
        else:
            assert rec.score_kind == "nll"
            assert rec.option_scores == pytest.approx(exact_audit[rec.question_id].option_scores, abs=1e-5)
            assert rec.event_nlls == pytest.approx(exact_audit[rec.question_id].event_nlls, abs=1e-5)
    if eligible:
        from dataclasses import replace
        from types import SimpleNamespace
        from benchmarks.run import validate_audit

        lm = next(rec for rec in rank.audit if rec.kind == "lm")
        proxy = next(rec for rec in rank.audit if rec.score_kind == "ranking_proxy")
        assert lm.batch_rows[0][0] == proxy.batch_rows[0][0]
        assert lm.greedy_tokens == exact_audit[lm.question_id].greedy_tokens
        shifted = replace(rank, audit=[replace(rec, option_scores=[x + 100 for x in rec.option_scores])
                                       if rec.score_kind == "ranking_proxy" else rec for rec in rank.audit])
        args = SimpleNamespace(arms=["rank", "packed"], max_rows=max_rows)
        report = validate_audit({"rank": shifted, "packed": exact}, {}, ds, args, 64, tok.get_bos_token_id())
        assert report["reference_arm"] == "packed" and report["failures"] == []
        assert report["per_arm"]["rank"]["proxy_questions_compared"] == 1
        inconsistent = replace(shifted, counts=replace(shifted.counts, scoring_candidate_rows=0))
        rejected = validate_audit({"rank": inconsistent, "packed": exact}, {}, ds, args, 64, tok.get_bos_token_id())
        assert any("proxy execution" in failure for failure in rejected["failures"])


def test_mixed_batch_reuses_exact_projection_for_greedy(prepared, model, tok, monkeypatch):
    from core_eval.scoring import NativeHead

    lm_row = next(r for r in prepared.rows() if r.kind == "lm")
    with torch.no_grad():
        logits = model(torch.tensor([lm_row.token_ids])).logits
    expected = logits.argmax(-1)[0, lm_row.score_start - 1:lm_row.score_end - 1].tolist()
    calls = []
    project = NativeHead.project

    def recording_project(self, hidden, rows=None):
        calls.append(hidden.shape[0])
        return project(self, hidden, rows)

    monkeypatch.setattr(NativeHead, "project", recording_project)
    result = evaluate(model, tok, prepared, device="cpu", max_rows=4, audit=True)
    events = sum(r.score_end - r.score_start for r in prepared.rows())
    assert sum(calls) == events
    assert result.counts.projected_states == events * 2
    record = next(a for a in result.audit if a.kind == "lm")
    assert record.greedy_tokens == expected
    assert record.correct == (expected == list(lm_row.token_ids[lm_row.score_start:lm_row.score_end]))


@pytest.mark.parametrize("vocab, capture", [(4096, True), (4097, False)])
def test_full_logit_audit_is_bounded(tmp_path, tok, vocab, capture):
    rows = [dict(task="lmq", question_id="lmq/0", source_index=0, type="lm", prompt="ctx",
                 choices=[], gold=-1, full="ctx" + "a" * 16, demo_ids=[], delimiter=" ")]
    tasks = [dict(task="lmq", type="lm", dataset_uri="lm.jsonl", N_t=1,
                  n_selected=1, random_baseline=0.0)]
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, tasks)
    ds = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    model = make_model(vocab=vocab)
    result = evaluate(model, tok, ds, device="cpu", audit=True)
    record = result.audit[0]
    assert (record.selected_logits is not None) == capture
    assert len(record.greedy_tokens) == len(record.event_nlls) == 16
    assert record.token_ids == [list(ds.row(0).token_ids)]
    assert record.score_spans == [(4, 20)]
    assert result.counts.head_calls == 1 + int(capture)


@pytest.mark.parametrize("strategy", ["ordinary", "packed"])
def test_gptlab_bf16_native_tie_uses_activation_precision(tmp_path, tok, monkeypatch, strategy):
    from test_model import make_gptlab_model

    model, _ = make_gptlab_model(n_kv_heads=1, softcap=12.0)
    model._enforce_precision(torch.bfloat16)
    prompt = "Q0? "
    targets = [tok._id("-"), tok._id("X")]
    ids = torch.tensor([tok_ids(prompt)])
    hidden = []
    hook = model.lm_head.register_forward_pre_hook(lambda module, args: hidden.append(args[0].detach()))
    with torch.no_grad():
        model(ids)
    hook.remove()
    state = hidden[0][0, -1]
    coord = int(state.abs().argmax())
    sign = float(state[coord].sign())
    with torch.no_grad():
        model.lm_head.weight[targets, :] = 0
        model.lm_head.weight[targets[0], coord] = sign
        model.lm_head.weight[targets[1], coord] = 1.003 * sign
        native_logits = model(ids).logits[0, -1]
    assert next(model.parameters()).dtype == model.lm_head.weight.dtype == torch.float32
    assert state.dtype == torch.bfloat16
    assert native_logits[targets[0]] == native_logits[targets[1]]
    rows = [dict(task="mcq", question_id="mcq/0", source_index=0, type="mc", prompt=prompt,
                 choices=[prompt + "-", prompt + "X"], gold=0, full="", demo_ids=[], delimiter=" ")]
    tasks = [dict(task="mcq", type="mc", dataset_uri="mcq.jsonl", N_t=1,
                  n_selected=1, random_baseline=0.5)]
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, tasks)
    ds = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    dtypes = []
    native_backend = evaluator_mod.get_attention_backend

    def recording_backend(*args, **kwargs):
        dtypes.append(kwargs["dtype"])
        return native_backend(*args, **kwargs)

    monkeypatch.setattr(evaluator_mod, "get_attention_backend", recording_backend)
    result = evaluate(gptlab_glue.gptlab_adapter(model, tok), None, ds, device="cpu",
                      strategy=strategy, attention_backend="torch", audit=True)
    record = result.audit[0]
    assert record.winner == 0 and record.correct
    assert record.option_scores[0] == record.option_scores[1]
    assert dtypes == [torch.bfloat16]
    expected_nlls = torch.logsumexp(native_logits.float(), dim=-1) - native_logits[targets].float()
    assert record.option_scores == pytest.approx(expected_nlls.tolist(), abs=1e-5)


@pytest.mark.parametrize("strategy", ["ordinary", "packed"])
def test_source_preparation_respects_model_capacity(tmp_path, tok, strategy):
    model = make_model(max_pos=3)
    rows = [
        dict(task="lmq", question_id=f"lmq/{i}", source_index=i, type="lm",
             prompt=p, choices=[], gold=-1, full=p + a, demo_ids=[], delimiter=" ")
        for i, (p, a) in enumerate((("ctx", "abcd"), ("a", "b")))
    ]
    tasks = [dict(task="lmq", type="lm", dataset_uri="lm.jsonl", N_t=2,
                  n_selected=2, random_baseline=0.0)]
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, tasks)
    stats = D.LoadStats()
    narrow = load_prepared(art, "cap16", tokenizer=tok, max_context=3,
                           cache_dir=tmp_path / "narrow", stats=stats)
    wide = load_prepared(art, "cap16", tokenizer=tok, max_context=64,
                         cache_dir=tmp_path / "wide")
    results = [evaluate(model, tok, source, device="cpu", strategy=strategy,
                        max_context=64, audit=True)
               for source in ((art, "cap16"), narrow, wide)]
    direct = results[0]
    assert direct.load["fingerprint"] == stats.fingerprint
    row = narrow.row(1)
    ids = torch.tensor([row.token_ids])
    with torch.no_grad():
        predictions = model(ids).logits.argmax(-1)
    correct = bool((predictions[0, row.score_start - 1:row.score_end - 1]
                    == ids[0, row.score_start:row.score_end]).all())
    for result in results:
        assert result.load["effective_context"] == 3
        assert result.counts.questions_evaluated == result.counts.questions_skipped == 1
        assert [s["question_id"] for s in result.skipped] == ["lmq/0"]
        assert result.audit[0].token_ids == [list(row.token_ids)]
        assert result.audit[0].correct == correct
        assert result.core == float(correct)


@pytest.mark.parametrize("strategy", ["ordinary", "packed"])
def test_real_hf_tokenizer_source_evaluation(tmp_path, strategy):
    import tokenizers

    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"[UNK]": 0, "[BOS]": 1, "A": 2, "B": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="[BOS]", unk_token="[UNK]")
    rows = [dict(task="lmq", question_id="lmq/0", source_index=0, type="lm",
                 prompt="A", choices=[], gold=-1, full="A B", demo_ids=[], delimiter=" ")]
    tasks = [dict(task="lmq", type="lm", dataset_uri="lm.jsonl", N_t=1,
                  n_selected=1, random_baseline=0.0)]
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, tasks)
    model = make_model(vocab=4)
    with torch.no_grad():
        logits = model(torch.tensor([[1, 2, 3]])).logits
    result = evaluate(model, tok, (art, "cap16"), device="cpu", strategy=strategy, audit=True)
    assert result.audit[0].token_ids == [[1, 2, 3]]
    assert result.audit[0].score_spans == [(2, 3)]
    assert result.audit[0].correct == bool(logits[0, 1].argmax() == 3)
    assert result.audit[0].event_nlls == pytest.approx(
        [float(F.cross_entropy(logits[0, 1:2], torch.tensor([3])))], abs=1e-6)


@pytest.mark.parametrize("mode", ["reference", "exact", "rank"])
@pytest.mark.parametrize("forced_tie", [False, True])
def test_audit_option_ids_follow_token_and_span_order(prepared, model, tok, mode, forced_tie):
    prepared.options[:3] = [2, 0, 1]
    if forced_tie:
        with torch.no_grad():
            model.lm_head.weight.zero_()  # uniform native logits: every target NLL is log(vocab)
    if mode == "reference":
        from benchmarks.reference import native_reference
        result = native_reference(ModelAdapter(model, tok), prepared, max_rows=1, audit=True)
    else:
        result = evaluate(model, tok, prepared, device="cpu", max_rows=1, scoring=mode,
                          strategy="packed" if mode == "rank" else "ordinary", audit=True)
    for record in result.audit:
        rows = [r for r in prepared.rows() if r.question_id == record.question_id]
        assert list(zip(record.option_ids, record.token_ids, record.score_spans)) == [
            (r.option, list(r.token_ids), (r.score_start, r.score_end)) for r in rows
        ]
        if record.question_id == "mcq/0":
            assert record.option_ids == [2, 0, 1]
            assert record.option_scores == pytest.approx(record.event_nlls, abs=1e-6)
            assert record.winner == min(zip(record.event_nlls, record.option_ids))[1]
            assert len({batch for batch, _ in record.batch_rows}) == 3
            assert all(row == 0 for _, row in record.batch_rows)
            assert record.score_kind == "nll"  # split options require exact fallback, even in rank mode
            if forced_tie:
                assert len(set(record.option_scores)) == 1
                assert record.option_scores == pytest.approx([math.log(model.config.vocab_size)] * 3)
                assert record.winner == 0  # evaluator returns the lowest tied option ID, not position 0's ID 2


@pytest.mark.parametrize("strategy", ["ordinary", "packed"])
def test_multitoken_lm_requires_every_token(tmp_path, model, tok, strategy):
    prompt = "ctx"
    ids = torch.tensor([tok_ids(prompt)])
    with torch.no_grad():
        first = int(model(ids).logits[0, -1].argmax())
        ids = torch.cat([ids, torch.tensor([[first]])], dim=1)
        second = int(model(ids).logits[0, -1].argmax())
    assert 4 <= first < 128 and 4 <= second < 128
    correct = chr(first - 4) + chr(second - 4)
    wrong = chr(first - 4) + ("A" if second != tok._id("A") else "B")
    rows = [
        dict(task="lmq", question_id=f"lmq/{i}", source_index=i, type="lm",
             prompt=prompt, choices=[], gold=-1, full=prompt + answer,
             demo_ids=[], delimiter=" ")
        for i, answer in enumerate((wrong, correct))
    ]
    tasks = [dict(task="lmq", type="lm", dataset_uri="lm.jsonl", N_t=2,
                  n_selected=2, random_baseline=0.0)]
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, tasks)
    ds = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    outcomes, _, core, _ = stock_reference(model, tok, ds)
    assert not outcomes["lmq/0"][3] and outcomes["lmq/1"][3]
    result = evaluate(model, tok, ds, device="cpu", strategy=strategy,
                      attention_backend="torch", audit=True)
    assert {a.question_id: a.correct for a in result.audit} == {
        q: outcome[3] for q, outcome in outcomes.items()
    }
    assert result.core == core == 0.5


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("strategy", ["ordinary", "packed"])
def test_nonfinite_scores_rejected(prepared, model, tok, strategy, value):
    with torch.no_grad():
        model.lm_head.weight[0].fill_(value)
    with pytest.raises(EvaluatorError, match="nonfinite"):
        evaluate(model, tok, prepared, device="cpu", strategy=strategy,
                 attention_backend="torch")


@pytest.mark.parametrize("scoring", ["exact", "rank"])
def test_scoring_rejects_target_in_padded_vocab(prepared, model, tok, scoring):
    from core_eval.scoring import ScoringError

    model.config.vocab_size = 127  # embedding/head storage still has 128 rows
    prepared.token_ids[int(prepared.row_offsets[1]) - 1] = 127
    with pytest.raises(ScoringError, match="target.*trimmed valid vocab"):
        evaluate(model, tok, prepared, device="cpu", strategy="packed", scoring=scoring)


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
    # audit=True adds one native head call per batch.
    assert r4.counts.projected_states == exp_u * 2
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


@pytest.mark.parametrize("other_alpha", [None, 1.0])
def test_strict_combine_rejects_mixed_weighting(big_prepared, model, tok, other_alpha):
    ranks = [evaluate(model, tok, big_prepared, device="cpu", rank_id=r, world_size=2, alpha=alpha)
             for r, alpha in enumerate((0.0, other_alpha))]
    for ordered in (ranks, ranks[::-1]):
        with pytest.raises(EvaluatorError, match="weight"):
            combine_results(ordered)


def test_weighted_combine_accepts_empty_first_rank(prepared, model, tok):
    ranks = [evaluate(model, tok, prepared, device="cpu", rank_id=r, world_size=5, alpha=0.5)
             for r in range(5)]
    assert ranks[-1].per_task == {} and ranks[-1].weighted["alpha"] == 0.5
    for i, rank in enumerate(ranks):
        rank.load["tokenize_calls"] = 1
        rank.load["parquet_rows_read"] = 2
        rank.load["cache_hit"] = bool(i % 2)
    result = combine_results(ranks[::-1])
    full = evaluate(model, tok, prepared, device="cpu", alpha=0.5)
    assert list(result.per_task) == list(full.per_task)
    assert result.load["shard_questions"] == dict(zip(prepared.question_ids, prepared.tasks))
    assert ranks[-1].load["shard_questions"] == {}
    assert result.load == combine_results(ranks).load
    assert not result.load.keys() & {"cache_hit", "parquet_rows_read", "tokenize_calls"}
    assert result.core == full.core
    assert result.weighted["C_alpha"] == pytest.approx(full.weighted["C_alpha"])
    assert result.weighted["weights"] == pytest.approx(full.weighted["weights"])


def test_strict_combine_requires_complete_consistent_ranks(big_prepared, model, tok):
    import dataclasses

    ranks = [evaluate(model, tok, big_prepared, device="cpu", rank_id=r, world_size=2)
             for r in range(2)]
    with pytest.raises(EvaluatorError, match="rank"):
        combine_results(ranks[:1])
    with pytest.raises(EvaluatorError, match="rank"):
        combine_results([ranks[0], dataclasses.replace(ranks[1], rank_id=2)])
    with pytest.raises(EvaluatorError, match="context"):
        other = evaluate(model, tok, big_prepared, device="cpu", max_context=32,
                         rank_id=1, world_size=2)
        combine_results([ranks[0], other])
    changed = dict(ranks[1].per_task)
    changed["mcq"] = dataclasses.replace(changed["mcq"], b_t=0.66)
    with pytest.raises(EvaluatorError, match="metadata"):
        combine_results([ranks[0], dataclasses.replace(ranks[1], per_task=changed)])
    big_prepared.token_ids[1] += 1
    other = evaluate(model, tok, big_prepared, device="cpu", rank_id=1, world_size=2)
    assert ranks[0].load["prepared_sha256"] != other.load["prepared_sha256"]
    with pytest.raises(EvaluatorError, match="prepared"):
        combine_results([ranks[0], other])


def test_strict_rejects_missing_question_group(tmp_path, model, tok):
    rows = [r for r in big_rows() if r["question_id"] != "mcq/0"]
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, BIG_TASKS)
    ds = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    with pytest.raises(EvaluatorError, match="question.*count"):
        evaluate(model, tok, ds, device="cpu")


def test_strict_combine_reconciles_skips_and_empty_ranks(tmp_path, model, tok):
    rows = [
        dict(task="lmq", question_id=f"lmq/{i}", source_index=i, type="lm",
             prompt=p, choices=[], gold=-1, full=p + a, demo_ids=[], delimiter=" ")
        for i, (p, a) in enumerate((("p" * 20, "a" * 10), ("ctx", "a")))
    ]
    tasks = [dict(task="lmq", type="lm", dataset_uri="lm.jsonl", N_t=2,
                  n_selected=2, random_baseline=0.0)]
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, tasks)
    ds = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache",
                       max_context=8)
    single = evaluate(model, tok, ds, device="cpu", max_context=8, audit=True)
    assert "shard_questions" not in single.load and "prepared_sha256" not in single.load
    assert combine_results([single]).core == single.core
    ranks = [evaluate(model, tok, ds, device="cpu", max_context=8, rank_id=r, world_size=3, audit=True)
             for r in range(3)]
    combined = combine_results(ranks)
    assert combined.counts.questions_evaluated == len(combined.audit) == 1
    assert [s["question_id"] for s in combined.skipped] == ["lmq/0"]
    assert not ranks[2].per_task and not ranks[2].skipped
    ranks[0].skipped.clear()
    with pytest.raises(EvaluatorError, match="coverage"):
        combine_results(ranks)


# --------------------------------------------------------------------------- #
# 4. bound enforcement, crops/skips reporting, instrumented counts           #
# --------------------------------------------------------------------------- #


def test_limits_rejected_never_silent(prepared, model, tok):
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", max_rows=5)
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", max_context=259)
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", strategy="flash")
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", scoring="invalid")
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", attention_backend="flash")
    # packed needs a C5 segments-aware op: native attention over a contiguous
    # packed buffer would leak across sibling branches -> rejected clearly
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", strategy="packed", attention_backend="native")


def test_fa4_backend_names_route_through_the_attention_dispatch(prepared, model, tok):
    """I1 follow-up: the B1 runner arms packed-fa4-mask / packed-fa4-sparse use
    attention_backend="fa4-mask" / "fa4-sparse".  The evaluator allow-list and
    the dispatch (get_attention_backend) both ACCEPT the names now and are
    strict on this CPU host: UnsupportedBackendError with the ORIGINAL device
    error chained — exactly like the metal arm off-MPS (no silent fallback,
    never faked)."""
    # the dispatch evaluate() delegates to: names accepted, strict + chained on CPU
    for name in ("fa4-mask", "fa4-sparse"):
        with pytest.raises(UnsupportedBackendError, match="CUDA SM90") as ei:
            get_attention_backend(name, device=torch.device("cpu"),
                                  dtype=next(model.parameters()).dtype)
        assert ei.value.__cause__ is not None and isinstance(ei.value.__cause__, RuntimeError)
    # metal arm on the same CPU host, for comparison: also strict UnsupportedBackendError
    with pytest.raises(UnsupportedBackendError, match="MPS"):
        get_attention_backend("metal", device=torch.device("cpu"))
    # through the public evaluate(): allow-list admits the fa4 names; strict
    # failure happens at the dispatch (original error chained), same as metal
    with pytest.raises(UnsupportedBackendError, match="CUDA SM90"):
        evaluate(model, tok, prepared, device="cpu", attention_backend="fa4-mask")
    with pytest.raises(UnsupportedBackendError, match="CUDA SM90"):
        evaluate(model, tok, prepared, device="cpu", strategy="packed", attention_backend="fa4-sparse")
    with pytest.raises(UnsupportedBackendError, match="MPS"):
        evaluate(model, tok, prepared, device="cpu", attention_backend="metal")


def test_max_rows_bound_and_forward_counts(prepared, model, tok):
    r = evaluate(model, tok, prepared, device="cpu", max_rows=2, attention_backend="torch")
    # 8 flattened rows, <= 2 rows per forward -> 4 batches, exactly 4 trunk forwards
    assert r.counts.batches == 4 and r.counts.forwards == 4
    assert r.counts.rows == prepared.n_rows == 8
    assert r.counts.max_width <= 258
    # one S1 projection per batch also supplies LM greedy predictions
    assert r.counts.head_calls == 4
    n_events = sum(row.score_end - row.score_start for row in prepared.rows())
    # head projects only selected predictor states (unique per row/col in ordinary),
    # never the full padded (rows x width) grid
    assert r.counts.projected_states == n_events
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


def test_state_restored_normal_and_exceptional(prepared, model, tok, monkeypatch):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    model.train()  # trainer mode
    model.model.layers[0].eval()
    states = [m.training for m in model.modules()]
    p0 = next(model.parameters()).detach().clone()
    res = evaluate(model, tok, prepared, device="cpu", attention_backend="torch")
    assert model.training is True  # restored after normal exit
    assert [m.training for m in model.modules()] == states
    assert not dict(ALL_ATTENTION_FUNCTIONS._local_mapping)  # attention override restored
    assert torch.equal(p0, next(model.parameters()).detach())  # no training-side effects
    assert res.counts.forwards > 0

    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", attention_backend="torch", scoring="invalid")
    assert model.training is True  # restored after exceptional exit
    assert not dict(ALL_ATTENTION_FUNCTIONS._local_mapping)

    # callable from a trainer with a ready adapter as `model`
    adapter = ModelAdapter(model, tok)
    res2 = evaluate(adapter, None, prepared, device="cpu", attention_backend="native")
    assert res2.counts.questions_evaluated == 4
    assert [m.training for m in model.modules()] == states

    def boom(*args, **kwargs):
        raise RuntimeError("batch failure")

    monkeypatch.setattr(evaluator_mod, "_run_batches", boom)
    with pytest.raises(RuntimeError, match="batch failure"):
        evaluate(adapter, None, prepared, device="cpu")
    assert [m.training for m in model.modules()] == states


def test_device_mismatch_rejected_without_moving_model(prepared, model, tok, monkeypatch):
    def unexpected_move(*args, **kwargs):
        pytest.fail("evaluation moved the caller's model")

    monkeypatch.setattr(model, "to", unexpected_move)
    with pytest.raises(EvaluatorError, match="device"):
        evaluate(model, tok, prepared, device="meta")
    assert next(model.parameters()).device == torch.device("cpu")
    assert evaluate(model, tok, prepared, device="cpu:0").counts.questions_evaluated == 4


def test_cuda_shorthand_matches_existing_device_without_move(prepared, model, tok, monkeypatch):
    adapter = ModelAdapter(model, tok)
    monkeypatch.setattr(ModelAdapter, "device", property(lambda self: torch.device("cuda:1")))

    def unexpected_move(*args, **kwargs):
        pytest.fail("evaluation moved the caller's model")

    def reached_loader(*args, **kwargs):
        raise RuntimeError("device check accepted")

    monkeypatch.setattr(model, "to", unexpected_move)
    monkeypatch.setattr(evaluator_mod, "_load_dataset", reached_loader)
    with pytest.raises(RuntimeError, match="device check accepted"):
        evaluate(adapter, None, prepared, device="cuda")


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


@pytest.mark.parametrize("form", ["tuple", "artifact", "prepared"])
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("cap", [-1, 500])
def test_incompatible_caps_rejected_for_all_input_forms(artifact, tok, tmp_path, model, form, strict, cap):
    if form == "tuple":
        dataset = (artifact, "cap16")
    elif form == "artifact":
        dataset = D.resolve_artifact(artifact, "cap16")
    else:
        dataset = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    with pytest.raises(ValueError, match="cap.*incompatible"):
        evaluate(model, tok, dataset, device="cpu", cap=cap, strict=strict)


# --------------------------------------------------------------------------- #
# 8. D3-style staged artifact (real D1 builder) end-to-end + stock parity     #
# --------------------------------------------------------------------------- #


def test_d3_staged_artifact_end_to_end_stock_parity(tmp_path, tok):
    from test_data import _d3_artifact

    art = _d3_artifact(tmp_path)  # real dataset/build.py staging, configs cap16/cap500/full
    ds = load_prepared(art, "full", tokenizer=tok, cache_dir=tmp_path / "cache")
    model = make_model(vocab=128, max_pos=258)
    res = evaluate(model, tok, ds, device="cpu", cap=-1, attention_backend="native", audit=True)
    outcomes, agg, core, _pt = stock_reference(model, tok, ds)
    assert list(res.per_task.keys()) == ["mc_task", "schema_task", "lm_task"]
    assert [res.per_task[t].b_t for t in res.per_task] == [0.25, 0.5, 0.0]
    assert [res.per_task[t].n_evaluated for t in res.per_task] == [20, 3, 4]  # full population
    capped = evaluate(model, tok, (art, "cap16"), device="cpu", cap=16, attention_backend="native")
    assert [capped.per_task[t].n_evaluated for t in capped.per_task] == [16, 3, 4]
    for source in (art, (art, "full"), D.resolve_artifact(art, "full")):
        full = evaluate(model, tok, source, device="cpu", cap=-1, attention_backend="native")
        assert full.counts.questions_evaluated == 27 and full.core == res.core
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


# --------------------------------------------------------------------------- #
# E2 — packed strategy: window normalization (TODO §14 review finding)        #
# --------------------------------------------------------------------------- #


def test_normalize_window_contract():
    # C5 window is LEFT-only: None/int pass through, (left, 0) -> int(left),
    # left < 0 -> None, right != 0 -> UnsupportedModelError before forward
    assert normalize_window(None) is None
    assert normalize_window(4) == 4
    assert normalize_window((4, 0)) == 4
    assert normalize_window([-1, 0]) is None
    assert normalize_window((-1, -1)) is None
    with pytest.raises(UnsupportedModelError):
        normalize_window((4, 2))       # right != 0 rejected
    with pytest.raises(UnsupportedModelError):
        normalize_window((0, 1))
    with pytest.raises(UnsupportedModelError):
        normalize_window((4,))         # malformed
    with pytest.raises(UnsupportedModelError):
        normalize_window(True)
    with pytest.raises(UnsupportedModelError):
        normalize_window("8")


def test_hf_sliding_window_through_packed_path(prepared, tok, monkeypatch):
    """HF sliding_window (right==0) works through the packed path; the C5 op
    receives the normalized LEFT-only int window, never a native tuple."""
    model = make_model(sliding_window=8, layer_types=["sliding_attention", "full_attention"])
    seen_windows = []
    orig = evaluator_mod.shared_prefix_attn

    def recording_op(q, k, v, **kw):
        seen_windows.append(kw.get("window"))
        return orig(q, k, v, **kw)

    monkeypatch.setattr(evaluator_mod, "shared_prefix_attn", recording_op)
    rp = evaluate(model, tok, prepared, device="cpu", strategy="packed", attention_backend="torch", audit=True)
    # every window the op received is None or a plain positive int (C5), never a tuple
    assert seen_windows and all(
        w is None or (isinstance(w, int) and not isinstance(w, bool) and w >= 1) for w in seen_windows
    )
    assert 8 in seen_windows  # the sliding layer's window reached the op as int(8)

    r_ord = evaluate(model, tok, prepared, device="cpu", strategy="ordinary", attention_backend="torch", audit=True)
    r_nat = evaluate(model, tok, prepared, device="cpu", strategy="ordinary", attention_backend="native",
                     max_rows=1, audit=True)
    ap = {a.question_id: a for a in rp.audit}
    ao = {a.question_id: a for a in r_ord.audit}
    an = {a.question_id: a for a in r_nat.audit}
    assert set(ap) == set(ao) == set(an)
    max_d_ord, max_d_nat = 0.0, 0.0
    for q in ap:
        assert ap[q].winner == ao[q].winner == an[q].winner, q
        assert ap[q].correct == ao[q].correct == an[q].correct, q
        for x, y in zip(ap[q].option_scores, ao[q].option_scores):
            max_d_ord = max(max_d_ord, abs(x - y))
        for x, y in zip(ap[q].option_scores, an[q].option_scores):
            max_d_nat = max(max_d_nat, abs(x - y))
    assert max_d_ord < 1e-5                      # packed vs ordinary, same oracle: rounding only
    assert max_d_nat < 5e-3                      # vs native windowed SDPA rows (reported drift)
    assert rp.core == r_ord.core == r_nat.core
    print(f"HF sliding_window=8 packed: op windows seen={sorted(set(map(str, seen_windows)))}, "
          f"max diff vs ordinary-oracle {max_d_ord:.2e}, vs native rows {max_d_nat:.2e}, core {rp.core:.6f}")


def test_gptlab_window_sizes_through_packed_path(tmp_path, tok):
    """GPT-Lab window_sizes with right==0 work through the packed path; a
    right!=0 window is rejected with UnsupportedModelError before any forward."""
    pytest.importorskip("gpt_lab.model.gpt", reason="gpt-lab source not available; set CORE_EVAL_GPTLAB_SRC")
    from gpt_lab.model.gpt import DenseTransformer
    from gpt_lab.utils.schemas import TransformerConfig

    torch.manual_seed(1234)
    cfg = TransformerConfig(
        vocab_size=100, max_context=32, d_model=32, d_ffn=64,
        n_heads=2, n_kv_heads=1, n_layers=2, d_head=16,
        window_pattern="SS", window_size=4, attn_impl="sdpa", softcap=12.0,
    )
    model = DenseTransformer(cfg).to("cpu")
    model.init_weights()
    with torch.no_grad():
        for block in model.blocks:
            block.attention.o_proj.weight.normal_(0, 0.1)
        model.lm_head.weight.normal_(0, 0.1)
    model.eval()
    assert model.window_sizes == [(4, 0), (-1, 0)]

    art = make_artifact(tmp_path / "art", "cap16", 16, gptlab_rows(), TINY_TASKS)
    ds = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    adapter = gptlab_glue.gptlab_adapter(model, tok)

    rp = evaluate(adapter, None, ds, device="cpu", strategy="packed", attention_backend="torch", audit=True)
    calls = adapter.stats.attention_calls
    # raw native windows kept as provenance; the C5 op got the normalized left-only int
    assert {tuple(c["window"]) for c in calls} == {(4, 0), (-1, 0)}
    assert {c["window_c5"] for c in calls} == {5, None}
    assert all(c["window_c5"] is None or isinstance(c["window_c5"], int) for c in calls)
    assert all(c["Hq"] == 2 and c["Hkv"] == 1 for c in calls)  # GQA shapes

    # independent ordinary teacher-forced rows (native attention, 1 row/forward)
    ro = evaluate(adapter, None, ds, device="cpu", strategy="ordinary", attention_backend="native",
                  max_rows=1, audit=True)
    multi = evaluate(adapter, None, ds, device="cpu", strategy="ordinary",
                     attention_backend="native", max_rows=4, audit=True)
    ap = {a.question_id: a for a in rp.audit}
    ao = {a.question_id: a for a in ro.audit}
    _compare_audits({a.question_id: a for a in multi.audit}, ao, tol=1e-5, label="GPT-Lab padded rows")
    assert set(ap) == set(ao)
    max_d = 0.0
    for q in ap:
        assert ap[q].winner == ao[q].winner and ap[q].correct == ao[q].correct, q
        assert ap[q].token_ids == ao[q].token_ids and ap[q].score_spans == ao[q].score_spans, q
        for x, y in zip(ap[q].event_nlls, ao[q].event_nlls):
            max_d = max(max_d, abs(x - y))
        if ap[q].kind == "lm":
            assert ap[q].greedy_tokens == ao[q].greedy_tokens, q
    assert max_d < 1e-5
    assert rp.core == ro.core
    assert rp.counts.unique_tokens < rp.counts.logical_tokens
    print(f"GPT-Lab SS window packed: core {rp.core:.6f} == native rows, max NLL diff {max_d:.2e}, "
          f"unique_tokens {rp.counts.unique_tokens} < logical {rp.counts.logical_tokens}")

    # right != 0 rejected BEFORE any forward (adapter construction = validate)
    trunk_before = adapter.stats.trunk_calls
    model.window_sizes = [(4, 1), (-1, 0)]
    with pytest.raises(UnsupportedModelError, match="right=1"):
        gptlab_glue.gptlab_adapter(model, tok)
    assert adapter.stats.trunk_calls == trunk_before  # no forward ran


# --------------------------------------------------------------------------- #
# E2 — packed vs ordinary vs independent native rows (HF)                     #
# --------------------------------------------------------------------------- #


def _compare_audits(a_packed, a_ref, *, tol, label):
    assert set(a_packed) == set(a_ref)
    max_d = 0.0
    for q in a_packed:
        assert a_packed[q].winner == a_ref[q].winner, q
        assert a_packed[q].correct == a_ref[q].correct, q
        assert a_packed[q].score_spans == a_ref[q].score_spans, q
        assert len(a_packed[q].event_nlls) == len(a_ref[q].event_nlls), q
        assert len(a_packed[q].option_scores) == len(a_ref[q].option_scores), q
        for x, y in zip(a_packed[q].option_scores, a_ref[q].option_scores):
            max_d = max(max_d, abs(x - y))
        for x, y in zip(a_packed[q].event_nlls, a_ref[q].event_nlls):
            max_d = max(max_d, abs(x - y))
        if a_packed[q].kind == "lm":
            assert a_packed[q].greedy_tokens == a_ref[q].greedy_tokens, q
    assert max_d < tol, f"{label}: max diff {max_d} >= {tol}"
    return max_d


def test_packed_vs_ordinary_vs_native_rows_hf(prepared, model, tok):
    """Packed (torch oracle) == ordinary (torch oracle) == independent native
    teacher-forced rows: winners, LM decisions, per-token NLLs, mean NLLs,
    selected logits, input identities, score spans, CORE."""
    r_ord = evaluate(model, tok, prepared, device="cpu", strategy="ordinary", attention_backend="torch", audit=True)
    r_ind = evaluate(model, tok, prepared, device="cpu", strategy="ordinary", attention_backend="native",
                     max_rows=1, audit=True)  # every row its own forward: independent rows
    r_pk = evaluate(model, tok, prepared, device="cpu", strategy="packed", attention_backend="torch", audit=True)
    assert r_pk.strategy == "packed" and r_ord.strategy == "ordinary"

    # stock CORE: identical (winners identical -> integer counts identical)
    assert r_pk.core == r_ord.core == r_ind.core
    assert {t: (x.n_correct, x.n_evaluated, x.c_t) for t, x in r_pk.per_task.items()} == {
        t: (x.n_correct, x.n_evaluated, x.c_t) for t, x in r_ord.per_task.items()}

    a_pk = {a.question_id: a for a in r_pk.audit}
    a_ord = {a.question_id: a for a in r_ord.audit}
    a_ind = {a.question_id: a for a in r_ind.audit}
    d_ord = _compare_audits(a_pk, a_ord, tol=1e-5, label="packed vs ordinary-oracle")
    d_ind = _compare_audits(a_pk, a_ind, tol=1e-4, label="packed vs native rows")

    # selected logits (full vocab per unique state) identical within rounding
    max_logit_d = 0.0
    for q in a_pk:
        assert a_pk[q].selected_logits is not None and a_ord[q].selected_logits is not None
        assert len(a_pk[q].selected_logits) == len(a_ord[q].selected_logits)
        for lp, lo in zip(a_pk[q].selected_logits, a_ord[q].selected_logits):
            assert len(lp) == len(lo) == model.config.vocab_size
            max_logit_d = max(max_logit_d, max(abs(x - y) for x, y in zip(lp, lo)))
    assert max_logit_d < 1e-4

    # input identities: packed audit rows equal the prepared rows exactly
    rows_by_q = {}
    for i in range(prepared.n_rows):
        r = prepared.row(i)
        rows_by_q.setdefault(r.question_id, []).append(r)
    for q, rec in a_pk.items():
        assert sorted(tuple(t) for t in rec.token_ids) == sorted(tuple(r.token_ids) for r in rows_by_q[q])
        assert [tuple(s) for s in rec.score_spans] == [(r.score_start, r.score_end) for r in rows_by_q[q]]

    # near-tie report: winner margins of the packed run (no flips vs ordinary)
    margins = []
    for q, rec in a_pk.items():
        if len(rec.option_scores) >= 2:
            s = sorted(rec.option_scores)
            margins.append((q, s[1] - s[0]))
    min_margin = min(m for _, m in margins) if margins else float("inf")
    assert all(a_pk[q].winner == a_ord[q].winner for q in a_pk)  # no near-tie flips

    # instrumentation: one trunk forward per planned batch, 2 attention calls
    # per forward (2 layers), head work only on unique predictor states
    assert r_pk.counts.forwards == r_pk.counts.batches
    assert r_pk.counts.attention_calls == r_pk.counts.forwards * 2
    assert r_pk.counts.rows == prepared.n_rows
    batches = plan_packed(prepared.rows(), max_rows=4, max_context=64, max_width=64)
    uniq_per_batch = []
    for b in batches:
        keys = torch.cat([b.score_map[r][:, 0] for r in range(b.n_rows)
                          if b.row_meta[r].score_end > b.row_meta[r].score_start])
        uniq_per_batch.append(int(torch.unique(keys).numel()))
    n_uniq = sum(uniq_per_batch)
    # exact scoring and audit native head each project once per batch
    assert r_pk.counts.projected_states == n_uniq * 2
    assert r_pk.counts.head_calls == len(batches) * 2
    assert r_pk.counts.projected_states < r_pk.counts.rows * r_pk.counts.max_width

    # unique vs ordinary token counts: the shared prefix is stored once
    assert r_pk.counts.logical_tokens == r_ord.counts.logical_tokens
    assert r_pk.counts.unique_tokens < r_pk.counts.logical_tokens
    assert r_pk.counts.max_width == max(b.physical_width for b in batches)
    print(f"packed vs ordinary/native: core {r_pk.core:.6f} identical; max NLL diff vs oracle {d_ord:.2e}, "
          f"vs native rows {d_ind:.2e}, max selected-logit diff {max_logit_d:.2e}; min winner margin {min_margin:.4f}; "
          f"unique_tokens {r_pk.counts.unique_tokens} < logical {r_pk.counts.logical_tokens}; "
          f"forwards {r_pk.counts.forwards}, attn_calls {r_pk.counts.attention_calls}, "
          f"head_calls {r_pk.counts.head_calls}, projected_states {r_pk.counts.projected_states} (unique {n_uniq}/batch-sum)")


def test_packed_layout_positions_and_score_map(prepared, tok):
    """L1 plan_packed maps/positions proven independently of the metadata:
    branch-local positions reset after the shared prefix, the prefix is stored
    exactly once, and every score_map entry is the exact (predictor, target)."""
    rows = prepared.rows()
    batches = plan_packed(rows, max_rows=4, max_context=64, max_width=64)
    assert batches
    row_by_key = {(r.question_id, r.option): r for r in rows}
    for b in batches:
        T = b.physical_width
        seg = b.segments.tolist()
        # segments form an ordered partition of [0, T)
        assert seg[0][0] == 0 and seg[-1][1] == T
        assert all(seg[i][1] == seg[i + 1][0] for i in range(len(seg) - 1))
        pl = b.prefix_len
        if pl > 0:
            assert seg[0] == [0, pl, 0]  # root prefix segment first
        for r, m in enumerate(b.row_meta):
            row = row_by_key[(m.question_id, m.option)]
            s, e, spl = (int(x) for x in b.segments[m.segment])
            # branch-local positions: sharing branch continues at prefix_len,
            # independent rows restart at 0
            if spl > 0:
                assert s >= pl
                assert b.positions[s:e].tolist() == list(range(pl, pl + (e - s)))
                # row tokens = shared prefix (stored once) + own branch
                assert b.input_ids[:pl].tolist() == list(row.token_ids[:pl])
                assert b.input_ids[s:e].tolist() == list(row.token_ids[pl:])

                def mapping(j, s=s):
                    return j if j < pl else s + (j - pl)
            else:
                assert b.positions[s:e].tolist() == list(range(e - s))
                assert b.input_ids[s:e].tolist() == list(row.token_ids)

                def mapping(j, s=s):
                    return s + j
            # exact score map: (predictor of t, target t) in packed coordinates
            sm = b.score_map[r].tolist()
            assert sm == [[mapping(t - 1), mapping(t)] for t in range(row.score_start, row.score_end)]
            # targets are the actual scored tokens
            tgt = [int(b.input_ids[tg]) for _, tg in sm]
            assert tgt == list(row.token_ids[row.score_start:row.score_end])
    # the shared prompt tokens appear exactly once in the buffer
    for b in batches:
        if b.prefix_len > 0:
            group = [m for m in b.row_meta if int(b.segments[m.segment][2]) > 0]
            assert len(group) >= 2
            common = rows[0].token_ids  # recompute common prefix of the group rows
            pref = None
            for m in group:
                row = row_by_key[(m.question_id, m.option)]
                if pref is None:
                    pref = list(row.token_ids)
                else:
                    k = 0
                    while k < min(len(pref), len(row.token_ids)) and pref[k] == row.token_ids[k]:
                        k += 1
                    pref = pref[:k]
            assert b.prefix_len == len(pref)
            assert b.input_ids[: b.prefix_len].tolist() == pref
    print(f"packed layout: {len(batches)} batches, prefix lens {[b.prefix_len for b in batches]}, "
          f"physical widths {[b.physical_width for b in batches]}; positions/score maps verified")


def test_packed_perturbation_isolation(prepared, model, tok):
    """Perturbing a sibling branch or another question's row in the same packed
    buffer leaves every other segment's hidden states and selected states
    bit-identical (and the perturbed row's own branch states change)."""
    rows = prepared.rows()
    # 2 options of mcq/0 (shared prefix) + both options of mcq/1 (cross-question
    # rows in the same buffer; mcq/1 opt1's scored span enters its own branch)
    sel = [r for r in rows if r.question_id == "mcq/0"][:2] + [r for r in rows if r.question_id == "mcq/1"]
    assert len(sel) == 4
    b = pack_shared_prefix(sel, max_rows=4, max_context=64, max_width=64)
    assert b.prefix_len > 0 and b.n_rows == 4  # mcq/0 shares its prefix, mcq/1 rides along
    adapter = ModelAdapter(model, tok)

    def run(ids):
        out = adapter.forward_hidden(
            ids.unsqueeze(0).long(), positions=b.positions.unsqueeze(0).long(),
            segments=b.segments, attention_op=shared_prefix_attn,
        )
        return out.hidden[0]  # (T, D)

    def seg_hidden(h, r):
        s, e, _ = (int(x) for x in b.segments[b.row_meta[r].segment])
        return h[s:e]

    def sel_states(h):
        return {r: h[b.score_map[r][:, 0].long()] for r in range(b.n_rows) if b.score_map[r].shape[0]}

    h0 = run(b.input_ids)
    s0 = sel_states(h0)
    vocab = model.config.vocab_size

    def perturb(row_idx):
        ids = b.input_ids.clone()
        s = int(b.segments[b.row_meta[row_idx].segment][0])
        ids[s] = (int(ids[s]) + 7) % vocab
        return ids

    # sibling branch (row 1, same question) perturbed -> every other segment's
    # hidden states and selected states bit-identical; row 1's branch changes
    h1 = run(perturb(1))
    s1 = sel_states(h1)
    for r in (0, 2, 3):
        assert torch.equal(seg_hidden(h0, r), seg_hidden(h1, r)), f"sibling perturbation leaked into row {r} segment"
        assert torch.equal(s0[r], s1[r]), f"sibling perturbation leaked into row {r} selected states"
    assert not torch.equal(seg_hidden(h0, 1), seg_hidden(h1, 1))
    # the shared prefix segment is untouched by a branch perturbation
    assert torch.equal(h0[: b.prefix_len], h1[: b.prefix_len])

    # other question's row (row 3 = mcq/1 opt1, span enters its own branch)
    # perturbed -> all mcq/0 rows unchanged, row 3's own states change
    h2 = run(perturb(3))
    s2 = sel_states(h2)
    for r in (0, 1, 2):
        assert torch.equal(seg_hidden(h0, r), seg_hidden(h2, r)), f"cross-question perturbation leaked into row {r}"
        assert torch.equal(s0[r], s2[r]), f"cross-question perturbation leaked into row {r} selected"
    assert not torch.equal(seg_hidden(h0, 3), seg_hidden(h2, 3))
    assert not torch.equal(s0[3], s2[3])  # its scored predictor sits in its own branch

    # selected logits through the native head obey the same isolation
    logits0 = {r: adapter.head(s0[r]) for r in s0}
    logits2 = {r: adapter.head(s2[r]) for r in s2}
    for r in (0, 1, 2):
        assert torch.equal(logits0[r], logits2[r])
    assert not torch.equal(logits0[3], logits2[3])
    print(f"perturbation isolation: {b.n_rows} rows, prefix_len={b.prefix_len}, T={b.physical_width}; "
          f"sibling and cross-question perturbations fully isolated (bitwise)")


def test_packed_native_attention_restored_on_exception(prepared, model, tok, monkeypatch):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    model.train()
    p0 = next(model.parameters()).detach().clone()

    def boom(*a, **k):
        raise RuntimeError("injected packed failure")

    monkeypatch.setattr(evaluator_mod, "shared_prefix_attn", boom)
    with pytest.raises(RuntimeError, match="injected packed failure"):
        evaluate(model, tok, prepared, device="cpu", strategy="packed", attention_backend="torch")
    monkeypatch.undo()
    assert not dict(ALL_ATTENTION_FUNCTIONS._local_mapping)  # registry restored despite the throw
    assert model.training is True
    assert torch.equal(p0, next(model.parameters()).detach())
    # and the packed path still works afterwards with the real op
    r = evaluate(model, tok, prepared, device="cpu", strategy="packed", attention_backend="torch")
    assert r.counts.questions_evaluated == 4 and r.counts.attention_calls > 0
    assert not dict(ALL_ATTENTION_FUNCTIONS._local_mapping)


def test_packed_gqa_nondefault_scale_softcap_hf(prepared, tok):
    """GQA + a nondefault native attention scale + logits softcap through the
    packed path, vs independent native rows and the stock reference."""
    model = make_model(num_key_value_heads=1, logits_softcap=30.0)  # GQA + softcap
    for layer in model.model.layers:
        layer.self_attn.scaling = 0.5  # nondefault native scale (not 1/sqrt(16)=0.25)
    adapter = ModelAdapter(model, tok)
    rp = evaluate(adapter, None, prepared, device="cpu", strategy="packed", attention_backend="torch", audit=True)
    calls = adapter.stats.attention_calls
    assert calls and {c["scale"] for c in calls} == {0.5}       # supplied scale forwarded, never overridden
    assert all(c["Hq"] == 2 and c["Hkv"] == 1 for c in calls)   # GQA head mapping

    r_ind = evaluate(model, tok, prepared, device="cpu", strategy="ordinary", attention_backend="native",
                     max_rows=1, audit=True)
    a_pk = {a.question_id: a for a in rp.audit}
    a_ind = {a.question_id: a for a in r_ind.audit}
    d = _compare_audits(a_pk, a_ind, tol=1e-4, label="GQA/scale/softcap packed vs native rows")
    assert rp.core == r_ind.core

    # logits softcap parity vs the pinned stock reference (full native forward)
    outcomes, agg, core, _pt = stock_reference(model, tok, prepared)
    for qid, (task, kind, gold, ok, winner, means) in outcomes.items():
        a = a_pk[qid]
        assert a.winner == winner and a.correct == ok, qid
        for got, want in zip(a.option_scores, means):
            assert abs(got - want) < 1e-5
    assert rp.core == pytest.approx(core, abs=1e-12)
    print(f"GQA + scale 0.5 + logits_softcap 30 packed: core {rp.core:.6f} == stock {core:.6f}, "
          f"max NLL diff vs native rows {d:.2e}")


def test_packed_big_dataset_stock_core_and_distributed(big_prepared, model, tok):
    """9-question fixture: packed vs ordinary stock CORE identical (incl.
    distributed shards), token savings, forward counts."""
    ro = evaluate(model, tok, big_prepared, device="cpu", strategy="ordinary", attention_backend="torch", audit=True)
    rp = evaluate(model, tok, big_prepared, device="cpu", strategy="packed", attention_backend="torch", audit=True)
    a_o = {a.question_id: a for a in ro.audit}
    a_p = {a.question_id: a for a in rp.audit}
    assert set(a_o) == set(a_p)
    max_d = 0.0
    for q in a_p:
        assert a_p[q].winner == a_o[q].winner and a_p[q].correct == a_o[q].correct, q
        assert a_p[q].token_ids == a_o[q].token_ids, q
        for x, y in zip(a_p[q].option_scores, a_o[q].option_scores):
            max_d = max(max_d, abs(x - y))
    assert max_d < 1e-5
    assert rp.core == ro.core  # winners identical -> integer aggregates identical
    assert {t: (x.n_correct, x.n_evaluated) for t, x in rp.per_task.items()} == {
        t: (x.n_correct, x.n_evaluated) for t, x in ro.per_task.items()}
    assert rp.counts.logical_tokens == ro.counts.logical_tokens
    assert rp.counts.unique_tokens < rp.counts.logical_tokens  # prefix sharing across options
    assert rp.counts.attention_calls == rp.counts.forwards * 2
    # packed trades a possibly larger forward count for unique tokens: report both
    print(f"  forwards: packed {rp.counts.forwards} vs ordinary {ro.counts.forwards} "
          f"(packed width-bounded microbatches), unique tokens {rp.counts.unique_tokens} "
          f"vs logical {rp.counts.logical_tokens}")

    # distributed packed shards combine to the same global CORE
    qids, seen = [], set()
    for q in big_prepared.question_ids:
        if q not in seen:
            seen.add(q)
            qids.append(q)
    W = 3
    ranks = [evaluate(model, tok, big_prepared, device="cpu", strategy="packed", attention_backend="torch",
                      rank_id=r, world_size=W) for r in range(W)]
    comb = combine_results(ranks)
    assert comb.core == rp.core
    assert comb.counts.unique_tokens == rp.counts.unique_tokens
    assert {t: (x.n_correct, x.n_evaluated) for t, x in comb.per_task.items()} == {
        t: (x.n_correct, x.n_evaluated) for t, x in rp.per_task.items()}
    print(f"big fixture packed: core {rp.core:.6f} == ordinary == combined-shards; max NLL diff {max_d:.2e}; "
          f"unique {rp.counts.unique_tokens} vs logical {rp.counts.logical_tokens}; "
          f"forwards packed {rp.counts.forwards} vs ordinary {ro.counts.forwards}")


def test_packed_mps_tiny_model_if_available(prepared, tok):
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available on this host")
    model_cpu = make_model()
    r_cpu_o = evaluate(model_cpu, tok, prepared, device="cpu", strategy="ordinary", attention_backend="torch", audit=True)
    r_cpu_p = evaluate(model_cpu, tok, prepared, device="cpu", strategy="packed", attention_backend="torch", audit=True)
    model_mps = make_model()
    model_mps.load_state_dict(model_cpu.state_dict())
    model_mps.to("mps")
    r_mps = evaluate(model_mps, tok, prepared, device="mps", strategy="packed", attention_backend="torch", audit=True)
    a_cpu = {a.question_id: a for a in r_cpu_p.audit}
    a_mps = {a.question_id: a for a in r_mps.audit}
    assert set(a_cpu) == set(a_mps)
    max_diff = 0.0
    for qid in a_cpu:
        assert a_cpu[qid].winner == a_mps[qid].winner and a_cpu[qid].correct == a_mps[qid].correct
        for x, y in zip(a_cpu[qid].option_scores, a_mps[qid].option_scores):
            max_diff = max(max_diff, abs(x - y))
    assert max_diff < 1e-3
    assert r_mps.core == pytest.approx(r_cpu_p.core, abs=1e-4)
    assert r_cpu_p.core == r_cpu_o.core  # CPU packed == CPU ordinary
    print(f"MPS packed: max NLL diff vs CPU packed {max_diff:.3e}, core {r_mps.core:.6f} vs {r_cpu_p.core:.6f}")


# --------------------------------------------------------------------------- #
# I1 — Metal attention backend integration (TODO §11 I1)                     #
# --------------------------------------------------------------------------- #


def test_attention_backend_name_and_hardware_rejection(prepared, tok):
    """Unknown attention_backend names are rejected; packed+native rejected;
    metal on non-MPS hardware is rejected BEFORE any forward with no silent
    fallback (the actual used backend is never faked)."""
    model = make_model()
    adapter = ModelAdapter(model, tok)
    with pytest.raises(EvaluatorError, match="attention_backend"):
        evaluate(adapter, tok, prepared, device="cpu", attention_backend="fa4")
    with pytest.raises(EvaluatorError, match="packed"):
        evaluate(adapter, tok, prepared, device="cpu", strategy="packed", attention_backend="native")
    with pytest.raises(UnsupportedBackendError, match="MPS"):
        evaluate(adapter, tok, prepared, device="cpu", strategy="packed", attention_backend="metal")
    assert adapter.stats.trunk_calls == 0  # rejected before any forward ran


def test_metal_packed_end_to_end_mps_if_available(prepared, tok, monkeypatch):
    """I1 acceptance: tiny end-to-end parity on MPS, strategy="packed",
    attention_backend="metal" vs "torch" (oracle) vs "native" independent rows
    on a tiny in-memory HF model + tiny staged artifact: identical winners/LM
    decisions, NLL drift within tolerance, CORE unchanged, and actual Metal
    kernel execution counted via the K4a binding's kernel_stats."""
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available on this host")
    monkeypatch.setenv("CORE_EVAL_METAL_DEV_JIT", "1")  # dev shader compile (qualification loop)

    model_cpu = make_model()
    r_torch_cpu = evaluate(model_cpu, tok, prepared, device="cpu", strategy="packed",
                           attention_backend="torch", audit=True)
    model_mps = make_model()
    model_mps.load_state_dict(model_cpu.state_dict())
    model_mps.to("mps")
    r_metal = evaluate(model_mps, tok, prepared, device="mps", strategy="packed",
                       attention_backend="metal", audit=True)
    r_torch_mps = evaluate(model_mps, tok, prepared, device="mps", strategy="packed",
                           attention_backend="torch", audit=True)
    r_native = evaluate(model_cpu, tok, prepared, device="cpu", strategy="ordinary",
                        attention_backend="native", max_rows=1, audit=True)  # independent rows

    # identical winners / LM decisions / input identities; CORE unchanged
    assert r_metal.core == r_torch_cpu.core == r_torch_mps.core == r_native.core
    a_m = {a.question_id: a for a in r_metal.audit}
    a_t = {a.question_id: a for a in r_torch_mps.audit}
    a_n = {a.question_id: a for a in r_native.audit}
    assert set(a_m) == set(a_t) == set(a_n)
    max_d_t = max_d_n = max_logit = 0.0
    for q in a_m:
        assert a_m[q].winner == a_t[q].winner == a_n[q].winner, q
        assert a_m[q].correct == a_n[q].correct, q
        assert a_m[q].token_ids == a_n[q].token_ids and a_m[q].score_spans == a_n[q].score_spans, q
        if a_m[q].kind == "lm":
            assert a_m[q].greedy_tokens == a_n[q].greedy_tokens, q
        for x, y in zip(a_m[q].option_scores, a_t[q].option_scores):
            max_d_t = max(max_d_t, abs(x - y))
        for x, y in zip(a_m[q].option_scores, a_n[q].option_scores):
            max_d_n = max(max_d_n, abs(x - y))
        for lm_, lt in zip(a_m[q].selected_logits, a_t[q].selected_logits):
            max_logit = max(max_logit, max(abs(x - y) for x, y in zip(lm_, lt)))
    assert max_d_t < 1e-4, f"metal vs torch oracle max NLL diff {max_d_t}"
    assert max_d_n < 5e-3, f"metal vs native rows max NLL diff {max_d_n}"
    assert max_logit < 1e-4, f"metal vs torch max selected-logit diff {max_logit}"

    # dispatch evidence: entered python function vs kernel imported vs executed
    # vs numerically qualified (the parity above is the numerical qualification)
    d = r_metal.attention_backend_detail
    assert r_metal.attention_backend == "metal"
    assert d["backend"] == "metal" and d["impl"].startswith("dev-binding")
    assert d["kernel_imported"] is True and d["kernel_executed"] is True
    assert d["python_calls"] == r_metal.counts.attention_calls  # every substituted call entered the op
    assert d["kernel_calls"] == d["warmup_kernel_calls"] + r_metal.counts.attention_calls  # real dispatches
    assert d["metadata_transfers"] == r_metal.counts.batches    # device transfer once per batch
    assert d["batches"] == r_metal.counts.batches
    ld = d["last_dispatch"]
    assert ld["kernel"] == "sp_attn_f32" and ld["device"].startswith("mps")
    assert ld["dtype"] == "torch.float32" and ld["Hq"] == 2 and ld["Hkv"] == 2 and ld["D"] == 16
    assert r_metal.counts.forwards == r_metal.counts.batches              # one trunk forward per batch
    assert r_metal.counts.attention_calls == r_metal.counts.forwards * 2  # 2 layers
    assert r_metal.counts.unique_tokens < r_metal.counts.logical_tokens   # prefix shared once
    print(f"I1 metal e2e: core {r_metal.core:.6f} == torch == native; max NLL diff vs oracle "
          f"{max_d_t:.2e}, vs native rows {max_d_n:.2e}; max selected-logit diff {max_logit:.2e}; "
          f"kernel_calls {d['kernel_calls']} (warmup {d['warmup_kernel_calls']} + "
          f"{r_metal.counts.attention_calls} layer dispatches), python_calls {d['python_calls']}, "
          f"metadata_transfers {d['metadata_transfers']} == batches {r_metal.counts.batches}, "
          f"forwards {r_metal.counts.forwards}, unique {r_metal.counts.unique_tokens} < "
          f"logical {r_metal.counts.logical_tokens}")

    # distributed: per-rank metal results combine with merged backend evidence
    ranks = [evaluate(model_mps, tok, prepared, device="mps", strategy="packed",
                      attention_backend="metal", rank_id=r, world_size=2) for r in (0, 1)]
    comb = combine_results(ranks)
    assert comb.core == r_metal.core
    assert comb.attention_backend == "metal"
    assert comb.attention_backend_detail["kernel_calls"] == sum(
        x.attention_backend_detail["kernel_calls"] for x in ranks)
    assert comb.attention_backend_detail["metadata_transfers"] == sum(
        x.attention_backend_detail["metadata_transfers"] for x in ranks)

    # unsupported compute dtype is rejected at backend resolution (no forward,
    # no fallback); MPS itself cannot hold a float64 model, so this is checked
    # at the dispatch boundary used by evaluate()
    with pytest.raises(UnsupportedBackendError, match="dtype"):
        get_attention_backend("metal", device="mps", dtype=torch.float64)


def test_metal_strict_load_error_surfaces_mps_if_available(prepared, tok, monkeypatch):
    """Strict metal backend surfaces the ORIGINAL load error (chained) when no
    shader toolchain is configured — no silent fallback to torch."""
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available on this host")
    for var in ("CORE_EVAL_METAL_DEV_JIT", "CORE_EVAL_METAL_METALLIB", "CORE_EVAL_LOCAL_KERNELS"):
        monkeypatch.delenv(var, raising=False)
    model_mps = make_model().to("mps")
    with pytest.raises(UnsupportedBackendError, match="load/exec probe") as ei:
        evaluate(model_mps, tok, prepared, device="mps", strategy="packed",
                 attention_backend="metal", allow_metal_jit=False)
    assert ei.value.__cause__ is not None
    assert "no Metal shader library" in str(ei.value.__cause__)


# --------------------------------------------------------------------------- #
# E2 GPT-Lab fixtures (uppercase-only text: token ids must stay < vocab 100)   #
# --------------------------------------------------------------------------- #


def gptlab_rows():
    """tiny_rows with uppercase/digit/punct-only text (TinyTokenizer ids < 100)."""
    return [
        dict(task="mcq", question_id="mcq/0", source_index=0, type="mc",
             prompt="Q0? ", choices=["Q0? A", "Q0? B", "Q0? C"], gold=1, full="",
             demo_ids=[], delimiter=" "),
        dict(task="mcq", question_id="mcq/1", source_index=1, type="mc",
             prompt="Q1? ", choices=["Q1? XX", "Q1? YY"], gold=0, full="",
             demo_ids=[], delimiter=" "),
        dict(task="schemaq", question_id="schemaq/0", source_index=0, type="schema",
             prompt="", choices=["CTX1 CONT", "CTX2 CONT"], gold=0, full="",
             demo_ids=[], delimiter=" "),
        dict(task="lmq", question_id="lmq/0", source_index=0, type="lm",
             prompt="CTX", choices=[], gold=-1, full="CTX ANS",
             demo_ids=[], delimiter=" "),
    ]


def test_gptlab_packed_vs_native_rows(tmp_path, tok):
    """Real tiny GPT-Lab model (benchmarks/gptlab.py adapter, GQA + logits
    softcap) through the public packed evaluator vs independent ordinary
    teacher-forced native rows."""
    pytest.importorskip("gpt_lab.model.gpt", reason="gpt-lab source not available; set CORE_EVAL_GPTLAB_SRC")
    from gpt_lab.model.gpt import DenseTransformer
    from gpt_lab.utils.schemas import TransformerConfig

    torch.manual_seed(1234)
    cfg = TransformerConfig(
        vocab_size=100, max_context=32, d_model=32, d_ffn=64,
        n_heads=2, n_kv_heads=1, n_layers=2, d_head=16,
        window_pattern="L", attn_impl="sdpa", softcap=18.0,
    )
    model = DenseTransformer(cfg).to("cpu")
    model.init_weights()
    model.eval()
    art = make_artifact(tmp_path / "art", "cap16", 16, gptlab_rows(), TINY_TASKS)
    ds = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    adapter = gptlab_glue.gptlab_adapter(model, tok)

    rp = evaluate(adapter, None, ds, device="cpu", strategy="packed", attention_backend="torch", audit=True)
    ro = evaluate(adapter, None, ds, device="cpu", strategy="ordinary", attention_backend="native",
                  max_rows=1, audit=True)
    assert rp.strategy == "packed"
    assert rp.core == ro.core
    a_p = {a.question_id: a for a in rp.audit}
    a_o = {a.question_id: a for a in ro.audit}
    d = _compare_audits(a_p, a_o, tol=1e-5, label="gptlab packed vs native rows")
    # input identities vs prepared rows
    rows_by_q = {}
    for i in range(ds.n_rows):
        r = ds.row(i)
        rows_by_q.setdefault(r.question_id, []).append(r)
    for q, rec in a_p.items():
        assert sorted(tuple(t) for t in rec.token_ids) == sorted(tuple(r.token_ids) for r in rows_by_q[q])
    # instrumentation
    assert rp.counts.forwards == rp.counts.batches
    assert rp.counts.attention_calls == rp.counts.forwards * 2
    assert rp.counts.unique_tokens < rp.counts.logical_tokens
    calls = adapter.stats.attention_calls
    assert all(c["Hq"] == 2 and c["Hkv"] == 1 for c in calls)  # GQA
    assert {c["scale"] for c in calls} == {0.25}              # native default 1/sqrt(d_head) resolved
    assert all(c["window_c5"] is None for c in calls)         # L pattern: (-1, 0) -> None
    # native flash_attn_func restored after the run
    for block in model.blocks:
        assert "flash_attn_func" in vars(block.attention.flash_attn)
    print(f"GPT-Lab packed: core {rp.core:.6f} == native rows; max NLL diff {d:.2e}; "
          f"forwards {rp.counts.forwards}, attn {rp.counts.attention_calls}, "
          f"unique {rp.counts.unique_tokens} < logical {rp.counts.logical_tokens}")


# --------------------------------------------------------------------------- #
# R2 — opt-in stratified selection, estimators and uncertainty (TODO §12)     #
#                                                                             #
# Deterministic hand-specified strata fixture over a tiny "full" artifact:   #
#   mcq     N_t=6: stratum 0 = {mcq/0,mcq/2,mcq/3,mcq/5} (N=4, ranks 1,2,5,6) #
#                  stratum 1 = {mcq/1,mcq/4}           (N=2, ranks 3,4)       #
#   schemaq N_t=4: stratum 0 = {schemaq/0,schemaq/2}   (N=2, ranks 1,3)      #
#                  stratum 1 = {schemaq/1,schemaq/3}   (N=2, ranks 2,4)      #
#   lmq     N_t=4: stratum 0 = {lmq/0,lmq/1,lmq/2}      (N=3, ranks 1,2,3)    #
#                  stratum 1 = {lmq/3}                 (N=1, rank 4)        #
# cap=2 -> mcq stratum1 and lmq stratum1 NOT entered (too-small-cap limitation);#
# cap=4 -> mcq disproportionate (n_s0=2 of N=4, n_s1=2 of N=2=census),        #
#          schemaq+lmq census; aggregate variance estimable.                 #
# cap>=6 -> census everywhere: Var=0 and alpha=0 == stock full CORE.         #
# --------------------------------------------------------------------------- #

STRAT_RANK_ROWS = [
    dict(task="mcq", question_id="mcq/0", stratum=0, rank=1),
    dict(task="mcq", question_id="mcq/2", stratum=0, rank=2),
    dict(task="mcq", question_id="mcq/1", stratum=1, rank=3),
    dict(task="mcq", question_id="mcq/4", stratum=1, rank=4),
    dict(task="mcq", question_id="mcq/3", stratum=0, rank=5),
    dict(task="mcq", question_id="mcq/5", stratum=0, rank=6),
    dict(task="schemaq", question_id="schemaq/0", stratum=0, rank=1),
    dict(task="schemaq", question_id="schemaq/1", stratum=1, rank=2),
    dict(task="schemaq", question_id="schemaq/2", stratum=0, rank=3),
    dict(task="schemaq", question_id="schemaq/3", stratum=1, rank=4),
    dict(task="lmq", question_id="lmq/0", stratum=0, rank=1),
    dict(task="lmq", question_id="lmq/1", stratum=0, rank=2),
    dict(task="lmq", question_id="lmq/2", stratum=0, rank=3),
    dict(task="lmq", question_id="lmq/3", stratum=1, rank=4),
]


def strat_rows():
    rows = []
    for i in range(6):
        rows.append(dict(task="mcq", question_id=f"mcq/{i}", source_index=i, type="mc",
                         prompt=f"Q{i}? ", choices=[f"Q{i}? aa{i}", f"Q{i}? bb{i}"],
                         gold=i % 2, full="", demo_ids=[], delimiter=" "))
    for i in range(4):
        rows.append(dict(task="schemaq", question_id=f"schemaq/{i}", source_index=i, type="schema",
                         prompt="", choices=[f"ctx{i} one cont", f"ctx{i} two cont"],
                         gold=i % 2, full="", demo_ids=[], delimiter=" "))
    for i in range(4):
        rows.append(dict(task="lmq", question_id=f"lmq/{i}", source_index=i, type="lm",
                         prompt=f"ctx{i}", choices=[], gold=-1, full=f"ctx{i} ans",
                         demo_ids=[], delimiter=" "))
    return rows


STRAT_TASKS = [
    dict(task="mcq", type="mc", dataset_uri="mcq.jsonl", N_t=6, n_selected=6, random_baseline=0.5),
    dict(task="schemaq", type="schema", dataset_uri="s.jsonl", N_t=4, n_selected=4, random_baseline=0.5),
    dict(task="lmq", type="lm", dataset_uri="l.jsonl", N_t=4, n_selected=4, random_baseline=0.0),
]


@pytest.fixture()
def strat_artifact(tmp_path):
    art = make_artifact(tmp_path / "art", "full", None, strat_rows(), STRAT_TASKS)
    man = D.load_manifest(art, "full")
    make_rank_sidecar(art, "hand", STRAT_RANK_ROWS, manifest=man, seed=11)
    return art


def _hand_stratified(correct, cap, tasks=STRAT_TASKS, rank_rows=STRAT_RANK_ROWS):
    """Independent test-side recomputation of the R2 stratified report from the
    actual per-question correctness and the hand-specified sidecar (plain Python
    arithmetic — NOT via evaluator internals)."""
    rows = {r["question_id"]: r for r in rank_rows}
    out = {}
    for entry in tasks:
        task = entry["task"]
        N_t = int(entry["N_t"])
        b = float(entry["random_baseline"])
        members: dict[int, list[str]] = {}
        for q, r in rows.items():
            if q.startswith(task + "/"):
                members.setdefault(r["stratum"], []).append(q)
        lim = min(cap, N_t)
        sel = {q for q, r in rows.items() if q.startswith(task + "/") and r["rank"] <= lim}
        strata = {}
        a_hat = 0.0
        for h, mem in members.items():
            N_th = len(mem)
            s = [q for q in mem if q in sel]
            ev = [q for q in s if q in correct]
            n_cor = sum(1 for q in ev if correct[q])
            a_th = (n_cor / len(ev)) if ev else None
            strata[h] = dict(N_th=N_th, n_selected=len(s), n_evaluated=len(ev),
                             n_correct=n_cor, a_th=a_th)
            if ev:
                a_hat += (N_th / N_t) * a_th
        n_sel = sum(s["n_selected"] for s in strata.values())
        n_ev = sum(s["n_evaluated"] for s in strata.values())
        n_cor = sum(s["n_correct"] for s in strata.values())
        raw = (n_cor / n_ev) if n_ev else float("nan")
        missing = sorted(h for h, s in strata.items() if s["n_selected"] > 0 and s["n_evaluated"] == 0)
        uncovered = sorted(h for h, s in strata.items() if s["n_selected"] == 0)
        complete = bool(strata) and not missing and not uncovered
        coverage = sum(s["N_th"] for h, s in strata.items() if s["n_selected"] > 0) / N_t
        var = float("nan")
        if complete and (n_sel - n_ev) == 0:
            if any(strata[h]["n_evaluated"] != strata[h]["N_th"] and strata[h]["n_evaluated"] == 1
                   for h in strata):
                var = float("nan")  # singleton noncensus stratum
            else:
                var = 0.0
                for h, s in strata.items():
                    n = s["n_evaluated"]
                    if n == s["N_th"]:
                        continue  # census: zero
                    p = s["a_th"]
                    s2 = n * p * (1.0 - p) / (n - 1)  # binary sample variance
                    var += (s["N_th"] / N_t) ** 2 * (1.0 - n / s["N_th"]) * s2 / n
        c_t = ((a_hat - b) / (1.0 - b)) if n_ev else float("nan")
        out[task] = dict(N_t=N_t, b=b, strata=strata, n_selected=n_sel, n_evaluated=n_ev,
                         n_correct=n_cor, raw=raw, a_hat=a_hat, c_t=c_t, complete=complete,
                         missing=missing, uncovered=uncovered, var=var, coverage=coverage)
    return out


def _hand_c_alpha(hand, alpha):
    ev = [t for t, v in hand.items() if v["n_evaluated"] > 0]
    w = {t: (1.0 if alpha == 0 else float(hand[t]["N_t"]) ** alpha) for t in ev}
    s = sum(w.values())
    w = {t: x / s for t, x in w.items()}
    c = sum(w[t] * hand[t]["c_t"] for t in ev)
    var = None
    if all(hand[t]["var"] == hand[t]["var"] and hand[t]["complete"] for t in ev):
        var = sum((w[t] / (1.0 - hand[t]["b"])) ** 2 * hand[t]["var"] for t in ev)
    return c, w, var


def test_r2_stratified_selection_cache_reuse_and_row_identity(strat_artifact, tok, tmp_path, model):
    cache = tmp_path / "cache"
    # stock full run first (cold) — establishes the prepared cache; stock protocol unchanged
    r_stock = evaluate(model, tok, (strat_artifact, "full"), device="cpu",
                       attention_backend="native", audit=True)
    assert r_stock.selection == "stock" and r_stock.stratified is None and r_stock.weighted is None
    assert r_stock.counts.questions_evaluated == 14

    # stratified cap=2: warm cache hit, identical prepared fingerprint (rank-only
    # change does NOT invalidate prepared rows), zero parquet/tokenize work
    r2 = evaluate(model, tok, (strat_artifact, "full"), device="cpu", attention_backend="native",
                  ranks="hand", stratified_cap=2, audit=True)
    assert r2.selection == "stratified" and r2.stratified is not None
    assert r2.load["cache_hit"] is True
    assert r2.load["parquet_rows_read"] == 0 and r2.load["tokenize_calls"] == 0
    assert r2.load["fingerprint"] == r_stock.load["fingerprint"]

    # nested selection by stable question_id: cap 2 selects ranks <= min(2, N_t)
    exp_sel = {"mcq": {"mcq/0", "mcq/2"}, "schemaq": {"schemaq/0", "schemaq/1"},
               "lmq": {"lmq/0", "lmq/1"}}
    got = {t: {a.question_id for a in r2.audit if a.task == t} for t in exp_sel}
    assert got == exp_sel
    assert r2.counts.questions_evaluated == 6
    assert r2.counts.forwards <= r_stock.counts.forwards  # selection really reduced work

    # rank-only change (cap 4): SAME fingerprint, still a warm hit
    r4 = evaluate(model, tok, (strat_artifact, "full"), device="cpu", attention_backend="native",
                  ranks="hand", stratified_cap=4, audit=True)
    assert r4.load["cache_hit"] is True and r4.load["fingerprint"] == r_stock.load["fingerprint"]
    assert r4.load["parquet_rows_read"] == 0 and r4.load["tokenize_calls"] == 0
    assert r4.counts.questions_evaluated == 12

    # row/option/score identity preserved: audit rows equal the prepared rows exactly
    ds = load_prepared(strat_artifact, "full", tokenizer=tok, cache_dir=cache)
    rows_by_q: dict[str, list] = {}
    for i in range(ds.n_rows):
        r = ds.row(i)
        rows_by_q.setdefault(r.question_id, []).append(r)
    for a in r2.audit:
        rws = rows_by_q[a.question_id]
        assert sorted(tuple(t) for t in a.token_ids) == sorted(tuple(r.token_ids) for r in rws)
        assert [tuple(s) for s in a.score_spans] == [(r.score_start, r.score_end) for r in rws]
        assert a.gold == rws[0].gold and a.task == rws[0].task and a.n_options == len(rws)

    # protocol metadata tracked: sidecar name, fingerprint, cap, seed, counts
    sr = r2.stratified
    assert sr.protocol == "stratified" and sr.ranks_name == "hand" and sr.seed == 11 and sr.cap == 2
    assert sr.rank_content_sha256 == D.rank_content_hash(STRAT_RANK_ROWS)
    assert sr.rank_content_sha256.startswith("sha256:")
    assert sr.dataset_fingerprint == D.load_manifest(strat_artifact, "full")["fingerprint"]
    assert sr.n_selected == 6 and sr.n_population == 14  # actual sample / population counts
    assert "ranks/hand.json" in sr.ranks_path
    print(f"R2 selection: cap2 -> {r2.counts.questions_evaluated} questions, warm cache hit "
          f"(fp {r2.load['fingerprint'][:12]}...), cap4 -> {r4.counts.questions_evaluated}, "
          f"forwards {r2.counts.forwards} <= stock {r_stock.counts.forwards}; rows identical")


def test_r2_hand_computed_strata_estimates(strat_artifact, tok, model):
    r_full = evaluate(model, tok, (strat_artifact, "full"), device="cpu",
                      attention_backend="native", audit=True)
    correct = {a.question_id: a.correct for a in r_full.audit}
    assert len(correct) == 14

    for cap in (2, 4):
        res = evaluate(model, tok, (strat_artifact, "full"), device="cpu",
                       attention_backend="native", ranks="hand", stratified_cap=cap, audit=True)
        hand = _hand_stratified(correct, cap)
        sr = res.stratified
        assert sr is not None and sr.cap == cap and sr.alpha == 0.0
        for task, exp in hand.items():
            tr = sr.per_task[task]
            assert tr.N_t == exp["N_t"] and tr.b_t == exp["b"]
            assert (tr.n_selected, tr.n_evaluated, tr.n_correct) == \
                   (exp["n_selected"], exp["n_evaluated"], exp["n_correct"])
            assert tr.raw_a_t == pytest.approx(exp["raw"])
            assert tr.a_hat_t == pytest.approx(exp["a_hat"])       # sum_h (N_th/N_t) a_hat_th
            assert tr.c_t == pytest.approx(exp["c_t"])             # (a_hat_t - b_t)/(1-b_t)
            assert tr.complete == exp["complete"]
            assert tr.missing_strata == exp["missing"] and tr.uncovered_strata == exp["uncovered"]
            assert tr.coverage == pytest.approx(exp["coverage"])
            got_strata = {s.stratum: s for s in tr.strata}
            for h, es in exp["strata"].items():
                gs = got_strata[h]
                assert (gs.N_th, gs.n_selected, gs.n_evaluated, gs.n_correct) == \
                       (es["N_th"], es["n_selected"], es["n_evaluated"], es["n_correct"])
                if es["a_th"] is None:
                    assert math.isnan(gs.a_hat_th)
                else:
                    assert gs.a_hat_th == pytest.approx(es["a_th"])
            if math.isnan(exp["var"]):
                assert math.isnan(tr.var_a)
            else:
                assert tr.var_a == pytest.approx(exp["var"])
        c0, w0, var0 = _hand_c_alpha(hand, 0.0)
        assert sr.c_alpha == pytest.approx(c0)          # equal-task default over stratified c_t
        assert sr.weights == pytest.approx(w0)
        if var0 is not None:
            assert sr.var == pytest.approx(var0)
            if var0 > 0:
                assert sr.estimable and sr.se == pytest.approx(math.sqrt(var0))
                z = 1.959963984540054
                assert sr.interval95 == pytest.approx((c0 - z * math.sqrt(var0), c0 + z * math.sqrt(var0)))
            else:
                assert not sr.estimable and math.isnan(sr.se) and sr.interval95 is None
        else:
            assert not sr.estimable and math.isnan(sr.var) and math.isnan(sr.se)
            assert sr.interval95 is None

    # cap=2: too-small cap for full stratum coverage is EXPOSED, not hidden
    res2 = evaluate(model, tok, (strat_artifact, "full"), device="cpu",
                    attention_backend="native", ranks="hand", stratified_cap=2)
    sr2 = res2.stratified
    assert sr2.per_task["mcq"].uncovered_strata == [1] and not sr2.per_task["mcq"].complete
    assert sr2.per_task["lmq"].uncovered_strata == [1] and not sr2.per_task["lmq"].complete
    assert math.isnan(sr2.per_task["mcq"].var_a) and math.isnan(sr2.per_task["lmq"].var_a)
    # schemaq at cap=2: both strata covered by exactly ONE question (singleton, noncensus)
    sch = sr2.per_task["schemaq"]
    assert sch.complete and sch.n_selected == 2
    assert math.isnan(sch.var_a) and "singleton" in sch.var_reason
    # partial mcq estimate uses ONLY the covered stratum (no silent fill from stratum 1)
    hand2 = _hand_stratified(correct, 2)
    mcq = sr2.per_task["mcq"]
    s0 = {s.stratum: s for s in mcq.strata}[0]
    assert mcq.a_hat_t == pytest.approx((s0.N_th / mcq.N_t) * s0.a_hat_th)
    assert mcq.a_hat_t == pytest.approx(hand2["mcq"]["a_hat"])
    assert any("INCOMPLETE" in w for w in sr2.warnings)
    assert not sr2.estimable and sr2.interval95 is None  # no falsely-unbiased interval

    # cap=4: mcq allocation is DISPROPORTIONATE (n_s0=2 of N=4, n_s1=2 of N=2) and the
    # stratified estimator corrects it: a_hat = (4/6) a_s0 + (2/6) a_s1 != raw mean
    res4 = evaluate(model, tok, (strat_artifact, "full"), device="cpu",
                    attention_backend="native", ranks="hand", stratified_cap=4)
    hand4 = _hand_stratified(correct, 4)
    mcq4 = res4.stratified.per_task["mcq"]
    st = {s.stratum: s for s in mcq4.strata}
    assert (st[0].N_th, st[0].n_selected) == (4, 2) and (st[1].N_th, st[1].n_selected) == (2, 2)
    assert mcq4.a_hat_t == pytest.approx((4 / 6) * st[0].a_hat_th + (2 / 6) * st[1].a_hat_th)
    assert mcq4.a_hat_t == pytest.approx(hand4["mcq"]["a_hat"])
    assert mcq4.raw_a_t == pytest.approx(hand4["mcq"]["raw"])
    print(f"R2 hand-computed: cap2 a_hat mcq={sr2.per_task['mcq'].a_hat_t:.4f} (partial, exposed), "
          f"cap4 a_hat={mcq4.a_hat_t:.4f} vs raw={mcq4.raw_a_t:.4f} (disproportionate corrected), "
          f"var_a cap4={mcq4.var_a:.6f}, aggregate estimable={res4.stratified.estimable}")


def test_r2_variance_se_interval_and_census_full_equivalence(strat_artifact, tok, model):
    r_full = evaluate(model, tok, (strat_artifact, "full"), device="cpu",
                      attention_backend="native", audit=True)
    correct = {a.question_id: a.correct for a in r_full.audit}

    # cap=4: preserve the FPC estimate, withholding a zero-width noncensus interval
    res4 = evaluate(model, tok, (strat_artifact, "full"), device="cpu",
                    attention_backend="native", ranks="hand", stratified_cap=4)
    hand4 = _hand_stratified(correct, 4)
    c0, w0, var0 = _hand_c_alpha(hand4, 0.0)
    sr4 = res4.stratified
    assert var0 is not None and var0 >= 0
    assert sr4.var == pytest.approx(var0)
    if var0 > 0:
        assert sr4.estimable and sr4.se == pytest.approx(math.sqrt(var0))
        z = 1.959963984540054
        assert sr4.interval95 == pytest.approx((sr4.c_alpha - z * sr4.se, sr4.c_alpha + z * sr4.se))
        assert any("APPROXIMATE" in w and "estimation" in w for w in sr4.warnings)
    else:
        assert not sr4.estimable and math.isnan(sr4.se) and sr4.interval95 is None
        assert any("zero empirical variance" in w for w in sr4.warnings)
    # per-task: census strata contribute exactly zero (schemaq, lmq at cap=4 are census)
    assert res4.stratified.per_task["schemaq"].var_a == 0.0
    assert res4.stratified.per_task["lmq"].var_a == 0.0
    # mcq stratum 1 is census (n=2=N) -> zero; stratum 0 noncensus n=2 -> the only term
    mcq4 = res4.stratified.per_task["mcq"]
    st = {s.stratum: s for s in mcq4.strata}
    p0 = st[0].a_hat_th
    s2 = 2 * p0 * (1 - p0) / (2 - 1)
    exp_var = (4 / 6) ** 2 * (1 - 2 / 4) * s2 / 2 + (2 / 6) ** 2 * 0.0
    assert mcq4.var_a == pytest.approx(exp_var)

    # cap >= N_t: census everywhere -> Var == 0, SE == 0, degenerate interval, and
    # full-population alpha=0 == stock full CORE for the same inputs/demos
    res99 = evaluate(model, tok, (strat_artifact, "full"), device="cpu",
                     attention_backend="native", ranks="hand", stratified_cap=99, audit=True)
    sr99 = res99.stratified
    for task, tr in sr99.per_task.items():
        assert tr.complete and tr.var_a == 0.0 and tr.coverage == 1.0
        assert tr.a_hat_t == pytest.approx(tr.raw_a_t)  # census: stratified == raw exactly
    assert sr99.estimable and sr99.var == 0.0 and sr99.se == 0.0
    assert sr99.interval95 == (sr99.c_alpha, sr99.c_alpha)
    assert sr99.n_selected == sr99.n_population == 14
    # full-population equivalence vs stock: identical questions/winners AND execution
    a_stock = {a.question_id: a for a in r_full.audit}
    a_strat = {a.question_id: a for a in res99.audit}
    assert set(a_stock) == set(a_strat)
    for q in a_stock:
        assert a_stock[q].winner == a_strat[q].winner and a_stock[q].correct == a_strat[q].correct
        assert a_stock[q].token_ids == a_strat[q].token_ids
        assert a_stock[q].score_spans == a_strat[q].score_spans
    assert res99.counts.forwards == r_full.counts.forwards  # no extra forward for selection/agg
    assert res99.counts.rows == r_full.counts.rows
    assert res99.core == r_full.core
    assert sr99.c_alpha == pytest.approx(r_full.core)          # alpha=0 full pop == stock CORE
    assert sr99.c_at_alpha(0.0) == pytest.approx(r_full.core)   # recompute without inference
    print(f"R2 variance: cap4 var={sr4.var:.6f} se={sr4.se:.6f} interval={sr4.interval95}; "
          f"census cap99 var=0, C_0={sr99.c_alpha:.6f} == stock core {r_full.core:.6f}")


def test_r2_skipped_question_breaks_variance(tmp_path, tok, model):
    """A selected but unscorable (cropped) question is reported as a skip and
    makes the fixed-n variance NOT estimable — no invalid uncertainty estimate."""
    rows = [
        dict(task="mcrop", question_id="mcrop/0", source_index=0, type="mc",
             prompt="same", choices=["same x", "same x"], gold=0, full="",
             demo_ids=[], delimiter=" "),
        dict(task="mcrop", question_id="mcrop/1", source_index=1, type="mc",
             prompt="Q? ", choices=["Q? a", "Q? b"], gold=0, full="",
             demo_ids=[], delimiter=" "),
    ]
    tasks = [dict(task="mcrop", type="mc", dataset_uri="r.jsonl", N_t=2, n_selected=2,
                  random_baseline=0.5)]
    art = make_artifact(tmp_path / "art", "full", None, rows, tasks)
    man = D.load_manifest(art, "full")
    make_rank_sidecar(art, "hand", [
        dict(task="mcrop", question_id="mcrop/0", stratum=0, rank=1),
        dict(task="mcrop", question_id="mcrop/1", stratum=0, rank=2),
    ], manifest=man)
    res = evaluate(model, tok, (art, "full"), device="cpu", attention_backend="native",
                   ranks="hand", stratified_cap=2, audit=True)
    assert {s["question_id"] for s in res.skipped} == {"mcrop/0"}  # explicit skip reporting
    tr = res.stratified.per_task["mcrop"]
    assert tr.n_selected == 2 and tr.n_evaluated == 1 and tr.n_skipped == 1
    assert tr.complete  # the stratum IS covered; the skip is exposed via var_reason
    assert math.isnan(tr.var_a) and "skipped" in tr.var_reason
    assert not res.stratified.estimable and math.isnan(res.stratified.se)
    assert res.stratified.interval95 is None
    combined = combine_results([
        evaluate(model, tok, (art, "full"), device="cpu", attention_backend="native",
                 ranks="hand", stratified_cap=2, rank_id=r, world_size=2) for r in range(2)])
    assert combined.warnings == res.warnings
    assert not combined.stratified.estimable and combined.stratified.n_selected == 2
    correct = {a.question_id: a.correct for a in res.audit}
    exp_a = 1.0 if correct["mcrop/1"] else 0.0
    assert tr.a_hat_t == pytest.approx(exp_a) and tr.raw_a_t == pytest.approx(exp_a)
    print(f"R2 skip: mcrop n_selected=2 n_evaluated=1 n_skipped=1, var not estimable "
          f"(reason={tr.var_reason!r}), a_hat={tr.a_hat_t:.1f}")


def test_r2_alpha_weights_0_1_intermediate_and_no_extra_forward(strat_artifact, tok, model):
    r_full = evaluate(model, tok, (strat_artifact, "full"), device="cpu",
                      attention_backend="native", audit=True)
    N = {t: ta.N_t for t, ta in r_full.per_task.items()}
    c = {t: ta.c_t for t, ta in r_full.per_task.items()}
    assert N == {"mcq": 6, "schemaq": 4, "lmq": 4}

    def hand(alpha):
        w = {t: (1.0 if alpha == 0 else float(N[t]) ** alpha) for t in N}
        s = sum(w.values())
        return sum(w[t] / s * c[t] for t in N), {t: w[t] / s for t in w}

    # alpha=0 == stock equal-task CORE; alpha=1 == population weights N_t/sum N_t;
    # intermediate alpha recomputable from the same results WITHOUT inference
    for alpha in (0.0, 0.25, 0.5, 1.0):
        exp_c, exp_w = hand(alpha)
        assert r_full.core_at_alpha(alpha) == pytest.approx(exp_c)
        assert sum(exp_w.values()) == pytest.approx(1.0)
    assert r_full.core_at_alpha(0.0) == pytest.approx(r_full.core)
    _c1, w1 = hand(1.0)
    assert w1 == pytest.approx({"mcq": 6 / 14, "schemaq": 4 / 14, "lmq": 4 / 14})

    # opt-in alpha on evaluate: separately labeled weighted metric, stock core unchanged,
    # and aggregation added NO extra forward
    ra = evaluate(model, tok, (strat_artifact, "full"), device="cpu",
                  attention_backend="native", alpha=1.0)
    assert ra.weighted is not None and ra.weighted["alpha"] == 1.0
    assert ra.weighted["C_alpha"] == pytest.approx(hand(1.0)[0])
    assert ra.weighted["weights"] == pytest.approx(w1)
    assert "alpha=1.0" in ra.weighted["label"] and "separately" in ra.weighted["label"]
    assert ra.core == r_full.core
    assert ra.counts.forwards == r_full.counts.forwards and ra.counts.rows == r_full.counts.rows
    f = ra.counts.forwards
    assert ra.core_at_alpha(0.5) == pytest.approx(hand(0.5)[0])  # recompute, no inference
    assert ra.counts.forwards == f

    # weights use manifest N_t over the EVALUATED task set — never sample counts:
    # a cap=2 run evaluates only 6 questions but the alpha=1 weights are still N_t-based
    r2 = evaluate(model, tok, (strat_artifact, "full"), device="cpu",
                  attention_backend="native", ranks="hand", stratified_cap=2, alpha=1.0)
    assert r2.counts.questions_evaluated == 6
    assert r2.weighted["weights"] == pytest.approx(w1)
    assert r2.stratified.c_at_alpha(1.0) == pytest.approx(
        sum(w1[t] * r2.stratified.per_task[t].c_t for t in w1))
    print(f"R2 alpha: C_0={r_full.core_at_alpha(0.0):.6f} == core; C_0.5={hand(0.5)[0]:.6f}; "
          f"C_1={hand(1.0)[0]:.6f} weights={ {t: round(w, 4) for t, w in w1.items()} }; "
          f"forwards alpha-run {ra.counts.forwards} == stock {r_full.counts.forwards}")


@pytest.mark.parametrize("cap", [2, 4, 99])
def test_r2_distributed_combine_stratified(strat_artifact, tok, model, cap):
    W = 2
    ranks_res = [
        evaluate(model, tok, (strat_artifact, "full"), device="cpu", attention_backend="native",
                 ranks="hand", stratified_cap=cap, rank_id=r, world_size=W)
        for r in range(W)
    ]
    ranks_res[0].warnings.append("rank-local diagnostic")
    comb = combine_results(ranks_res)
    single = evaluate(model, tok, (strat_artifact, "full"), device="cpu",
                      attention_backend="native", ranks="hand", stratified_cap=cap)
    assert comb.selection == "stratified" and comb.stratified is not None
    assert comb.core == single.core
    # merged per-stratum counts sum to the single-rank totals; estimators recomputed
    for task, tr in comb.stratified.per_task.items():
        sr = single.stratified.per_task[task]
        assert (tr.n_selected, tr.n_evaluated, tr.n_correct) == \
               (sr.n_selected, sr.n_evaluated, sr.n_correct)
        assert tr.a_hat_t == pytest.approx(sr.a_hat_t)
        assert tr.c_t == pytest.approx(sr.c_t)
        assert tr.var_a == pytest.approx(sr.var_a, nan_ok=True)
    assert comb.stratified.c_alpha == pytest.approx(single.stratified.c_alpha)
    assert comb.stratified.var == pytest.approx(single.stratified.var, nan_ok=True)
    assert comb.stratified.estimable == single.stratified.estimable
    assert comb.stratified.rank_content_sha256 == single.stratified.rank_content_sha256
    assert comb.stratified.n_selected == single.stratified.n_selected == {2: 6, 4: 12, 99: 14}[cap]
    assert comb.stratified.warnings == single.stratified.warnings
    assert comb.warnings == ["rank-local diagnostic", *single.warnings]
    print(f"R2 distributed: W=2 combined c_alpha={comb.stratified.c_alpha:.6f} == single-rank "
          f"{single.stratified.c_alpha:.6f}, var={comb.stratified.var:.6f}, "
          f"n_selected={comb.stratified.n_selected}")


def test_r2_validation_errors(strat_artifact, tok, model, tmp_path):
    with pytest.raises(EvaluatorError, match="stratified_cap"):
        evaluate(model, tok, (strat_artifact, "full"), device="cpu", ranks="hand")
    with pytest.raises(EvaluatorError, match="stratified_cap"):
        evaluate(model, tok, (strat_artifact, "full"), device="cpu", ranks="hand", stratified_cap=0)
    with pytest.raises(EvaluatorError, match="alpha"):
        evaluate(model, tok, (strat_artifact, "full"), device="cpu", alpha=-0.5)
    # stratified selection requires the FULL population (cap=None, config full)
    art16 = make_artifact(tmp_path / "a16", "cap16", 16, strat_rows(), STRAT_TASKS)
    with pytest.raises(EvaluatorError, match="FULL population"):
        evaluate(model, tok, (art16, "cap16"), device="cpu", cap=16, ranks="hand", stratified_cap=2)
    # unknown sidecar name
    with pytest.raises(Exception):
        evaluate(model, tok, (strat_artifact, "full"), device="cpu", ranks="nope", stratified_cap=2)
    # sidecar whose IDs do not cover the full prepared population -> strict coverage error
    bad = [dict(r) for r in STRAT_RANK_ROWS]
    for r in bad:
        if r["question_id"] == "lmq/3":
            r["question_id"] = "lmq/9"
    make_rank_sidecar(strat_artifact, "badcov", bad, manifest=D.load_manifest(strat_artifact, "full"))
    with pytest.raises(EvaluatorError, match="ID coverage"):
        evaluate(model, tok, (strat_artifact, "full"), device="cpu", ranks="badcov", stratified_cap=4)


@pytest.mark.parametrize("alpha", [float("inf"), -float("inf"), float("nan")])
def test_nonfinite_alpha_rejected_in_weighting_entry_points(strat_artifact, tok, model, alpha):
    empty = evaluate(model, tok, (strat_artifact, "full"), device="cpu", cap=-1,
                     ranks="hand", stratified_cap=4, rank_id=14, world_size=15)
    assert math.isnan(empty.core_at_alpha(0.5)) and math.isnan(empty.stratified.c_at_alpha(0.5))
    operations = (
        lambda: evaluate(model, tok, (strat_artifact, "full"), device="cpu", alpha=alpha),
        lambda: evaluator_mod.task_weights({"task": 1}, alpha, ["task"]),
        lambda: evaluator_mod.weighted_core_alpha({}, alpha),
        lambda: empty.core_at_alpha(alpha),
        lambda: empty.stratified.c_at_alpha(alpha),
    )
    for operation in operations:
        with pytest.raises(EvaluatorError, match="alpha"):
            operation()


# --------------------------------------------------------------------------- #
# I2 — output-scoring backend integration (TODO §11 I2)                        #
#                                                                          #
# Prepared (NOT run here — no CUDA on this Mac) GPU parity/benchmark         #
# commands for Q-H100, after a K5 build of kernels/output_scoring with the   #
# official kernel-builder on the CUDA host:                                  #
#   kernels build kernels/output_scoring   # -> built artifact, e.g.        #
#     <build>/output-scoring                                                  #
#   CORE_EVAL_LOCAL_KERNELS=<build>/output-scoring <cudavenv>/bin/python \   #
#     -m pytest kernels/output_scoring/tests/test_output_scoring.py -q       #
#   CORE_EVAL_LOCAL_KERNELS=<build>/output-scoring PYTHONPATH=src \          #
#     <cudavenv>/bin/python -m pytest tests/test_evaluator.py tests/test_scoring.py -q  #
#   CORE_EVAL_LOCAL_KERNELS=<build>/output-scoring PYTHONPATH=src \          #
#     <cudavenv>/bin/python -c "...evaluate(model, tok, ds, device='cuda',  #
#     strategy='packed', attention_backend='torch', scoring_backend='cuda') #
#     vs scoring_backend='torch' on identical inputs: winners/LM/core equal,#
#     NLL drift within fp tolerance; result.scoring_backend_detail shows      #
#     backend='cuda', kernel_calls>0, lse_calls == unique states..."         #
# --------------------------------------------------------------------------- #


def test_scoring_backend_name_and_strict_rejection(prepared, tok):
    """Unknown scoring_backend names are rejected; scoring_backend='cuda' on
    non-CUDA hardware is rejected BEFORE any forward with the original error
    (no silent fallback under strict)."""
    from core_eval.scoring import UnsupportedBackendError as ScoringUnsupported

    model = make_model()
    adapter = ModelAdapter(model, tok)
    with pytest.raises(EvaluatorError, match="scoring_backend"):
        evaluate(adapter, tok, prepared, device="cpu", scoring_backend="fa4")
    with pytest.raises(ScoringUnsupported, match="CUDA"):
        evaluate(adapter, tok, prepared, device="cpu", scoring_backend="cuda")
    assert adapter.stats.trunk_calls == 0   # rejected before any forward ran
    assert adapter.stats.head_calls == []   # and before any head/projection


def test_scoring_backend_cuda_nonstrict_fallback_recorded(prepared, model, tok):
    """strict=False: requesting 'cuda' on CPU falls back to the S1 torch path with
    the ACTUAL used backend + reason recorded in scoring_backend_detail; results
    are identical to the explicit torch run (winners, per-token NLLs, LM, core)."""
    r_torch = evaluate(model, tok, prepared, device="cpu", scoring_backend="torch", audit=True)
    r_fb = evaluate(model, tok, prepared, device="cpu", scoring_backend="cuda", strict=False, audit=True)
    assert r_fb.scoring_backend == "torch"  # actual used backend reported
    d = r_fb.scoring_backend_detail
    assert d["requested"] == "cuda" and d["backend"] == "torch" and d["impl"] == "s1-native-head"
    assert d["fallback_reason"] and "cuda" in d["fallback_reason"]
    assert d["kernel_calls"] == 0  # no kernel executed
    assert r_fb.core == r_torch.core
    a_fb = {a.question_id: a for a in r_fb.audit}
    a_t = {a.question_id: a for a in r_torch.audit}
    assert set(a_fb) == set(a_t)
    for q in a_fb:
        assert a_fb[q].winner == a_t[q].winner and a_fb[q].correct == a_t[q].correct
        assert a_fb[q].event_nlls == a_t[q].event_nlls
        assert a_fb[q].greedy_tokens == a_t[q].greedy_tokens
        assert a_fb[q].option_scores == a_t[q].option_scores


def test_integrated_selected_scoring_counts_and_no_full_head(prepared, model, tok):
    """I2 acceptance on CPU: integrated selected scoring on identical inputs —
    ONE trunk forward per batch and the native full head NEVER executed
    (instrumented), one LSE normalization per unique projected predictor state,
    scored events == actual scored tokens, and correct MC/schema/LM behavior vs
    the pinned stock reference (native full forward)."""
    # instrumented run (no audit -> the native head is never called at all)
    adapter = ModelAdapter(model, tok)
    r = evaluate(adapter, tok, prepared, device="cpu", attention_backend="native")
    assert r.counts.forwards == r.counts.batches          # one trunk forward per batch
    assert adapter.stats.head_calls == []                  # full projection skipped
    assert r.scoring_backend == "torch"
    assert r.scoring_backend_detail["requested"] == "torch"
    assert r.scoring_backend_detail["backend"] == "torch"
    n_events = sum(row.score_end - row.score_start for row in prepared.rows())
    assert r.counts.scoring_events == n_events             # actual scored (state, target) pairs
    assert r.counts.scoring_lse == r.counts.scoring_states > 0  # one LSE per unique state
    # parity run (audit) vs the pinned stock reference on the same model/inputs
    r_a = evaluate(model, tok, prepared, device="cpu", attention_backend="native", audit=True)
    outcomes, agg, core, per_token = stock_reference(model, tok, prepared)
    audit = {a.question_id: a for a in r_a.audit}
    assert set(audit) == set(outcomes)
    max_nll = 0.0
    for qid, (task, kind, gold, ok, winner, means) in outcomes.items():
        a = audit[qid]
        assert a.winner == winner and a.correct == ok, qid
        for got, want in zip(a.option_scores, means):
            max_nll = max(max_nll, abs(got - want))
        for got, want in zip(a.event_nlls, per_token[qid]):
            max_nll = max(max_nll, abs(got - want))
    assert max_nll < 1e-5
    assert r_a.core == pytest.approx(core, abs=1e-12)
    assert r_a.core == r.core  # the audit option does not change results
    print(f"I2 CPU integrated scoring: core {r.core:.6f} == stock {core:.6f}; max NLL diff "
          f"{max_nll:.2e}; forwards {r.counts.forwards} == batches {r.counts.batches}; "
          f"full-head calls {len(adapter.stats.head_calls)}; scoring_lse {r.counts.scoring_lse} "
          f"== scoring_states {r.counts.scoring_states}; scoring_events {r.counts.scoring_events}")


def test_packed_and_ordinary_share_the_same_scoring_op(prepared, model, tok):
    """The packed path uses the SAME scoring op as ordinary (no fork): identical
    winners/core, same actual backend, and one-LSE-per-unique-state accounting
    in both; packed dedups the shared prompt predictor (<= states than ordinary)."""
    r_ord = evaluate(model, tok, prepared, device="cpu", strategy="ordinary",
                     attention_backend="native", audit=True)
    r_pk = evaluate(model, tok, prepared, device="cpu", strategy="packed",
                    attention_backend="torch", audit=True)
    assert r_ord.core == r_pk.core
    assert r_ord.scoring_backend == r_pk.scoring_backend == "torch"
    assert r_pk.scoring_backend_detail["backend"] == "torch"
    a_o = {a.question_id: a for a in r_ord.audit}
    a_p = {a.question_id: a for a in r_pk.audit}
    assert set(a_o) == set(a_p)
    for q in a_o:
        assert a_o[q].winner == a_p[q].winner and a_o[q].correct == a_p[q].correct, q
    assert r_ord.counts.scoring_events == r_pk.counts.scoring_events
    assert r_ord.counts.scoring_lse == r_ord.counts.scoring_states
    assert r_pk.counts.scoring_lse == r_pk.counts.scoring_states
    assert r_pk.counts.scoring_states <= r_ord.counts.scoring_states  # shared predictor deduped
    assert r_pk.counts.unique_tokens < r_pk.counts.logical_tokens      # prefix stored once


def test_combine_results_merges_scoring_backend_evidence(big_prepared, model, tok):
    """Distributed: per-rank results combine with summed scoring counts and the
    merged actual-backend detail (backend must agree across ranks)."""
    ranks = [evaluate(model, tok, big_prepared, device="cpu", attention_backend="native",
                      rank_id=r, world_size=2) for r in (0, 1)]
    comb = combine_results(ranks)
    single = evaluate(model, tok, big_prepared, device="cpu", attention_backend="native")
    assert comb.core == single.core
    assert comb.scoring_backend == "torch"
    assert comb.scoring_backend_detail["backend"] == "torch"
    assert comb.scoring_backend_detail["requested"] == "torch"
    assert comb.counts.scoring_lse == sum(r.counts.scoring_lse for r in ranks)
    assert comb.counts.scoring_events == sum(r.counts.scoring_events for r in ranks)
    assert comb.counts.scoring_states == sum(r.counts.scoring_states for r in ranks)
    assert comb.counts.scoring_lse == comb.counts.scoring_states
    # a strict=False fallback still reports the ACTUAL used backend ("torch")...
    fb = evaluate(model, tok, big_prepared, device="cpu", attention_backend="native",
                  scoring_backend="cuda", strict=False, rank_id=0, world_size=2)
    assert fb.scoring_backend == "torch"
    assert fb.scoring_backend_detail["requested"] == "cuda"
    # ...so it still combines with a torch-backend rank (same ACTUAL backend)
    assert combine_results([fb, ranks[1]]).core == comb.core
    # ...but results with differing ACTUAL scoring backends cannot be combined
    import dataclasses
    fake = dataclasses.replace(ranks[0], scoring_backend="cuda", rank_id=9)
    with pytest.raises(EvaluatorError, match="scoring_backend"):
        combine_results([ranks[0], fake])


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("case", ["cross_task", "missing_id"])
def test_r2_task_membership_matches_prepared_population(strat_artifact, tok, model, strict, case):
    rows = [dict(row) for row in STRAT_RANK_ROWS]
    mc = next(row for row in rows if row["question_id"] == "mcq/0")
    if case == "cross_task":
        schema = next(row for row in rows if row["question_id"] == "schemaq/0")
        mc["question_id"], schema["question_id"] = schema["question_id"], mc["question_id"]
    else:
        mc["question_id"] = "mcq/missing"
    make_rank_sidecar(strat_artifact, "invalid", rows,
                      manifest=D.load_manifest(strat_artifact, "full"))
    with pytest.raises(EvaluatorError, match="task/question.*coverage"):
        evaluate(model, tok, (strat_artifact, "full"), device="cpu",
                 ranks="invalid", stratified_cap=4, strict=strict)


# Stratum tuples contain population, selected count, evaluated count, and correct count.
@pytest.mark.parametrize("strata,point,variance,estimable,reason", [
    ({"t": [(100, 2, 2, 2)]}, 1.0, 0.0, False, "zero empirical variance"),
    ({"t": [(100, 1, 1, 1)]}, 1.0, None, False, None),
    ({"t": [(2, 2, 2, 2)]}, 1.0, 0.0, True, None),
    ({"t": [(100, 2, 2, 2)], "u": [(100, 2, 2, 1)]}, 0.75, 0.06125, True, None),
    ({"t": [(50, 2, 2, 2), (50, 2, 2, 1)]}, 0.75, 0.06, True, None),
    ({"a": [(1, 1, 0, 0)], "b": [(1, 1, 1, 1)]}, 1.0, None, False, "selected question(s) skipped"),
])
def test_r2_uncertainty_validity(strata, point, variance, estimable, reason):
    from types import SimpleNamespace
    populations, counts, task_info = {}, {}, {}
    for task, entries in strata.items():
        populations[task] = {h: entry[0] for h, entry in enumerate(entries)}
        counts[task] = {h: dict(n_selected=selected, n_evaluated=evaluated,
                                n_correct=correct, n_skipped=selected - evaluated)
                        for h, (_, selected, evaluated, correct) in enumerate(entries)}
        task_info[task] = dict(kind="mc", N_t=sum(populations[task].values()), b_t=0.0)
    sidecar = SimpleNamespace(strata_sizes=populations,
                             task_sizes={task: info["N_t"] for task, info in task_info.items()})
    report = evaluator_mod._finalize_stratified_report(
        sidecar, counts, task_info, alpha=0.0, warnings=[],
        proto=dict(ranks_name="counts", ranks_path="memory", rank_content_sha256="counts", cap=2))
    assert report.c_alpha == pytest.approx(point)
    assert report.estimable == estimable
    if variance is None:
        assert math.isnan(report.var)
    else:
        assert report.var == pytest.approx(variance)
    if estimable:
        half = 1.959963984540054 * math.sqrt(variance)
        assert report.interval95 == pytest.approx((point - half, point + half))
    else:
        assert math.isnan(report.se) and report.interval95 is None
    if reason:
        assert any(reason in warning for warning in report.warnings)
    if "a" in strata:
        assert report.weights == {"b": 1.0}
    else:
        assert all(task.complete for task in report.per_task.values())
