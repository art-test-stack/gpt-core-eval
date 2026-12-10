"""B0 — minimal common benchmark runner (TODO §13 B0; AGENTS.md).

ONE runner with configurable arms/caps/model/device/row+token budget/warm
repeats/audit+timing mode — no file per experiment.  All artifacts, caches and
result JSON stay under the git-ignored ``.tmp/`` workdir; only this file (with
the reproduction commands below) is committed.

What it does (tiny, deterministic, CPU-smoke by default):

1. Stages a tiny synthetic eval bundle under ``--workdir`` and builds a tiny
   ``cap16`` staged artifact with the REAL merged D1 builder
   (``dataset/build.py``) — no download of the full eval bundle.
2. Builds a tiny HF-style causal LM in-code (bench extra ``transformers``)
   inside the laptop limits (<=2 layers, d_model/depth <= 32, <=2 query heads,
   logical context <= 258, <= 4 rows/forward incl. expanded options) and
   hands the already-in-memory model to the E1 evaluator.
3. Loads the prepared dataset through the D2/D3 cache-first loader, timing
   COLD (fresh empty cache dir: parquet parse + tokenize + cache write) vs
   WARM (populated cache: verified hit, ``parquet_rows_read == 0`` and
   ``tokenize_calls == 0``) with matched repetitions; reader backend
   (python/rust) is auto-detected and the ACTUAL backend is recorded — no
   silent fallback claim (``--reader rust`` is strict).
4. Runs the arms through the single E1 ``evaluate()`` (``strategy="ordinary"``):
   ``reference`` = stock one-question-per-batch reference (world_size sharding
   so each rank evaluates exactly one question per batch, combined with
   ``combine_results``); ``ordinary`` = cross-question batching at
   ``--max-rows``; ``torch-oracle`` = same batching with the L1 torch attention
   backend (``attention_backend="torch"``) vs ``native``; ``rank`` =
   ``scoring="rank"`` (E1 supports exact only — recorded as unsupported, never
   faked).
5. AUDIT pass (``audit=True``, kept separate from all timed runs) validates
   ACTUAL token IDs, logical positions and score spans against the re-planned
   layout and the prepared rows, checks question-ID completeness/uniqueness
   (missing/duplicate IDs FAIL the audit), and checks cross-arm parity:
   winner/LM-decision agreement, per-option NLL drift, per-task counts, CORE.
6. TIMING pass (``audit=False``): device synchronized at every measurement
   boundary, setup/JIT (artifact build, model build, warm cache load, one
   warmup pass over all arms) separated from timed runs, then
   ``--repeats`` matched repetitions interleaved arm-outer-free
   (repetition-outer, arm-inner — no cold-first-vs-warm-second arm bias);
   reports median AND individuals per arm and per cold/warm load.

Reproduction commands (run from the repo root; results land in the git-ignored
workdir, nothing is checked in):

    # tiny CPU smoke, Python prepared-reader (default auto)
    <venv-with-torch+transformers+pyarrow+datasets>/bin/python benchmarks/run.py \
        --workdir .tmp/codex/b0/run-cpu --device cpu --config cap16 --repeats 3

    # same, exercising the Rust prepared-reader (read-only reuse of an
    # already-built corebin_py extension; auto mode records whichever backend
    # actually ran, --reader rust fails loudly if it is not importable)
    CORE_EVAL_RUST_MODULE_DIR=<dir-containing-corebin_py.so> \
        <venv>/bin/python benchmarks/run.py --workdir .tmp/codex/b0/run-rust \
        --device cpu --reader auto

    # tiny MPS check (only where torch.backends.mps.is_available(); serialized)
    <venv>/bin/python benchmarks/run.py --workdir .tmp/codex/b0/run-mps \
        --device mps --repeats 2

Exit code is 0 only if every audit check passed (missing/duplicate question
IDs, token/span/position mismatch, parity drift beyond tolerance all fail).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (str(REPO / "src"), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

from core_eval import data as D  # noqa: E402
from core_eval.data import CONFIG_CAPS, LoadStats  # noqa: E402
from core_eval.evaluator import combine_results, evaluate  # noqa: E402
from core_eval.layout import MAX_LOGICAL_CONTEXT, MAX_ROWS_PER_FORWARD, plan_ordinary  # noqa: E402

# --------------------------------------------------------------------------- #
# Laptop limits (AGENTS.md) — enforced, never silently relaxed                  #
# --------------------------------------------------------------------------- #

MAX_LAYERS = 2
MAX_DMODEL_OVER_DEPTH = 32
MAX_HEADS = 2

# Parity tolerances (reported; breaching them fails the audit).
NLL_DRIFT_FAIL = 1e-3      # max |option NLL drift| between arms (exact modes)
CORE_DRIFT_FAIL = 1e-6     # max |CORE drift| between arms
WINNER_AGREEMENT_FAIL = 1.0  # winner/LM agreement must be exactly 1.0


# --------------------------------------------------------------------------- #
# Tiny deterministic fixtures (in-code; no downloads)                           #
# --------------------------------------------------------------------------- #


class TinyTokenizer:
    """Char-level deterministic tokenizer with the stock nanochat protocol:
    ``tokenizer(texts, prepend=bos_id)`` prepends BOS, ``get_bos_token_id()``.
    """

    def __init__(self, name="b0-tiny-char", revision="rev1", vocab=128):
        self.name_or_path = name
        self.init_kwargs = {"revision": revision}
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.unk_token_id = 3
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"
        self._vocab = vocab

    def __len__(self):
        return self._vocab

    @property
    def vocab_size(self):
        return self._vocab

    def get_bos_token_id(self):
        return self.bos_token_id

    def get_eos_token_id(self):
        return self.eos_token_id

    def get_pad_token_id(self):
        return self.pad_token_id

    @staticmethod
    def _id(ch: str) -> int:
        tid = ord(ch) + 4  # printable ASCII -> distinct ids >= 36, < vocab for safe chars
        if not 0 <= tid < 128:
            raise ValueError(f"char {ch!r} maps outside the tiny vocab")
        return tid

    def __call__(self, texts, prepend=None, append=None):
        out = []
        for t in texts:
            ids = [self._id(c) for c in t]
            if prepend is not None:
                ids = [prepend] + ids
            if append is not None:
                ids = ids + [append]
            out.append(ids)
        return out


CORE_YAML = """icl_tasks:
-
  label: b0_mc
  dataset_uri: cat/mc.jsonl
  num_fewshot: [2]
  icl_task_type: multiple_choice
  continuation_delimiter: "\\nAnswer: "
-
  label: b0_schema
  dataset_uri: cat/schema.jsonl
  num_fewshot: [0]
  icl_task_type: schema
-
  label: b0_lm
  dataset_uri: cat/lm.jsonl
  num_fewshot: [1]
  icl_task_type: language_modeling
"""

META_CSV = (
    "Eval Task,Task Category,Task Type,#shots,#datapoints,Random baseline,Centered Metric?,Description\n"
    'b0_mc,cat,multiple choice,2,8,25,,"b0 tiny mc fixture"\n'
    'b0_schema,cat,schema,0,3,50,,"b0 tiny schema fixture"\n'
    'b0_lm,cat,language modeling,1,3,0,,"b0 tiny lm fixture"\n'
)


def write_tiny_bundle(root: Path) -> Path:
    """Write a tiny synthetic stock-format eval bundle (no download)."""
    root = Path(root)
    (root / "eval_data" / "cat").mkdir(parents=True, exist_ok=True)
    (root / "core.yaml").write_text(CORE_YAML, encoding="utf-8")
    (root / "eval_meta_data.csv").write_text(META_CSV, encoding="utf-8")
    mc = []
    for i in range(8):
        choices = [f"alpha{i}", f"beta{i}"] + ([f"gamma{i}"] if i % 3 == 0 else [])
        mc.append({"query": f"Question {i}?", "choices": choices, "gold": i % len(choices)})
    schema = [
        {"context_options": ["The cat sat on the", "The cat sat under the"],
         "continuation": "mat.", "gold": 0},
        {"context_options": ["Birds fly", "Worms crawl"], "continuation": "south.", "gold": 1},
        {"context_options": ["A B", "C D"], "continuation": "E", "gold": 0},
    ]
    lm = [
        {"context": "The capital of France is", "continuation": "Paris"},
        {"context": "2+2=", "continuation": "4"},
        {"context": "Line one", "continuation": "Line two"},
    ]
    for name, rows in (("mc", mc), ("schema", schema), ("lm", lm)):
        with open(root / "eval_data" / "cat" / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return root


def build_tiny_artifact(workdir: Path, config: str) -> Path:
    """Build the tiny staged artifact with the REAL merged D1 builder."""
    from dataset import build as B

    bundle_dir = workdir / "bundle"
    if not (bundle_dir / "core.yaml").is_file():
        write_tiny_bundle(bundle_dir)
    out = workdir / "artifact"
    bundle = B.load_bundle(bundle_dir)
    try:
        manifests = B.build_all(bundle, out, [config])
    finally:
        bundle.close()
    man = manifests[config]
    print(f"[setup] staged tiny artifact: {out} config={config} "
          f"num_rows={man['num_rows']} fingerprint={man['fingerprint'][:16]}...", flush=True)
    return out


def make_tiny_model(seed: int, vocab: int, d_model: int, layers: int,
                    heads: int, kv_heads: int, head_dim: int, max_pos: int):
    """Tiny HF-style causal LM built in-code (bench extra), laptop limits."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=vocab, hidden_size=d_model, intermediate_size=2 * d_model,
        num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=kv_heads,
        head_dim=head_dim, max_position_embeddings=max_pos,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        attention_bias=False, tie_word_embeddings=False,
    )
    return LlamaForCausalLM(cfg).eval()


# --------------------------------------------------------------------------- #
# Device sync at measurement boundaries                                         #
# --------------------------------------------------------------------------- #


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    # cpu: nothing to synchronize


# --------------------------------------------------------------------------- #
# Arms                                                                          #
# --------------------------------------------------------------------------- #

# name -> params.  ``reference`` is the stock one-question-per-batch reference
# realized through the public E1 evaluator by sharding with world_size =
# n_questions (each rank evaluates exactly one question per batch) and
# combining with combine_results — no second evaluator.
ARM_SPECS = {
    "reference": {"kind": "reference", "attention_backend": "native", "scoring": "exact"},
    "ordinary": {"kind": "ordinary", "attention_backend": "native", "scoring": "exact"},
    "torch-oracle": {"kind": "ordinary", "attention_backend": "torch", "scoring": "exact"},
    "rank": {"kind": "ordinary", "attention_backend": "native", "scoring": "rank",
             "expect_unsupported": True},  # E1 supports exact only
}


# --------------------------------------------------------------------------- #
# Runner                                                                        #
# --------------------------------------------------------------------------- #


class Runner:
    def __init__(self, args):
        self.args = args
        self.workdir = Path(args.workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(args.device)
        self.config = args.config
        self.cap = CONFIG_CAPS[self.config]
        self.cap_arg = -1 if self.cap is None else int(self.cap)
        self.tok = TinyTokenizer(vocab=args.vocab)
        self.failures: list[str] = []

    # -- setup (never timed as part of an arm) ------------------------------ #

    def setup(self):
        a = self.args
        t0 = time.perf_counter()
        self.artifact = build_tiny_artifact(self.workdir, self.config)
        t1 = time.perf_counter()
        self.model = make_tiny_model(
            a.seed, a.vocab, a.d_model, a.layers, a.heads, a.kv_heads, a.head_dim, a.max_context
        )
        if self.device.type != "cpu":
            self.model.to(self.device)
        t2 = time.perf_counter()
        self.setup_seconds = {"artifact_build": t1 - t0, "model_build": t2 - t1}
        print(f"[setup] model: layers={a.layers} d_model={a.d_model} heads={a.heads} "
              f"kv_heads={a.kv_heads} head_dim={a.head_dim} vocab={a.vocab} "
              f"max_pos={a.max_context} device={self.device}", flush=True)
        # reader backend: auto-detect; record the ACTUAL backend, never claim silently
        if a.reader == "auto":
            self.backend = "rust" if D.rust_module_available() else "python"
        else:
            self.backend = a.reader
        self.strict_reader = a.reader == "rust"  # strict: no silent fallback
        self.reader_requested = a.reader
        print(f"[setup] prepared-reader requested={a.reader} actual={self.backend} "
              f"rust_module_available={D.rust_module_available()}", flush=True)

    # -- cold/warm prepared loading (D2/D3 cache), timed with repetitions --- #

    def timed_loads(self):
        a = self.args
        cache_root = self.workdir / "cache"
        cold, warm, cold_stats, warm_stats = [], [], [], []
        ds = None
        for rep in range(a.repeats):
            cdir = cache_root / f"cold-{rep}"  # fresh empty dir -> guaranteed cold miss
            s = LoadStats()
            sync_device(self.device)
            t0 = time.perf_counter()
            ds = D.load_prepared(
                self.artifact, self.config, tokenizer=self.tok, cache_dir=cdir,
                backend=self.backend, strict=self.strict_reader, stats=s,
            )
            sync_device(self.device)
            t1 = time.perf_counter()
            cold.append(t1 - t0)
            cold_stats.append(asdict(s))
            s2 = LoadStats()
            sync_device(self.device)
            t0 = time.perf_counter()
            ds = D.load_prepared(
                self.artifact, self.config, tokenizer=self.tok, cache_dir=cdir,
                backend=self.backend, strict=self.strict_reader, stats=s2,
            )
            sync_device(self.device)
            t1 = time.perf_counter()
            warm.append(t1 - t0)
            warm_stats.append(asdict(s2))
        # definitions: cold = first load into an EMPTY cache dir (parquet parse +
        # tokenize + atomic cache write + read); warm = load with populated cache
        # (fingerprint hit BEFORE any parsing/tokenization).
        assert cold_stats[0]["cache_hit"] is False and cold_stats[0]["parquet_rows_read"] > 0
        for s in warm_stats:
            assert s["cache_hit"] is True and s["parquet_rows_read"] == 0 and s["tokenize_calls"] == 0
        self.load_report = {
            "definitions": {
                "cold": "first load_prepared into a fresh empty cache dir (parquet parse + "
                        "stock tokenize + atomic corebin write + read back)",
                "warm": "load_prepared with the populated cache (fingerprint hit before any "
                        "parsing/tokenization; verified parquet_rows_read==0, tokenize_calls==0)",
            },
            "reader_requested": self.reader_requested,
            "reader_actual": warm_stats[-1]["backend"],
            "fallback_reason": warm_stats[-1]["fallback_reason"],
            "fingerprint": warm_stats[-1]["fingerprint"],
            "cold_seconds": _timing_dict(cold),
            "warm_seconds": _timing_dict(warm),
            "cold_stats": [{k: cold_stats[-1][k] for k in
                            ("cache_hit", "parquet_rows_read", "tokenize_calls", "cache_writes",
                             "backend", "load_seconds")}],
            "warm_stats": [{k: warm_stats[-1][k] for k in
                            ("cache_hit", "parquet_rows_read", "tokenize_calls", "cache_writes",
                             "backend", "load_seconds")}],
        }
        print(f"[load] cold median {statistics.median(cold):.4f}s "
              f"(individuals {[round(x, 4) for x in cold]}), "
              f"warm median {statistics.median(warm):.4f}s "
              f"(individuals {[round(x, 4) for x in warm]}), backend={self.load_report['reader_actual']}",
              flush=True)
        return ds  # warm-loaded prepared dataset used by all arms

    # -- one arm execution --------------------------------------------------- #

    def run_arm(self, name: str, ds, *, audit: bool):
        a = self.args
        spec = ARM_SPECS[name]
        ctx = min(a.max_context, int(self.model.config.max_position_embeddings))
        common = dict(
            model=self.model, tokenizer=self.tok, dataset=ds, device=self.device,
            cap=self.cap_arg, max_rows=a.max_rows, max_context=ctx,
            strategy="ordinary", attention_backend=spec["attention_backend"],
            scoring=spec["scoring"], strict=True, audit=audit,
        )
        if spec["kind"] == "reference":
            qids, seen = [], set()
            for q in ds.question_ids:
                if q not in seen:
                    seen.add(q)
                    qids.append(q)
            W = len(qids)
            results = [
                evaluate(**{**common, "rank_id": r, "world_size": W}) for r in range(W)
            ]
            return combine_results(results, strict=True)
        return evaluate(**common)

    # -- audit pass: run every arm once with audit=True and validate -------- #

    def audit_pass(self, ds):
        a = self.args
        ctx = min(a.max_context, int(self.model.config.max_position_embeddings))
        bos = int(self.tok.get_bos_token_id())
        results, statuses = {}, {}
        for name in a.arms:
            try:
                res = self.run_arm(name, ds, audit=True)
                results[name] = res
                statuses[name] = "ok"
            except Exception as e:  # E1 rejects scoring="rank" by contract
                statuses[name] = f"unsupported: {type(e).__name__}: {e}"
                print(f"[audit] arm {name}: {statuses[name]}", flush=True)
        self.parity = validate_audit(results, statuses, ds, a, ctx, bos)
        for f in self.parity["failures"]:
            self.failures.append(f)
        self.audit_results = results
        self.arm_status = statuses
        return results

    # -- timing pass: warmups separated, then interleaved matched repeats --- #

    def timing_pass(self, ds):
        a = self.args
        ok_arms = [n for n in a.arms if self.arm_status.get(n) == "ok"]
        # setup/JIT separation: one full untimed warmup pass over all arms first
        for _ in range(a.warmups):
            for name in ok_arms:
                self.run_arm(name, ds, audit=False)
        samples = {name: [] for name in ok_arms}
        counts = {}
        # repetition-outer / arm-inner interleaving: no cold-first-vs-warm-second bias
        for rep in range(a.repeats):
            for name in ok_arms:
                sync_device(self.device)
                t0 = time.perf_counter()
                res = self.run_arm(name, ds, audit=False)
                sync_device(self.device)
                t1 = time.perf_counter()
                samples[name].append(t1 - t0)
                counts[name] = asdict(res.counts)
        self.timing = {name: _timing_dict(samples[name]) for name in ok_arms}
        self.timed_counts = counts
        for name in ok_arms:
            t = self.timing[name]
            print(f"[time] {name}: median {t['median']:.4f}s min {t['min']:.4f}s "
                  f"individuals {[round(x, 4) for x in t['individuals']]}", flush=True)

    # -- report -------------------------------------------------------------- #

    def report(self, ds):
        arms = {}
        for name in self.args.arms:
            entry = {"params": dict(ARM_SPECS[name]), "status": self.arm_status.get(name)}
            res = self.audit_results.get(name)
            if res is not None:
                entry["core"] = res.core
                entry["per_task"] = {
                    t: {k: getattr(ta, k) for k in
                        ("task", "kind", "n_evaluated", "n_correct", "a_t", "b_t", "c_t", "N_t", "n_selected")}
                    for t, ta in res.per_task.items()
                }
                entry["counts"] = asdict(res.counts)
                entry["skipped"] = res.skipped
                entry["cropped"] = res.cropped
                entry["load"] = res.load
            if name in self.timing:
                entry["timing_seconds"] = self.timing[name]
                entry["timed_counts"] = self.timed_counts[name]
            arms[name] = entry
        git = {}
        try:
            git = {
                "branch": subprocess.run(["git", "-C", str(REPO), "branch", "--show-current"],
                                         capture_output=True, text=True, timeout=10).stdout.strip(),
                "head": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                       capture_output=True, text=True, timeout=10).stdout.strip(),
            }
        except Exception:
            pass
        return {
            "runner": "benchmarks/run.py",
            "task": "B0 minimal common benchmark runner",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git": git,
            "args": vars(self.args),
            "limits_enforced": {
                "max_layers": MAX_LAYERS, "max_dmodel_over_depth": MAX_DMODEL_OVER_DEPTH,
                "max_heads": MAX_HEADS, "max_rows_per_forward": MAX_ROWS_PER_FORWARD,
                "max_logical_context": MAX_LOGICAL_CONTEXT,
            },
            "setup_seconds": self.setup_seconds,
            "artifact": {
                "path": str(self.artifact), "config": self.config,
                "n_rows": ds.n_rows, "n_questions": len(set(ds.question_ids)),
                "task_table": ds.task_table,
            },
            "load": self.load_report,
            "arms": arms,
            "parity": self.parity,
            "failures": self.failures,
        }

    def run(self):
        a = self.args
        self.setup()
        ds = self.timed_loads()
        self.audit_pass(ds)
        self.timing_pass(ds)
        rep = self.report(ds)
        outdir = self.workdir / "results"
        outdir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        out = outdir / f"b0-{self.config}-{self.device.type}-{stamp}.json"
        out.write_text(json.dumps(rep, indent=2, default=_jsonable) + "\n")
        print(f"[done] report written to {out} (git-ignored under .tmp/)", flush=True)
        print("[summary] arm statuses: " + json.dumps(self.arm_status), flush=True)
        print("[summary] parity: " + json.dumps({k: v for k, v in self.parity.items() if k != "failures"}),
              flush=True)
        if self.failures:
            print("[FAIL] audit failures:", flush=True)
            for f in self.failures:
                print("  - " + f, flush=True)
            return 1
        print("[PASS] all audit checks passed (IDs complete+unique, token IDs/spans/positions "
              "validated, cross-arm parity within tolerance)", flush=True)
        return 0


# --------------------------------------------------------------------------- #
# Validation (audit): IDs, token IDs, spans, positions, cross-arm parity        #
# --------------------------------------------------------------------------- #


def _timing_dict(samples):
    return {
        "individuals": list(samples),
        "median": statistics.median(samples),
        "min": min(samples),
        "max": max(samples),
        "spread": max(samples) - min(samples),
    }


def _jsonable(o):
    if isinstance(o, (int, float, str, bool)) or o is None:
        return o
    if isinstance(o, float) and math.isnan(o):
        return "nan"
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return str(o)


def validate_audit(results, statuses, ds, args, ctx, bos):
    """Validate actual token IDs, logical positions, score spans, ID
    completeness/uniqueness, and cross-arm parity vs the reference arm."""
    failures: list[str] = []
    checks = {}
    rows = ds.rows()
    qids, seen = [], set()
    for r in rows:
        if r.question_id not in seen:
            seen.add(r.question_id)
            qids.append(r.question_id)
    rows_by_q: dict[str, list] = {}
    for r in rows:
        rows_by_q.setdefault(r.question_id, []).append(r)

    audits = {}
    for name, res in results.items():
        recs = res.audit or []
        audits[name] = {a.question_id: a for a in recs}
        # -- ID audit: missing/duplicate question IDs FAIL ------------------- #
        ids = [a.question_id for a in recs]
        dup = sorted({q for q in ids if ids.count(q) > 1})
        if dup:
            failures.append(f"arm {name}: duplicate question IDs in audit: {dup[:5]}")
        evaluated = set(ids)
        skipped = {s["question_id"] for s in res.skipped}
        missing = sorted(set(qids) - evaluated - skipped)
        if missing:
            failures.append(f"arm {name}: missing question IDs: {missing[:5]}")
        checks.setdefault("id_audit", {})[name] = {
            "n_questions": len(qids), "n_evaluated": len(evaluated),
            "n_skipped": len(skipped), "duplicates": dup, "missing": missing,
        }
        # -- token IDs + score spans vs prepared rows (post-crop expected) --- #
        bad_tok = bad_span = 0
        for qid, rec in audits[name].items():
            exp = sorted(tuple(r.token_ids) for r in rows_by_q.get(qid, []))
            got = sorted(tuple(t) for t in rec.token_ids)
            if got != exp:
                bad_tok += 1
            exp_spans = sorted((r.score_start, r.score_end) for r in rows_by_q.get(qid, []))
            got_spans = sorted(tuple(s) for s in rec.score_spans)
            if got_spans != exp_spans:
                bad_span += 1
        if bad_tok:
            failures.append(f"arm {name}: token-ID mismatch vs prepared rows on {bad_tok} questions")
        if bad_span:
            failures.append(f"arm {name}: score-span mismatch vs prepared rows on {bad_span} questions")
        checks.setdefault("token_span_audit", {})[name] = {
            "questions_token_mismatch": bad_tok, "questions_span_mismatch": bad_span}

    # -- logical positions + planned layout bounds (non-sharded ordinary arms) -- #
    for name, res in results.items():
        spec = ARM_SPECS[name]
        if spec["kind"] != "ordinary":
            continue
        batches = plan_ordinary(rows, max_rows=args.max_rows, max_context=ctx, pad_token_id=bos)
        pos_bad = bound_bad = 0
        for b in batches:
            if b.n_rows > args.max_rows or b.width > ctx:
                bound_bad += 1
            for r in range(b.n_rows):
                L = int(b.attention_mask[r].sum().item())
                if b.positions[r, :L].tolist() != list(range(L)):
                    pos_bad += 1
        # per-record (batch,row) exact check against the audit trace
        trace_bad = 0
        for qid, rec in audits[name].items():
            for k, (bi, r) in enumerate(rec.batch_rows):
                b = batches[bi]
                L = int(b.attention_mask[r].sum().item())
                if b.input_ids[r, :L].tolist() != rec.token_ids[k]:
                    trace_bad += 1
                if tuple(rec.score_spans[k]) != (b.row_meta[r].score_start, b.row_meta[r].score_end):
                    trace_bad += 1
        if pos_bad or bound_bad or trace_bad:
            failures.append(
                f"arm {name}: layout validation failed (positions_bad={pos_bad}, "
                f"bound_violations={bound_bad}, trace_mismatches={trace_bad})")
        checks.setdefault("positions_audit", {})[name] = {
            "batches": len(batches), "positions_bad": pos_bad,
            "bound_violations": bound_bad, "trace_mismatches": trace_bad,
        }

    # -- cross-arm parity vs the reference (or first ok) arm ----------------- #
    baseline = "reference" if "reference" in results else next(iter(results), None)
    parity = {"reference_arm": baseline, "checks": checks, "per_arm": {}, "failures": failures}
    if baseline is None:
        failures.append("no supported arm ran; nothing to compare")
        return parity
    base = audits[baseline]
    for name, res in results.items():
        if name == baseline:
            continue
        other = audits[name]
        if set(other) != set(base):
            failures.append(f"parity {baseline} vs {name}: different question ID sets")
            continue
        n = winners_ok = lm_total = lm_match = 0
        max_nll = 0.0
        for qid in base:
            a, b = base[qid], other[qid]
            n += 1
            if a.winner == b.winner and a.correct == b.correct:
                winners_ok += 1
            if a.kind == "lm":
                lm_total += 1
                if a.greedy_tokens == b.greedy_tokens:
                    lm_match += 1
            for x, y in zip(a.option_scores, b.option_scores):
                max_nll = max(max_nll, abs(x - y))
        agreement = winners_ok / n if n else float("nan")
        lm_agreement = lm_match / lm_total if lm_total else float("nan")
        core_drift = abs(results[baseline].core - res.core)
        task_counts_equal = {
            t: (results[baseline].per_task[t].n_evaluated, results[baseline].per_task[t].n_correct)
            == (res.per_task[t].n_evaluated, res.per_task[t].n_correct)
            for t in results[baseline].per_task if t in res.per_task
        }
        if agreement < WINNER_AGREEMENT_FAIL:
            failures.append(f"parity {baseline} vs {name}: winner agreement {agreement} < 1.0")
        if lm_total and lm_agreement < 1.0:
            failures.append(f"parity {baseline} vs {name}: LM decision agreement {lm_agreement} < 1.0")
        if core_drift > CORE_DRIFT_FAIL:
            failures.append(f"parity {baseline} vs {name}: CORE drift {core_drift} > {CORE_DRIFT_FAIL}")
        if max_nll > NLL_DRIFT_FAIL:
            failures.append(f"parity {baseline} vs {name}: option NLL drift {max_nll} > {NLL_DRIFT_FAIL}")
        if not all(task_counts_equal.values()):
            failures.append(f"parity {baseline} vs {name}: per-task counts differ")
        parity["per_arm"][name] = {
            "winner_agreement": agreement, "lm_decision_agreement": lm_agreement,
            "max_option_nll_drift": max_nll, "core_drift": core_drift,
            "per_task_counts_equal": all(task_counts_equal.values()) if task_counts_equal else False,
        }
    return parity


# --------------------------------------------------------------------------- #
# CLI                                                                           #
# --------------------------------------------------------------------------- #


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="benchmarks/run.py",
        description="B0 minimal common benchmark runner (tiny CPU smoke by default; "
                    "results stay under the git-ignored .tmp workdir).",
    )
    p.add_argument("--workdir", default=str(REPO / ".tmp" / "codex" / "b0" / "run1"),
                   help="disposable workdir (git-ignored .tmp) for bundle/artifact/cache/results")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"],
                   help="cpu default; mps only where available and serialized; no CUDA without authorization")
    p.add_argument("--config", default="cap16", choices=sorted(CONFIG_CAPS), help="staged artifact config")
    p.add_argument("--max-rows", type=int, default=MAX_ROWS_PER_FORWARD, help="row budget per forward")
    p.add_argument("--max-context", type=int, default=MAX_LOGICAL_CONTEXT, help="token/logical-context budget")
    p.add_argument("--repeats", type=int, default=3, help="matched warm repetitions per arm/load")
    p.add_argument("--warmups", type=int, default=1, help="untimed warmup passes per arm (setup/JIT separation)")
    p.add_argument("--arms", default="reference,ordinary,torch-oracle,rank",
                   help="comma-separated subset of: " + ",".join(ARM_SPECS))
    p.add_argument("--reader", default="auto", choices=["auto", "python", "rust"],
                   help="prepared-reader backend; auto records the actual backend, rust is strict")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--vocab", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--head-dim", type=int, default=16)
    args = p.parse_args(argv)

    # enforce laptop limits (AGENTS.md)
    if not 1 <= args.layers <= MAX_LAYERS:
        p.error(f"--layers must be in [1, {MAX_LAYERS}]")
    if not args.d_model // args.layers <= MAX_DMODEL_OVER_DEPTH:
        p.error(f"d_model/depth must be <= {MAX_DMODEL_OVER_DEPTH}")
    if not 1 <= args.heads <= MAX_HEADS or not 1 <= args.kv_heads <= args.heads:
        p.error(f"--heads/--kv-heads violate the <= {MAX_HEADS} query-head limit")
    if not 1 <= args.max_rows <= MAX_ROWS_PER_FORWARD:
        p.error(f"--max-rows must be in [1, {MAX_ROWS_PER_FORWARD}]")
    if not 1 <= args.max_context <= MAX_LOGICAL_CONTEXT:
        p.error(f"--max-context must be in [1, {MAX_LOGICAL_CONTEXT}]")
    if args.repeats < 1 or args.warmups < 0:
        p.error("--repeats >= 1 and --warmups >= 0 required")
    if args.device == "mps" and not torch.backends.mps.is_available():
        p.error("--device mps requested but torch.backends.mps.is_available() is False on this host")
    if args.vocab < 128:
        p.error("--vocab must be >= 128 (tiny char tokenizer ids start at 36, specials 0..3)")
    args.arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in args.arms if a not in ARM_SPECS]
    if unknown:
        p.error(f"unknown arms {unknown}; choose from {sorted(ARM_SPECS)}")
    return args


def main(argv=None):
    args = parse_args(argv)
    return Runner(args).run()


if __name__ == "__main__":
    sys.exit(main())
