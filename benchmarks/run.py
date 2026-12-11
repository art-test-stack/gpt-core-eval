"""B1 and R3 benchmark runner (TODO §13 B1 and §12 R3).

B1 defaults to a deterministic tiny CPU model and synthetic stock CORE bundle,
staged with dataset/build.py under the ignored workdir. Laptop bounds include
expanded options: <=2 layers, d_model/depth <=32, <=2 query heads, context <=258,
and <=4 rows per forward. A local model/artifact may be supplied instead.

Cold loads use fresh caches; warm hits must read zero Parquet rows and make
zero tokenizer calls. The actual Python/Rust reader is reported; --reader rust
is strict. Setup, audit and warmups precede interleaved measured repetitions.
Device synchronization bounds each measurement; JSON reports individuals,
medians and actual model/head/attention/token work, crops and skips.

The reference uses independent native full-head forwards and CE, with bounded
per-question batches. Other arms use evaluate(): ordinary native attention,
ordinary Torch oracle, packed Torch, and eligible candidate-only rank scoring
with exact fallback. Packed native attention would leak across sibling branches.
Rank parity uses winners and additive-invariant margins. CPU BF16 alone compares
NLL with independent shape-matched native at 1e-3, retaining strict canonical
winners, LM greedy, task and CORE agreement and all three drift relationships.
Diagnostics remain outside timed runs.

ARM_SPECS defines wired arms; PREPARED_ARMS describes comparators and commands.
FA4 and CUDA scoring require built artifacts via CORE_EVAL_LOCAL_KERNELS and the
official kernels loader. Metal supports its explicit dev or artifact workflow.
Availability never establishes qualification. GPU execution needs authorization;
MPS timing is a separate serialized experiment. Unsupported arms are not timed.

Reproduction commands (run from the repo root; results land in the git-ignored
workdir, nothing is checked in):

    # tiny CPU smoke, Python prepared-reader (default auto)
    <venv-with-torch+transformers+pyarrow+datasets>/bin/python benchmarks/run.py \
        --workdir .tmp/codex/b1/run-cpu --device cpu --config cap16 --repeats 3

    # same, exercising the Rust prepared-reader strictly (read-only reuse of an
    # already-built corebin_py extension; auto mode records whichever backend
    # actually ran, --reader rust fails loudly if it is not importable)
    CORE_EVAL_RUST_MODULE_DIR=<dir-containing-corebin_py.so> \
        <venv>/bin/python benchmarks/run.py --workdir .tmp/codex/b1/run-rust \
        --device cpu --reader rust

    # tiny MPS run for the arms that work there (serialized; only where
    # torch.backends.mps.is_available())
    <venv>/bin/python benchmarks/run.py --workdir .tmp/codex/b1/run-mps \
        --device mps --repeats 2

    # --device cuda is ACCEPTED by argparse; on a host WITHOUT CUDA the run
    # fails cleanly (exit 1, report written, every arm recorded "unsupported"
    # with the original torch error — nothing faked, no timings invented):
    <venv>/bin/python benchmarks/run.py --workdir .tmp/codex/b1gpu/run-cuda-nogpu \
        --device cuda --repeats 1 --warmups 0

    # MPS smoke including the wired metal arm (I1; dev shader compile loop):
    CORE_EVAL_METAL_DEV_JIT=1 <venv>/bin/python benchmarks/run.py \
        --workdir .tmp/codex/b1gpu/run-mps --device mps \
        --arms reference,ordinary,torch-oracle,packed,packed-metal,rank --repeats 2

    # kernel-backed arms (fa4 mask/sparse, cuda scoring) — ONLY with a locally
    # BUILT kernel-builder artifact loadable via the official kernels loader
    # (CORE_EVAL_LOCAL_KERNELS); on an authorized H100 runner only (TODO §13
    # Q-H100).  Without CORE_EVAL_LOCAL_KERNELS these arms are recorded
    # prepared-not-run with explicit commands (PREPARED_ARMS), never faked:
    CORE_EVAL_LOCAL_KERNELS=<built artifact> <cuda venv>/bin/python benchmarks/run.py \
        --workdir .tmp/codex/b1gpu/run-h100 --device cuda --repeats 5 \
        --arms reference,ordinary,torch-oracle,packed,packed-fa4-mask,packed-fa4-sparse,scoring-cuda

    # prepared (NOT run here) GPU-only comparator qualification, only with
    # explicit H100 authorization (TODO §13 Q-H100) — see PREPARED_ARMS below:
    #   <cuda venv>/bin/python -m pytest kernels/shared_prefix_attn/tests/test_fa4_attn.py -q
    #   <cuda venv>/bin/python -m pytest kernels/output_scoring/tests/test_output_scoring.py -q
    #   <venv>/bin/python -m pytest kernels/shared_prefix_attn/tests/test_metal_attn.py -q   # MPS, serialized

Exit code is 0 only if every audit check passed (missing/duplicate question
IDs, token/span/position/score-map mismatch, parity drift beyond tolerance
all fail).  Unsupported arms (any arm on an unavailable
``--device cuda``) are recorded ``unsupported: <original error>``, never
counted as runs and never timed; kernel-backed arms without a built
``CORE_EVAL_LOCAL_KERNELS`` artifact are recorded ``prepared-not-run`` with
their explicit command.  With no runnable arm (e.g. ``--device cuda`` on a
GPU-less host) the run exits non-zero cleanly with the original torch error
in ``failures`` — nothing is ever faked.

R3 — sampling-estimator comparison (TODO §12 R3; opt-in research evaluation,
``--experiment r3``; the default ``--experiment b1`` path above is unchanged):

R3 uses the same frozen full-population prompts for both arms through
``evaluate(ranks=..., stratified_cap=n)``. Random ranks use one stratum per task,
reducing to SRSWOR with finite-population variance. Stratified ranks use a supplied
hashed-BoW matrix over verified raw queries, LM contexts and sorted unlabeled
schema contexts, excluding answers and demonstrations. Selections are nested.
The stock cap16 protocol changes few-shot prompts and is reported separately.

Bias/variance/RMSE use the first measured repetition per seed, matching complete
finite point estimates across both arms. Interval coverage has separate
estimability requirements. Runtime and work include every measured cell, even
excluded seeds. Alpha0/alpha1 and per-task results are reported; there is no
adaptive allocation or assumed improvement from stratification. The recorded
experiment is in benchmarks/R3.md; generated results stay in the ignored workdir.

Reproduction commands (run from the repo root; venv needs torch +
transformers + numpy + pyarrow + datasets + pyyaml + jinja2, CPU only):

    # R3 comparison, tiny staged bundle, 8 seeds x caps 8,16,24,48, 3 timed repeats
    <venv>/bin/python benchmarks/run.py --experiment r3 \
        --workdir .tmp/codex/r3/run-cpu --device cpu
    # quick smoke: --r3-seeds 0,1 --r3-caps 8,48 --r3-repeats 1 --r3-warmups 0
    # options: --r3-seeds 0,1,... --r3-caps 8,16,24,48 --r3-repeats 3 --r3-warmups 1 \
    #          --r3-rows-per-task 48 --r3-max-strata 8 --r3-min-stratum-size 12 \
    #          --r3-embed-dim 48
    # report: <workdir>/results/r3-*.json (git-ignored); committed report: benchmarks/R3.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (str(REPO / "src"), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

from core_eval import data as D  # noqa: E402
from core_eval.data import CONFIG_CAPS, LoadStats  # noqa: E402
from core_eval.attention import UnsupportedBackendError as AttentionUnavailable  # noqa: E402
from core_eval.evaluator import evaluate, EvaluatorError  # noqa: E402
from benchmarks.reference import (  # noqa: E402
    NativeGeometryError, native_reference, observe_geometry, shape_matched_native_nll,
)
from core_eval.scoring import (  # noqa: E402
    ScoringAudit, ScoringResult, compare_results,
    UnsupportedBackendError as ScoringUnavailable,
)
from core_eval.layout import (  # noqa: E402
    MAX_LOGICAL_CONTEXT,
    MAX_ROWS_PER_FORWARD,
    PackedBatch,
    plan_ordinary,
    plan_packed,
)
from core_eval.model import ModelAdapter, UnsupportedModelError  # noqa: E402

# --------------------------------------------------------------------------- #
# Laptop limits (AGENTS.md) — enforced, never silently relaxed                  #
# --------------------------------------------------------------------------- #

MAX_LAYERS = 2
MAX_DMODEL_OVER_DEPTH = 32
MAX_HEADS = 2

# Parity tolerances (reported; breaching them fails the audit).
NLL_DRIFT_FAIL = 1e-3      # max token NLL, option NLL, or proxy margin drift
CORE_DRIFT_FAIL = 1e-6     # max |CORE drift| between arms
WINNER_AGREEMENT_FAIL = 1.0  # winner/LM agreement must be exactly 1.0


# --------------------------------------------------------------------------- #
# Tiny deterministic fixtures (in-code; no downloads)                           #
# --------------------------------------------------------------------------- #


class TinyTokenizer:
    """Char-level deterministic tokenizer with the stock nanochat protocol:
    ``tokenizer(texts, prepend=bos_id)`` prepends BOS, ``get_bos_token_id()``.
    """

    def core_eval_tokenizer_identity(self):
        return {"algorithm": "tiny-char-ord-plus-four-v1", "vocab_size": self._vocab}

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
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        # else: unavailable cuda device — the Runner records the ORIGINAL torch
        # error (device_availability probe) and every arm unsupported; there is
        # nothing to synchronize, and syncing must not raise a second time
    elif device.type == "mps":
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
    # cpu: nothing to synchronize


def device_availability(device: torch.device):
    """Return ``(ok, original_error_or_None)`` for the requested device.

    For ``cuda`` the ORIGINAL torch error is surfaced via a tiny probe (never
    a fabricated message): with no CUDA the runner records every arm
    ``unsupported`` with this error and fails cleanly — no fake run.
    """
    if device.type == "cuda":
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return True, None
        err = None
        try:
            torch.zeros(1, device=device)
        except Exception as e:  # original torch error, surfaced verbatim
            err = f"{type(e).__name__}: {e}"
        if err is None:
            err = (f"torch.cuda.is_available()={torch.cuda.is_available()}, "
                   f"device_count={torch.cuda.device_count()}")
        return False, err
    if device.type == "mps" and not torch.backends.mps.is_available():
        return False, f"torch.backends.mps.is_available()={torch.backends.mps.is_available()}"
    return True, None


def local_kernel_artifact():
    """I1-style K5 loader probe (same contract as core_eval.attention/scoring).

    Returns ``(artifact_path, None)`` when ``CORE_EVAL_LOCAL_KERNELS`` points at
    a locally BUILT kernel-builder artifact loadable through the official
    ``kernels.get_local_kernel`` loader; otherwise ``(None, reason)``.  Kernel
    arms gated on this (``requires_local_kernels``) are recorded
    ``prepared-not-run`` without an artifact — availability is never faked.
    """
    local = os.environ.get("CORE_EVAL_LOCAL_KERNELS", "")
    if not local:
        return None, "CORE_EVAL_LOCAL_KERNELS is not set (no built kernel-builder artifact)"
    try:
        from kernels import get_local_kernel  # official HF kernels loader (K5)
    except Exception as e:
        return None, f"official `kernels` loader not importable: {type(e).__name__}: {e}"
    try:
        get_local_kernel(Path(local))
    except Exception as e:
        return None, f"get_local_kernel({local!r}) failed: {type(e).__name__}: {e}"
    return local, None


# --------------------------------------------------------------------------- #
# Arms                                                                          #
# --------------------------------------------------------------------------- #

# Reference runs the loaded HF Llama directly with its full vocabulary head.
# Other arms share the public evaluator. Packed native attention is unsupported
# because a contiguous packed buffer would leak across sibling branches.
ARM_SPECS = {
    "reference": {"kind": "reference", "strategy": "ordinary", "attention_backend": "native", "scoring": "exact", "scoring_backend": "torch"},
    "ordinary": {"kind": "ordinary", "strategy": "ordinary", "attention_backend": "native", "scoring": "exact", "scoring_backend": "torch"},
    "torch-oracle": {"kind": "ordinary", "strategy": "ordinary", "attention_backend": "torch", "scoring": "exact", "scoring_backend": "torch"},
    "packed": {"kind": "packed", "strategy": "packed", "attention_backend": "torch", "scoring": "exact", "scoring_backend": "torch"},
    "rank": {"kind": "packed", "strategy": "packed", "attention_backend": "torch", "scoring": "rank",
             "scoring_backend": "torch"},
    # -- B1 follow-up: GPU-capable arms wired through the SAME evaluate() ----- #
    # attention_backend="metal" (I1, merged): the reviewed K4a native Metal op,
    # MPS only.  Runs via the K4a dev binding (CORE_EVAL_METAL_DEV_JIT=1 /
    # CORE_EVAL_METALLIB=<path>) or a built CORE_EVAL_LOCAL_KERNELS artifact;
    # on any other device the arm is recorded "unsupported" with the original
    # error chained — never faked.
    "packed-metal": {"kind": "packed", "strategy": "packed", "attention_backend": "metal",
                     "scoring": "exact", "scoring_backend": "torch"},
    # FA4 mask-only (K1) / sparse (K2b): attempted ONLY when a locally BUILT
    # kernel-builder artifact is loadable through the official kernels loader
    # (CORE_EVAL_LOCAL_KERNELS + get_local_kernel — the I1-style loader);
    # otherwise recorded prepared-not-run with prepared_command.  Both backend
    # names are wired into evaluate(); unavailable targets remain unsupported
    # with their original errors.
    "packed-fa4-mask": {"kind": "packed", "strategy": "packed", "attention_backend": "fa4-mask",
                        "scoring": "exact", "scoring_backend": "torch",
                        "requires_local_kernels": True,
                        "prepared_command": (
                            "CORE_EVAL_LOCAL_KERNELS=<built fa4 noarch artifact> <cuda venv>/bin/python "
                            "benchmarks/run.py --device cuda --workdir .tmp/codex/b1gpu/run-h100 "
                            "--dtype bfloat16 --arms ordinary,packed,packed-fa4-mask --repeats 5   # authorized H100 only; "
                            "isolated parity first: <cuda venv>/bin/python -m pytest "
                            "kernels/shared_prefix_attn/tests/test_fa4_attn.py -q -k gpu")},
    "packed-fa4-sparse": {"kind": "packed", "strategy": "packed", "attention_backend": "fa4-sparse",
                          "scoring": "exact", "scoring_backend": "torch",
                          "requires_local_kernels": True,
                          "prepared_command": (
                              "CORE_EVAL_LOCAL_KERNELS=<built fa4 noarch artifact> <cuda venv>/bin/python "
                              "benchmarks/run.py --device cuda --workdir .tmp/codex/b1gpu/run-h100 "
                              "--dtype bfloat16 --arms ordinary,packed,packed-fa4-sparse --repeats 5   # authorized H100 only; "
                              "isolated parity first: <cuda venv>/bin/python -m pytest "
                              "kernels/shared_prefix_attn/tests/test_fa4_attn.py -q -k 'gpu and sparse'")},
    # scoring_backend="cuda" (I2, merged): the reviewed S2a/S2b output-scoring
    # kernels, CUDA devices only, loaded ONLY through the K5 local-artifact
    # loader (CORE_EVAL_LOCAL_KERNELS + get_local_kernel) — same artifact gate;
    # without an artifact (or off-CUDA) the arm is prepared-not-run /
    # unsupported with the original error, never faked.
    "scoring-cuda": {"kind": "ordinary", "strategy": "ordinary", "attention_backend": "native",
                     "scoring": "exact", "scoring_backend": "cuda",
                     "requires_local_kernels": True,
                     "prepared_command": (
                         "CORE_EVAL_LOCAL_KERNELS=<built kernels/output_scoring artifact> <cuda venv>/bin/python "
                         "benchmarks/run.py --device cuda --workdir .tmp/codex/b1gpu/run-h100 "
                         "--arms reference,ordinary,scoring-cuda --repeats 5   # authorized H100 only; "
                         "isolated parity first: CORE_EVAL_LOCAL_KERNELS=<...> <cuda venv>/bin/python -m pytest "
                         "kernels/output_scoring/tests/test_output_scoring.py -q")},
}

# GPU-only / not-yet-wired comparator arms: PREPARED ONLY — explicit
# reproduction commands, status "prepared-not-run", timings None.  Never
# fabricated: no CUDA device exists on this Mac and no H100 authorization is
# given (TODO §13 Q-H100).  Where a backend is now WIRED into evaluate()
# (I1 metal, I2 scoring_backend='cuda'; fa4 arms gated on a built
# CORE_EVAL_LOCAL_KERNELS artifact), the status points at the corresponding
# runner arm in ARM_SPECS; unqualified comparators stay prepared-not-run.
# (Q-METAL is a separate serialized MPS experiment, not compared to H100.)
PREPARED_ARMS = [
    {"name": "gathered-varlen-fa3",
     "hypothesis": "Prompt computed once, branch K/V gathered via varlen FA3 — a comparator, NOT the direct custom attention.",
     "requires": "CUDA SM90 + flash-attn>=3.0 (hopper extra) + I1 wiring of a gathered-varlen backend name",
     "command": "<cuda venv with flash-attn>/bin/python benchmarks/run.py --device cuda --arms ordinary,packed-gathered-fa3 --repeats 5  # after I1 merges the backend (TODO §13 Q-H100, authorization required)",
     "status": "prepared-not-run", "blocker": "no CUDA device on this Mac; no H100 authorization", "timings": None},
    {"name": "gathered-varlen-fa4",
     "hypothesis": "Prompt computed once, branch K/V gathered via varlen FA4 (DSL JIT — JIT time disclosed separately from warm).",
     "requires": "CUDA SM90 + pinned flash-attn4 + a gathered-varlen comparator implementation and runner wiring",
     "command": "",
     "status": "prepared-not-run", "blocker": "gathered-varlen comparator not implemented; no CUDA device on this Mac; no H100 authorization", "timings": None},
    {"name": "stock-paged-fa3",
     "hypothesis": "Stock paged shared-prefix FA3 via the PUBLIC flash_attn_with_kvcache API (page_table + cache_seqlens, complete prompt-page sharing, partial-boundary copies) — comparator, not a private launcher.",
     "requires": "CUDA SM90 + flash-attn>=3.0; public API only (K0-FA3 verified cu_seqlens_k+page_table is rejected by the stable API)",
     "command": "<cuda venv with flash-attn>/bin/python benchmarks/run.py --device cuda --arms ordinary,paged-fa3 --repeats 5  # after the paged comparator arm is wired (Q-H100)",
     "status": "prepared-not-run", "blocker": "no CUDA device on this Mac; no H100 authorization", "timings": None},
    {"name": "pr63-paged-prototype",
     "hypothesis": "Original GPT-Lab PR #63 paged prototype — distinct historical approach; run only if recovered and qualified, never silently replaced.",
     "requires": "recovered PR #63 artifact + qualification + explicit user approval",
     "command": "<cuda venv>/bin/python benchmarks/run.py --device cuda --arms ordinary,pr63-paged --repeats 5  # only after the prototype is recovered/qualified (TODO §13 B1)",
     "status": "prepared-not-run", "blocker": "prototype not recovered/qualified on greenfield master", "timings": None},
    {"name": "prefix-prefill",
     "hypothesis": "One prompt prefill + batched teacher-forced suffix branches (bounded chunks, temporary K/V discarded) — count ALL prefill/suffix forwards incl. repeated projection.",
     "requires": "CUDA or MPS + a dedicated comparator implementation (not in E2)",
     "command": "<venv>/bin/python benchmarks/run.py --device cuda --arms ordinary,prefix-prefill --repeats 5  # after the comparator is implemented and reviewed",
     "status": "prepared-not-run", "blocker": "comparator not implemented; no CUDA authorization", "timings": None},
    {"name": "direct-fa4-mask",
     "hypothesis": "Direct FA4 mask-only over original contiguous Q/K/V + branch metadata (may still execute masked tiles).",
     "requires": "CUDA SM90 + K1 merged source + built FA4 artifact loadable via CORE_EVAL_LOCAL_KERNELS + target parity qualification",
     "command": "CORE_EVAL_LOCAL_KERNELS=<built fa4 noarch artifact> <cuda venv>/bin/python benchmarks/run.py --device cuda --dtype bfloat16 --arms ordinary,packed,packed-fa4-mask  # NOW a runner arm (packed-fa4-mask); attempted only with a built artifact; isolated parity first: -m pytest kernels/shared_prefix_attn/tests/test_fa4_attn.py -q -k gpu",
     "status": "prepared-not-run — wired as runner arm 'packed-fa4-mask' (attempted only when CORE_EVAL_LOCAL_KERNELS loads a built artifact via the official kernels loader; unavailable targets are recorded unsupported with the original error)",
     "blocker": "no CUDA device on this Mac; FA4 artifact packaging/build pending; target parity pending; no H100 authorization", "timings": None},
    {"name": "direct-fa4-sparse",
     "hypothesis": "Direct FA4 block-sparse: same unique tensors, wholly masked tiles skipped (K2b); executed tile counts vs theoretical allowed pairs reported.",
     "requires": "CUDA SM90 + K2b merged source + built FA4 artifact loadable via CORE_EVAL_LOCAL_KERNELS + target parity qualification",
     "command": "CORE_EVAL_LOCAL_KERNELS=<built fa4 noarch artifact> <cuda venv>/bin/python benchmarks/run.py --device cuda --dtype bfloat16 --arms packed,packed-fa4-sparse  # NOW a runner arm (packed-fa4-sparse); isolated parity first: -m pytest kernels/shared_prefix_attn/tests/test_fa4_attn.py -q -k 'gpu and sparse'",
     "status": "prepared-not-run — wired as runner arm 'packed-fa4-sparse' (same artifact gate; unavailable targets are recorded unsupported with the original error)",
     "blocker": "no CUDA device on this Mac; FA4 artifact packaging/build pending; target parity pending; no H100 authorization", "timings": None},
    {"name": "direct-fa3",
     "hypothesis": "Direct FA3 two-range branch tile traversal over original contiguous K/V (K3a option A, pending user approval for K3b).",
     "requires": "user approval of K3a option A + SM90a + K3b implementation",
     "command": "<cuda venv>/bin/python benchmarks/run.py --device cuda --arms packed,packed-fa3-direct --repeats 5  # only after K3b is approved+merged and H100 is authorized",
     "status": "prepared-not-run", "blocker": "K3b awaits user approval of the K3a design record; no CUDA device", "timings": None},
    {"name": "metal-direct",
     "hypothesis": "Direct native Metal shared-prefix attention (K4a source merged, I1 wiring merged) — independent M2 experiment, NEVER compared against H100.",
     "requires": "MPS + K4a dev binding (CORE_EVAL_METAL_DEV_JIT=1 / CORE_EVAL_METALLIB) or built CORE_EVAL_LOCAL_KERNELS artifact; serialized quiet timing slot (Q-METAL)",
     "command": "CORE_EVAL_METAL_DEV_JIT=1 <venv>/bin/python benchmarks/run.py --device mps --arms ordinary,packed,packed-metal --repeats 2  # NOW wired as runner arm 'packed-metal' (attention_backend='metal'); off-MPS recorded unsupported, never faked. Isolated: -m pytest kernels/shared_prefix_attn/tests/test_metal_attn.py -q (MPS, serialized)",
     "status": "wired as runner arm 'packed-metal' (attention_backend='metal', I1 merged; Q-METAL PR #23 passed on M2: parity 9.5e-7, CORE identical, real kernel dispatch via dev-binding(jit))",
     "blocker": "none on MPS with the dev binding/AOT artifact; not a CUDA arm — MPS results are never compared to H100", "timings": None},
    {"name": "output-kernel-candidate",
     "hypothesis": "Candidate-only output projection (S2a): candidate weight rows only, no full-vocab LSE — rank-only proxy; winner agreement + additive-invariant margins, never absolute NLL drift.",
     "requires": "CUDA + S2a/S2b + K5 built artifact via CORE_EVAL_LOCAL_KERNELS; candidate-only evaluator scoring is opt-in and requires eligible shared-state choices",
     "command": "CORE_EVAL_LOCAL_KERNELS=<built kernels/output_scoring artifact> <cuda venv>/bin/python benchmarks/run.py --device cuda --arms reference,ordinary,scoring-cuda  # runner arm 'scoring-cuda' (scoring_backend='cuda', I2 merged) runs the exact S2a/S2b path; isolated parity: -m pytest kernels/output_scoring/tests/test_output_scoring.py -q",
     "status": "prepared-not-run — 'scoring-cuda' uses exact scoring; 'rank' exercises candidate-only evaluator scoring with the Torch backend",
     "blocker": "no CUDA device on this Mac; no built output_scoring artifact; no H100 authorization", "timings": None},
    {"name": "output-kernel-exact",
     "hypothesis": "Exact streamed/selected full-vocab LSE per unique predictor state (S2b), one trunk pass, LM argmax without repeat trunk.",
     "requires": "CUDA + S2b + K5 build + built artifact via CORE_EVAL_LOCAL_KERNELS",
     "command": "CORE_EVAL_LOCAL_KERNELS=<built kernels/output_scoring artifact> <cuda venv>/bin/python benchmarks/run.py --device cuda --arms reference,ordinary,packed,scoring-cuda --repeats 5  # runner arm 'scoring-cuda'; isolated exact parity: -m pytest kernels/output_scoring/tests/test_output_scoring.py -q -k exact",
     "status": "prepared-not-run — wired as runner arm 'scoring-cuda' (scoring_backend='cuda' exact path, I2 merged; artifact gate as above)",
     "blocker": "no CUDA device on this Mac; no built artifact; no H100 authorization", "timings": None},
]


# --------------------------------------------------------------------------- #
# Runner                                                                        #
# --------------------------------------------------------------------------- #


class Runner:
    def __init__(self, args):
        self.args = args
        self.workdir = Path(args.workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(args.device)
        self.device_ok, self.device_error = device_availability(self.device)
        self.local_artifact, self.local_artifact_reason = (
            local_kernel_artifact() if self.device_ok else (None, self.device_error)
        )
        self.config = args.config
        self.cap = CONFIG_CAPS[self.config]
        self.cap_arg = -1 if self.cap is None else int(self.cap)
        self.tok = TinyTokenizer(vocab=args.vocab)
        self.failures: list[str] = []
        self.arm_attention: dict[str, dict] = {}  # per-arm actual attention-op instrumentation
        self.audit_results = {}
        self.reference_geometry = {}
        self.timing = {}
        self.timed_counts = {}
        self.timed_results = {}
        self.warmup_profiles = {}
        self.setup_seconds = {}
        self.load_report = None

    # -- setup (never timed as part of an arm) ------------------------------ #

    def setup(self):
        a = self.args
        t0 = time.perf_counter()
        self.artifact = (Path(a.artifact).resolve() if a.artifact else
                         build_tiny_artifact(self.workdir, self.config))
        t1 = time.perf_counter()
        dtype = getattr(torch, a.dtype)
        if a.checkpoint:
            from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM

            config = AutoConfig.from_pretrained(a.checkpoint, local_files_only=True)
            if getattr(config, "model_type", None) != "llama":
                raise ValueError("local checkpoint must use the supported native Llama architecture")
            layers = int(config.num_hidden_layers)
            width = int(config.hidden_size)
            heads = int(config.num_attention_heads)
            if self.device.type in ("cpu", "mps") and (
                not 1 <= layers <= MAX_LAYERS or width / layers > MAX_DMODEL_OVER_DEPTH
                or not 1 <= heads <= MAX_HEADS
            ):
                raise ValueError("local checkpoint exceeds laptop layer/width/head limits")
            self.tok = AutoTokenizer.from_pretrained(a.checkpoint, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                a.checkpoint, config=config, local_files_only=True, torch_dtype=dtype,
                attn_implementation="sdpa",
            )
        else:
            self.model = make_tiny_model(
                a.seed, a.vocab, a.d_model, a.layers, a.heads, a.kv_heads, a.head_dim, a.max_context
            ).to(dtype=dtype)
        if self.device.type != "cpu":
            self.model.to(self.device)
        t2 = time.perf_counter()
        # one C4 adapter around the already-in-memory model; evaluate() accepts
        # it directly, and adapter.stats gives actual per-call attention
        # instrumentation (host-side list only — no device sync in timed path)
        self.adapter = ModelAdapter(self.model, self.tok, max_rows=a.max_rows)
        t3 = time.perf_counter()
        self.setup_seconds = {"artifact_build": t1 - t0, "model_build": t2 - t1,
                              "adapter_wrap": t3 - t2}
        config = self.model.config
        print(f"[setup] model: layers={config.num_hidden_layers} d_model={config.hidden_size} heads={config.num_attention_heads} "
              f"kv_heads={config.num_key_value_heads} head_dim={config.head_dim} vocab={config.vocab_size} "
              f"max_pos={a.max_context} device={self.device} dtype={a.dtype} "
              f"attn_impl={self.adapter.capabilities.attn_impl} "
              f"gqa={self.adapter.capabilities.gqa} "
              f"max_context_cap={self.adapter.capabilities.max_context}", flush=True)
        print(f"[setup] device={self.device} ok={self.device_ok} error={self.device_error} "
              f"cuda_available={torch.cuda.is_available()} "
              f"mps_available={torch.backends.mps.is_available()} "
              f"CORE_EVAL_LOCAL_KERNELS={os.environ.get('CORE_EVAL_LOCAL_KERNELS', '')!r} "
              f"local_kernel_artifact={self.local_artifact} "
              f"probe_reason={self.local_artifact_reason}", flush=True)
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
        cache_parent = self.workdir / "cache"
        cache_parent.mkdir(parents=True, exist_ok=True)
        cache_run = tempfile.TemporaryDirectory(prefix="run-", dir=cache_parent)
        cache_root = Path(cache_run.name)
        cold, warm, cold_stats, warm_stats = [], [], [], []
        ds = None
        for rep in range(a.repeats):
            cdir = cache_root / f"cold-{rep}"  # fresh empty dir -> guaranteed cold miss
            for samples, stats in ((cold, cold_stats), (warm, warm_stats)):
                load_stats = LoadStats(tokenize_seconds=0.0) if a.profile else LoadStats()
                sync_device(self.device)
                t0 = time.perf_counter()
                ds = D.load_prepared(
                    self.artifact, self.config, tokenizer=self.tok, cache_dir=cdir,
                    backend=self.backend, strict=self.strict_reader, stats=load_stats,
                    max_context=min(a.max_context, int(self.adapter.capabilities.max_context)),
                )
                sync_device(self.device)
                samples.append(time.perf_counter() - t0)
                stats.append(asdict(load_stats))
        cache_run.cleanup()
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
            "phase_measurement": {
                "profiled": a.profile,
                "cold_tokenize_seconds": cold_stats[-1].get("tokenize_seconds"),
                "warm_tokenize_seconds": warm_stats[-1].get("tokenize_seconds"),
                "cold_collation_seconds": None,
                "collation_reason": "load_prepared does not collate; collation/layout belongs to prepared-input evaluation",
                "warm_tokenize_calls": warm_stats[-1]["tokenize_calls"],
            },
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

    def run_arm(self, name: str, ds, *, audit: bool, profile=False):
        a = self.args
        spec = ARM_SPECS[name]
        ctx = min(a.max_context, int(self.adapter.capabilities.max_context))
        common = dict(
            model=self.adapter, tokenizer=self.tok, dataset=ds, device=self.device,
            cap=self.cap_arg, max_rows=a.max_rows, max_context=ctx,
            strategy=spec["strategy"], attention_backend=spec["attention_backend"],
            scoring=spec["scoring"], scoring_backend=spec.get("scoring_backend", "torch"),
            strict=True, audit=audit,
        )
        profile_options = {"profile": True} if profile else {}
        # actual substituted-attention call instrumentation (host-side only)
        attn_before = len(self.adapter.stats.attention_calls)
        if spec["kind"] == "reference":
            res = native_reference(self.adapter, ds, max_rows=a.max_rows,
                                   max_context=ctx, audit=audit, **profile_options)
        elif audit and self.device.type == "cpu" and a.dtype == "bfloat16":
            with observe_geometry(spec["strategy"], self.adapter) as geometry:
                res = evaluate(**common)
            self.reference_geometry[name] = geometry
        else:
            res = evaluate(**common, **profile_options)
        if not audit:
            return res
        calls = self.adapter.stats.attention_calls[attn_before:]
        if spec["attention_backend"] == "torch":
            tile_note = ("torch oracle: dense (T,T) mask per call — that is the executed-tile "
                         "volume of the ORACLE, not of a sparse kernel; sparse-kernel tile counts "
                         "are only measured by the prepared FA4/FA3 arms")
        else:
            tile_note = (f"attention_backend={spec['attention_backend']!r}: actual kernel dispatch "
                         f"counts land in EvalResult.attention_backend_detail (reported below); "
                         f"sparse-kernel tile counts only from the prepared FA4/FA3 arms")
        self.arm_attention[name] = {
            "op_calls": len(calls),  # substituted C5 op invocations (layers x batches)
            "query_tokens_executed": sum(int(c["T"]) for c in calls),
            "tile_note": tile_note,
        }
        return res

    # -- audit pass: run every arm once with audit=True and validate -------- #

    def audit_pass(self, ds):
        a = self.args
        ctx = min(a.max_context, int(self.adapter.capabilities.max_context))
        pad_token_id = D.get_pad_token_id(self.tok)
        results, statuses = {}, {}
        diagnostic_failures = []
        self.reference_geometry = {}
        for name in a.arms:
            spec = ARM_SPECS[name]
            if spec.get("requires_local_kernels") and self.local_artifact is None:
                # fa4 / cuda-scoring arms: only with a BUILT artifact loadable
                # via the official kernels loader (I1-style); else prepared
                statuses[name] = (f"prepared-not-run: no built kernel artifact loadable via "
                                  f"CORE_EVAL_LOCAL_KERNELS ({self.local_artifact_reason}); "
                                  f"explicit command: {spec.get('prepared_command')}")
                print(f"[audit] arm {name}: {statuses[name]}", flush=True)
                continue
            try:
                res = self.run_arm(name, ds, audit=True)
                results[name] = res
                statuses[name] = "ok"
            except NativeGeometryError as e:
                statuses[name] = f"failed: {e}"
                diagnostic_failures.append(f"arm {name}: {e}")
            except (AttentionUnavailable, ScoringUnavailable, UnsupportedModelError) as e:
                statuses[name] = f"unsupported: {type(e).__name__}: {e}"
                print(f"[audit] arm {name}: {statuses[name]}", flush=True)
        shape_matches = {}
        if self.device.type == "cpu" and a.dtype == "bfloat16" and "reference" in results:
            for name, result in results.items():
                if name != "reference":
                    try:
                        shape_matches[name] = shape_matched_native_nll(
                            self.adapter, ds, result, max_rows=a.max_rows, max_context=ctx,
                            pad_token_id=pad_token_id, geometry=self.reference_geometry.get(name))
                    except EvaluatorError as e:
                        diagnostic_failures.append(f"arm {name}: shape-matched native reference failed: {e}")
        self.parity = validate_audit(results, statuses, ds, a, ctx, pad_token_id, shape_matches=shape_matches)
        self.parity["failures"].extend(diagnostic_failures)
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
        for warmup in range(a.warmups):
            for name in ok_arms:
                if a.profile and warmup == 0:
                    cuda_peak = self.device.type == "cuda"
                    sync_device(self.device)
                    if cuda_peak:
                        torch.cuda.reset_peak_memory_stats(self.device)
                    t0 = time.perf_counter()
                    result = (self.run_arm(name, ds, audit=False, profile=True)
                              if self.device.type == "cpu" else self.run_arm(name, ds, audit=False))
                    sync_device(self.device)
                    self.warmup_profiles[name] = {
                        "wall_seconds": time.perf_counter() - t0,
                        "phase_seconds": result.phase_seconds,
                        "peak_memory_bytes": torch.cuda.max_memory_allocated(self.device) if cuda_peak else None,
                        "peak_memory_scope": "absolute PyTorch CUDA allocator peak including live model; excludes external allocations" if cuda_peak else None,
                        "peak_memory_unavailable_reason": None if cuda_peak else "CPU/MPS absolute peak allocator memory is not measured",
                    }
                else:
                    self.run_arm(name, ds, audit=False)
        samples = {name: [] for name in ok_arms}
        counts = {}
        timed_runs = {name: [] for name in ok_arms}
        # repetition-outer / arm-inner interleaving: no cold-first-vs-warm-second bias
        for rep in range(a.repeats):
            for name in ok_arms:
                sync_device(self.device)
                attn_before = len(self.adapter.stats.attention_calls)
                t0 = time.perf_counter()
                res = self.run_arm(name, ds, audit=False)
                sync_device(self.device)
                t1 = time.perf_counter()
                samples[name].append(t1 - t0)
                counts[name] = asdict(res.counts)
                self.timed_results[name] = res
                calls = self.adapter.stats.attention_calls[attn_before:]
                evidence = {}
                for key, detail in (("attention", res.attention_backend_detail),
                                    ("scoring", res.scoring_backend_detail)):
                    detail = detail or {}
                    probe_calls = int(detail.get("warmup_kernel_calls", 0))
                    evidence[key] = {"backend": detail.get("backend"),
                                     "kernel_calls": int(detail.get("kernel_calls", 0)) - probe_calls,
                                     "probe_kernel_calls": probe_calls}
                timed_runs[name].append({
                    "counts": counts[name], "backend_calls": evidence,
                    "seconds": t1 - t0,
                    "attention": {"op_calls": len(calls),
                                  "query_tokens_executed": sum(int(c["T"]) for c in calls)},
                })
        self.timing = {name: _timing_dict(samples[name]) for name in ok_arms}
        self.timed_counts = counts
        self.timed_runs = timed_runs
        for name in ok_arms:
            t = self.timing[name]
            print(f"[time] {name}: median {t['median']:.4f}s min {t['min']:.4f}s "
                  f"individuals {[round(x, 4) for x in t['individuals']]}", flush=True)

    # -- report -------------------------------------------------------------- #

    def report(self, ds):
        arms = {}
        for name in self.args.arms:
            entry = {"params": dict(ARM_SPECS[name]), "status": self.arm_status.get(name)}
            if ARM_SPECS[name].get("prepared_command"):
                entry["prepared_command"] = ARM_SPECS[name]["prepared_command"]
            res = self.audit_results.get(name)
            if res is not None:
                entry["core"] = res.core
                # I1/I2 actual-dispatch evidence: requested+used backend names and
                # kernel execution counts (never faked)
                entry["attention_backend"] = res.attention_backend
                entry["attention_backend_detail"] = res.attention_backend_detail
                entry["scoring_backend"] = res.scoring_backend
                entry["scoring_backend_detail"] = res.scoring_backend_detail
                entry["per_task"] = {task: asdict(value) for task, value in res.per_task.items()}
                entry["counts"] = asdict(res.counts)
                entry["attention"] = self.arm_attention.get(name)
                entry["skipped"] = res.skipped
                entry["cropped"] = res.cropped
                entry["load"] = res.load
            if name in self.timing:
                entry["timing_seconds"] = self.timing[name]
                entry["timed_counts"] = self.timed_counts[name]
                entry["quality"] = {"source": "last timed unaudited run",
                                    **_quality_summary(self.timed_results[name], ds.task_table)}
                runs = [{
                    **run,
                    "work": _work_summary(run["counts"], run["seconds"]),
                    "linear_head_estimate": _dense_head_estimate(
                        self.adapter, run["counts"], run["backend_calls"]["scoring"]["backend"],
                        self.device, ARM_SPECS[name]["kind"] == "reference"),
                } for run in self.timed_runs[name]]
                entry["timed_runs"] = runs
                entry["work"] = {
                    **{key: runs[-1]["work"][key] for key in ("padding_tokens", "shared_prefix_tokens_saved")},
                    "rates_per_second": {
                        key: statistics.median(values) if (values := [run["work"]["rates_per_second"][key]
                            for run in runs if run["work"]["rates_per_second"][key] is not None]) else None
                        for key in runs[0]["work"]["rates_per_second"]},
                    "aggregation": "median of per-run count/seconds rates; token accounting from last timed run",
                }
                profile = self.warmup_profiles.get(name)
                entry["profile"] = {
                    "requested": self.args.profile, "source": "first existing untimed non-audit warmup",
                    "warmup": profile,
                    "phase_unavailable_reason": (None if profile and profile["phase_seconds"] is not None else
                        "not requested, no existing warmup, or CPU phase clocks unavailable on this device"),
                }
                if self.load_report is not None:
                    entry["estimated_cache_plus_evaluation_seconds"] = {
                        kind: _timing_dict([load + run["seconds"] for load, run in
                                           zip(self.load_report[f"{kind}_seconds"]["individuals"], runs)])
                        for kind in ("cold", "warm")}
            arms[name] = entry
        # packed-vs-ordinary accounting on identical inputs (same logical tokens)
        packing = {}
        ord_arms = [n for n in self.args.arms
                    if n in self.timed_counts and ARM_SPECS[n]["kind"] == "ordinary"]
        pack_arms = [n for n in self.args.arms
                     if n in self.timed_counts and ARM_SPECS[n]["kind"] == "packed"]
        for pn in pack_arms:
            pc = self.timed_counts[pn]
            for on in ord_arms:
                oc = self.timed_counts[on]
                packing[f"{pn}_vs_{on}"] = {
                    "unique_tokens_packed": pc["unique_tokens"],
                    "unique_tokens_ordinary": oc["unique_tokens"],
                    "logical_tokens_packed": pc["logical_tokens"],
                    "logical_tokens_ordinary": oc["logical_tokens"],
                    "logical_tokens_equal_same_inputs": pc["logical_tokens"] == oc["logical_tokens"],
                    "token_saving_ratio": (1.0 - pc["unique_tokens"] / oc["unique_tokens"])
                                          if oc["unique_tokens"] else None,
                    "forwards_packed": pc["forwards"], "forwards_ordinary": oc["forwards"],
                    "attention_op_calls_packed": pc["attention_calls"],
                    "attention_op_calls_ordinary": oc["attention_calls"],
                    "head_calls_packed": pc["head_calls"], "head_calls_ordinary": oc["head_calls"],
                    "projected_states_packed": pc["projected_states"],
                    "projected_states_ordinary": oc["projected_states"],
                    "max_width_packed": pc["max_width"], "max_width_ordinary": oc["max_width"],
                    "cropped_rows_packed": pc["cropped_rows"], "cropped_rows_ordinary": oc["cropped_rows"],
                    "questions_skipped_packed": pc["questions_skipped"],
                    "questions_skipped_ordinary": oc["questions_skipped"],
                }
        return {
            "runner": "benchmarks/run.py",
            "task": "B1 incremental experiment arms in the ONE benchmark runner",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git": _git_info(),
            "args": vars(self.args),
            "hardware": {
                "device": self.device.type,
                "device_ok": self.device_ok,
                "device_error": self.device_error,  # original torch error when unavailable
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_device_count": (torch.cuda.device_count() if torch.cuda.is_available() else 0),
                "mps_available": bool(torch.backends.mps.is_available()),
                "local_kernels_env": os.environ.get("CORE_EVAL_LOCAL_KERNELS", ""),
                "local_kernel_artifact": self.local_artifact,
                "local_kernel_artifact_reason": self.local_artifact_reason,
            },
            "limits_enforced": {
                "max_layers": MAX_LAYERS, "max_dmodel_over_depth": MAX_DMODEL_OVER_DEPTH,
                "max_heads": MAX_HEADS, "max_rows_per_forward": MAX_ROWS_PER_FORWARD,
                "max_logical_context": MAX_LOGICAL_CONTEXT,
            },
            "measurement_contract": {
                "matched": "same artifact/fingerprint, config/cap, model seed+weights, device, "
                           "precision (compute dtype from the model), crop policy, answer order",
                "device_sync": "sync_device() at every measurement boundary (cuda/mps synchronize)",
                "setup_vs_warm": "artifact build, model build, adapter wrap, warm cache load and "
                                 "--warmups untimed passes all precede timed runs",
                "timed_scope": "end-to-end arm latency, including per-evaluation backend loading and "
                               "hardware probes; probe calls are counted separately from workload calls",
                "timed_input": "already prepared dataset; excludes raw artifact loading and tokenization",
                "estimated_cache_plus_evaluation_scope": "sum of same-index load and arm repetitions, measured separately; "
                    "excludes setup/warmups and is neither contiguous latency nor trainer pause",
                "profiling": "opt-in CPU perf_counter wall clocks on first existing untimed non-audit warmup; "
                    "no extra forward when warmups=0; native forward includes its full head",
                "interleaving": "repetition-outer / arm-inner matched repeats (no cold-first bias)",
                "report": "median AND individuals per arm and per cold/warm load",
                "actual_counts": "forwards, head_calls, attention op calls + query tokens, rows, "
                                 "unique vs logical tokens, max width, crops/skips (res.counts, "
                                 "native head hooks and adapter.stats); oracle tiles are dense (T,T) per call — sparse "
                                 "kernel tile counts only from the prepared FA4/FA3 arms",
                "no_per_token_sync_timed": "audit=False in timed runs; native reference reduces "
                                            "per-option scalars on the host without token transfers",
                "results_location": "git-ignored .tmp workdir only; nothing checked in",
            },
            "setup_seconds": self.setup_seconds,
            "work_definitions": {
                "rates": "per-run actual counts divided by that run's seconds, then median; no audit counts",
                "expanded_forwarded_tokens": "unique_tokens + shared_prefix_tokens_saved; actual forwarded tokens expanded over branches",
                "scoring_events": "executed continuation scoring events, including work on questions later skipped; "
                    "questions_evaluated is the separate useful-question denominator",
                "padding_tokens": "physical_tokens - unique_tokens; physical is actual B*W including padding",
                "shared_prefix_tokens_saved": "actual logical prefix tokens avoided by sharing, including skipped-row accounting",
                "logical_tokens": "legacy logical row tokens; packed counts omit unscorable rows",
                "scoring_candidate_rows": "distinct candidate vocabulary rows; candidate projections and LSE/argmax "
                    "state counts are separate actual work counters",
            },
            "unavailable_measurements": {
                "compilation_seconds": None,
                "compilation_reason": "not measured separately; first warmup/backend setup may include probes or initialization, not necessarily compilation",
                "trainer_pause_seconds": None, "total_flops": None, "hardware_activity": None,
                "tflops_per_second": None, "mfu": None,
                "reason": "no complete operation model, hardware trace/peak, or surrounding trainer measurement",
            },
            "model": ({"checkpoint": self.args.checkpoint, "dtype": str(next(self.model.parameters()).dtype),
                       "query_heads": self.model.config.num_attention_heads,
                       "key_value_heads": self.model.config.num_key_value_heads,
                       "head_dim": self.model.config.head_dim} if ds is not None else None),
            "artifact": None if ds is None else {
                "path": str(self.artifact), "config": self.config,
                "n_rows": ds.n_rows, "n_questions": len(set(ds.question_ids)),
                "task_table": ds.task_table,
            },
            "load": self.load_report,
            "arms": arms,
            "packing": packing,
            "prepared_arms": PREPARED_ARMS,  # status prepared-not-run, timings None — never faked
            "parity": self.parity,
            "failures": self.failures,
        }

    def run(self):
        a = self.args
        if self.device_ok:
            self.setup()
            ds = self.timed_loads()
            self.audit_pass(ds)
            self.timing_pass(ds)
        else:
            reason = f"device {self.device.type} unavailable on this host: {self.device_error}"
            self.failures.append(reason)
            self.arm_status = dict.fromkeys(a.arms, f"unsupported: {reason}")
            self.parity = {"reference_arm": None, "checks": {}, "per_arm": {}, "failures": [reason]}
            ds = None
        rep = self.report(ds)
        outdir = self.workdir / "results"
        outdir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        out = outdir / f"b1-{self.config}-{self.device.type}-{stamp}.json"
        out.write_text(json.dumps(_jsonable(rep), indent=2, allow_nan=False) + "\n")
        print(f"[done] report written to {out} (git-ignored under .tmp/)", flush=True)
        print("[summary] arm statuses: " + json.dumps(self.arm_status), flush=True)
        print("[summary] parity: " + json.dumps(
            _jsonable({k: v for k, v in self.parity.items() if k != "failures"}), allow_nan=False),
              flush=True)
        if self.failures:
            print("[FAIL] audit failures:", flush=True)
            for f in self.failures:
                print("  - " + f, flush=True)
            return 1
        if len(a.arms) == 1:
            rank_check = self.parity["checks"].get("rank_execution", {}).get(a.arms[0])
            if rank_check is not None and not rank_check["proxy_questions"]:
                print("[SMOKE PASS] evaluator used exact fallback; no eligible proxy comparison", flush=True)
            else:
                print("[SMOKE PASS] requested arm completed its audit checks", flush=True)
        else:
            print("[PASS] requested arms completed audit and cross-arm parity checks", flush=True)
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


def _quality_summary(result, task_table=None):
    """Stock sample scores and optional design-based estimates are distinct."""
    table = {str(row["task"]): row for row in
             (task_table if task_table is not None else result.load.get("task_table", []))}
    selected = result.load.get("selected_counts", {})
    skips = Counter(row["task"] for row in result.skipped)
    stratified = result.stratified
    estimates = stratified.per_task if stratified else {}
    tasks = dict.fromkeys([*table, *result.per_task, *estimates, *skips])
    per_task = {}
    for task in tasks:
        raw, estimate = result.per_task.get(task), estimates.get(task)
        population = (estimate.N_t if estimate else table.get(task, {}).get("N_t", raw.N_t if raw else None))
        population = population if population is not None and population > 0 else None
        n_selected = (estimate.n_selected if estimate else selected.get(task,
                      table.get(task, {}).get("n_selected", raw.n_selected if raw else None)))
        n_evaluated = raw.n_evaluated if raw else 0
        per_task[task] = {
            "N_t": population, "n_selected": n_selected, "n_evaluated": n_evaluated,
            "n_correct": raw.n_correct if raw else 0, "n_skipped": skips[task],
            "a_t": raw.a_t if raw else None, "c_t": raw.c_t if raw else None,
            "selected_fraction_of_population": n_selected / population if population and n_selected is not None else None,
            "evaluated_fraction_of_population": n_evaluated / population if population else None,
            "evaluated_fraction_of_selected": n_evaluated / n_selected if n_selected else None,
        }
        if estimate:
            per_task[task]["stratified_estimate"] = {
                "a_hat_t": estimate.a_hat_t, "c_t": estimate.c_t,
                "covered_stratum_population_fraction": estimate.coverage,
                "complete": estimate.complete, "var_a": estimate.var_a,
                "var_reason": estimate.var_reason,
            }
    evaluated = [raw for raw in result.per_task.values() if raw.n_evaluated > 0]
    weighted_available = bool(evaluated) and all(
        raw.N_t is not None and raw.N_t > 0 for raw in evaluated)
    return {
        "selection": result.selection, "core": result.core,
        "core_alpha1": result.core_at_alpha(1.0) if weighted_available else None,
        "core_alpha1_unavailable_reason": None if weighted_available else "no evaluated tasks or missing positive population sizes",
        "score_scope": "stock sample accuracy and centered CORE over evaluated tasks; alpha1 weights use full populations",
        "per_task": per_task,
        "stratified_estimate": ({
            "core_alpha0": stratified.c_at_alpha(0.0),
            "core_alpha1": stratified.c_at_alpha(1.0) if weighted_available else None,
            "alpha": stratified.alpha, "estimable": stratified.estimable, "se": stratified.se,
            "interval95": stratified.interval95,
        } if stratified else None),
        "uncertainty_scope": ("design-based stratified sampling uncertainty" if stratified else
                              "stock protocol: no sampling uncertainty estimated"),
    }


def _work_summary(counts, seconds):
    """Rates use this run's measured wall time and actual executed work."""
    valid_time = seconds is not None and math.isfinite(seconds) and seconds > 0
    physical, unique = counts.get("physical_tokens"), counts.get("unique_tokens")
    work = {key: counts.get(key) for key in (
        "questions_evaluated", "scoring_events", "physical_tokens", "logical_tokens", "unique_tokens",
        "forwards", "head_calls", "projected_states", "scoring_lse", "scoring_candidate_rows",
        "scoring_candidate_projections", "scoring_argmax", "shared_prefix_tokens_saved",
    )}
    work["executed_continuation_tokens"] = counts.get("scoring_events")
    saved = counts.get("shared_prefix_tokens_saved")
    work["expanded_forwarded_tokens"] = unique + saved if unique is not None and saved is not None else None
    return {
        "padding_tokens": physical - unique if physical is not None and unique is not None else None,
        "shared_prefix_tokens_saved": saved,
        "rates_per_second": {key: value / seconds if valid_time and value is not None else None
                             for key, value in work.items()},
    }


def _dense_head_estimate(adapter, counts, scoring_backend, device, reference):
    """Conventional multiply-add estimate for a proven dense linear head only."""
    head = getattr(adapter.model, "lm_head", None)
    available = (device.type == "cpu" and type(head) is torch.nn.Linear
                 and scoring_backend == "torch" and counts["scoring_candidate_projections"] == 0)
    rows = (head.weight.shape[0] if reference else adapter.vocab_size) if available else None
    available = available and 0 < rows <= head.weight.shape[0]
    return {
        "flops": 2 * counts["projected_states"] * head.weight.shape[1] * rows if available else None,
        "hidden_dim": head.weight.shape[1] if available else None,
        "vocab_rows": rows if available else None,
        "scope": "partial dense linear multiply-adds only; excludes trunk, input casts, bias, softcap and reductions",
        "unavailable_reason": None if available else "requires CPU native/Torch dense linear work with no candidate projections",
    }


def _jsonable(o):
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, (int, float, str, bool)) or o is None:
        return o
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return str(o)


def _max_drift(left, right, qid, maximum, maximum_qid):
    for x, y in zip(left, right):
        drift = abs(x - y)
        if maximum_qid is None or drift > maximum:
            maximum, maximum_qid = drift, qid
    return maximum, maximum_qid


def validate_audit(results, statuses, ds, args, ctx, pad_token_id, *, shape_matches=None):
    """Validate actual token IDs, logical positions, score spans, ID
    completeness/uniqueness, and cross-arm parity vs the reference arm."""
    shape_matches = shape_matches or {}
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
    malformed_arms = set()
    for name, res in results.items():
        recs = res.audit or []
        audits[name] = {a.question_id: a for a in recs}
        # -- ID audit: missing/duplicate question IDs FAIL ------------------- #
        ids = [a.question_id for a in recs]
        dup = sorted(q for q, count in Counter(ids).items() if count > 1)
        if dup:
            failures.append(f"arm {name}: duplicate question IDs in audit: {dup[:5]}")
        evaluated = set(ids)
        skipped = {s["question_id"] for s in res.skipped}
        if not evaluated:
            failures.append(f"arm {name}: no evaluated questions")
        elif not math.isfinite(res.core) or any(
            not math.isfinite(task.c_t) for task in res.per_task.values() if task.n_evaluated
        ):
            failures.append(f"arm {name}: nonfinite aggregate CORE")
        unexpected = sorted((evaluated | skipped) - set(qids))
        overlap = sorted(evaluated & skipped)
        if unexpected or overlap:
            failures.append(f"arm {name}: unexpected IDs {unexpected[:5]} or evaluated/skipped overlap {overlap[:5]}")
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
            expected_rows = rows_by_q.get(qid, [])
            expected = [(r.option, tuple(r.token_ids), (r.score_start, r.score_end))
                        for r in expected_rows]
            lengths = (len(rec.option_ids), len(rec.token_ids), len(rec.score_spans), len(rec.batch_rows))
            if any(length != len(expected) for length in lengths):
                bad_tok += 1
                malformed_arms.add(name)
                continue
            actual = [(option, tuple(tokens), tuple(span)) for option, tokens, span
                      in zip(rec.option_ids, rec.token_ids, rec.score_spans)]
            if actual != expected:
                bad_tok += 1
            if expected_rows and (rec.task, rec.kind, rec.gold) != (
                expected_rows[0].task, expected_rows[0].kind, expected_rows[0].gold
            ):
                bad_span += 1
            expected_events = sum(end - start for _, _, (start, end) in expected)
            if rec.score_kind == "ranking_proxy":
                expected_events = 0
            elif rec.score_kind != "nll":
                failures.append(f"arm {name}: unknown score kind {rec.score_kind!r} for {qid}")
            if (len(rec.event_nlls) != expected_events
                or len(rec.option_scores) != len(expected)
                or not all(math.isfinite(x) for x in rec.event_nlls + rec.option_scores)):
                failures.append(f"arm {name}: invalid score lengths or nonfinite values for {qid}")
        if bad_tok:
            failures.append(f"arm {name}: ordered option/token/span identity mismatch vs prepared rows on {bad_tok} questions")
        if bad_span:
            failures.append(f"arm {name}: task/kind/gold mismatch vs prepared rows on {bad_span} questions")
        checks.setdefault("token_span_audit", {})[name] = {
            "questions_token_mismatch": bad_tok, "questions_span_mismatch": bad_span}
        if res.scoring == "rank":
            n_proxy = sum(rec.score_kind == "ranking_proxy" for rec in recs)
            measured = res.counts.scoring_candidate_rows > 0
            if bool(n_proxy) != measured:
                failures.append(f"arm {name}: proxy execution labels disagree with measured candidate rows")
            checks.setdefault("rank_execution", {})[name] = {
                "proxy_questions": n_proxy,
                "status": ("proxy_executed" if n_proxy and measured else
                           "inconsistent_proxy_evidence" if n_proxy or measured else
                           "no_eligible_proxy_comparison"),
                "n_lse": res.counts.scoring_lse,
                "candidate_rows": res.counts.scoring_candidate_rows,
            }
            if not n_proxy and len(args.arms) > 1:
                failures.append(f"arm {name}: no eligible proxy comparison; rank comparison incomplete")

    # -- logical positions + planned layout bounds (optimized arms) -------- #
    for name, res in results.items():
        if name in malformed_arms:
            continue
        spec = ARM_SPECS[name]
        if spec["kind"] == "packed":
            # re-plan with the SAME limits evaluate() used and audit the actual
            # packed layout: bounds, branch-local positions, segments, score map
            batches = plan_packed(rows, max_rows=args.max_rows, max_context=ctx, max_width=ctx)
            pos_bad = bound_bad = trace_bad = sm_bad = 0
            widths, prefixes = [], []
            for b in batches:
                assert isinstance(b, PackedBatch)
                widths.append(b.physical_width)
                prefixes.append(b.prefix_len)
                if b.n_rows > args.max_rows or b.physical_width > ctx or b.logical_context > ctx:
                    bound_bad += 1
                for s, e, pl in b.segments.tolist():
                    # branch-local logical positions reset after the shared prefix
                    if b.positions[s:e].tolist() != list(range(pl, pl + (e - s))):
                        pos_bad += 1
                    # sharing branches must start at/after the shared prefix (no leak)
                    if pl > 0 and s < b.prefix_len:
                        pos_bad += 1
                for r, m in enumerate(b.row_meta):
                    s, e, pl = (int(x) for x in b.segments[m.segment])
                    row_toks = (b.input_ids[:pl].tolist() + b.input_ids[s:e].tolist()) \
                        if pl > 0 else b.input_ids[s:e].tolist()
                    span_js = []
                    for p, t in b.score_map[r].tolist():
                        j = int(b.positions[t])  # row-local logical index of the target
                        span_js.append(j)
                        # predictor of token j is j-1, packed; target token matches the row
                        if int(b.positions[p]) != j - 1 or int(b.input_ids[t]) != row_toks[j]:
                            sm_bad += 1
                    if sorted(span_js) != list(range(m.score_start, m.score_end)):
                        sm_bad += 1  # score map covers exactly the declared span
            for qid, rec in audits[name].items():
                for k, (bi, r) in enumerate(rec.batch_rows):
                    b = batches[bi]
                    m = b.row_meta[r]
                    if m.option != rec.option_ids[k]:
                        trace_bad += 1
                    s, e, pl = (int(x) for x in b.segments[m.segment])
                    toks = (b.input_ids[:pl].tolist() + b.input_ids[s:e].tolist()) \
                        if pl > 0 else b.input_ids[s:e].tolist()
                    if toks != rec.token_ids[k]:
                        trace_bad += 1
                    if tuple(rec.score_spans[k]) != (m.score_start, m.score_end):
                        trace_bad += 1
            if pos_bad or bound_bad or trace_bad or sm_bad:
                failures.append(
                    f"arm {name}: packed layout validation failed (positions_bad={pos_bad}, "
                    f"bound_violations={bound_bad}, trace_mismatches={trace_bad}, "
                    f"score_map_bad={sm_bad})")
            checks.setdefault("packed_layout_audit", {})[name] = {
                "batches": len(batches), "physical_widths": widths, "prefix_lens": prefixes,
                "positions_bad": pos_bad, "bound_violations": bound_bad,
                "trace_mismatches": trace_bad, "score_map_bad": sm_bad,
            }
            continue
        if spec["kind"] != "ordinary":
            continue
        batches = plan_ordinary(rows, max_rows=args.max_rows, max_context=ctx, pad_token_id=pad_token_id)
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
                if b.row_meta[r].option != rec.option_ids[k]:
                    trace_bad += 1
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
    baseline = "reference" if "reference" in results else next(
        (name for name, result in results.items() if result.scoring == "exact"),
        next(iter(results), None),
    )
    parity = {"reference_arm": baseline, "checks": checks, "per_arm": {}, "failures": failures}
    if baseline is None:
        failures.append("no supported arm ran; nothing to compare")
        return parity
    if len(args.arms) > 1 and len(results) != len(args.arms):
        failures.append("comparison incomplete: every requested arm must run")
    base = audits[baseline]
    if not base:
        return parity
    for name, res in results.items():
        if name == baseline:
            continue
        other = audits[name]
        if set(other) != set(base):
            failures.append(f"parity {baseline} vs {name}: different question ID sets")
            continue
        base_skipped = {(entry["question_id"], entry["task"]) for entry in results[baseline].skipped}
        other_skipped = {(entry["question_id"], entry["task"]) for entry in res.skipped}
        skipped_equal = base_skipped == other_skipped
        if not skipped_equal:
            failures.append(f"parity {baseline} vs {name}: skipped question IDs/tasks differ")
        if (baseline == "reference" and getattr(args, "device", None) == "cpu"
                and getattr(args, "dtype", None) == "bfloat16" and name not in shape_matches):
            failures.append(f"arm {name}: required shape-matched native comparison unavailable")
            continue
        if name in shape_matches and set(shape_matches[name]) != set(other):
            failures.append(f"arm {name}: shape-matched native question ID set differs")
            continue
        n = winners_ok = lm_total = lm_match = 0
        max_token_nll = max_option_nll = 0.0
        max_token_qid = max_option_qid = None
        canonical_token_drift = canonical_option_drift = 0.0
        canonical_token_qid = canonical_option_qid = None
        native_shape_token_drift = native_shape_option_drift = 0.0
        native_shape_token_qid = native_shape_option_qid = None
        nll_questions = proxy_questions = 0
        max_margin_drift = 0.0
        near_ties, flips = [], []
        for qid in base:
            a, b = base[qid], other[qid]
            n += 1
            if a.winner == b.winner and a.correct == b.correct:
                winners_ok += 1
            if a.kind == "lm":
                lm_total += 1
                if a.greedy_tokens == b.greedy_tokens:
                    lm_match += 1
            if (a.task, a.kind, a.gold, a.option_ids, a.token_ids, a.score_spans) != (
                b.task, b.kind, b.gold, b.option_ids, b.token_ids, b.score_spans
            ):
                failures.append(f"parity {baseline} vs {name}: ordered input mismatch for {qid}")
            if len(a.option_scores) != len(b.option_scores):
                failures.append(f"parity {baseline} vs {name}: score length mismatch for {qid}")
                continue
            if "ranking_proxy" in (a.score_kind, b.score_kind):
                exact, proxy = (a, b) if a.score_kind == "nll" else (b, a)
                comparison = compare_results(
                    ScoringResult(kind="nll", question_ids=(qid,),
                                  option_scores=[torch.tensor(exact.option_scores, dtype=torch.float64)],
                                  winners=torch.tensor([exact.winner]), audit=ScoringAudit()),
                    ScoringResult(kind="ranking_proxy", question_ids=(qid,),
                                  option_scores=[torch.tensor(proxy.option_scores, dtype=torch.float64)],
                                  winners=torch.tensor([proxy.winner]), audit=ScoringAudit()),
                )
                proxy_questions += comparison.n_questions
                max_margin_drift = max(max_margin_drift, comparison.max_gap_drift)
                near_ties.extend(comparison.near_ties)
                flips.extend(comparison.flips)
            else:
                nll_questions += 1
                if len(a.event_nlls) != len(b.event_nlls):
                    failures.append(f"parity {baseline} vs {name}: event NLL length mismatch for {qid}")
                    continue
                if name in shape_matches:
                    canonical_token_drift, canonical_token_qid = _max_drift(
                        a.event_nlls, b.event_nlls, qid, canonical_token_drift, canonical_token_qid)
                    canonical_option_drift, canonical_option_qid = _max_drift(
                        a.option_scores, b.option_scores, qid, canonical_option_drift, canonical_option_qid)
                token_target, option_target = a.event_nlls, a.option_scores
                if name in shape_matches:
                    matched = shape_matches[name].get(qid)
                    if (matched is None or matched["option_ids"] != b.option_ids
                        or matched["token_ids"] != b.token_ids
                        or matched["score_spans"] != [tuple(span) for span in b.score_spans]
                        or matched["positions"] != [list(range(len(tokens))) for tokens in b.token_ids]
                        or len(matched["events"]) != len(b.event_nlls)
                        or len(matched["scores"]) != len(b.option_scores)
                        or not all(math.isfinite(x) for x in matched["events"] + matched["scores"])):
                        failures.append(f"arm {name}: shape-matched native identity/length mismatch for {qid}")
                        continue
                    token_target, option_target = matched["events"], matched["scores"]
                    native_shape_token_drift, native_shape_token_qid = _max_drift(
                        a.event_nlls, token_target, qid, native_shape_token_drift, native_shape_token_qid)
                    native_shape_option_drift, native_shape_option_qid = _max_drift(
                        a.option_scores, option_target, qid, native_shape_option_drift, native_shape_option_qid)
                max_token_nll, max_token_qid = _max_drift(
                    token_target, b.event_nlls, qid, max_token_nll, max_token_qid)
                max_option_nll, max_option_qid = _max_drift(
                    option_target, b.option_scores, qid, max_option_nll, max_option_qid)
        agreement = winners_ok / n if n else float("nan")
        lm_agreement = lm_match / lm_total if lm_total else float("nan")
        core_drift = abs(results[baseline].core - res.core)
        if set(results[baseline].per_task) != set(res.per_task):
            failures.append(f"parity {baseline} vs {name}: different task sets")
        task_counts_equal = {
            t: (results[baseline].per_task[t].n_evaluated, results[baseline].per_task[t].n_correct)
            == (res.per_task[t].n_evaluated, res.per_task[t].n_correct)
            for t in results[baseline].per_task if t in res.per_task
        }
        # per-task centered CORE drift (per-task c_t, not only the mean)
        task_core_drift = max(
            (abs(results[baseline].per_task[t].c_t - res.per_task[t].c_t)
             for t in results[baseline].per_task
             if t in res.per_task and results[baseline].per_task[t].n_evaluated > 0
             and res.per_task[t].n_evaluated > 0),
            default=0.0,
        )
        # actual execution counts of this arm vs the baseline (unique vs
        # ordinary tokens, forwards, head/attention calls, crops/skips)
        bc, cc = results[baseline].counts, res.counts
        counts_cmp = {
            f: {"this": getattr(cc, f), "baseline": getattr(bc, f)}
            for f in ("batches", "forwards", "head_calls", "attention_calls",
                      "projected_states", "rows", "unique_tokens", "logical_tokens",
                      "max_width", "cropped_rows", "questions_skipped", "questions_evaluated")
        }
        # Native reference can omit skipped questions that share an executed
        # batch with scored rows in the evaluator. Keep actual counts visible.
        logical_equal = bc.logical_tokens == cc.logical_tokens
        skipped_execution_difference = (skipped_equal and bool(base_skipped) and
            (ARM_SPECS[baseline]["kind"] == "reference" or ARM_SPECS[name]["kind"] == "reference"))
        if not logical_equal and not skipped_execution_difference:
            failures.append(
                f"parity {baseline} vs {name}: logical token counts differ on identical inputs "
                f"({bc.logical_tokens} vs {cc.logical_tokens})")
        if agreement < WINNER_AGREEMENT_FAIL:
            failures.append(f"parity {baseline} vs {name}: winner agreement {agreement} < 1.0")
        if lm_total and lm_agreement < 1.0:
            failures.append(f"parity {baseline} vs {name}: LM decision agreement {lm_agreement} < 1.0")
        if core_drift > CORE_DRIFT_FAIL:
            failures.append(f"parity {baseline} vs {name}: CORE drift {core_drift} > {CORE_DRIFT_FAIL}")
        if task_core_drift > CORE_DRIFT_FAIL:
            failures.append(
                f"parity {baseline} vs {name}: per-task CORE drift {task_core_drift} > {CORE_DRIFT_FAIL}")
        if max_token_nll > NLL_DRIFT_FAIL:
            failures.append(
                f"parity {baseline} vs {name}: token NLL drift {max_token_nll} > {NLL_DRIFT_FAIL} ({max_token_qid})")
        if max_option_nll > NLL_DRIFT_FAIL:
            failures.append(
                f"parity {baseline} vs {name}: option NLL drift {max_option_nll} > {NLL_DRIFT_FAIL} ({max_option_qid})")
        if max_margin_drift > NLL_DRIFT_FAIL:
            failures.append(f"parity {baseline} vs {name}: proxy margin drift {max_margin_drift} > {NLL_DRIFT_FAIL}")
        if not all(task_counts_equal.values()):
            failures.append(f"parity {baseline} vs {name}: per-task counts differ")
        parity["per_arm"][name] = {
            "winner_agreement": agreement, "lm_decision_agreement": lm_agreement,
            "max_token_nll_drift": max_token_nll, "max_token_nll_drift_question_id": max_token_qid,
            "max_option_nll_drift": max_option_nll, "max_option_nll_drift_question_id": max_option_qid,
            "nll_reference": "shape-matched-native" if name in shape_matches else baseline,
            "shape_matched_max_token_nll_drift": max_token_nll if name in shape_matches else None,
            "shape_matched_max_token_nll_drift_question_id": max_token_qid if name in shape_matches else None,
            "shape_matched_max_option_nll_drift": max_option_nll if name in shape_matches else None,
            "shape_matched_max_option_nll_drift_question_id": max_option_qid if name in shape_matches else None,
            "canonical_max_token_nll_drift": canonical_token_drift if name in shape_matches else None,
            "canonical_max_token_nll_drift_question_id": canonical_token_qid,
            "canonical_max_option_nll_drift": canonical_option_drift if name in shape_matches else None,
            "canonical_max_option_nll_drift_question_id": canonical_option_qid,
            "native_shape_max_token_nll_drift": native_shape_token_drift if name in shape_matches else None,
            "native_shape_max_token_nll_drift_question_id": native_shape_token_qid,
            "native_shape_max_option_nll_drift": native_shape_option_drift if name in shape_matches else None,
            "native_shape_max_option_nll_drift_question_id": native_shape_option_qid,
            "core_drift": core_drift,
            "nll_questions_compared": nll_questions, "proxy_questions_compared": proxy_questions,
            "proxy_max_margin_drift": max_margin_drift, "proxy_near_ties": near_ties, "proxy_flips": flips,
            "per_task_core_drift": task_core_drift,
            "per_task_counts_equal": all(task_counts_equal.values()) if task_counts_equal else False,
            "logical_tokens_equal": logical_equal,
            "skipped_question_ids_and_tasks_equal": skipped_equal,
            "skipped_execution_difference": skipped_execution_difference and not logical_equal,
            "counts_vs_baseline": counts_cmp,
        }
    return parity


# --------------------------------------------------------------------------- #
# R3 — sampling-estimator comparison (TODO §12 R3; opt-in, --experiment r3)   #
# --------------------------------------------------------------------------- #

R3_TOPICS = ("capital", "animal", "color", "math", "fruit", "music")


def write_r3_bundle(root: Path, rows_per_task: int) -> Path:
    """Write a tiny synthetic stock-format bundle for R3 (no download).

    Bigger than the B1 bundle and topical, so the embedding strata are
    meaningful: question texts cycle through a small topic vocabulary.  All
    characters map inside the tiny char tokenizer's vocab (ord < 124).
    """
    root = Path(root)
    (root / "eval_data" / "r3cat").mkdir(parents=True, exist_ok=True)
    n = int(rows_per_task)
    core_yaml = (
        "icl_tasks:\n"
        "-\n"
        "  label: r3_mc\n"
        "  dataset_uri: r3cat/mc.jsonl\n"
        "  num_fewshot: [2]\n"
        "  icl_task_type: multiple_choice\n"
        "  continuation_delimiter: \"\\\\nAnswer: \"\n"
        "-\n"
        "  label: r3_schema\n"
        "  dataset_uri: r3cat/schema.jsonl\n"
        "  num_fewshot: [0]\n"
        "  icl_task_type: schema\n"
        "-\n"
        "  label: r3_lm\n"
        "  dataset_uri: r3cat/lm.jsonl\n"
        "  num_fewshot: [1]\n"
        "  icl_task_type: language_modeling\n"
    )
    (root / "core.yaml").write_text(core_yaml, encoding="utf-8")
    meta_csv = (
        "Eval Task,Task Category,Task Type,#shots,#datapoints,Random baseline,Centered Metric?,Description\n"
        f'r3_mc,r3cat,multiple choice,2,{n},25,,"r3 tiny mc fixture"\n'
        f'r3_schema,r3cat,schema,0,{n},50,,"r3 tiny schema fixture"\n'
        f'r3_lm,r3cat,language modeling,1,{n},0,,"r3 tiny lm fixture"\n'
    )
    (root / "eval_meta_data.csv").write_text(meta_csv, encoding="utf-8")
    mc, schema, lm = [], [], []
    for i in range(n):
        topic = R3_TOPICS[i % len(R3_TOPICS)]
        choices = [f"{topic} opt{j} q{i}" for j in range(4)]
        mc.append({"query": f"{topic} question q{i}?", "choices": choices, "gold": i % 4})
        schema.append({"context_options": [f"{topic} ctxA q{i}", f"{topic} ctxB q{i}"],
                       "continuation": f"{topic} end q{i}", "gold": i % 2})
        lm.append({"context": f"{topic} line q{i}", "continuation": f"next q{i}"})
    for name, rows in (("mc", mc), ("schema", schema), ("lm", lm)):
        with open(root / "eval_data" / "r3cat" / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return root


def build_r3_artifact(workdir: Path, rows_per_task: int, configs=("full", "cap16")) -> Path:
    """Build the tiny staged artifact with the REAL merged D1 builder (configs
    ``full`` — frozen full-population prompts used by both sampling arms — and
    ``cap16`` — the stock cap-dependent few-shot protocol, reported separately)."""
    from dataset import build as B

    bundle_dir = workdir / "r3_bundle"
    write_r3_bundle(bundle_dir, rows_per_task)  # deterministic rewrite (idempotent)
    out = workdir / "r3_artifact"
    bundle = B.load_bundle(bundle_dir)
    try:
        manifests = B.build_all(bundle, out, list(configs))
    finally:
        bundle.close()
    for cfg, man in manifests.items():
        print(f"[r3 setup] staged tiny artifact config={cfg} num_rows={man['num_rows']} "
              f"fingerprint={str(man['fingerprint'])[:16]}...", flush=True)
    return out


def _hash_bow(text: str, dim: int):
    """Deterministic hashed bag-of-words (sha256, process-independent) over the
    raw question/context text: char 3-grams + whole words."""
    import numpy as np

    v = np.zeros(dim, dtype=np.float64)
    for tok in text.split():
        grams = [tok[i:i + 3] for i in range(len(tok) - 2)] if len(tok) >= 3 else [tok]
        for gram in grams:
            h = int.from_bytes(hashlib.sha256(gram.encode("utf-8")).digest()[:8], "big")
            v[h % dim] += 1.0
        h = int.from_bytes(hashlib.sha256(("w:" + tok).encode("utf-8")).digest()[:8], "big")
        v[h % dim] += 1.0
    return v


def build_r3_embeddings(artifact: Path, out_npz: Path, dim: int) -> dict:
    """Supplied embedding matrix (R1 ``matrix:<path.npz>``) over the full
    config's question IDs and verified raw question/context text."""
    import numpy as np

    from dataset import rank as R

    manifest, tasks = R.load_population(artifact, "full")
    qids, rows = [], []
    for _t, entries in tasks.items():
        for qid, prompt in entries:
            qids.append(qid)
            rows.append(_hash_bow(prompt or "", dim))
    mat = np.asarray(rows, dtype=np.float32)
    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, question_ids=np.array(qids), embeddings=mat)
    return {
        "path": str(out_npz),
        "kind": "supplied_matrix",
        "dim": int(dim),
        "n_question_ids": len(qids),
        "sha256": hashlib.sha256(out_npz.read_bytes()).hexdigest(),
        "rank_text_sha256": manifest["rank_text"]["sha256"],
        "preprocessing": ("sha256-hashed bag-of-words (char 3-grams + words) over verified "
                          "raw MC queries, LM contexts and sorted unlabeled schema contexts; R1 L2-normalizes"),
    }


def _r3_audit_check(res, ds, expected_qids, label):
    """Audit one R3 evaluate() result: evaluated question IDs == expected
    selection, no duplicates, audit token IDs/spans == prepared rows, and no
    silent skips/crops (the fixed-n sampling design requires none)."""
    fails = []
    recs = res.audit or []
    ids = [a.question_id for a in recs]
    if len(ids) != len(set(ids)):
        fails.append(f"{label}: duplicate question IDs in audit")
    if set(ids) != set(expected_qids):
        fails.append(
            f"{label}: evaluated IDs != expected selection "
            f"(missing {sorted(set(expected_qids) - set(ids))[:3]}, "
            f"extra {sorted(set(ids) - set(expected_qids))[:3]})"
        )
    rows_by_q: dict[str, list] = {}
    for r in ds.rows():
        rows_by_q.setdefault(r.question_id, []).append(r)
    bad_tok = bad_span = 0
    for a in recs:
        exp = sorted(tuple(r.token_ids) for r in rows_by_q.get(a.question_id, []))
        got = sorted(tuple(t) for t in a.token_ids)
        if got != exp:
            bad_tok += 1
        exp_spans = sorted((r.score_start, r.score_end) for r in rows_by_q.get(a.question_id, []))
        if sorted(tuple(s) for s in a.score_spans) != exp_spans:
            bad_span += 1
    if bad_tok:
        fails.append(f"{label}: token-ID mismatch vs prepared rows on {bad_tok} questions")
    if bad_span:
        fails.append(f"{label}: score-span mismatch vs prepared rows on {bad_span} questions")
    if res.skipped:
        fails.append(f"{label}: unexpected skipped questions (breaks fixed-n design): {res.skipped[:2]}")
    if res.cropped:
        fails.append(f"{label}: unexpected cropped rows: {res.cropped[:2]}")
    if res.counts.questions_evaluated != len(set(ids)):
        fails.append(f"{label}: questions_evaluated {res.counts.questions_evaluated} != audit {len(set(ids))}")
    return fails


def _r3_eval(adapter, tok, ds, device, args, ctx, *, ranks_path=None, cap_arg=None,
             stratified_cap=None, audit=False):
    return evaluate(
        model=adapter, tokenizer=tok, dataset=ds, device=device, cap=cap_arg,
        max_rows=args.max_rows, max_context=ctx, strategy="ordinary",
        attention_backend="native", scoring="exact", strict=True, audit=audit,
        ranks=str(ranks_path) if ranks_path is not None else None,
        stratified_cap=stratified_cap, alpha=0.0 if ranks_path is not None else None,
    )


def _r3_stock_summary(result, seconds):
    return {
        "core": result.core, "core_alpha1": result.core_at_alpha(1.0),
        "per_task": {task: {key: getattr(value, key) for key in
                      ("a_t", "c_t", "b_t", "N_t", "n_evaluated", "n_correct")}
                     for task, value in result.per_task.items()},
        "counts": asdict(result.counts), "seconds": seconds,
        "quality": _quality_summary(result), "work": _work_summary(asdict(result.counts), seconds),
    }


def _r3_cell_record(res, arm, cap, seed, name, seconds):
    st = res.stratified
    per_task = {}
    for t, r in (st.per_task if st else res.per_task).items():
        entry = {
            "c_t": r.c_t, "N_t": r.N_t,
            "n_selected": r.n_selected, "n_evaluated": r.n_evaluated,
        }
        if st is not None:
            entry.update({
                "a_hat_t": r.a_hat_t, "raw_a_t": r.raw_a_t, "b_t": r.b_t,
                "var_a": r.var_a, "var_reason": r.var_reason,
                "coverage": r.coverage, "complete": r.complete,
                "missing_strata": r.missing_strata, "uncovered_strata": r.uncovered_strata,
                "n_correct": r.n_correct, "n_skipped": r.n_skipped,
                "strata": [{"stratum": s.stratum, "N_th": s.N_th, "n_selected": s.n_selected,
                            "n_evaluated": s.n_evaluated, "n_correct": s.n_correct,
                            "a_hat_th": s.a_hat_th} for s in r.strata],
            })
        else:
            entry.update({"a_t": r.a_t, "b_t": r.b_t, "n_correct": r.n_correct})
        per_task[t] = entry
    return {
        "arm": arm, "cap": cap, "seed": seed, "ranks": name, "seconds": seconds,
        "selection": res.selection,
        "rank_content_sha256": st.rank_content_sha256 if st else None,
        "estimate_core_alpha0": st.c_alpha if st else res.core,
        "estimate_core_alpha1": st.c_at_alpha(1.0) if st else res.core_at_alpha(1.0),
        "stock_core_of_sample": res.core,
        "stock_core_alpha1_of_sample": res.core_at_alpha(1.0),
        "se": st.se if st else None,
        "interval95": list(st.interval95) if (st and st.interval95 is not None) else None,
        "estimable": st.estimable if st else False,
        "n_selected": st.n_selected if st else res.counts.questions_evaluated,
        "n_population": st.n_population if st else None,
        "per_task": per_task,
        "counts": asdict(res.counts),
        "quality": _quality_summary(res), "work": _work_summary(asdict(res.counts), seconds),
        "warnings": res.warnings,
    }


def _r3_point_reasons(cell, expected_tasks):
    """Explain why a seed lacks a complete point estimate, independently of SE."""
    reasons = []
    if set(cell["per_task"]) != set(expected_tasks):
        reasons.append("task population mismatch")
    for task, result in cell["per_task"].items():
        if not result.get("complete", False) or result.get("missing_strata") or result.get("uncovered_strata"):
            reasons.append(f"{task}: incomplete stratum coverage")
        if result.get("n_skipped", 0) or result["n_evaluated"] != result["n_selected"]:
            reasons.append(f"{task}: selected questions skipped")
        if not math.isfinite(result["c_t"]):
            reasons.append(f"{task}: nonfinite point estimate")
    if cell["counts"]["questions_skipped"]:
        reasons.append("selected questions skipped")
    if not all(math.isfinite(cell[key]) for key in ("estimate_core_alpha0", "estimate_core_alpha1")):
        reasons.append("nonfinite aggregate point estimate")
    return reasons


def _r3_cell_stats(cells, truth, runtime_cells=None):
    """Aggregate one (arm, cap) across matched complete SEEDS (``cells`` holds ONE cell per seed
    — the timing repeats are not independent samples and must not enter
    bias/variance/coverage; ``runtime_cells`` holds all repeats and is used for
    runtime/work stats only): bias/variance/RMSE of the alpha=0 CORE estimate
    vs the full-population truth, alpha=1 error, mean reported SE, 95%
    interval coverage when independently eligible, per-task bias/RMSE and interval
    coverage. Runtime and actual work use every measured cell, including excluded seeds."""
    n = len(cells)
    runtime_cells = runtime_cells if runtime_cells is not None else cells
    errs = [c["estimate_core_alpha0"] - truth["core"] for c in cells]
    bias = sum(errs) / n if n else float("nan")
    var = (sum((e - bias) ** 2 for e in errs) / (n - 1)) if n > 1 else float("nan")
    rmse = math.sqrt(sum(e * e for e in errs) / n) if n else float("nan")
    errs1 = [c["estimate_core_alpha1"] - truth["core_alpha1"] for c in cells]
    bias1 = sum(errs1) / n if n else float("nan")
    rmse1 = math.sqrt(sum(e * e for e in errs1) / n) if n else float("nan")
    est = [c for c in cells if c["estimable"] and c["interval95"] is not None
           and c["se"] is not None and math.isfinite(c["se"])
           and all(math.isfinite(bound) for bound in c["interval95"])
           and ((c["se"] > 0 and c["interval95"][0] < c["interval95"][1])
                or c["n_selected"] == c["n_population"])]
    mean_se = (sum(c["se"] for c in est) / len(est)) if est else float("nan")
    # containment with a small numerical tolerance: a census cell (se == 0)
    # recomputes the truth through a different float path (stratum-weighted
    # sums), so exact containment would fail on a 1-ulp difference
    _tol = 1e-9
    coverage = (
        sum(1 for c in est
            if c["interval95"][0] - _tol <= truth["core"] <= c["interval95"][1] + _tol) / len(est)
        if est else None
    )
    secs = sorted(c["seconds"] for c in runtime_cells)
    per_task = {}
    for t, tt in truth["per_task"].items():
        te = [c["per_task"][t]["c_t"] - tt["c_t"] for c in cells if t in c["per_task"]]
        tb = sum(te) / len(te) if te else float("nan")
        tr = math.sqrt(sum(e * e for e in te) / len(te)) if te else float("nan")
        iv = []
        for c in cells:
            pt = c["per_task"].get(t)
            if pt and pt.get("complete") and math.isfinite(pt.get("var_a", float("nan"))) \
                    and pt.get("n_evaluated", 0) > 0 and pt.get("b_t", 0.0) != 1.0 \
                    and (pt["var_a"] > 0 or pt["n_evaluated"] == pt["N_t"]):
                half = 1.959963984540054 * math.sqrt(pt["var_a"]) / (1.0 - pt["b_t"])
                iv.append(pt["c_t"] - half - 1e-9 <= tt["c_t"] <= pt["c_t"] + half + 1e-9)
        per_task[t] = {
            "bias_c_t": tb, "rmse_c_t": tr, "n_seeds": len(te),
            "interval_coverage": (sum(iv) / len(iv)) if iv else None,
            "n_intervals": len(iv),
        }
    counts = {}
    for k in ("forwards", "rows", "questions_evaluated", "logical_tokens", "unique_tokens",
              "batches", "head_calls", "max_width", "cropped_rows", "questions_skipped"):
        vals = sorted(c["counts"][k] for c in runtime_cells)
        counts[k] = {"median": statistics.median(vals) if vals else float("nan"),
                     "min": vals[0] if vals else None, "max": vals[-1] if vals else None}
    return {
        "n_seeds": n,
        "matched_seeds": [c["seed"] for c in cells],
        "n_runtime_cells": len(runtime_cells),
        "core_alpha0": {"bias": bias, "variance": var, "rmse": rmse,
                        "mean_reported_se": mean_se, "coverage95": coverage,
                        "n_estimable": len(est)},
        "core_alpha1": {"bias": bias1, "rmse": rmse1},
        "per_task": per_task,
        "runtime_seconds": {"median": statistics.median(secs) if secs else float("nan"),
                            "min": secs[0] if secs else None, "max": secs[-1] if secs else None,
                            "individuals": secs},
        "counts": counts,
        "n_selected_set": sorted({c["n_selected"] for c in runtime_cells}),
    }


def _git_info():
    try:
        return {
            "branch": subprocess.run(["git", "-C", str(REPO), "branch", "--show-current"],
                                     capture_output=True, text=True, timeout=10).stdout.strip(),
            "head": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   capture_output=True, text=True, timeout=10).stdout.strip(),
        }
    except Exception:
        return {}


def run_r3(args) -> int:
    """R3 driver: stage tiny D1 artifact + rank sidecars, run the full-
    population truth, the stock cap16 protocol (separately), and the
    (arm x cap x seed) sampling-estimator grid through the public evaluator."""
    from dataset import rank as R

    device = torch.device(args.device)
    available, device_error = device_availability(device)
    if not available:
        print(f"[r3 FAIL] requested device unavailable: {device_error}", flush=True)
        return 1
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in str(args.r3_seeds).split(",") if str(x).strip() != ""]
    caps = [int(x) for x in str(args.r3_caps).split(",") if str(x).strip() != ""]
    if not seeds or not caps or min(caps) < 1:
        print("[r3 FAIL] need non-empty --r3-seeds and --r3-caps >= 1", flush=True)
        return 1
    failures: list[str] = []
    tok = TinyTokenizer(vocab=args.vocab)

    print(f"[r3] staging tiny D1 bundle/artifact under {workdir} "
          f"(rows_per_task={args.r3_rows_per_task}, configs full+cap16)...", flush=True)
    artifact = build_r3_artifact(workdir, args.r3_rows_per_task)
    emb = build_r3_embeddings(artifact, workdir / "r3_embeddings.npz", args.r3_embed_dim)
    print(f"[r3] supplied embeddings: {emb['n_question_ids']} ids dim={emb['dim']} "
          f"sha256={emb['sha256'][:16]}... (verified raw question/context text)", flush=True)

    ds_full = D.load_prepared(artifact, "full", tokenizer=tok, max_context=args.max_context,
                              cache_dir=workdir / "cache-full", backend="python")
    ds_cap16 = D.load_prepared(artifact, "cap16", tokenizer=tok, max_context=args.max_context,
                               cache_dir=workdir / "cache-cap16", backend="python")
    print(f"[r3] prepared: full n_rows={ds_full.n_rows} questions={len(set(ds_full.question_ids))} "
          f"fingerprint={ds_full.manifest_fingerprint[:16]}...; "
          f"cap16 n_rows={ds_cap16.n_rows}", flush=True)

    model = make_tiny_model(args.seed, args.vocab, args.d_model, args.layers, args.heads,
                            args.kv_heads, args.head_dim, args.max_context).to(dtype=getattr(torch, args.dtype))
    if device.type != "cpu":
        model.to(device)
    model_dtype = str(next(model.parameters()).dtype)
    adapter = ModelAdapter(model, tok, max_rows=args.max_rows)
    ctx = min(args.max_context, int(adapter.capabilities.max_context))
    print(f"[r3] model: layers={args.layers} d_model={args.d_model} heads={args.heads} "
          f"kv_heads={args.kv_heads} head_dim={args.head_dim} vocab={args.vocab} device={device} "
          f"ctx={ctx} dtype={model_dtype}", flush=True)

    # -- R1 rank sidecars per (arm, seed); validate + nesting-check each ---- #
    sidecars: dict[tuple[str, int], dict] = {}
    selections = {}
    for s in seeds:
        for arm, ms, mss in (("random", 1, 1),
                             ("stratified", args.r3_max_strata, args.r3_min_stratum_size)):
            name = f"{arm}-s{s}"
            meta = R.generate_ranks(artifact, config="full",
                                    embeddings=f"matrix:{emb['path']}", name=name, seed=s,
                                    max_strata=ms, min_stratum_size=mss)
            path = artifact / "ranks" / f"{name}.json"
            rep = R.validate_rank_set(path, artifact, config="full")
            rows, _m = R.load_rank_sidecar(path)
            sels = {c: R.selection_for_cap(rows, c) for c in caps}
            if s == seeds[0]:
                selections[arm] = sels
            nesting_ok = all(
                all(set(sels[c1][t]) <= set(sels[c2][t]) for t in sels[c1])
                for c1 in caps for c2 in caps if c2 > c1
            )
            if not rep["ok"]:
                failures.append(f"sidecar {name}: R1 validation failed: {rep['checks']}")
            if not nesting_ok:
                failures.append(f"sidecar {name}: nested selection broken across caps {caps}")
            sidecars[(arm, s)] = {
                "name": name, "path": str(path), "arm": arm, "seed": s,
                "validate_ok": rep["ok"], "nesting_ok": nesting_ok,
                "content_sha256": meta["content_sha256"],
                "H_t": {t["task"]: t["H_t"] for t in meta["clustering"]["tasks"]},
                "strata_N": {t["task"]: [x["N"] for x in t["strata"]]
                             for t in meta["clustering"]["tasks"]},
                "embedding_source": f"matrix:{emb['path']}",
                "max_strata": ms, "min_stratum_size": mss,
            }
    print(f"[r3] generated+validated {len(sidecars)} rank sidecars "
          f"(random H_t=1; stratified H_t={sidecars[('stratified', seeds[0])]['H_t']})", flush=True)

    # -- truth: full population, stock protocol, frozen full prompts -------- #
    sync_device(device)
    t0 = time.perf_counter()
    truth_res = _r3_eval(adapter, tok, ds_full, device, args, ctx, audit=True)
    sync_device(device)
    truth_seconds = time.perf_counter() - t0
    if truth_res.selection != "stock" or truth_res.stratified is not None:
        failures.append("truth run is not the stock protocol")
    all_qids = sorted(set(ds_full.question_ids))
    failures.extend(_r3_audit_check(truth_res, ds_full, all_qids, "truth(full)"))
    truth = {
        **_r3_stock_summary(truth_res, truth_seconds),
        "protocol": "stock full population (config full, cap=None, frozen full-population prompts)",
    }
    print(f"[r3] TRUTH full population: CORE={truth['core']:.6f} CORE_alpha1={truth['core_alpha1']:.6f} "
          f"questions={truth_res.counts.questions_evaluated} secs={truth_seconds:.3f} "
          f"per_task={ {t: round(v['c_t'], 4) for t, v in truth['per_task'].items()} }", flush=True)

    # -- stock cap16 protocol (cap-dependent few-shot) — reported SEPARATELY #
    sync_device(device)
    t0 = time.perf_counter()
    stock16 = _r3_eval(adapter, tok, ds_cap16, device, args, ctx, cap_arg=16, audit=True)
    sync_device(device)
    stock16_seconds = time.perf_counter() - t0
    cap16_qids = sorted(set(ds_cap16.question_ids))
    failures.extend(_r3_audit_check(stock16, ds_cap16, cap16_qids, "stock-cap16"))
    stock16_rep = {
        **_r3_stock_summary(stock16, stock16_seconds),
        "error_vs_truth_core": stock16.core - truth["core"],
        "note": ("STOCK cap16 protocol: cap applied at render BEFORE few-shot draws, so "
                 "prompts/demos differ from the full config by construction — reported "
                 "separately, NOT part of the fair full-prompt estimator comparison; its "
                 "error vs truth is confounded by the prompt change"),
    }
    print(f"[r3] STOCK cap16 protocol (separate): CORE={stock16_rep['core']:.6f} "
          f"(error vs truth {stock16_rep['error_vs_truth_core']:+.6f}, confounded by "
          f"cap-dependent demos) secs={stock16_seconds:.3f}", flush=True)

    # -- audit pass over the grid (first seed per arm, every cap) ----------- #
    audit_cells = []
    for arm in ("random", "stratified"):
        s0 = seeds[0]
        for cap in caps:
            sc = sidecars[(arm, s0)]
            expected = sorted(q for ids in selections[arm][cap].values() for q in ids)
            res = _r3_eval(adapter, tok, ds_full, device, args, ctx,
                           ranks_path=sc["path"], stratified_cap=cap, audit=True)
            label = f"audit {arm} cap={cap} seed={s0}"
            if res.selection != "stratified" or res.stratified is None:
                failures.append(f"{label}: selection is not 'stratified'")
            elif res.stratified.rank_content_sha256 != sc["content_sha256"]:
                failures.append(f"{label}: rank content hash mismatch vs sidecar")
            failures.extend(_r3_audit_check(res, ds_full, expected, label))
            audit_cells.append({"arm": arm, "cap": cap, "seed": s0, "ranks": sc["name"],
                                "expected_n": len(expected),
                                "evaluated_n": res.counts.questions_evaluated,
                                "n_selected": res.stratified.n_selected if res.stratified else None})
    print(f"[r3] audit pass done over {len(audit_cells)} cells (first seed per arm)", flush=True)

    # -- timed grid: arms x caps x seeds, warmups separated from repeats ---- #
    grid, measured, first = [], {}, {}
    for arm in ("random", "stratified"):
        for cap in caps:
            for s in seeds:
                sc = sidecars[(arm, s)]
                for rep in range(args.r3_warmups + args.r3_repeats):
                    sync_device(device)
                    t0 = time.perf_counter()
                    res = _r3_eval(adapter, tok, ds_full, device, args, ctx,
                                   ranks_path=sc["path"], stratified_cap=cap, audit=False)
                    sync_device(device)
                    dt = time.perf_counter() - t0
                    if rep < args.r3_warmups:
                        continue  # untimed warmup (setup/JIT separation)
                    cell = _r3_cell_record(res, arm, cap, s, sc["name"], dt)
                    grid.append(cell)
                    measured.setdefault((arm, cap), []).append(cell)
                    first.setdefault((arm, cap), {}).setdefault(s, cell)
            print(f"[r3] grid done arm={arm} cap={cap} "
                  f"(last estimate core0={grid[-1]['estimate_core_alpha0']:.6f})", flush=True)

    # -- aggregate stats per (arm, cap) -------------------------------------- #
    stats, matched = {}, {}
    for cap in caps:
        reasons = {seed: {arm: _r3_point_reasons(first[(arm, cap)][seed], truth["per_task"])
                          for arm in ("random", "stratified")} for seed in seeds}
        eligible = [seed for seed, reason in reasons.items() if not any(reason.values())]
        for arm in ("random", "stratified"):
            stats[f"{arm}@cap{cap}"] = _r3_cell_stats(
                [first[(arm, cap)][seed] for seed in eligible], truth,
                runtime_cells=measured[(arm, cap)])
        per_arm = {arm: stats[f"{arm}@cap{cap}"]["n_selected_set"]
                   for arm in ("random", "stratified")}
        matched[f"cap{cap}"] = {
            "per_arm_n_selected": per_arm,
            "equal_across_arms": per_arm["random"] == per_arm["stratified"],
            "matched_point_estimate_seeds": eligible,
            "excluded_point_estimate_seeds": {seed: reason for seed, reason in reasons.items()
                                               if any(reason.values())},
        }
        if per_arm["random"] != per_arm["stratified"]:
            failures.append(f"cap {cap}: n_selected differs across arms {per_arm} (matched caps broken)")

    # -- print summary table -------------------------------------------------- #
    print("\n[r3] ===== sampling-estimator comparison (error vs full-population truth) =====",
          flush=True)
    print(f"[r3] truth CORE(alpha0)={truth['core']:.6f}  CORE(alpha1)={truth['core_alpha1']:.6f}  "
          f"seeds={seeds} caps={caps}", flush=True)
    for key in sorted(stats):
        s = stats[key]
        c0 = s["core_alpha0"]
        cov = "n/a" if c0["coverage95"] is None else f"{c0['coverage95']:.2f}"
        print(f"[r3] {key:18s} bias={c0['bias']:+.6f} var={c0['variance']:.3e} rmse={c0['rmse']:.6f} "
              f"meanSE={c0['mean_reported_se']:.6f} cov95={cov} ({c0['n_estimable']}/{s['n_seeds']} est) "
              f"rmse_a1={s['core_alpha1']['rmse']:.6f} t_med={s['runtime_seconds']['median']:.4f}s "
              f"n_sel={s['n_selected_set']} fwd_med={s['counts']['forwards']['median']}", flush=True)
        for t, pt in s["per_task"].items():
            tcov = "n/a" if pt["interval_coverage"] is None else f"{pt['interval_coverage']:.2f}"
            print(f"[r3]   task {t:10s} bias_c={pt['bias_c_t']:+.6f} rmse_c={pt['rmse_c_t']:.6f} "
                  f"task_cov95={tcov} ({pt['n_intervals']}/{pt['n_seeds']})", flush=True)

    report = {
        "runner": "benchmarks/run.py --experiment r3",
        "task": "R3 (TODO section 12): ordinary seeded random sampling vs nested "
                "embedding-stratified sampling (R2 rank sidecars), matched per-task "
                "caps, multiple seeds, same frozen full-population prompts",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": _git_info(),
        "args": vars(args),
        "model": {"dtype": model_dtype, "query_heads": args.heads, "key_value_heads": args.kv_heads,
                  "head_dim": args.head_dim},
        "limits_enforced": {
            "max_layers": MAX_LAYERS, "max_dmodel_over_depth": MAX_DMODEL_OVER_DEPTH,
            "max_heads": MAX_HEADS, "max_rows_per_forward": MAX_ROWS_PER_FORWARD,
            "max_logical_context": MAX_LOGICAL_CONTEXT,
        },
        "design": {
            "fair_comparison": ("both arms select from the SAME prepared 'full' config "
                                "(frozen full-population prompts) through the SAME R2 path "
                                "evaluate(ranks=..., stratified_cap=n); only the rank "
                                "ordering differs"),
            "random_arm": ("R1 sidecar with H_t=1 stratum per task: ranks are a pure seeded "
                           "permutation, so cap n selects a uniform random n-subset without "
                           "replacement; the R2 estimator reduces to the SRSWOR sample mean "
                           "with finite-population variance"),
            "stratified_arm": ("R1 nested ranks from k-means strata over supplied hashed-BoW "
                               "embeddings of verified raw question/context text, with rank-text and matrix digests"),
            "stock_protocol": ("cap16 artifact evaluated separately; its prompts are "
                               "cap-dependent by construction and are NOT part of the fair "
                               "comparison"),
            "no_adaptive_allocation": True,
            "metrics": ("matched seeds with complete point estimates in both arms: error vs full-population "
                        "truth, bias/variance/RMSE of the alpha=0 "
                        "CORE estimate (alpha=1 also recorded), mean reported SE, 95% "
                        "interval coverage when estimable, per-task bias/RMSE + coverage, "
                        "runtime and execution counts from all measured cells"),
        },
        "artifact": {"path": str(artifact),
                     "full_fingerprint": ds_full.manifest_fingerprint,
                     "full_content_sha256": ds_full.manifest_content_sha256,
                     "full_n_rows": ds_full.n_rows,
                     "full_n_questions": len(all_qids),
                     "cap16_n_rows": ds_cap16.n_rows,
                     "task_table": ds_full.task_table},
        "embeddings": emb,
        "sidecars": sorted(sidecars.values(), key=lambda d: (d["arm"], d["seed"])),
        "truth_full_population": truth,
        "stock_cap16_protocol": stock16_rep,
        "audit_cells": audit_cells,
        "grid": grid,
        "stats": stats,
        "matched_caps": matched,
        "failures": failures,
    }
    outdir = workdir / "results"
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = outdir / f"r3-{device.type}-{stamp}.json"
    out.write_text(json.dumps(_jsonable(report), indent=2, allow_nan=False) + "\n")
    print(f"[r3 done] report written to {out} (git-ignored under .tmp/)", flush=True)
    if failures:
        print("[r3 FAIL] failures:", flush=True)
        for f in failures:
            print("  - " + f, flush=True)
        return 1
    print("[r3 PASS] sidecars validated+nested, audit ID/token/span checks passed, "
          "no skips/crops, matched per-task caps across arms", flush=True)
    return 0


# --------------------------------------------------------------------------- #
# CLI                                                                           #
# --------------------------------------------------------------------------- #


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="benchmarks/run.py",
        description="ONE benchmark runner: B1 incremental experiment arms (default) or the "
                    "R3 sampling-estimator comparison (--experiment r3); tiny CPU smoke by "
                    "default; results stay under the git-ignored .tmp workdir.",
    )
    p.add_argument("--experiment", default="b1", choices=["b1", "r3"],
                   help="b1 = incremental experiment arms (default, unchanged); "
                        "r3 = sampling-estimator comparison (TODO section 12 R3)")
    p.add_argument("--workdir", default=None,
                   help="disposable workdir (git-ignored .tmp) for bundle/artifact/cache/results; "
                        "default .tmp/codex/<experiment>/run1")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"],
                   help="cpu default; mps only where available and serialized; cuda only on an "
                        "authorized GPU host (TODO §13 Q-H100) — plumbed to evaluate(device=...); "
                        "without CUDA the run fails cleanly with the original torch error and "
                        "every arm recorded unsupported (never faked)")
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    p.add_argument("--artifact", help="local staged dataset artifact directory (b1)")
    p.add_argument("--checkpoint", help="local HF model and tokenizer directory (b1)")
    p.add_argument("--config", default="cap16", choices=sorted(CONFIG_CAPS), help="staged artifact config (b1)")
    p.add_argument("--max-rows", type=int, default=MAX_ROWS_PER_FORWARD, help="row budget per forward")
    p.add_argument("--max-context", type=int, default=MAX_LOGICAL_CONTEXT, help="token/logical-context budget")
    p.add_argument("--repeats", type=int, default=3, help="matched warm repetitions per arm/load (b1)")
    p.add_argument("--warmups", type=int, default=1, help="untimed warmup passes per arm (setup/JIT separation) (b1)")
    p.add_argument("--profile", action="store_true",
                   help="profile first existing non-audit warmup (CPU phases/CUDA allocator peak) plus load tokenization (b1 only; no extra forwards)")
    p.add_argument("--arms", default="reference,ordinary,torch-oracle,packed",
                   help="comma-separated subset of: " + ",".join(ARM_SPECS) + " (b1)")
    p.add_argument("--reader", default="auto", choices=["auto", "python", "rust"],
                   help="prepared-reader backend; auto records the actual backend, rust is strict (b1)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--vocab", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--head-dim", type=int, default=16)
    # R3-only options (TODO section 12 R3)
    p.add_argument("--r3-seeds", default="0,1,2,3,4,5,6,7",
                   help="comma-separated independent sampling seeds (r3)")
    p.add_argument("--r3-caps", default="8,16,24,48",
                   help="comma-separated matched per-task caps (r3); cap >= N_t is the census sanity cell")
    p.add_argument("--r3-repeats", type=int, default=3, help="timed repetitions per grid cell (r3)")
    p.add_argument("--r3-warmups", type=int, default=1, help="untimed warmup per grid cell (r3)")
    p.add_argument("--r3-rows-per-task", type=int, default=48, help="tiny bundle rows per task (r3)")
    p.add_argument("--r3-max-strata", type=int, default=8, help="R1 max_strata for the stratified arm (r3)")
    p.add_argument("--r3-min-stratum-size", type=int, default=12,
                   help="R1 min_stratum_size for the stratified arm (r3): H_t = min(max_strata, N_t//min_stratum_size)")
    p.add_argument("--r3-embed-dim", type=int, default=48, help="supplied hashed-BoW embedding dim (r3)")
    args = p.parse_args(argv)
    if args.profile and args.experiment != "b1":
        p.error("--profile is B1-only; R3 cell timings and rates remain unprofiled")

    if args.workdir is None:
        args.workdir = str(REPO / ".tmp" / "codex" / args.experiment / "run1")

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
    # NOTE: --device cuda is intentionally NOT rejected here: it is plumbed to
    # evaluate(device=...); on a GPU-less host the Runner records every arm
    # "unsupported" with the original torch error (device_availability probe)
    # and exits cleanly with a written report — never faked.
    if args.vocab < 128:
        p.error("--vocab must be >= 128 (tiny char tokenizer ids start at 36, specials 0..3)")
    if args.experiment == "b1":
        args.arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        if any(arm in args.arms for arm in ("packed-fa4-mask", "packed-fa4-sparse")) and args.dtype == "float32":
            p.error("FA4 comparisons require --dtype bfloat16 or --dtype float16 for every arm")
        for path in (args.artifact, args.checkpoint):
            if path and not Path(path).is_dir():
                p.error(f"local input directory does not exist: {path}")
        if (args.device == "cpu" and args.dtype == "bfloat16" and len(args.arms) > 1
                and "reference" not in args.arms):
            p.error("multi-arm CPU BF16 qualification requires the canonical reference arm")
        unknown = [a for a in args.arms if a not in ARM_SPECS]
        if unknown:
            p.error(f"unknown arms {unknown}; choose from {sorted(ARM_SPECS)}")
    else:  # r3
        if args.r3_repeats < 1 or args.r3_warmups < 0:
            p.error("--r3-repeats >= 1 and --r3-warmups >= 0 required")
        if args.r3_rows_per_task < 4:
            p.error("--r3-rows-per-task must be >= 4")
        if not 1 <= args.r3_max_strata or not 1 <= args.r3_min_stratum_size:
            p.error("--r3-max-strata/--r3-min-stratum-size must be >= 1")
        if not 1 <= args.r3_embed_dim:
            p.error("--r3-embed-dim must be >= 1")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.experiment == "r3":
        return run_r3(args)
    return Runner(args).run()


if __name__ == "__main__":
    sys.exit(main())
