# core-eval

Fast, numerically faithful evaluation of the [CORE benchmark](https://arxiv.org/abs/2406.11794)
for a model that is already in memory, during LLM pretraining. First consumer: GPT-Lab's
trainer evaluation hook.

The package is small and independently installable: it needs only `torch`, `jinja2` and
`pyyaml` (verified on Python 3.12 / PyTorch 2.11 — GPT-Lab's environment — without GPT-Lab,
Eval-Lab, or transformers installed). It evaluates a live model object through a thin
adapter (`GPTLabAdapter` for GPT-Lab's `DenseTransformer`, `HFAdapter` for HuggingFace
causal LMs such as SmolLM2), runs locally on Apple MPS, and has a guarded optimized
inference path for Hopper GPUs (FA3 varlen / FA4 varlen).

## Compatibility target

Pinned reference: GPT-Lab `src/gpt_lab/evaluate/core.py` at commit
`3a2b132a442c0896edd6c2f976c3ca43e885bf5c` (itself adapted from nanochat's
`core_eval.py`, MIT Andrej Karpathy), cross-checked against Eval-Lab
`src/eval_lab/tasks/core.py` at `0bce1fd882ba0df121f6710d37dca93f51675471`,
GPT-Lab PR #61 (`b4ec6bd6…`), PR #62 (`69f2d1d9…`), PR #63 (`9267733b…`), and TRL PR #7328.

Recorded evaluation configuration:

| Item | Value |
|---|---|
| Task bundle | `eval_bundle.zip` from `https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip`, sha256 `90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200` (22 `icl_tasks` in `core.yaml`, random baselines in `eval_meta_data.csv`) |
| Workload slice | `max_per_task=16` → the 352-question slice (16 × 22 tasks) used in PRs #61/#62; cap-500 and full CORE use the same code path |
| Few-shot selection | `random.Random(1234 + idx).sample(all indices except idx, num_fewshot)`; task data shuffled with `random.Random(1337)` **before** the cap slice — the cap changes the few-shot pool, so a cap-500 run cannot be reproduced by slicing a fully prepared dataset |
| Tokenizer | bundle tokenizer for GPT-Lab models; `HuggingFaceTB/SmolLM2-360M` @ `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` with BOS prepended manually (`add_special_tokens=False`) for HF models |
| Checkpoints | native GPT-Lab `DenseTransformer` checkpoint (benchmark: seeded `gptlab-tiny`, 6 layers, d_model 384, vocab 49152, BF16, max_context 2048, SDPA) and `SmolLM2-360M` @ `f8027fd0…` BF16, SDPA, `max_seq_len=2048` |
| Context length / cropping | `model.max_seq_len` (2048); over-length rows keep the **last** `max_seq_len` tokens and spans shift down (stock order) |
| Dtype | BF16 weights, float32 loss (stock upcasts logits before the loss) |

Stock order of rendering (jinja2 templates, byte-identical), tokenization, and cropping is
preserved in `core_eval/data.py`. All three scoring modes follow the reference:

- **multiple choice**: lowest mean NLL over the option's scored continuation wins; exact
  ties go to the **first** option (`mean_losses.index(min(mean_losses))` semantics).
- **schema**: the common suffix is scored under each candidate context, same tie rule.
- **language modeling**: every teacher-forced target token in the span must match its
  argmax prediction.

Per-task scores are aggregated exactly like stock: accuracy, centered result
`(acc - 0.01*random)/(1 - 0.01*random)`, `core/accuracy`, `core/core`.

## Install

```bash
pip install .            # or: uv pip install .
```

Python ≥ 3.12. No GPT-Lab / Eval-Lab / transformers dependency (transformers is only used
by the benchmark runners and the optional `HFAdapter`).

## Usage

```python
from core_eval import CoreEvaluator, HFAdapter, HFTokenizerAdapter

adapter = HFAdapter(hf_model, max_seq_len=2048)   # adapters for other model
tok = HFTokenizerAdapter(hf_tokenizer)            # families live in benchmarks/ (e.g. gptlab_glue.GPTLabAdapter)

ev = CoreEvaluator(data_dir="path/with/eval_bundle", strategy="single_token",
                   cache_dir="path/to/prepared-cache")
results = ev.evaluate(adapter, tok, device, max_per_task=16)   # stock-shaped dict
# results["core/core"], results["core/accuracy"], results["all_core_results"], ...
```

`evaluate` runs under `torch.inference_mode()` with `eval()` semantics and restores the
model's previous training state afterwards. Strategies (`core_eval/evaluator.py`):

| strategy | what it does |
|---|---|
| `reference` | stock: one forward per question, options batched, full `(B,T,V)` projection |
| `batched` | multiple questions per forward under a token budget (`max_questions` / `token_budget` / `padded_width`), question/choice identity preserved |
| `selected` | `batched` + project only the predictor positions through the model's native `lm_head` (vocab trim, softcap, float32 loss and tie handling stay in the model's own code) |
| `single_token` | PR #62's shortcut batched across questions: eligible questions (shared cropped prompt, one scored token per option) forward ONE prompt row and project ONE head row per question (last REAL prompt position); per-option NLLs come from one shared logsumexp over that row |
| `packed` | shared-prefix packed layout (`core_eval.hopper`) scored through the adapter's attention-override capability with the requested backend |

All non-reference strategies take `score_mode` (`native` | `candidate_exact` |
`candidate_rank`) and `score_backend` (`auto` | `torch` | `cuda`): `native` projects
the selected rows through the model's own head; the `candidate_*` modes skip the
full-vocab projection entirely via the adapter's `hidden_at` capability (the head
input is swapped for an empty tensor) and use `core_eval.scoring` — candidate-target
logits only (ranking proxy, NOT an NLL), or exact NLL with ONE shared full-vocab
LSE per row (streamed on torch; the actual fused CUDA NLL kernel on `cuda`, one
launch with the LSE streamed in-kernel). Trimmed vocab, bias, softcap and the
float32 loss upcast are preserved in every mode; unsupported heads/dtypes are
rejected. Per-question details report token NLLs, decisions and winners.

Prepared token IDs, offsets, score spans and labels are cached per
`(bundle, dataset, task meta, cap, tokenizer, max_seq_len, prepare-version)` fingerprint
(`core_eval.data.PreparedCache`). The cache is checked FIRST — its key is computed
from manifest metadata / memoized hashes without reading raw JSONL or rendered
rows — and raw data is loaded only on a miss; cold preparation and warm loading are
timed separately (`core/prep_cold_s`, `core/prep_warm_s`). The tokenizer
fingerprint is derived from the vocab + special tokens when possible and an
`unknown` fingerprint is rejected when caching. Cache writes are atomic
(unique temp + `os.replace`), so concurrent creation in multiple processes is safe.

## Layout

```
Three independent workflows:

- `src/core_eval/`  — the evaluation package (runtime only; install via pyproject.toml):
    ├── __init__.py     # public API
    ├── data.py         # bundle download/verify, stock-order render/tokenize/crop, fingerprinted cache
    ├── dataset.py      # runtime loading of the versioned dataset (manifest, CETX blobs, Rust loader, integrity)
    ├── model.py        # HFAdapter / HFTokenizerAdapter, inference-mode context
    ├── strategies.py   # reference, multi-question batching, selected-position head, single-token
    ├── evaluator.py    # CoreEvaluator entry point (stock-shaped results)
    ├── hopper.py       # shared-prefix layout + attention backends (torch oracle, fa3_varlen, fa4_varlen)
    ├── scoring.py      # output-scoring: PyTorch reference + optional forward-only CUDA kernel
    ├── rust_loader.py  # guarded loader for the optional Rust loader (CEPB prepared cache + CETX blobs)
    └── kernel_loader.py # guarded loader for the optional precompiled Hopper kernel (pinned revision)
- `kernels/`        — independent HF Kernels projects, built once per target on GPU hosts
                    (never during evaluation or package install):
    └── output_scoring/ # HF Kernels project (kernel-builder): output_scoring_cuda/ + torch-ext/ + build.toml + flake.nix
- `dataset/`        — standalone renderer for the tokenizer-independent CORE preprocessing
                      (cap16/cap500/full), run once per dataset revision; published to HF
                      Datasets only when redistribution rights are established.

benchmarks/         # runnable benchmark entry points (stock + experimental comparators)
tests/              # dependency-free unit tests (python -m pytest tests/)
results/            # measured JSON reports + README with the numbers
```

## Benchmarks

Run from the repo root with a Python 3.12 + torch 2.11 environment. All commands take
`--data-dir` (default `.tmp/codex/data`; the bundle is downloaded and sha256-verified
automatically), `--device` (default: MPS if available), `--model`, `--cap`, and `--out`.

Local smoke tests (this laptop, 16 GB RAM, MPS) use the default tiny model `hf-nano`
(<1M params, 4 layers, built on the fly — no downloads) and short contexts. Each arm in
its own process (the MPS driver OOMs on many distinct tensor shapes per process), with a
fixed padded width to bound shapes:

```bash
PY=/path/to/python   # e.g. GPT-Lab's .venv/bin/python on the author's machine
bash benchmarks/build_dataloader.sh $PY          # optional Rust prepared-cache loader
$PY benchmarks/step1_workload.py --model hf-nano --device mps --cap 16            # -> .tmp/codex/benchmarks/m2/
$PY benchmarks/step1_dataset.py  --device cpu --tasks 4                            # HF dataset: build, parity, warm loads, redistribution
$PY benchmarks/step2_dataloading.py --model hf-nano --device mps --cap 16 --clamp-crop   # Rust vs Python, sync vs overlap
$PY benchmarks/step2_dataloading_audit.py --model hf-nano --device mps --cap 16 --clamp-crop  # overlap attribution (cold vs warm, components)
$PY benchmarks/step2_batching.py --model hf-nano --device mps --cap 16 --clamp-crop --padded-width 258
$PY benchmarks/step3_head.py     --model hf-nano --device mps --cap 16 --clamp-crop --padded-width 258
$PY benchmarks/step3_scoring_kernel.py --model hf-nano --device mps --cap 16 --clamp-crop  # output-scoring arms (--backend auto|torch|cuda)
$PY benchmarks/step4_hopper.py   --model hf-nano --device mps --cap 16 --clamp-crop --budget 1032  # incl. batched suffix scoring
$PY benchmarks/step4_strict.py   --model hf-nano --device mps --cap 16 --clamp-crop --tasks 3  # strict dispatch through the public evaluator
$PY benchmarks/step5_verify.py   --model hf-nano --device mps --cap 16 --clamp-crop
$PY benchmarks/parity_stock.py   --model hf-nano --device mps --cap 16 --clamp-crop --skip-full
# Hopper only (needs nvcc + CUDA torch): build the forward-only output-scoring kernel
kernel-builder build && kernel-builder upload   # in kernels/output_scoring/ (GPU host, once per target); then step3 --backend cuda
# no --out: local runs write to .tmp/codex/benchmarks/m2/ (never committed); on Hopper
# (CUDA device) the default is results/ for committed verified summaries
```

`--clamp-crop` is a **local-test-only** deviation: stock asserts the score span survives
cropping (true at the reference 2048 context); `clamp_crop` clamps span indices into the
cropped row instead, and the changed spans are recorded. GPU runs use the real 2048
context, where the stock asserts hold and no clamping happens. GPU benchmark machines
additionally use `--model gptlab-tiny|gptlab-nano|smollm2` (native GPT-Lab checkpoints /
SmolLM2-360M) at full context; `benchmarks/gptlab_packed.py` wires the packed layout into
a native GPT-Lab model there.

See `results/README.md` for the measured numbers on Apple M2 Pro (MPS) and the list of
Hopper measurements still pending.

## Hopper qualification commands (run on the H100 machine; NOT executed here)

Real 2048 context, no `--clamp-crop`, CUDA device. `cap16` = the 352-question slice,
`cap500` / `full` (`--cap -1`) use the same code path; the versioned dataset configs
`cap16`/`cap500`/`full` are built by step1_dataset and must match `--cap` when
`--dataset-dir` is used.

```bash
PY=/path/to/benchmark-venv/bin/python   # python 3.12 + torch 2.11.0+cu128 + flash-attn
cd /path/to/gpt-core-eval
# 0) versioned dataset (cap16/cap500/full) + integrity verification
$PY benchmarks/step1_dataset.py --device cuda --configs cap16,cap500,full
# 1) workload + data path (Rust loader after `bash benchmarks/build_dataloader.sh`)
$PY benchmarks/step1_workload.py --model smollm2 --device cuda --cap 16
$PY benchmarks/step2_dataloading.py --model smollm2 --device cuda --cap 16
$PY benchmarks/step2_dataloading_audit.py --model smollm2 --device cuda --cap 16
# 2) batching arms
$PY benchmarks/step2_batching.py --model gptlab-tiny --device cuda --cap 16
$PY benchmarks/step2_batching.py --model smollm2 --device cuda --cap 16
# 3) output scoring: build the forward-only CUDA kernel first, then all modes
kernel-builder build+upload in kernels/output_scoring/ (one-time GPU-side)
$PY benchmarks/step3_head.py --model gptlab-tiny --device cuda --cap 16
$PY benchmarks/step3_head.py --model smollm2 --device cuda --cap 16
$PY benchmarks/step3_scoring_kernel.py --model smollm2 --device cuda --cap 16 --backend cuda
# 4) packed shared-prefix on the REQUESTED backends + strict dispatch through the
#    public evaluator (paged FA3 is not a src/ backend: the pinned artifact's ABI
#    is the 6-arg square paged d=64 kernel; PR #63 per-question paged wiring is
#    benchmark-side, Hopper-only)
$PY benchmarks/step4_hopper.py --model gptlab-tiny --device cuda --cap 16 --backends torch,fa3_varlen,fa4_varlen
$PY benchmarks/step4_strict.py --model smollm2 --device cuda --cap 16 --tasks 3
# 5) verify sweep (batched/selected/single_token/fused/packed arms, matched warm
#    medians, per-arm executed-layout FLOPs and forward MFU vs measured peak)
$PY benchmarks/step5_verify.py --model gptlab-tiny --device cuda --cap 16
$PY benchmarks/step5_verify.py --model smollm2 --device cuda --cap 16
# stock parity replay against the pinned evaluator
$PY benchmarks/parity_stock.py --model gptlab-tiny --device cuda --cap 16
$PY benchmarks/parity_stock.py --model smollm2 --device cuda --cap 16
# full qualification: cap500 and full CORE on the trained native model and SmolLM2
$PY benchmarks/step5_verify.py --model gptlab-tiny --device cuda --cap 500
$PY benchmarks/step5_verify.py --model gptlab-tiny --device cuda --cap -1
$PY benchmarks/step5_verify.py --model smollm2 --device cuda --cap 500
$PY benchmarks/step5_verify.py --model smollm2 --device cuda --cap -1
$PY benchmarks/step4_hopper.py --model smollm2 --device cuda --cap 500 --backends torch,fa3_varlen,fa4_varlen
$PY benchmarks/parity_stock.py --model smollm2 --device cuda --cap 500
```

On Hopper, results default to `results/` (committed verified summaries); on M2/CPU
they go to `.tmp/codex/benchmarks/m2/` and never enter Git.

## Versioned HF dataset (`core_eval.dataset`)

`build_hf_dataset(bundle_dir, out_dir)` freezes all tokenizer-independent CORE
preprocessing into a versioned HF dataset layout (`README.md` card + `manifest.json`
with per-config sha256 revisions + parquet under `<config>/data/` + per-task CETX
binary blobs under `<config>/tasks/`). Configs are the stock caps applied before
few-shot sampling: `cap16` (352-question slice), `cap500`, `full`. Rows store task /
question IDs, task type, stock-seeded demo IDs, rendered options in stock order
(whitespace/delimiters verbatim; LM rows keep both prompt-only and full text), gold
labels and random baselines. Tokenization is left to the checkpoint tokenizer;
`prepare_from_rows` derives spans/crops/prefixes afterwards and is parity-checked
against the stock render path (`stock_parity_check`, exact string equality).
`CoreEvaluator(..., dataset_dir=..., dataset_config=...)` sources task data from the
dataset (Rust CETX loader on warm hits) and pins `dataset_revision` + config into the
prepared-cache fingerprint, so warm tokenized-cache hits bypass JSONL parsing,
rendering AND tokenization; the Python baseline is retained. The upstream bundle
ships no license file, so the dataset is staged locally and publication is blocked
unless the source terms permit (`redistribution_status` records the scan + auth).

## Package boundaries

`src/core_eval/` is model-agnostic: no references to, imports of, identifiers for, or
adapters for any specific training repo (no gpt-lab/eval-lab names anywhere in `src/`),
and no transformers import. It talks to models through generic adapters
(`HFAdapter` / `HFTokenizerAdapter` for HuggingFace causal LMs). All repo-specific glue
— the duck-typed adapter for GPT-Lab's `DenseTransformer` call signature
(`benchmarks/gptlab_glue.py`), the revision pins, and every comparison against GPT-Lab
PRs #61/#62/#63, the pinned stock scorer, Eval-Lab and TRL #7328 — lives under
`benchmarks/` (e.g. `parity_stock.py` replays the pinned evaluator, `gptlab_packed.py`
wires the packed layout into a native GPT-Lab model) and is meant for the GPU benchmark
machines. Locally, benchmarks default to `hf-nano`: a tiny (<1M params) HuggingFace
Llama built and checkpointed on the fly — no downloads, no gpt-lab.

## Laptop-run limits (M2/MPS or CPU)

Every local run is enforced (asserted and recorded in each result JSON under
`laptop_limits`) to: at most **2 layers**, aspect ratio `d_model/n_layers == 32`, at
most **2 attention heads**, `max_seq_len <= 258` (defaulted to 258), and at most **4
input rows per forward** including expanded choices (`--max-rows`, enforced by the
batch planner + option microbatching). Padded and packed input sizes are bounded too
(`--padded-width`, packed `--budget` clamped to 258*4 on laptop). Questions and inputs
are sliced, options are microbatched, and scores are reassembled by question; cropping,
skipped examples and changed score spans are recorded per task (`cropping`,
`examples_skipped_long`) and token savings are derived from the executed layout
(`core/executed_layout`), after cropping. Local comparisons always use identical slices
(same cap/tokenizer/max_seq_len; `benchmarks/compare.py` requires identical question
IDs, options, targets and spans before comparing outputs). Larger models, contexts and
batches are reserved for Hopper.

All M2/CPU outputs default to `.tmp/codex/benchmarks/m2/` and stay out of Git
(`results/` is gitignored too and reserved for committed, verified Hopper summaries).
Reproduction commands are below and in `benchmarks/`.

## Step 4 (Hopper) notes

`core_eval/hopper.py` builds a packed shared-prefix layout (unique prompt + branch tokens
forwarded once; each segment gathers its root-to-branch K/V, TRL PR #7328 style) and can
score it with a portable torch SDPA oracle (exact, runs on MPS/CPU — validated bitwise
against stock on GPT-Lab models), with one `flash_attn_varlen_func` call on Hopper
(bf16, head dims 64/128, MHA/GQA, variable lengths/batch sizes), FA4 varlen (flash-attn 4;
FA4's varlen entry takes cu_seqlens, not a branch mask, so there is no branch-masked FA4
arm), or prefix-prefill + batched suffix scoring via a KV cache. (Paged shared-K/V FA3
via the pinned artifact — PR #63 style — is not a src/ backend: its 6-arg square paged
d=64 ABI does not fit the packed varlen layout; that wiring is benchmark-side, Hopper-only.)
Branch-local positions keep RoPE identical to the stock per-option rows; prompt attention
stays causal, siblings and unrelated questions stay isolated, and sliding windows follow
branch-local positions. RoPE scaling is checked before sharing states across differently
sized forwards. On non-Hopper hardware every kernel path reports a fallback reason and the
MPS path stays usable. The custom output-scoring kernel lives outside the package at
`kernels/output_scoring/` (an official kernel-builder project, built once per target with
`kernel-builder build` and published with `kernel-builder upload`; the evaluator loads it
at a pinned revision via `kernels.get_kernel("core-eval/output-scoring", revision=...)`).
The experimental shared-K/V FA3 prototype (GPT-Lab PR #63 port) is an UNQUALIFIED benchmark
reference under `benchmarks/shared_fa3_prototype/` — not a supported packed-varlen backend.
`core_eval/kernel_loader.py` loads the STOCK flash-attn FA3/FA4 varlen APIs at runtime on
Hopper only (guarded; MPS/CPU never import them) and falls back to the torch oracle. (The
loader module is named `kernel_loader` because the top-level `kernels/` directory would
shadow the HF `kernels` library on sys.path.) The Rust data-loading
path lives in `rust/core_eval_dataloader/` (build: `benchmarks/build_dataloader.sh`);
`core_eval/rust_loader.py` loads it when built and `core_eval.data.PreparedCache`
falls back to the Python `torch.load` baseline otherwise — both are benchmarked in
`benchmarks/step2_dataloading.py`.

## Stratified CORE sampling (opt-in; stock CORE unchanged)

`core_eval/stratified.py` adds an opt-in embedding-based stratified protocol on top of the
`full` (cap=-1) dataset config. Stock configs, caps and aggregation are untouched
(`sampling="stock"` is the default everywhere).

Protocol (per task, over the FULL population N_t, reusing the full rendered dataset — no
re-rendering per cap; few-shot demos stay the frozen full-population ones):

1. Embed the question/context text only (MC `query`, schema `context_options`, LM trimmed
   `context`; normalized lowercase/whitespace-collapsed; NO choices/continuation/gold/demos).
2. Cluster L2-normalized embeddings into K=8 semantic strata (seeded k-means, k-means++,
   cosine, torch CPU; seed 424242).
3. Shuffle within strata (seeded RNG), then proportionally interleave into ONE nested rank
   per question (exact rational key j/N_s). Cap n selects the first min(n, N_t) ranks; the
   first K ranks hold one item per stratum, so small strata are covered whenever n >= K.

Ranks are generated ONCE in the dataset workflow and stored as one JSON sidecar keyed by
stable IDs (`<task_label>::<question_idx>`) at `<out>/ranks/<name>.json`, with provenance
(model/revision, preprocessing, clustering params, seed, content hash, bundle/dataset
revisions). Default pinned model: `sentence-transformers/all-MiniLM-L12-v2` (lazy, optional
`transformers` bench extra, rank-generation time only); any supplied embedding matrix
aligned by question ID works without an encoder and without re-rendering/retokenizing:

```
python dataset/build.py --bundle .tmp/codex/data/eval_bundle --out .tmp/codex/data/core_eval_dataset \
    --ranks default                                  # default pinned HF model
python dataset/build.py ... --ranks alt --embeddings my_embeddings.json --num-strata 8 --seed 424242
```

Runtime (minimal selection + aggregation):

```
ev = CoreEvaluator(data_dir, dataset_dir=OUT, dataset_config="full",
                   sampling="stratified", ranks_path=f"{OUT}/ranks/default.json", alpha=0.0)
res = ev.evaluate(adapter, tokenizer, device, max_per_task=16)   # nested rank cap 16
```

`res["core/sampling_protocol"]` is `"stratified"` (vs `"stock"`), with `core/ranks_sha256`,
`core/alpha`, `core/weighting`, per-task stratum sample/population counts and
finite-population (SRSWOR) uncertainty when estimable. Per task, accuracy is estimated from
stratum means weighted by FULL-population stratum proportions; centering uses the original
random baseline; `C_alpha = sum_t w_t c_t` with `w_t = N_t^alpha / sum_j N_j^alpha` over full
populations (never sampled counts). alpha=0 (default) is equal-task CORE and matches stock
full CORE at full coverage; alpha=1 is population-weighted; changing alpha needs no new
inference. Caps too small for coverage report `accuracy=None`, `coverage_complete=False`
and no uncertainty — no imputation, no invalid CIs. No dataset artifacts are published
until redistribution rights are clear. Tests: `python -m pytest tests/test_stratified.py`.
