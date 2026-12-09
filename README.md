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
    ├── hopper.py       # shared-prefix layout + attention backends (torch oracle, fa3_varlen, fa4_varlen, shared_prefix_fa3)
    ├── scoring.py      # output-scoring: PyTorch reference + optional forward-only CUDA kernel
    ├── rust_loader.py  # guarded loader for the optional Rust loader (CEPB prepared cache + CETX blobs)
    └── kernel_loader.py # guarded loaders for the optional published Hopper kernels (pinned revisions)
- `kernels/`        — independent HF Kernels projects, built once per target on GPU hosts
                    (never during evaluation or package install):
    ├── output_scoring/      # output_scoring_cuda/ + torch-ext/ + build.toml + flake.nix (repo-id core-eval/output-scoring)
    └── shared_prefix_attn/  # DEDICATED packed shared-prefix attention kernel (SM90a, bf16, d=64/128):
                             # stock pinned FA3 paged-TMA forward over unique paged K/V + per-branch page
                             # table (built once per batch by core_eval.hopper.build_page_layout);
                             # repo-id core-eval/shared-prefix-attn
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
# 4) packed shared-prefix arms (batched FA3/FA4, gathered varlen, stock paged
#    flash_attn_with_kvcache, dedicated packed shared-prefix, prefix prefill)
#    + strict dispatch through the public evaluator. The dedicated kernel
#    builds once on a GPU host: kernel-builder build+upload in
#    kernels/shared_prefix_attn/ (PR #63's custom-patched paged FA3 stays a
#    benchmark-side reference only: benchmarks/shared_fa3_prototype/, Hopper-only)
$PY benchmarks/step4_hopper.py --model gptlab-tiny --device cuda --cap 16 --backends torch,fa3_varlen,fa4_varlen,paged_fa3_stock,shared_prefix_fa3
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
forwarded once) and scores it with a portable torch SDPA oracle (exact, runs on MPS/CPU —
validated bitwise against stock on GPT-Lab models), gathered varlen FA3/FA4 on Hopper
(`flash_attn_varlen_func`; bf16, head dims 64/128, MHA/GQA, variable lengths; FA4's varlen
entry natively supports page_table/gather_kv_indices/mask_mod but is used here as
gathered-K/V varlen), the STOCK paged shared-prefix comparator `paged_fa3_stock`
(`flash_attn_with_kvcache` with page_table + cache_seqlens + cu_seqlens_q — the pinned FA3
rejects cu_seqlens_k with page_table; K/V populated temporarily per layer, no persistent
cache), the DEDICATED packed shared-prefix backend `shared_prefix_fa3`
(kernel project `kernels/shared_prefix_attn/`: unique paged K/V + per-branch page-table rows
built from seg.path ONCE per batch by `build_page_layout` — complete prompt pages shared, only
the partial boundary copied into branch-private pages, logical KV lengths via cache_seqlens —
stock pinned FA3 SM90a paged-TMA forward, no gather; loaded via `kernels.get_kernel` at a
pinned revision), or prefix-prefill + batched suffix scoring via a KV cache. (The original
PR #63 custom-patched paged FA3 — its 6-arg square paged d=64 ABI — is NOT a src/ backend; it
stays an unqualified benchmark reference under `benchmarks/shared_fa3_prototype/`.)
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
Hopper only (guarded; MPS/CPU never import them) and the dedicated shared-prefix kernel
(`load_shared_prefix_attn`, `kernels.get_kernel("core-eval/shared-prefix-attn", revision=<pinned>)`
— unpinned/unpublished loads are rejected, never silently swapped) . (The
loader module is named `kernel_loader` because the top-level `kernels/` directory would
shadow the HF `kernels` library on sys.path.) The Rust data-loading
path lives in `rust/core_eval_dataloader/` (build: `benchmarks/build_dataloader.sh`);
`core_eval/rust_loader.py` loads it when built and `core_eval.data.PreparedCache`
falls back to the Python `torch.load` baseline otherwise — both are benchmarked in
`benchmarks/step2_dataloading.py`.
