# Measured results

> Note (post-review revision): local M2/CPU outputs now default to
> `.tmp/codex/benchmarks/m2/` and stay out of Git; this file and `results/` hold only
> committed, verified summaries (Hopper). The older raw JSONs from the review commit
> remain as untracked local artifacts. Laptop runs are now enforced to <=2 layers,
> aspect ratio 32, <=2 heads, max_seq_len 258, <=4 rows per forward (see the main
> README). New arms since the review: `step2_dataloading` (Rust cache loader vs Python
> baseline, collation/transfer, sync vs overlap), `step3_scoring_kernel` (full
> projection+gather vs selected-row projection vs fused candidate scorer, ranking vs
> exact NLL, streaming LSE, batched readback, overlap).

Hardware: MacBook Pro M2 Pro (Mac14,7, 8 cores, 16 GB unified memory, ~9 GB usable),
Apple MPS, Python 3.12.12, torch 2.11.0. **No CUDA device on this machine: all Hopper
(H100) measurements are pending** and listed at the bottom. Raw JSON is next to this
file (`results/*.json`, per-arm `results/parts/*.json`); benchmark commands are in the
repo README. Every benchmark arm ran in its own process with a fixed `--padded-width`
(the MPS driver OOMs on many distinct tensor shapes per process), using the tiny local
model `hf-nano` (<1M params, 4 layers, built on the fly) at `--max-seq-len 256
--clamp-crop` (local-test-only clamping; stock asserts hold at the real 2048 context).

Recorded pins: GPT-Lab evaluator `3a2b132a442c0896edd6c2f976c3ca43e885bf5c`, PR #63
`9267733befd2139f25ac581ea741f850860db94d`, PR #61 `b4ec6bd6…`, PR #62 `69f2d1d9…`,
Eval-Lab `0bce1fd882ba0df121f6710d37dca93f51675471`, TRL PR #7328, nanochat
`core_eval.py` (master), CORE bundle sha256
`90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200`, SmolLM2-360M @
`f8027fd0eaeea54caa13c31d31b9fdc459c38b49` (BF16, SDPA, max_seq_len 2048 wrapper),
native GPT-Lab `DenseTransformer` checkpoints `gptlab-tiny` (6 layers, d_model 384,
6 heads, vocab 49152, softcap 18, BF16, max_context 2048) and `gptlab-nano` (4 layers,
GQA kv-heads 2, sliding-window pattern SSSSL window 64).

## Parity vs pinned stock (compatibility target)

`parity_stock_hfnano_cap16.json` — replays the pinned stock `evaluate_example` from
`git show 3a2b132a…` and compares per-option mean NLLs on identical prepared rows
(22 tasks × cap 16 = 352 questions, 816 options, hf-nano, MPS, max_seq_len 256):

- **816/816 options bitwise equal, max |Δ NLL| = 0.0, 0 decision mismatches.**

## Step 1 — workload on the 352-question slice (cap = 16 × 22 tasks)

`step1_workload_cap16.json` (SmolLM2 tokenizer, real 2048 context, stock cropping —
this is tokenizer-independent shape data, measured without any model):

- 352 questions, 816 option rows; 176 multiple-choice questions (608 MC rows)
- choices/question: median 2, max 4 (mean 2.32)
- prompt length (tokens before the scored span): median 418, p75 849, p95 2047, max 2047
- answer (scored span) length: median 3, p75 8, p95 42, max 75 tokens
- stock per-option padding inside a question batch: median 0, p95 12, max 31 tokens
- single-token scored options: **39.1% of all options**
- eligible single-token questions (shared cropped prompt, every span exactly 1 token):
  **123/352 = 34.9%** of questions
- genuinely shareable prefix after per-option cropping: sharing prompt compute across
  options saves **288,311 / 415,317 = 69.4% of MC tokens** (498,464 tokens stock in
  total over all rows)

`step1_workload_hfnano_cap16.json` (hf-nano byte tokenizer, same slice): prompt median
1717 / answer median 12, single-token options 23.5%, eligible questions 48/352,
MC sharing saves 77.4% of MC tokens.

## Step 2 — ordinary multi-question batching (hf-nano, cap 16, msl 256, warm e2e, MPS)

`step2_hfnano_cap16.json`. All arms: `core/core = -0.00019438621493728483` identical to
reference, accuracy 0.2159, 0 winner flips, max drift 5.67e-4, 780/816 options bitwise
(padding/batch-layout float noise only, no decision changes).

| arm | warm e2e (s) | speedup | prep warm (s) |
|---|---|---|---|
| reference (stock: 1 question/fwd) | 5.60 | 1.0× | 0.118 |
| batched_q2 | 3.19 | 1.76× | 0.099 |
| batched_q4 | 2.34 | 2.39× | 0.095 |
| batched_q8 | 2.25 | 2.49× | 0.079 |
| batched_b1024 (token budget) | 3.65 | 1.53× | 0.107 |
| batched_b4096 | **2.07** | **2.71×** | 0.089 |
| batched_b8192 | 2.20 | 2.55× | 0.086 |

Preparation (fingerprinted cache): cold 0.4 s (hf-nano byte tokenizer; 2.7 s wall with
the SmolLM2 HF tokenizer incl. bundle stats in step 1), warm load 0.08–0.12 s vs 5–6 s
warm e2e → **preparation is ~2% of warm end-to-end; a Rust dataloader is not justified**
by profiling, so preparation/collation stays in Python (recorded decision).

## Step 3 — selected-position vocabulary head (hf-nano cap 16; SmolLM2-360M 2 tasks)

`step3_hfnano_cap16.json`, `step3_head_smollm2_cap16_t2.json`. All hf-nano arms:
0 winner flips, 0 decision changes; `selected_q1` drift 9.5e-7 (single question per
forward ⇒ same shapes as stock). SmolLM2 (2 tasks, 80 options): core **0.604167
identical on every arm**, 0 flips, 74–76/80 bitwise, drift ≤ 2.25e-2.

| hf-nano arm | warm e2e (s) | speedup vs reference 5.14 s |
|---|---|---|
| reference | 5.14 | 1.0× |
| selected_q1 | 6.22 | 0.83× (batch-of-1 = stock shapes, tiny overhead) |
| selected_q4 | 3.02 | 1.70× |
| selected_q8 | 2.56 | 2.01× |
| selected_q16 | **2.30** | **2.23×** |
| single_token_q8 | 4.87 | 1.06× (only 48/352 eligible at msl 256) |

| SmolLM2 arm | warm e2e (s) | speedup vs reference 15.10 s |
|---|---|---|
| reference | 15.10 | 1.0× |
| selected_q4 | **8.99** | 1.68× |
| selected_q8 | 9.29 | 1.63× |
| single_token_q4 | 9.01 | 1.68× |
| batched_q8 | 14.42 | 1.05× |

## Step 4 — shared-prefix strategies, torch varlen oracle (MPS; Hopper kernels pending)

`step4_hopper_hfnano_cap16.json`, `step4_hopper_gptlab-tiny_cap16.json`,
`step4_hopper_gptlab-nano_window_gqa.json`. Packed layout: unique prompt + branch
tokens forwarded once through the whole model, each segment gathers its root-to-branch
K/V, one varlen attention call per layer (TRL PR #7328 style); branch-local RoPE
positions, causal prompt, sibling/question isolation, branch-local sliding windows.

| model / arm | warm e2e (s) | bitwise | drift | flips | duplicate prompt tokens eliminated |
|---|---|---|---|---|---|
| hf-nano packed_varlen_torch (budget 512) | 10.00 | 661/816 | 2.0e-3 | **0** | 40,406 / 180,293 stock fwd tokens |
| hf-nano prefix_prefill (KV cache) | 17.55 | 696/816 | 2.0e-3 | **0** | (per-question prompt reuse) |
| gptlab-tiny packed_varlen_torch | 9.71 | 213/216 | 9.5e-7 | **0** | 35,510 / 55,681 |
| gptlab-nano (window SSSSL/64, GQA 2) packed | 3.76 | 206/216 | 9.5e-7 | **0** | 8,300 / 45,861 |

Sibling-isolation check (one MC question scored alone vs packed with unrelated
questions): **bitwise equal** mean NLLs and winners on all arms. The prefix-prefill
comparator initially showed 4 flips; investigation found transformers 5.x mutates a
passed KV cache in place even with `use_cache=False`, so branch i attended to branch
j's suffix — fixed by deep-copying the prompt K/V per branch; after the fix 0 flips.

## Step 5 — combined speed + parity sweeps (hf-nano, cap 16, msl 256, warm e2e, MPS)

`step5_hfnano_cap16.json` (merged from `results/parts/step5_*.json`). Forward-only MFU
convention: `2*proj_params + 4*H*D*min(window, max_context)` FLOPs per token per layer
(no causal discount) = 5,570,816 FLOPs/token for hf-nano.

| arm | warm e2e (s) | questions/s | fwd MFU | core | drift | flips | LM changes |
|---|---|---|---|---|---|---|---|
| reference | 6.26 | 56.2 | 0.160 | -0.000194 | 0 | – | – |
| selected_q1 | 5.73 | 61.4 | – | -0.000194 | 9.5e-7 | 0 | 0 |
| selected_q4 | 3.11 | 113.3 | – | -0.000194 | 5.7e-4 | 0 | 0 |
| selected_q16 | **2.86** | **123.0** | **0.351** | -0.000194 | 5.7e-4 | 0 | 0 |
| single_token_q16 | 5.12 | 68.7 | 0.196 | -0.000194 | 9.5e-7 | 0 | 0 |
| batched_q4_w128 | 3.00 | 117.1 | – | -0.000194 | 5.7e-4 | 0 | 0 |
| batched_q4_w256 | 2.87 | 122.8 | – | -0.000194 | 5.7e-4 | 0 | 0 |

Token accounting at msl 256: stock forwards 180,293 tokens; the single-token path
forwards 143,381 (48 eligible questions). Peak memory hf-nano cap 16: 2.86 MB
reference / 262 MB peak on the gptlab-tiny packed arm (activations), all far under the
9 GB MPS budget at this scale.

Net local result: **reference 6.26 s → best 2.86 s warm e2e (2.2×) with identical
core score, 0 winner flips, 0 LM exact-match changes**; parity vs the pinned stock
scorer is bitwise (816/816 options).

## Pending Hopper measurements (no CUDA on this machine — recorded as UNRUN)

Not runnable on the M2 laptop (no CUDA device); the entry points are ready and the
commands are in the main README. Explicitly unrun cases:

- Step 4 on Hopper: BF16, head dims 64/128, MHA/GQA, unequal branches, partial
  batches/pages, ordinary batched FA3 (direct flash_attn call, version-recorded)
  /FA4 vs gathered varlen FA3/FA4 vs the STOCK paged comparator
  (flash_attn_with_kvcache: page_table + cache_seqlens + cu_seqlens_q) vs the
  DEDICATED packed shared-prefix kernel vs prefix-prefill+parallel suffixes vs
  PR #63 paged FA3, with actual dispatch/fallback records
  (`hopper.resolve_backend`), inference-only + model-state restore, and the
  change-one-answer/sibling-score verification at scale. Page-layout metadata is
  CPU-verified: reconstruct_kv_indices(page layout) == layout.kv_index for every
  segment (multiple siblings, aligned/unaligned prompts, multiple questions).
- Step 4: build + publish the dedicated shared-prefix kernel as the
  revision-pinned HF Kernels project `core-eval/shared-prefix-attn`
  (`kernels/shared_prefix_attn/`, kernel-builder edition 6, depending on the
  pinned `kernels-community/flash-attn3` port; stock FA3 SM90a paged-TMA forward
  over unique paged K/V + per-branch page table built once per batch). The
  original PR #63 custom-patched prototype stays an unqualified benchmark
  reference under `benchmarks/shared_fa3_prototype/`. Qualification (kernel
  build, `kernel-builder build`/`check-abi`, H100 run) is pending GPU hardware —
  only then may it beat the best arm end-to-end.
- Step 5 on Hopper: each change vs stock and the best previous arm — 352-question
  slice first, then cap-500 and full CORE on a trained GPT-Lab checkpoint and
  SmolLM2-360M; repeated warm trainer-pause latency, cold setup, peak memory,
  actual trunk/head positions, TFLOP/s and forward-only MFU vs hardware peak;
  token/option NLL drift, winner flips, LM decisions, per-task/aggregate CORE.
  Verified Hopper summaries + commands get committed here.

## Pending Hopper measurements (no CUDA on this machine)

Runnable qualification commands for 352 (cap16) / cap500 / full CORE on the trained
native checkpoint and SmolLM2-360M are in the main README ("Hopper qualification
commands"); they are commands only — no local result summaries are committed.

- gathered varlen FA3/FA4 vs ordinary batched FA3/FA4 vs the dedicated packed
  shared-prefix kernel (`shared_prefix_fa3`: unique paged K/V, per-branch page
  table, partial pages via cu_seqlens_k) vs prefix-prefill vs PR #63 paged FA3
  (FA4 varlen natively supports page_table/gather_kv_indices/mask_mod but is
  used here as gathered-K/V varlen), on H100: BF16, head dims 64 and 128, MHA
  and GQA, full and sliding-window layers, variable lengths and batch sizes,
  tile/page boundaries (incl. partial pages), mixed layer windows, sibling
  isolation — end-to-end including layout construction, K/V scatters and mask
  preparation.
- Which work each candidate removes (PR #63's native path shares complete prompt K/V
  pages but still computes prompt Q, projections and MLPs per choice; the packed
  layout removes those too — quantify both).
- Precompiled, revision-pinned Hugging Face Kernels artifact `core-eval-shared-fa3`
  (variant `torch211-cxx11-cu128-x86_64-linux`) for any winning custom kernel;
  sources (prototype, benchmark-side), loader `core_eval/kernel_loader.py` (guarded; MPS/CPU
  never import it — on this machine the capability probe reports `backends=["torch"]`,
  `hopper=false`).
- cap-500 and full-CORE qualification of the winning candidates on a native GPT-Lab
  checkpoint and SmolLM2 at the real 2048 context (stock asserts, no clamping).

## Post-review additions (local, M2/MPS + CPU; raw JSON in .tmp/codex/benchmarks/m2/)

### Versioned HF dataset (`benchmarks/step1_dataset.py`, `core_eval.dataset`)

Built into `.tmp/codex/data/core_eval_dataset` (out of Git) with configs cap16 /
cap500 / full; manifest revision `aa1dfa30061e5887…` (sha256 over builder version +
bundle zip sha256 + per-config content hash; rebuild reproduces it exactly).

- **Stock rendering parity: exact string equality on all rows** — cap16 352/352,
  cap500 9345/9345, full 91037/91037 (question IDs, demo IDs from the stock
  1234+idx sampling, rendered options in stock order incl. whitespace/delimiters,
  LM prompt-only + full text, golds, baselines).
- `prepare_from_rows` (dataset → tokens/spans/crops) is **identical** to stock
  `prepare_task` on the same slice; prepared-cache fingerprints pin
  `dataset_revision` + config (verified: distinct revisions → distinct keys).
- Warm row loads bypass JSONL parsing + rendering + tokenization: Rust CETX blob
  ≈0.0002–0.0004 s/task vs stock JSONL+render ≈0.024–0.117 s/task; prepared
  tokenized-cache hits (Rust CEPB) bypass tokenization too. Python baselines kept.
- **Redistribution: staged, publication blocked** — the upstream bundle ships no
  LICENSE file (only EVAL_GAUNTLET.md, which states no redistribution terms);
  hub auth exists (`ai-testack`) but terms are not clearly permitted.

### Overlap audit (`benchmarks/step2_dataloading_audit.py`) — corrects the earlier 1.54s→0.32s

The earlier sync 1.54 s vs overlap 0.32 s was a **cold-vs-warm artifact**: with
matched inputs/cache state and identical sync boundaries, the cold-first arm
ratio is 2.30× (one-time MPS kernel compilation lands in whichever arm runs
first), but interleaved warm medians are sync 0.302 s vs overlap 0.297 s
(**1.015× — no real gain** on this slice): transfer is 0.008 s vs forward
0.277 s, so there is almost nothing to hide; `overlap_no_transfer` ≈
`forward_only` (1.002×) and `sync_e2e` ≈ forward + transfer (1.06×). Warm
component medians (10 repeats): rust warm load 0.0015 s, python 0.0173 s,
collation 0.0020 s, transfer+sync 0.0080 s, enqueue-only 0.0076 s,
forward-only 0.277 s. Overlap is worth revisiting only where transfer is a
large fraction of step time (large batches on GPU).

### Batched suffix scoring (`core_eval.hopper.prefix_prefill_score_hf`)

Per-answer forwards + per-branch `copy.deepcopy` of the prefix cache are gone:
one prefill forward per question, then ONE batched forward of all branch tails
(right-padded, logical position_ids continuing at the prefix length, attention
mask for unequal tails) against a batch-replicated prefix K/V built with
tensor `.repeat` into a fresh temporary DynamicCache (no deepcopy, no persistent
generation cache; v5 mutates passed caches in place, so the pristine prefix
cache is never touched). `max_rows` chunks the suffix forwards. Matches the
reference and the packed torch oracle exactly on MPS (winners, decisions,
NLLs < 1e-4); perturbation of one answer's tail changes only that option's NLL;
forward count is 1 prefill + ceil(options/max_rows) per question (recorded via
LayoutStats). Measured in `step4_hopper` (`prefix_prefill_batched_suffix`).

### Strict dispatch (`benchmarks/step4_strict.py`)

Every advertised backend is exercised through the PUBLIC evaluator
(`CoreEvaluator(strategy="packed", backend=..., strict=True)`) with a
`DISPATCH_LOG` entry recorded at each backend's own kernel entry: on MPS,
`torch` runs end-to-end; `fa3_varlen` / `fa4_varlen` each reach
their kernel entry and raise their own precondition (CUDA/Hopper required) —
no silent fallback (`strict_dispatch_ok: true`). `resolve_backend(strict=True)`
rejects fallbacks by raising. HF Kernels artifact loading is pinned to an
immutable revision (pinned `revision=` in `kernels.get_kernel`, verified against the Hub commit sha;
unset until the artifact is published).

### Forward-only CUDA output-scoring kernel — source ready, GPU build pending

`kernels/output_scoring/output_scoring_cuda/output_scoring.cu` implements forward-only
`candidate_logits` / `streaming_lse` / `fused_candidate_nll` (float32 accum,
bias + native softcap preserved, streamed full-vocab LSE never materializes
(N,V), rank mode needs no normalizer). Bindings build via
`kernel-builder build` in `kernels/output_scoring/` (nvcc + CUDA torch, GPU host).
This machine has no CUDA toolchain (`torch.version.cuda is None`, no nvcc),
so **compilation, execution and any performance claim remain pending on
Hopper**; `core_eval.scoring` auto-falls back to the PyTorch reference and
records `backend_used`, and `--backend cuda` is strict (raises until built).
Local M2 arms (step3_scoring_kernel, `--backend auto`): 0 winner flips on all
modes; fused_candidate_rank fastest single-token arm (0.102 s), fused_proj_loss
fastest multi-token (1.08 s vs 2.28 s selected CE), 0 flips.
