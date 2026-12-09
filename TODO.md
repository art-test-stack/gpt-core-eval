# CORE Eval rewrite — task registry

Status vocabulary: `pending`, `ready`, `in_progress`, `blocked`, `review`, `merged`. Coordinator is the sole editor of this file. For each task record owner, worktree, branch, exact base SHA, PR, status, evidence and blockers. A worker may not claim another task or edit files owned by another worker. Dependencies refer to reviewed and merged implementations, not agent reports. Read-only inspection may proceed earlier.

## Objective and invariants

Standalone fast, numerically faithful CORE evaluation of in-memory causal LMs. The central experiment is one contiguous packed transformer forward: shared prompt states computed once at every layer, unique Q/K/V consumed directly by branch-aware attention, each suffix sees its prompt and its own causal history only. Reuse native FA3/FA4/Metal algorithms and APIs rather than reimplementing MMA/softmax. MPS is qualified independently of Hopper. Native RoPE, Q/K normalization, scale, softcap, sliding windows, MHA/GQA, variable lengths and precision must be preserved; unsupported semantics must be rejected explicitly.

Separate three workflows: runtime package, standalone HF kernel build/export, standalone tokenizer-independent HF dataset rendering. Keep benchmarks small: one common runner (`benchmarks/run.py`), GPT-Lab glue (`benchmarks/gptlab.py`), and a reference helper only if needed. No numbered benchmark scripts, no tracked local results. Keep legacy research in archival refs; recover experimental comparators selectively for actual qualification, never silently delete the research objective.

Existing references observed at planning time (verify latest refs before cleanup): master `1fe2481c06c0a6095c17d7142aeab9ef12785185`; PR #1 `fix/review` at `f39ae10cee3303163fd10cc051d92cc0d6be0302`; GPT-Lab native source reference `3a2b132a442c0896edd6c2f976c3ca43e885bf5c`; original GPT-Lab PR #63 paged prototype. Read the actual pinned sources, not only old agent reports. No force-push or history rewrite.

## Queue and ownership

| ID | Depends on | Exclusive implementation ownership | Status |
|---|---|---|---|
| P0 | — | Coordinator: archival refs, AGENTS.md, TODO.md, cleanup PR | pending |
| P1 | P0 | Coordinator: minimal shared contracts in this file, package metadata, exports | pending |
| D1 | P1 | dataset/build.py; tests/test_dataset.py | pending |
| L1 | P1 | src/core_eval/layout.py, attention.py (Torch oracle only); tests/test_layout.py | pending |
| A1 | P1 | src/core_eval/model.py, benchmarks/gptlab.py; tests/test_model.py | pending |
| S1 | P1 | src/core_eval/scoring.py; tests/test_scoring.py | pending |
| D2 | D1 | src/core_eval/data.py, rust/; runtime-data tests | pending |
| E1 | D2, L1, A1, S1 | src/core_eval/evaluator.py; tests/test_evaluator.py | pending |
| E2 | E1 | evaluator.py; tests/test_evaluator.py; coordinated adapter/layout corrections only if approved | pending |
| K0 | P1 | Read-only: pinned FA3, FA4, Metal feasibility; coordinator records findings | pending |
| K1 | L1, K0 | shared attention project FA4 mask implementation and its isolated tests | pending |
| K2 | K1 | Same FA4 files + sparse tile metadata; L1 files only after explicit handoff | pending |
| K3 | L1, K0 | Shared attention project FA3 source and isolated tests; approved design required | pending |
| K4 | L1, K0 | Shared attention project Metal source and isolated tests | pending |
| S2 | S1 | kernels/output_scoring/ and isolated kernel tests | pending |
| K5 | E2, K1/K2, K3, K4, S2 | Coordinator: shared bindings/build configuration, kernel loading and evaluator integration | pending |
| R1 | D1 | dataset/rank.py; tests/test_rank.py | pending |
| R2 | R1, E2, D2 | data.py/evaluator.py aggregation + selection; tests/test_evaluator.py, exclusive handoff | pending |
| B1 | E2, K5 | benchmarks/run.py, optional benchmarks/reference.py; benchmark tests only if essential | pending |

A slash in `K1/K2` means K2 replaces or adds to K1 after its own review; a source-verified upstream limitation may block either task without blocking unrelated supported backends. K5/B1 can integrate reviewed implementations incrementally; never represent blocked hardware arms as qualified. Coordinator may split an overly broad task into smaller sequential PRs, but must record dependencies and nonoverlapping paths before delegation. Do not create a PR for read-only inspection alone. No worker edits common kernel bindings, build.toml or package exports in parallel; the coordinator assigns a single owner and integrates backend-specific sources. If official builder support requires separate FA4 noarch and compiled CUDA/Metal projects, agree the smallest supported arrangement with the same logical operation before implementation.

## P0 — Preserve and clean master

Inspect git status, branches, worktrees, remote refs and any concurrent work. Do not stash, overwrite or delete user-authored changes. Preserve current master and PR #1 with durable, pushed archival refs; verify they resolve to the recorded SHAs before removing code. Leave PR #1 and its branch intact as research references, not a merge candidate. Save AGENTS.md and TODO.md in a reviewed commit before removing legacy implementation. Create a cleanup PR targeting master, retaining LICENSE, gitignore, Python/project metadata as applicable, the two planning files and a minimal README; remove the obsolete runtime, Rust, kernels, benchmarks and tests from the new baseline, not Git history. Do not copy legacy implementations into a new tracked archive directory. Preserve untracked local data/environments. Merge cleanup after review and required approvals. No parallel implementation starts on the old master.

## P1 — Agree interfaces, then freeze the baseline

Read archived code selectively and agree the smallest data and call contracts needed by independent tasks. Record in this file: public evaluator entry and returned metrics; tokenizer-independent row schema/stable IDs/manifest; prepared token representation and score spans; row and packed layout including branch-local positions; native model adapter inputs/outputs (single trunk, selected hidden states and native head semantics); attention tensor shapes, metadata and parameter semantics; scoring return contract (exact NLL vs ranking proxy, LM decisions). Decide format/dependencies only where required. Use one concrete choice at a time for unresolved decisions; obtain user approval before freezing. Create only the minimal installable package baseline, no speculative stubs/placeholder implementations. Record its merge SHA. Give every worker the relevant agreed signatures, original requirements, exclusions and owned paths. Workers should import their modules directly in scoped tests until exports are integrated.

## D1 — Offline dataset renderer

Render tokenizer-independent CORE examples once per revision into HF-compatible artifacts. Stock cap16/cap500/full must reproduce stock order, seeded shuffle, cap BEFORE few-shot selection, demo IDs, exact rendered strings and option order, LM prompt/full, gold labels and task random baselines. Preserve stable IDs and full task population sizes. Record provenance and manifest integrity. Use the existing stock implementation as the independent reference, compare rendered rows across all configurations, keep the simplest interoperable format. Stage locally; establish redistribution rights before publication. No model evaluation, embedding ranks, runtime loader or packaging work here.

## L1 — Layout and portable oracle

Implement ordinary cross-question batching and contiguous shared-prefix layout using original rows and score spans. Prompt, suffix and independent rows retain native logical positions; no sibling/cross-question connectivity. The Torch oracle may gather internally for simplicity, but the dedicated operation consumes original contiguous unique Q/K/V + minimal segment/position metadata. Handle unequal lengths, schema/LM, cap and padding; verify actual token IDs, predictor/target mapping and numerical attention outputs against independent causal sequences. Check MHA/GQA, nondefault scale, softcap, window, sibling isolation; reject unsupported configurations. Enforce row and width limits, microbatch/reassemble oversized questions instead of disabling limits. No hardware kernel or page layout in the primary path.

## A1 — Native model interface

Minimal adapter for existing causal LMs, using actual HF and pinned GPT-Lab forwards. Preserve normal projections, RoPE, Q/K norm, layer windows/scales/softcap, dtype and original native behavior; reject unsupported configurations. Capture selected hidden states without executing the full vocabulary head; one transformer forward. Explicit head metadata only for supported scoring semantics. GPT-Lab adapter exclusively in benchmarks/gptlab.py. Verify real tiny model outputs, hooks restored on error, and genuine skipped projection. Do not invent a model compatibility framework or change evaluator/layout/scoring files.

## S1 — Output scoring math

One operation for normalized conditional NLL at arbitrary scored positions, one candidate-only ranking operation for single-token options sharing a predictor state, native vocabulary argmax for LM. Exact shared-state NLL computes one normalizer per unique state; never cancel normalizers across differing states. Preserve trimming, bias, native projection/softcap precision and first-option ties. Prefer native selected GEMM+CE as exact baseline. Distinguish exact NLL from proxy; avoid redundant forward/head work and host readback. Test deterministic native parity and rank equivalence; no custom CUDA kernel here.

## D2 — Runtime data and Rust

Consume a revision-pinned Hub snapshot or local artifact through one loader; validate manifest, dataset repo type and cap. Tokenize/cache per dataset/config/tokenizer/context fingerprint. Warm cache lookup before raw reads/render/tokenization. Use one prepared-record format readable by Rust and Python; Rust is the normal optimized path, Python an explicit correctness reference/fallback with honest reporting. Prefer flat arrays usable directly for collation, not rebuilding every token list. Preserve atomicity and invalidation. Test roundtrip and scoped warm-loading+collation; no duplicate serializers or new abstraction layer. Use isolated Rust build outputs.

## E1/E2 — Working evaluator

E1: integrate stock independent-row and cross-question batching with D2/L1/A1/S1. Verify stock task accuracy, centered CORE, exact sample identity, all scored spans, NLLs and LM decisions. Correct distributed aggregation and missing/duplicate IDs. E2: plug the existing packed layout/Torch oracle into the same public evaluator; compare actual logits/NLLs/decisions with ordinary rows on tiny real HF and GPT-Lab models, including sibling isolation and restoration. Reuse scoring, avoid double trunk passes, batch device-to-host reductions. Optional detailed parity audit is not part of timed evaluation. No CUDA implementation during E1/E2.

## K0–K2 — FA4 path, in small steps

K0 read-only: inspect pinned real sources/APIs for FA4 mask_mod/score_mod/block_sparse_tensors and SM90 support, FA3 mainloop/tile traversal/TMA/WGMMA, and metal-flash-sdpa/official Metal builder. Report exact limitations, no invented API. K1: implement only a branch-aware FA4 mask over original contiguous unique tensors, no dense mask/gather/page conversion; reuse supported mask mechanism, prepare isolated parity. K2: construct sparse tile metadata (full/partial/empty) on CPU, verify expansion equals token-level connectivity incl. unaligned boundaries and windows; connect to existing FA4 sparse scheduling only after review. Skip masked tiles, use online softmax/MMA unchanged. Cache metadata per batch and layer-parameter configuration. Preserve mask-only comparator. If pinned SM90 support is absent, mark blocked and retain reference, don't silently substitute another backend.

## K3 — FA3 direct packed experiment

Use K0 and L1 to present the smallest viable FA3 change (physical offsets/tile traversal and branch-local masking). Obtain design approval before editing. Read two disjoint visible K/V ranges directly; preserve native tile loads, TMA/WGMMA where valid, online softmax and warp specialization. No page-table or gathered-K/V conversion for the dedicated operation. Support BF16, head dims 64/128, MHA/GQA, windows/softcap/scale or reject clearly. Recover original PR #63 prototype only as a distinct comparator. No CUDA execution; prepare isolated correctness tests. Do not write a duplicate stock paged launcher.

## K4 — Metal direct packed experiment

Implement equivalent logical attention using native Metal and existing optimized metal-flash-sdpa mechanisms where possible, not a Torch composition labeled custom. Reuse the common interface, allow hardware-specific scheduling. First isolate attention parity and timings against native MPS SDPA and stock Metal FlashAttention/gathered reference, then integrate. Compile outside timed regions, serialize warm repeats. Respect laptop limits. MPS evidence applies to MPS only; no H100 comparison or deletion of CUDA arms.

## S2 — Custom output-scoring kernel

Recover useful CUDA candidate and exact-NLL operations selectively; genuine tensor-only kernel, no full-head execution hidden behind hooks. Single-token rank touches candidates only; exact shares one LSE per state; arbitrary states require exact NLL. Preserve bias, trimmed vocabulary, native BF16 rounding and softcap. Compare against native selected GEMM+CE; streamed vocab can be slower, do not claim a speedup without measurements. Prepare isolated tests and leave Hopper qualification pending. No new Metal output kernel unless separately approved.

## K5 — Distribution and integration

Use official HF Kernels builder conventions, independent attention/output projects (common public operation for hardware variants). Pin actual upstream/build dependencies; validate official builder schema and local exports, distinguish AOT binaries from FA4 CuTe DSL runtime JIT. Qualify through get_local_kernel/LOCAL_KERNELS before publication, then immutable get_kernel revisions. Verify intended Hub namespace and permissions. Do not compile at runtime, manually copy .so, silently fall back in strict mode or fetch GPU kernels for explicit Torch. Integrate with existing evaluator/attention/scoring via minimal loading logic. MPS build/tests where possible; CUDA compilation/ABI/execution blockers explicit, no unqualified publishing. Do not provision H100.

## R1/R2 — Independent stratified sampling follow-up

R1: separate worktree. Keep stock cap semantics unchanged. On full rendered questions, freeze full-population demo selection for the opt-in protocol. Agree default pinned embedding model and minimal clustering strategy; exclude gold leakage. Seeded within-stratum sampling without replacement; proportionally interleave nested ranks for arbitrary caps. Store versioned sidecar keyed by stable IDs with stratum, population sizes, embedding/revision/preprocessing/clustering/seed/hash provenance. Regenerate ranks for alternative embeddings or user matrix without rerendering unchanged text. Test deterministic nesting/coverage. R2: select ranks and estimate task accuracy from population-weighted stratum means; center by stock baseline b_t. Support C_alpha with weights N_t^alpha / sum(N_j^alpha), alpha=0 default, alpha=1 population-weighted, no new inference to change alpha. Report uncertainty with finite-population correction when estimable; explicitly handle missing/singleton strata, do not claim valid intervals without coverage. Full-population alpha=0 must equal stock full CORE. No adaptive allocation or unrelated changes; compare sampled estimation error to seeded random subsets across checkpoints later.

## B1 — Common benchmark and qualification

Use one runner with selected arms, not one script per historical step. Compare matched stock ordinary FA3/FA4, gathered packed, stock paged shared-prefix, original PR #63, direct branch-mask/sparse FA4, direct FA3, prefix-prefill + batched teacher-forced suffix, native/custom output scoring and data loading. MPS: native SDPA, stock Metal, gathered, direct Metal independently. Recover comparators from archived sources only when needed; label unqualified or unavailable honestly. Matched inputs/checkpoints/spans/precision/crops, warm repeat timing and synchronization. Report per-task CORE, token/option NLL drift, winners/margins for ranking proxy, LM decisions; actual trunk/head forwards, tokens/tiles, duplicated storage, peak memory, data loading+collation, transfer, layout, attention, head and trainer-pause latency. Count executed work once (no head FLOP double-counting); distinguish achieved TFLOP/s, theoretical MFU, measured GEMM efficiency. Prove real overlap with profiler evidence, not transfer order. Local MPS results only in ignored .tmp/codex/benchmarks/m2/. Prepare Hopper commands for cap16/cap500/full and trained checkpoints, but execute only with separate authorization. Report pending hardware and redistribution checks rather than invent results.

## Handoff record (one per assigned task, coordinator maintains)

ID / owner / branch / worktree / base SHA / owned paths / dependencies / status / PR / checks run and outcomes / blockers / review decision. Task status changes only when evidence supports them. Stop at an unresolved design or resource conflict; do not absorb the next task.
