# CORE Eval — greenfield implementation and parallel work plan

**This file is the source of truth for scope, work assignment, dependencies and acceptance.** Read `AGENTS.md` first. The coordinator maintains this file; implementation workers receive an assigned task and the relevant sections. This plan specifies a new implementation, not a migration or a compatibility exercise.

## 0. Starting point — already settled

- **P0 is DONE.** The user cleaned master. Verified starting commit: `c68b346bab468211770afdf2d5c1011c1d19c06a`. At that point master contains only `.gitignore`, `.python-version`, `AGENTS.md`, `LICENSE`, `README.md`, `TODO.md`, and `pyproject.toml`. There is no functional package to preserve.
- Build the package from scratch in new focused PRs targeting clean master and its subsequent approved greenfield commits. Do not clean master again, archive it again, recreate deleted files to maintain compatibility, migrate old APIs, or merge PR #1. Do not interpret 'stock parity' as parity with the deleted package.
- PR #1 (`fix/review`, last reviewed `f39ae10cee3303163fd10cc051d92cc0d6be0302`), old master `1fe2481c06c0a6095c17d7142aeab9ef12785185`, and GPT-Lab PR #63 are optional read-only research references. Look at a particular useful fragment if needed; never port a whole legacy module by default. Some of those implementations are incorrect or unqualified. Do not make a legacy audit a prerequisite.
- Ground correctness in the pinned original CORE evaluator (nanochat), the actual native model forward, and the actual upstream kernel APIs. Record exact revisions in the task evidence. GPT-Lab native reference: `art-test-stack/gpt-lab@3a2b132a442c0896edd6c2f976c3ca43e885bf5c`, unless a later revision is explicitly selected. This is a benchmark consumer, not a runtime dependency.

## 1. Product and research requirements

### 1.1 Product

A small standalone evaluator for CORE on an already-in-memory causal LM, suitable for pausing and resuming pretraining. Primary consumer: GPT-Lab. Other supported native causal models (initially HF-style causal LMs) must use the same evaluator. Do not load a new model inside evaluation; do not require a separate generation server, training framework, or GPT-Lab import in `src/`. Preserve the model's training/eval state and any temporarily patched functions even on exceptions.

A single public evaluation interface accepts a model adapter, tokenizer, dataset artifact/config, device, sampling budget, batch limits and explicitly selected attention/scoring mode. It returns standard CORE and per-task results. Exact public signatures belong to P1; do not invent incompatible interfaces independently. Keep optional audit details separate from the timed hot path.

### 1.2 Core algorithm — the primary research objective

For multiple-choice answers with identical causal prompt tokens, pack the prompt and answer branches in one contiguous sequence. Run one native transformer forward over unique tokens per batch. At each layer compute prompt Q/K/V, normalization, attention, MLP and residual states once; compute branch states once. The only modified connectivity is attention. Other token-wise computations remain native.

Example: `[P, A, B, C]`. P queries see causal P. A queries see P and causal A, B sees P and causal B, etc. Independent questions/rows cannot see each other. Branch-local positions reset after each shared prompt, not after the preceding sibling. Attention outputs must equal independent teacher-forced rows within the agreed numerical contract.

The dedicated attention operation receives **original contiguous unique Q/K/V plus compact branch/position metadata**. Its kernel visits only visible K/V ranges, uses online softmax across them, skips fully masked tiles and masks partial tiles. No expanded branch K/V, per-branch gathered prompt tensor, page-table conversion, boundary-page copying, persistent generation cache, separate prefix-prefill forward or materialized dense attention mask in this dedicated path. Those are different experimental comparators. No assumption of exact alignment at token, page or tile boundaries. Parallelize query tiles where possible; 'sequentially packed' describes logical order, not serial GPU execution of all branches.

Use FA3/FA4/Metal's existing optimized machinery rather than rewriting the matrix multiplications, softmax or memory pipeline. On Hopper reuse WGMMA, TMA where applicable, warp specialization, online softmax and native scheduling. FA4: investigate actual `mask_mod`, `score_mod`, sparse block metadata and supported SM90 execution. MPS: use a genuine Metal kernel, independently evaluate against native MPS SDPA and existing Metal FlashAttention. MPS is NOT a proxy for H100. More GPU architectures may be supported later only when qualified. Keep a portable Torch correctness oracle; it may gather internally for simplicity, but that is not the custom kernel implementation.

### 1.3 Three independent workflows

1. `src/core_eval/`: installed runtime, artifact loading, tokenizer-specific preparation/cache, Rust loading, batching, model forward, scoring, aggregation. No dataset rendering/building or bespoke kernel compilation during runtime or installation.
2. `dataset/`: one-time tokenizer-independent stock CORE rendering, manifest and (later) embedding ranks. Render once per revision/config, stage HF Datasets-compatible artifacts, publish only when redistribution rights are established.
3. `kernels/`: standalone HF Kernels projects for shared-prefix attention and output scoring. Compile/build once per supported target/config, qualify locally before publication, pin immutable revisions at runtime. Use official kernel-builder; FA4 noarch/CuTe DSL may have upstream runtime JIT, which must be disclosed and timed separately from warm execution. Do not promise AOT for a DSL that is not AOT.

### 1.4 Numerical and statistical contract

- Preserve stock upstream CORE order, cap semantics, few-shot draws, rendering, tokenizer BOS/delimiter/continuation handling, scoring spans and task random baselines. No answer leakage, changed examples or crop policies disguised as speedup.
- MC/schema: mean normalized conditional NLL over the actual scored answer tokens; first option wins an exact tie. LM: native greedy vocabulary argmax must match every scored continuation token. Preserve vocabulary trimming, bias, softcap, projection and loss precision. Exact NLL and candidate-only ranking proxy are different quantities.
- Standard centered task score `c_t = (a_t - b_t)/(1 - b_t)`; standard CORE `mean_t(c_t)`. Correct global numerator/denominator and task aggregation in distributed runs (including uneven or empty rank shards); no averaging rank averages. Record which tasks/examples were actually evaluated.
- Single-token options sharing the same predictor state can rank via negative candidate logits; the normalization cancels **only** across that state. Exact mode computes one full-vocab LSE per unique predictor state. Arbitrary multi-token/schema states need conditional normalization; LM needs argmax. Do not accidentally execute the full output head just to intercept hidden states, or run the trunk twice for LM. Deduplicate selected predictor positions where safe.
- Stratified sampling and population-weighted CORE are separate opt-in research features, not replacements for stock CORE. See R1/R2.

## 2. Engineering, resource and evidence rules (apply to every task)

- Prefer the smallest working code for each agreed behavior. Reuse an existing operation or upstream API instead of wrapping/reimplementing it. Add no speculative provider registry, generic compatibility framework, workflow engine, duplicated CLI, abstraction layer or numbered step scripts. Do not make LOC reduction a separate optimization goal; nevertheless inspect new LOC and justify all new paths against the clean target branch. Remove redundant code in the owning task rather than work around it. No placeholder production implementations that merely report support.
- Before an unresolved design, API, dependency, workflow or testing decision, present one concrete next choice with options, tradeoffs and recommendation; wait for the user as specified in AGENTS.md. Do not ask again for a settled choice. Continue other independent work. Coordinator handles shared decisions once and communicates them to affected workers. Task splitting is allowed; scope expansion is not.
- Use small deterministic behavioral tests, preferably extend the test module owned by that task family. Do not add a test file for each tiny change, source-presence checks, tests that validate only dispatch strings, or large redundant suites. Test the actual data/outputs. Run relevant checks. Report hardware skips distinctly, never as kernel correctness. Use an independent reviewer for substantial work.
- Local model limit: at most 2 layers, d_model/depth aspect <=32, <=2 query heads, logical context <=258, <=4 input rows per forward including expanded options. Microbatch and reassemble without changing scores. Enforce actual padded and packed physical widths separately from logical context; choose a legal packed token budget within model position/mask capacity and local memory constraints. Never silently disable a limit for an oversized question. Record crops/skips and denominators. Kernel-only fixtures may exercise required head dimensions independently, but must remain small; no larger local model loads. Larger models, batches or full model benchmarks need separate authorization.
- No H100 provisioning, remote compute or CUDA execution without explicit user authorization. Local Metal/MPS and CPU verification are allowed. CUDA source preparation, static inspection and build-only verification may be done if the local toolchain exists and within constraints; compilation does not intrinsically require a GPU, execution does. Don't install costly dependencies, provision hardware or publish to the Hub on your own. Serialize MPS performance runs; concurrent agents must not run compute-heavy tests during a timed experiment.
- Temporary paths: each worktree uses `.tmp/codex/<task-id>/` for disposable scripts, logs, downloads, binaries, environments and intermediates; M2 results `.tmp/codex/benchmarks/m2/`. All ignored, no committed model weights, raw dataset dumps, prepared caches, generated build outputs, local benchmark result summaries or secrets. Commit minimal reproduction commands, source, needed lockfiles and support status. Clean only files you created once no longer needed. Use isolated environments or non-editable dependencies; shared editable installs can point at the wrong worktree. Give each Rust/CUDA build a separate target/cache directory.
- No unapproved publication, and no dataset redistribution without actual verified rights (presence of a LICENSE file alone is insufficient). Use the user-authorized HF namespace; do not invent a production repo ID as if available. Artifacts remain staged if publication is blocked.
- Every task handoff must state inspected, implemented, executed and verified separately. Full diff against assigned base and later integration target, changed paths, net LOC, commands and actual outcomes, evidence of parity, pending checks, deviations, blockers. No claims of performance or full completion without supporting evidence.

## 3. Coordinator protocol — parallel work without collisions

### 3.1 Scheduling

P1 is the first implementation prerequisite. Start read-only K0-FA3, K0-FA4 and K0-METAL upstream investigations immediately, in parallel with P1; they do not modify any files. Stock CORE and native model source inspection can inform P1 without waiting for kernel decisions. Complete only the minimal common contracts; freeze each contract once approved, not a massive up-front architecture. Workers do not wait for unrelated GPU execution. Use at most three active implementation workers on the local Mac. Light read-only inspections and reviews may run within resource limits.

Use the dependency registry below as a DAG. A task is ready only when its required contracts are approved, its code prerequisites are reviewed/merged (read-only prerequisites done), its design decision is settled, and none of its exclusive paths is owned by an active task. A parent group label is not an extra implementation task. Do not assign multiple workers to the same module. Split further if a task mixes independent hypotheses, but update the registry first. Never send 'do Goals 2–7' to a worker that has no context.

When a worker is blocked on an unresolved interface or toolchain, record the precise blocker, release unused resources, assign another ready task. Do not make workers fill gaps by writing stubs, duplicate adapters or local private APIs. Cross-task blockers go to coordinator. Hardware absence blocks execution/qualification, not independent source preparation, local correctness or other backends. If an upstream API cannot implement the required semantics on SM90, record the exact limitation; do not replace the required experiment with a different algorithm and declare it complete.

For the correctness review follow-up, group work under evaluator correctness, data correctness, and kernel/benchmark readiness. Use the individual task boundaries below to assign review-sized changes. Serialize ownership of `scoring.py` from native precision and LM projection to installed CUDA loading, `evaluator.py` from evaluator fixes through rank scoring to R2, and `benchmarks/gptlab.py` from tokenizer integration through native adapter fixes. Record each handoff before the next writer starts.

The coordinator keeps the finding checklist with before/after evidence and unverified checks under `.tmp/codex/`, reviews full diffs, independently verifies behavior, and integrates reviewed tasks. After interruptions, reconstruct HEADs, worktree status, active ownership and pending findings before resuming. Keep fixes in their owning modules and reuse CUDA host code from the runtime without compilation. Keep GPT-Lab's environment and other repositories untouched. Isolated mock diagnostics give no integration evidence. Apply the existing local resource and temporary-file limits and check in only for unsettled design decisions. Compression, K3b, FA4 packaging, publication and GPU execution are outside this follow-up.

### 3.2 Worktrees and PRs

Coordinator only: check git status, branches, active worktrees and latest origin/master. Starting master is already clean of old implementation. Do not stash, overwrite or delete unrelated user changes. Ensure revised TODO and AGENTS are present on the greenfield planning baseline before delegation. Commit agreed contracts in a normal focused PR if needed. No cleanup or archival PR.

For each ready code task, use an exact new-master SHA containing all prerequisites. Example (replace TASK and BASE; choose an unused sibling directory):

```sh
git fetch origin
BASE=$(git rev-parse origin/master)
git worktree add -b rewrite/<TASK> ../core-eval-<TASK> "$BASE"
```

Workers get their own branch and physical worktree, not just a separate agent session in the same directory. Check actual `pwd`, branch, HEAD, ownership and clean/unrelated state before writing. Native Vibe subagents may inspect/review; only use them for implementation if verified isolated worktrees are supported. If the coordinator cannot launch independent Vibe sessions, provide exact worktree/session commands and a self-contained assignment prompt for the user to launch. Never claim background execution that did not start. Do not build an orchestration service in this repository.

One task, one branch, one worktree, one PR. Worker commits only task-owned changes. No worker edits master, another branch/worktree, merges, rebases, force pushes or changes shared contracts without coordinator authorization. A worker that needs another path requests ownership; coordinator waits for the current owner, assigns an explicit follow-up, or splits the integration. No worker edits TODO, AGENTS, README, pyproject, common exports, common kernel build/bindings or lockfiles unless specifically assigned. Coordinator owns those shared paths and serializes their changes.

Review: worker reports evidence, coordinator inspects entire PR diff, checks original scope and acceptance, requests minimal fixes, obtains independent review as appropriate. Integrate against current new master with no lost work. Resolve dependencies through normal reviewed PRs; no mega-merge of unreviewed parallel branches. Merge only with required approvals. If user has not authorized merging/publishing, leave the PR ready for review. After merge update registry and release paths. Retain worktrees until their PRs are reviewed and user changes safe; don't delete a worktree with unrelated work.

### 3.3 Handoff template (use for EVERY worker)

Keep the launch prompt within the agent's prompt limit (for Vibe, <=4000 characters); use this file as the detailed specification. Include the relevant actual requirements, not only task IDs. Instruct the worker to read AGENTS, this section, the assigned task and agreed contracts from its own worktree. If details are omitted from the short prompt, they must exist in the committed task spec available to that worker.

```text
Implement <ID> only, a greenfield task (no legacy compatibility).
Repo / base SHA / worktree / branch:
Owned paths and prohibited paths:
Required merged prerequisites and contract versions:
Objective and concrete requirements (include relevant user instructions):
Settled design decisions and unresolved decision checkpoint (if any):
Explicit exclusions:
Acceptance checks, resource limits and evidence to report:
Commit/PR instructions:
Do not start other tasks. Stop at scope conflicts; coordinator handles integration.
```

Coordinator's record for each task: ID | owner | branch | worktree | base SHA | owned paths | prerequisite commits | status | PR | checks and evidence | blockers | review/merge decision. Status values: `pending`, `ready`, `in_progress`, `blocked`, `review`, `merged`, `done` (read-only/design). Maintain hardware qualification separately (`not_run`, `blocked`, `passed`, `failed`) per backend/variant. A source PR may be reviewed without hardware qualification if accurately labeled experimental; do not advertise an unqualified backend as supported. Only coordinator changes registry state.

## 4. Target files and dependency registry

Suggested minimal structure, not an instruction to create empty files or premature scaffolding:

```text
src/core_eval/{__init__,evaluator,data,layout,model,attention,scoring}.py
rust/                       # one runtime loader extension
dataset/{build,rank}.py      # rank only for opt-in follow-up
kernels/shared_prefix_attn/ # one logical op, backend-specific source folders
kernels/output_scoring/    # separate op project
benchmarks/run.py           # common runner, modes/arms, no numbered scripts
benchmarks/gptlab.py        # only GPT-Lab glue
benchmarks/reference.py     # optional if independent reference/comparators need it
tests/                      # small tests by owned module/task family
```

Actual file names/signatures follow P1. Use official kernel-builder source layouts, not arbitrary package conventions. If one project cannot mix FA4 noarch and compiled Metal/CUDA in the actual builder, agree the smallest supported arrangement with the same logical operation. Do not duplicate the runtime pipeline. Common files are owned by coordinator; backend sources and isolated tests have distinct paths. Tests within the same module are handed off serially. Table ownership is exhaustive for concurrent writes; shared-path amendments need explicit permission.

| Task | Required predecessors | Exclusive implementation ownership | Initial status |
|---|---|---|---|
| P0 | — | None: already-clean baseline | done |
| P1 | P0 | Coordinator: contracts in TODO, minimal package metadata/exports | done (C1–C7 frozen in §14) |
| K0-FA3 | P0 | Read-only upstream FA3 inspection | in_progress (agent k0-fa3) |
| K0-FA4 | P0 | Read-only upstream FA4 inspection | in_progress (agent k0-fa4) |
| K0-METAL | P0 | Read-only upstream Metal/builder inspection | in_progress (agent k0-metal) |
| D1 | P1 dataset contract (C1) | dataset/build.py, tests/test_dataset.py | merged (PR #6, squash a4f9b7b) |
| L1 | P1 layout contract (C2/C3) | src/core_eval/layout.py, src/core_eval/attention.py (Torch oracle only), tests/test_layout.py | merged (PR #3, squash 3cdddea) |
| A1 | P1 model contract (C4) | src/core_eval/model.py, benchmarks/gptlab.py, tests/test_model.py | merged (PR #5, squash 8bc3216) |
| S1 | P1 scoring contract (C6) | src/core_eval/scoring.py, tests/test_scoring.py | merged (PR #4, squash 7c8ebdb) |
| D2 | P1 data contract (C1/C2) | src/core_eval/data.py, rust/, tests/test_data.py | merged (PR #8, squash ca0eec3) |
| D3 | D1, D2 | data.py + dataset compatibility/integration tests by explicit handoff | merged (PR #12, squash 46ae601) |
| E1 | D3, L1, A1, S1 | src/core_eval/evaluator.py, tests/test_evaluator.py | merged (PR #16, squash 1191568) |
| E2 | E1 | src/core_eval/evaluator.py, tests/test_evaluator.py; plus APPROVED HANDOFF: window normalization in model.py + benchmarks/gptlab.py | merged (PR #18, squash 69f24cb) |
| K1 | L1, K0-FA4 | FA4-specific mask implementation/isolated tests in shared attention project | merged (PR #11, squash c266005; GPU parity prepared-not-run) |
| K2a | L1, K0-FA4 | FA4-specific sparse tile metadata and same test family | merged (PR #13, squash 2ef3792) |
| K2b | K1, K2a | FA4-specific sparse execution and same tests | merged (PR #15, squash abe6e4c; GPU parity pending) |
| K3a | L1, K0-FA3 | Read-only FA3 design checkpoint | done (design record below; K3b awaits user approval) |
| K3b | K3a approved | FA3-specific source and isolated tests | pending |
| K4a | L1, K0-METAL | Metal-specific source and isolated tests in kernels/shared_prefix_attn | merged (PR #9, squash c8df5cb; experimental, MPS correctness verified, AOT export pending K5) |
| K4b | K4a, applicable local kernel build | Same Metal paths; isolated parity/benchmark evidence, serialized MPS time | pending |
| S2a | S1 | CUDA output kernel candidate operation source/tests in kernels/output_scoring | merged (PR #10, squash 8e96bf1; GPU checks pending) |
| S2b | S2a (merged) | Same output kernel files; exact/streaming operations | merged (PR #14, squash 0a22b58; GPU checks pending) |
| K5 | P1, relevant source task | Coordinator: shared bindings/build/lock/exports/loaders, per-backend small PRs | merged narrow slice (PR #17, squash 21e59f4: schema-validated project configs; builds/loading pending) |
| I1 | E2, relevant K5 (merged; K4a Metal source merged) | attention.py, model.py/evaluator.py integration, scoped tests | merged (PR #22 dee89fd Metal; PR #28 51e4303 fa4 dispatch; evaluator allow-list fix on master; FA4 artifact execution pending H100) |
| I2 | E1, S2a/S2b + relevant K5 (all merged) | scoring.py/model.py/evaluator.py integration, scoped tests | merged (PR #24, squash a70388b; CUDA parity prepared-not-run) |
| B0 | E1 (merged) | benchmarks/run.py, optional reference.py | merged (PR #19, squash f2d4d7a) |
| B1 | B0, E2 (both merged) | Same benchmark paths (benchmarks/run.py), add reviewed arms incrementally | merged (PR #20, 9b6281f, packed CPU/MPS; PR #27, 0a5fc91, CUDA CLI and kernel arms prepared) |
| Q-METAL | I1 Metal (merged), B1 arms (merged) | Local qualification only; no source edits during timing | merged (PR #23, squash e598222; M2 passed: parity 9.5e-7, CORE identical, real kernel dispatch; AOT arm pending toolchain) |
| Q-H100 | Relevant I1/I2, B1 arms; authorization for execution only | Prepared qualification commands (benchmarks/QH100.md); execute only when authorized | merged prep (PR #25, squash 4f49bab); execution blocked on user GPU authorization |
| R1 | D1 | Separate worktree: dataset/rank.py, tests/test_rank.py | merged (PR #7, squash 9d27117) |
| R2 | R1, E2, D3 (all merged) | data.py/evaluator.py, tests/test_evaluator.py by exclusive handoff | merged (PR #21, squash 01f3eba) |
| R3 | R2, B1 and suitable checkpoints (merged) | benchmarks/run.py by exclusive handoff or analysis using existing outputs | merged runner (PR #26, d39f29f); corrected sampling analysis verified on the tiny CPU fixture |

Dependencies mean reviewed merged code, except read-only/design tasks. K0 is the group of the three read-only inspections. K2 is K2a+K2b, K3 is K3a+K3b, K4 is K4a+K4b, S2 is S2a+S2b. K5/I1/I2/B1 are incremental: do not wait for all hardware backends. K5 can establish approved shared project configuration before backend implementation if needed to compile locally; serialize common file ownership. A proven upstream limitation may block one backend without blocking others. Q-H100 is not a dependency of any unrelated source task. R2 must not edit runtime files concurrently with E2/I1/I2; R1 can proceed in parallel with them. B1 only adds applicable arms, not another runner. A task family shares its test module; if separate isolated test paths are necessary, coordinator approves those in the handoff.

**Example schedule, not a fixed barrier:** P1 + K0 read-only inspections; then D1, L1, A1; as workers finish, start S1 and D2 on frozen contracts; D3/E1 then E2 while K1/K3a/K4a and S2a run independently. K2a can be designed alongside K1 but may not edit the same FA4 files at the same time (split ownership explicitly or wait). B0 starts on E1, R1 starts on D1, K5/I1/I2 integrate each reviewed backend as ready. MPS qualification reserved a quiet time slot. H100 remains prepared/pending authorization. Coordinator chooses the actual schedule from readiness and path ownership, not a mandate to run every task at once.

## 5. P1 — minimal contracts and clean installable baseline

**Owner:** coordinator. **No other implementation task owns these decisions.** Do not design a complete framework. Ask the user only for choices genuinely unresolved, one next concrete choice at a time; a choice may be deferred until a dependent task needs it. Pin original nanochat CORE behavior and actual target model versions. Allow workers to inspect upstream independently. Freeze the smallest compatible contracts below in this section (or an appended decision record) before assigning affected writers. The following are semantic requirements; exact Python names and types are to be agreed, not assumed settled.

| Contract | Minimum content to settle | Unblocks |
|---|---|---|
| Rendered row | Task label/type, stable example ID/source index, original order, full task population, rendered MC/schema alternatives or LM prompt/full, gold, demo IDs, continuation delimiter, random baseline; config + revision and manifest/hash format | D1, D2, R1 |
| Prepared records | Flat token IDs, row/example offsets, start/end score spans, gold/ID/task, lengths/crop metadata; tokenizer/context/cache identity; one format and Python/Rust read contract | D2, L1 |
| Layout | Row and packed input IDs, logical positions, compact segment spans/path and per-score predictor/target mapping, microbatch reassembly, actual width/row budget; metadata ownership/lifetime | L1, A1, K1–K4 |
| Model adapter | Existing model/tokenizer input, one native trunk forward with selected hidden states and native selected head, declared supported model features, attention call substitution/restoration; native parameters and head compute semantics | A1, S1, E1/E2 |
| Attention op | Q `(T,Hq,D)`, K/V `(T,Hkv,D)` or one equivalent fixed batch-axis convention, branch span/position tensors, per-layer scale/window/softcap; shape/dtype/device rules; output same query ordering; no page/gather API in dedicated operation | L1, K1–K4, K5 |
| Scoring | Unique predictor states, mapping to target IDs/spans, exact per-token NLL and/or LM argmax, single-token rank-only result with explicit kind; one reduction to decisions | S1, S2, E1/E2 |
| Public evaluator | Dataset/config + tokenizer/model adapter/device; cap, row/token limits, strategy/backend/strict settings; standard CORE/per-task aggregate and opt-in audit; actual dispatch evidence | E1/E2, B0 |

**Status: all seven contracts are frozen as decision records C1–C7 in §14 (P1 commit on master). They are ready and unblock the listed tasks; deferred micro-choices are listed in the same record.**

Prefer ordinary functions/dataclasses or typed tensors over registries/protocol hierarchies. Decide whether an explicit adapter capability is required by real native models; do not make a generic framework for hypothetical architectures. Worker tests can use agreed tiny fixtures and directly import their owned modules until package exports are integrated. Do not introduce placeholder modules solely to let imports succeed. A minimal package metadata PR may remove stale legacy package-data entries and select approved dependencies; workers request dependency changes instead of editing `pyproject.toml` independently. No implementation parity requirement to old master. Record approved signatures, choices, dependency versions and their commit SHA; mark each contract ready. Start ready independent tasks without waiting for all kernel design decisions.

## 6. Dataset and runtime data tasks

### D1 — Offline stock CORE renderer

**Deliverable:** `dataset/build.py`, a standalone one-time build command and deterministic manifest. **Owns:** dataset/build.py and dataset tests. **Depends:** P1 rendered-row contract, pinned upstream reference.

- Inspect original CORE bundle/evaluator, including task configuration, seeded shuffle, cap application BEFORE few-shot draws, demonstration exclusion of current question, templating, exact whitespace/delimiters and random baselines. Do not assume prompt rendering is interchangeable across caps. Use cap16, cap500 and full stock-compatible configurations. Earlier bundle counts were 352 / 9,345 / 91,037 examples; verify against the pinned source rather than hard-coding those numbers.
- Stable question ID derived from original task/source identity and original example index, before shuffle/cap. Retain ordered choices, gold and task type, demo IDs, rendered MC/schema strings and LM prompt plus full string, task metadata, full population N_t and random baseline b_t. No tokenizer-specific IDs or pretokenization in published dataset. Keep question/context text suitable for later rank computation without leaking gold labels. Ensure exact source/render identity across repeated builds.
- Stock full configuration contains frozen full-population prompts and can be reused by future stratified selection. Stock capped configurations preserve their own cap-dependent demos. Do not generate separate rendered copies for every possible stratified cap or embedding model.
- Use the smallest interoperable HF Datasets representation consistent with the agreed runtime/Rust contract (e.g. Parquet plus necessary manifest; if an additional transport representation is justified, document why and avoid gratuitous duplicates). Manifest includes schema version, source revision/hash, task counts, config cap, full population, file hashes, deterministic dataset fingerprint. Distinguish content fingerprint from actual HF Hub commit SHA.
- Provide reproducible staging and publication instructions; verify rights task-by-task and actual destination authorization before any publication. Publication is not part of this source task. Do not download or commit large outputs without need.

**Acceptance:** compare exact rendered rows/IDs/demo IDs/golds/baselines against independent pinned stock preparation for each supported configuration, including tiny caps, full task, LM/schema and uneven task sizes. Record actual compared counts/mismatches. Test deterministic build and tamper detection on tiny fixtures. Full rendering is CPU work; if actual source download/size/license prevents running it, record pending validation honestly. No inference needed.

**Exclusions:** runtime cache, Rust, model integration, embedding clustering, artifact uploads.

### D2 — Runtime prepared format and Rust loader

**Deliverable:** one versioned prepared format and one normal optimized Rust reader, with Python reference/fallback. **Owns:** `data.py`, `rust/`, data tests. **Depends:** P1 rendered/prepared contracts; can implement from tiny agreed fixtures concurrently with D1. No need to wait for full dataset rendering.

- Runtime consumes already-rendered rows from local artifact or revision-pinned Hub snapshot. Pin and verify dataset repository type and exact immutable Hub revision; use dataset APIs, not `model_info` for datasets. Reuse snapshot path for runtime loading. Don't create separate Hub loader whose results cannot be consumed by the evaluator. D3 handles cross-workflow integration.
- Tokenize as stock does, derive continuation boundaries from original tokenization, preserve BOS, padding, answer order and start/end spans. A scored token at index i is predicted by i-1; no negative predictors. Preserve crop behavior from the chosen stock reference and explicitly handle unscorable/cropped spans. Document how LM/schema and multi-token alternatives are represented. Validate max context and cap/config compatibility before scoring.
- Prepared-cache fingerprint covers dataset content/config/revision, tokenizer identity (including vocabulary/special tokens/settings), context/crop policy, format/preparation version, and any factor changing token IDs/spans. Rank-only changes must not invalidate unchanged full prepared rows. Cache lookup occurs BEFORE loading/parsing rendered examples or tokenizing; cheap manifest/cache identity reads are fine. No repeated full raw-data scans on a warm hit. Avoid stale sidecar assumptions that treat mutable input files as immutable.
- One prepared serialization format readable by Python and Rust. Rust is a mandatory implementation deliverable, not an optional future optimization; its availability and actual use are reported. Do not write both `.pt` and `.corebin` for the same record content. Prefer flat arrays/offsets that can feed collation without reconstructing huge Python nested lists; check actual allocations/ownership. Validate sizes, bounds, format version and integrity. Atomic writes and correct concurrent reader/writer behavior (including interrupted writes and invalidation). Don't overengineer a general data engine.
- Runtime install must not build CUDA/Metal kernels. Rust extension packaging/build instructions are separate and reproducible; coordinator approves dependencies/build approach. Use isolated cargo target directories. No hidden compilation triggered during evaluation. Python reference path may be used for portability and correctness; strict Rust benchmark must not silently fall back.

**Acceptance:** tiny local roundtrip, exact prepared token IDs/spans/golds/IDs, same bytes/semantics read by Python and Rust; cache hit bypasses parsing/tokenization (instrument actual call counts), changed fingerprint invalidates; malformed/incomplete input rejected; collation from the same flat records. Measure warm loader + collation matched on actual records, distinguish Rust importable vs Rust invoked, include conversion time. No performance claim from pure parser microbench alone.

**Exclusions:** dataset rendering, layout scheduling, new cache formats, embedding generation, GPU optimization.

### D3 — Data workflow integration

**Deliverable:** actual staged dataset -> runtime -> prepared cache -> Rust/Python read and collation contract. **Owns:** `data.py` and focused integration assertions in existing data/dataset tests after D1/D2 handoff. No concurrent writer to these files.

- Build a tiny stock-compatible artifact with the real D1 builder, read it through D2, verify exact stock-derived prepared records and repeat warm hits. If using HF `snapshot_download`, validate repo_type='dataset' and revision, with local artifacts providing the same manifest semantics; do not require publication to test. Prefer standard HF tooling to a second fetch/verify framework. Confirm user-facing cap16/cap500/full mapping and full population preserved.
- Measure local cold preparation, warm loading and collation on identical records; record actual Rust dispatch and fallback. Keep prepared caches ignored. Correct any contract mismatch by changing the owning module with coordinator approval, not by adapters that duplicate serialization.

**Acceptance:** documented reproduction command for staged local artifact; exact records and verified warm cache bypass, both reader paths, integrity/cap mismatch handling. A prepared dataset can feed E1 without raw bundle access. Dataset publication remains blocked until rights are clear.

## 7. Layout, native model and scoring tasks

### L1 — Ordinary batching, contiguous shared-prefix layout, Torch oracle

**Deliverable:** small layout module and portable attention reference. **Owns:** `layout.py`, `attention.py` (Torch only), layout tests. **Depends:** P1 layout and prepared contracts.

- Ordinary rows: flatten answer alternatives across questions, plan cross-question batches with row/token/width limits, right padding that cannot alter valid causal positions, mapping from flattened row to question/option, reassemble oversize questions across microbatches. Account for actual rows after expanding choices. Empty/short/unequal answers and LM/schema retain correct score spans. Do not skip examples to make batching appear fast.
- Shared layout: use common actual cropped token prefix, not merely common text; preserve original scored spans even when some matching tokens are scored or some options have unscored suffix tokens. If sharing is not semantically valid, use independent rows with explicit semantics. Prompt/suffix layout contains each shared prefix once, branch-local logical positions, compact source spans/path, score map. Different questions and independent rows remain isolated. Do not require per-token gathered K/V metadata for dedicated kernel; prefer compact segments and optional per-token IDs/positions for masks. No page tables in main layout contract.
- Map original answer token IDs and predictors exactly, including one-token options whose predictor is the final prompt token; a shared predictor can serve many target IDs. Ensure position 0 never predicts a negative index. Score only the declared start/end interval, not every tail by assumption. Apply row/width bounds to all forward strategies, not just ordinary batching; split/partition or use a valid bounded alternative with explicit accounting.
- Torch oracle computes mathematically correct causal attention over root-to-branch paths. It may gather K/V or use a dense reference mask for small tests, but no such conversion enters the dedicated kernel contract. MHA/GQA (head mapping, no fake MHA-only behavior), native scale, attention softcap before softmax, logical sliding window and bottom-right causality for suffix queries. Mask all siblings/other questions. Use actual supplied scale, not a guessed value when a model specifies a different one. Reject unsupported window/position/attention features clearly.
- Prove logical packing independently of its own metadata: construct expected token/position/score maps directly from original rows and compare. For every segment compare attention outputs to an independently computed full causal row using the original sequence; perturb a sibling and another question. Include unequal/one-token branches, nonaligned lengths, independent schema/LM rows, GQA and nondefault scale/softcap/window. Use valid LM spans (start >=1). A metadata-shape assertion is insufficient.

**Acceptance:** deterministic small CPU tests of actual packing/scoring positions and attention numerical outputs, sibling isolation and limit enforcement; the new contract consumed by A1/E1/E2 and hardware tasks. No actual CUDA/Metal implementation. One simple oracle, not multiple duplicate implementations.

### A1 — Minimal native model adapter

**Deliverable:** existing native model integration with selected hidden-state/head support and attention override capability. **Owns:** `model.py`, `benchmarks/gptlab.py`, model tests. **Depends:** P1 adapter/layout/scoring contracts. Can use tiny test fixtures before L1 is merged; do not implement L1 inside adapter.

- Inspect actual native model code and forward behavior. GPT-Lab reference `3a2b132`: normal attention takes/returns `(B,T,H,D)`, not `(B,H,T,D)`; HF attention registry normally uses `(B,H,T,D)` inputs with model-specific return layout. Confirm actual versions before transposing. Do not guess from tensor rank. Preserve native RoPE application and Q/K normalization before kernel entry. Preserve native causal/sliding windows, actual supplied attention scale, attention softcap if supported, and GQA. Do not override model scale with `1/sqrt(d_head)` if native supplies another value. Handle RoPE config `rope_type` as well as `type`; reject dynamic/unsupported length-dependent positions, absolute-position modes or other unsupported semantics before forward rather than silently warn and proceed. Support only demonstrated models/semantics, not every HF architecture.
- Wrap or use minimal native trunk API to obtain selected predictor hidden states without executing the full vocabulary projection. Avoid hooks that capture hidden then still call the original full head. Preserve final normalization, embeddings, residuals, MLP, bias, tied weights, native head postprocessing, loss semantics. Preserve dtype/autocast actual projection compute/output dtype, which need not equal weight-storage dtype. GPT-Lab uses `config.softcap` for logits, applied before FP32 loss/upcast (check the actual selected forward), not a guessed `logits_softcap` field. HF has model-specific final-logit softcap/trim behavior; explicitly describe supported metadata and reject unsupported cases instead of silently assuming GPT-Lab's rules apply universally. Keep native selected head as the correctness baseline.
- One native transformer forward per batch, return required selected states/logits without repeat trunk calls. Ordinary and packed modes share adapter; GPT-Lab-specific glue lives only in benchmarks/gptlab.py. Allow public evaluator to pass each batch's layout/positions through the approved capability; don't create a second GPT-Lab evaluator or wrapper permanently bound to one layout. Native attention override must be restored on normal and exceptional exit, along with eval/train state and any native hooks/configuration. Packed physical width must fit actual model capacity or be rejected/bounded; logical position reuse alone does not guarantee a native model accepts an arbitrarily long tensor.

**Acceptance:** use real tiny causal transformers within laptop limits, compare selected output to native full forward for identical inputs and positions. Instrument full head call/shape and trunk count; prove hidden capture skips full projection. Verify exception restoration. Exercise ordinary and injected attention contract with actual shapes/parameters. E2 handles full integration parity, not a duplicate end-to-end evaluator here.

**Exclusions:** output scoring math/kernels, layout implementation, distribution, benchmark runner, large checkpoint loads.

### S1 — Output scoring math (Torch/native baseline)

**Deliverable:** minimal scoring primitives plus deterministic reductions. **Owns:** `scoring.py`, scoring tests. **Depends:** P1 scoring/head contract. No custom hardware kernels yet.

- Exact arbitrary-position scoring: native selected projection + cross entropy as baseline; compute only selected predictor positions, normalized conditional NLL at each actual target. Native LM vocabulary argmax; use same forward/head results when possible. Multi-token/schema scores average over their actual answer tokens. Different predictor states have different normalizers; never rank them by unnormalized target logits, even if caller selects rank mode.
- Shared-state single-token options: one unique hidden state per prompt, project only candidate weight rows for rank-only. Exact mode full trimmed-vocab LSE computed once per unique state, reused across candidate targets. Distinguish result kind `nll` vs `ranking_proxy`, preserve candidate order and first-option tie behavior. Exact scores and candidate-only proxy can differ by an additive constant; do not compare absolute NLL drift for a proxy. Use winner agreement and additive-invariant score gaps/margins. Near ties may flip due to rounding and must be measured, not hidden.
- Head contract from native adapter: actual valid vocabulary, weight and optional bias, projection/softcap compute and rounding semantics, output dtype then loss precision. Reject unsupported quantized/nonlinear/mixed precision configurations unless explicitly supported. Use actual native selected head rather than reinventing unsupported behavior. No generic guessing from arbitrary model attributes in scoring module. Preserve native argmax and loss even for padded vocabulary or softcap. Keep Torch implementation correct and small; no unnecessary vocabulary normalization for candidate-only ranking.
- Batch candidate rows across questions; avoid per-option host sync. Reduce on device and transfer minimal aggregates, optional audit details separately. No duplicate operations or scoring modes merely to expose the same mathematics. Preserve explicit selection of native reference.

**Acceptance:** deterministic counterexample where unnormalized multi-token scores would choose a different answer; exact native parity including trimmed padded vocab, bias, BF16/head compute dtype and softcap, first ties and LM decisions. Instrument one LSE per unique shared state, zero LSE for rank mode. Verify heterogeneous choice counts, empty safe cases, target bounds. Do not add a separate test module per operation.

## 8. Evaluator tasks

### E1 — Working ordinary CORE evaluator

**Deliverable:** first functional installed package with stock independent-row reference and cross-question batching. **Owns:** `evaluator.py`, evaluator tests. **Depends:** D3, L1, A1, S1. Coordinator integrates exports and approved package dependencies separately.

- Consume one prepared dataset/config through the runtime loader, plan bounded ordinary batches, execute model already in memory, score through S1, aggregate by actual question/task IDs. Stock reference may batch one question at a time; optimized ordinary batching must share same scoring/result assembly path. Do not create two evaluators. Set inference/eval mode correctly and restore state. No training-side optimizer/data-order effects.
- Preserve stock cap and full coverage, task order, scored tokens/spans, gold and denominator; explicit skip/crop reporting. Distributed ranks get disjoint stable question IDs; global aggregation uses actual correct counts/totals per task, not average-of-rank-averages. Check no missing/duplicate IDs, including empty ranks/tasks and uneven shards. Keep audit records across ranks when requested; don't assume rank 0's details represent whole evaluation. Standard centered CORE computed from actual task accuracies and stock baselines, not population weighting by default.
- Native selected-position head, candidate exact/rank where applicable, LM decision without repeat trunk; use the S1 contracts. Normal evaluation returns only necessary aggregate fields and actual execution counts. Audit mode captures input identity, spans, selected logits/NLLs/winners and provenance; do not impose per-token `.item()`/`.tolist()` synchronization on timed execution. Evaluation should be callable from a trainer; package no dependency on GPT-Lab or Transformers imports unless approved and necessary for the supported adapter.

**Acceptance:** compare stock upstream preparation and scoring on identical tiny real models/questions; exact sample identities, MC/schema mean conditional NLLs and LM decisions, random-baseline correction and per-task score; compare ordinary single-question vs cross-question batches; correct distributed reduction with deterministic uneven/empty shard fixtures. Verify bound enforcement and actual forward/head counts. Do not treat successful smoke imports as parity. Run scoped CPU tests; MPS tiny-model correctness if available. Full official dataset/checkpoint parity can be staged pending resource limits.

**Exclusions:** new attention implementation, kernel packaging, stratification, benchmark CLI proliferation.

### E2 — Packed evaluator with Torch oracle

**Deliverable:** same public evaluator supports contiguous shared-prefix packing with portable attention. **Owns:** same E1 files after merge; A1/L1/S1 changes require explicit handoff. **Depends:** E1.

- Swap only layout and attention operation in existing native forward. Compute shared prompt states once throughout transformer; maintain branch-local positions, correct score spans and native selected-head contract. Cross-question batching works for packed and ordinary strategies. Use one output scoring/result reduction path; deduplicate shared predictor positions and avoid duplicate trunk forward for LM. Track actual unique vs ordinary token counts.
- Test real tiny HF and GPT-Lab (benchmark adapter) against independent ordinary teacher-forced rows. Verify selected logits, per-token NLLs, mean NLLs, winners, LM decisions, actual input identities, branch-local positions and score maps. Perturb sibling and other question; original native attention restored even if forward throws. Test valid GQA/scale/softcap/windows where supported. Do not claim parity from a DummyLM that never executes attention. Unsupported native configuration must fail clearly or explicit reference fallback, with accurate mode report.
- Keep no page/gather conversion in the dedicated future interface. Torch oracle may gather; that is correctness-only. No CUDA/Metal code here. Retain bounded layout/microbatch behavior including physical tensor width limits.

**Acceptance:** all applicable independent-row parity tests and actual public evaluator integration for both adapters, stock CORE score unchanged under supported packed semantics within agreed numerical tolerance, documented deviations near ties if any. Report actual model calls and head work. Do not add duplicate evaluator wrappers. This establishes the end-to-end logical baseline that later backend integrations must match.

## 9. Attention kernel research — independent backend tasks

### K0-FA3 / K0-FA4 / K0-METAL — inspect actual upstream mechanisms

**Read-only, three independent assignments.** Can run during P1. Deliver a concise source-based feasibility note to coordinator (not a PR or a new tracked research report). Record repository, full commit SHA, file/function/line references, supported operation/shape/dtype/device, dependencies, exact limitations, minimal recommended design. Each agent must examine the actual implementation, not just documentation or an old agent report. No code changes, GPU provisioning or publication.

- **K0-FA3:** inspect Dao-AILab/flash-attention and `kernels-community/flash-attn3`, historical reference `71242fd3e91e5b51a70b75d7b8f418e25d881336`. Determine current actual exported API, tile scheduler/mainloop, physical K/V offsets, TMA eligibility, WGMMA, GQA, causal/window/softcap handling, required scheduler metadata and launch constraints. Identify how direct two-range traversal can reuse the native pipeline; distinguish from paged cache. The inspected historical FA3 stable API rejects `cu_seqlens_k` with `page_table`; its public `flash_attn_with_kvcache` supports `page_table`, `cache_seqlens` and variable-length queries. Verify that contract for the chosen revision if using the stock comparator. Never manually fill a private launch struct merely because a function exists.
- **K0-FA4:** inspect `https://github.com/huggingface/kernels-community/tree/main/flash-attn4`, `https://huggingface.co/kernels/kernels-community/flash-attn4` and actual upstream CuTe DSL source. Resolve a full pin. Verify exact mask callback signature and device-accessible metadata, score modification/softcap, sparse block metadata shape and tile constraints, causal/window semantics, GQA, output layout and supported architectures (especially SM90). Determine whether mask-only and block-sparse modes are usable on Hopper. Do not equate different SM variants or promise Blackwell optimizations on SM90. Note which code is AOT and which is DSL JIT. Recommend reuse of existing masks/scheduling before any kernel rewrite.
- **K0-METAL:** inspect `https://github.com/huggingface/kernels-community/tree/main/metal-flash-sdpa`, its actual MPS API and source, and official multi-backend builder examples (`relu`, Metal projects). Determine the minimal Metal extension for direct branch spans and online softmax, supported Apple M2 dtype/head dimensions, build/export tools and timing controls. A Metal shader is required for the native experiment, not a series of Torch calls. Identify supported common tensor API and what must be hardware-specific. `torch.mps.compile_shader`/`load_metallib` may be considered for development/qualification; don't introduce a runtime compiler outside the agreed workflow.

**Acceptance:** concrete options and tradeoffs backed by actual pinned source. No unsupported API claims. Flag any unresolved design decisions and ask the coordinator to obtain user approval before implementation. Upstream limitations block only affected work; preserve alternative research directions. K0 does not require waiting for a GPU.

### K1 — Minimal direct FA4 branch-aware mask

**Owns:** FA4-specific source + isolated test family only; common build/export files owned by K5. **Depends:** L1 and K0-FA4. **Deliverable:** a minimal correct mask-only FA4 operation over original contiguous unique tensors (source and prepared GPU parity).

- Use actual supported FA4 custom masking with branch membership and logical position metadata. Query key visibility is same question AND same causal segment or shared ancestor, with logical causal/window conditions. No sibling/cross-question access. Do not use global packed indices for causal or sliding windows when logical positions differ. Metadata produced once per batch; native layer configuration passed through.
- Use original Q/K/V with actual FA4 tensor layout/API. Never materialize a production dense mask, expand prompt K/V, create pages or copy boundary pages. Do not implement new MMA, softmax, scheduler or a fake Python mask callback that cannot compile under the chosen DSL. Reuse native score modification for scale/softcap only where supported. Explicitly reject missing semantics.
- Mask-only implementation is deliberately a comparator: it may still execute masked tiles. Do not claim sparse execution until K2b. If pinned FA4 cannot execute the required mask on SM90, document source evidence and mark this Hopper arm blocked; retain correct portable contract and investigate other backend independently. Do not silently use FA2/FA3 and call it FA4.

**Acceptance:** CPU expansion/evaluation of the intended token-level predicate matches L1 independent causal reference across multiple questions/unequal branches/windows. Prepare isolated GPU parity with valid pinned callable and native layout, BF16, supported dims 64/128, MHA/GQA, actual scale/softcap and sibling perturbation; run only available non-CUDA checks. Report exact source capability vs unrun hardware test. No sparse scheduling work in this PR.

### K2a — Sparse tile metadata (CPU-verifiable)

**Owns:** FA4-specific metadata/test paths after explicit handoff from K1; if independent file needed, coordinator assigns it first. **Depends:** L1, K0-FA4. Can design/inspect while K1 runs, but cannot concurrently edit same paths. **Deliverable:** compact metadata that matches the actual FA4 sparse interface.

- For actual kernel query/key tile dimensions classify each pair as fully visible, partially visible (requires element mask), or fully invisible (skip). Handle unaligned prompt/answer boundaries, tiles spanning questions and siblings, unequal lengths, standalone rows, logical sliding window and GQA. Do not assume one segment per tile or page-aligned packing. Fully visible means every real pair is permitted; boundary/padded positions must not leak.
- Generate only metadata needed by supported interface; avoid materializing O(T^2) token mask on production path. CPU oracle may expand a tiny dense mask to verify correctness. Reuse common compact layout; do not introduce a second layout framework. Cache batch metadata per actual tile/window configuration, not per layer when identical. Account for metadata generation and transfer overhead in later timings.

**Acceptance:** for adversarial small layouts, expand full/partial/empty tiles plus mask predicate and prove exact equality with independent token-level connectivity. Assert no allowed pair is skipped, no forbidden pair admitted; compare metadata sizes, actual tile counts. No GPU execution or low-level CUDA changes here. This task must be independently reviewable before connecting execution.

### K2b — Connect sparse tile scheduling to FA4

**Owns:** FA4 source and same isolated tests; handoff after K1/K2a merge. **Depends:** K1 + K2a, supported upstream API. **Deliverable:** sparse branch-aware FA4 path using native execution machinery.

- Pass validated compact sparse metadata and partial-tile mask to actual FA4 operation. Reuse original contiguous Q/K/V, native online softmax, MMA and memory pipeline. Skip fully masked tiles; do not concatenate prompt/suffix K/V or use paged attention. Build/upload reusable device metadata once per batch/config; no per-layer CPU tensor creation for the same layout.
- Preserve mask-only arm as separate hypothesis to isolate the benefit of sparse traversal, sharing code wherever possible. Don't duplicate the evaluator or softmax implementation. Explicitly preserve native parameters or reject unsupported combinations.

**Acceptance:** prepared isolated comparison of mask-only, sparse and Torch oracle using same Q/K/V; valid sparse metadata and invocation verified against pinned source; report executed tile counts vs theoretical allowed pairs, partial tile overhead and memory. H100 timing/parity pending. If upstream SM90 sparse path is unsupported, report blocker rather than creating a speculative low-level replacement. K3/Metal can proceed.

### K3a — FA3 direct packed design checkpoint

**Read-only design task.** Depends L1 + K0-FA3. Present the smallest viable change to FA3 physical offsets/tile traversal over original contiguous K/V, with actual affected upstream files. Inspect whether existing abstractions can express two disjoint visible spans without paged/gathered conversion. Compare minimal upstream extension versus alternate existing API; include tile boundary masks, TMA alignment/stride constraints, correct scheduler metadata, GQA/window/softcap and native stream semantics. Identify exact research hypothesis beyond the stock paged comparator. Obtain user decision before editing. Do not add a duplicate stock paged launcher or rewrite FA3 softmax/MMA. Output a short approved design record in TODO through coordinator, not implementation.

### K3b — Implement approved direct FA3 kernel

**Owns:** FA3-specific source and isolated tests in shared attention project. **Depends:** K3a approved. **Deliverable:** actual direct SM90a branch-aware attention experiment, not a wrapper around paged cache.

- Follow only approved design. Unique contiguous tensors + compact branch metadata; each query tile visits its shared prompt range and own causal range using native online softmax state across both. Skip masked sibling/other-question tiles. Preserve WGMMA, TMA where legal, asynchronous pipeline and warp specialization rather than replacing optimized math. Handle unaligned boundary tiles and real variable lengths. No duplicated/gathered prompt K/V, page-table or generation cache conversion, no per-layer rebuilding of common metadata.
- Native BF16, head dimensions 64/128, MHA/GQA, scale, softcap and sliding windows supported where implemented; reject unsupported configurations clearly. Use upstream launch checks and proper metadata buffers. If using private launch internals is unavoidable and approved, allocate all required scheduler buffers, ensure physical strides and actual tile-size/architecture constraints, validate against pinned implementation. Do not confuse `cu_seqlens_k` with per-sequence used lengths; no unsupported ABI mix. Prefer a small patch and reproducible pin over a fork of whole FlashAttention.
- Source may remain unqualified until H100 exists. Do not delete this research direction because GPU is unavailable or because MPS results are poor. If a necessary upstream restriction prevents implementation, report exact limitation and request the next design choice; do not fake a working kernel or replace it with stock paged.

**Acceptance:** static/source verification against actual ABI/build dependencies and prepared isolated parity tests for full/sliding causal, scale/softcap, GQA, dims 64/128, unaligned ranges and sibling isolation. Test host-side layout on CPU. Fixtures must be internally consistent, use legal dimensions and actual copied/shared data where needed; assertions compare outputs rather than only shapes. Build-only checks where possible; no CUDA execution. K5/I1 integrate once source reviewed; Q-H100 performs hardware qualification.

### K4a — Native Metal direct packed attention

**Owns:** Metal-specific source and isolated tests in shared attention project. **Depends:** L1 + K0-METAL. **Deliverable:** genuine Metal implementation of same logical attention operation, independently optimized for Apple Silicon.

- Reuse existing optimized `metal-flash-sdpa` machinery where feasible; implement smallest necessary changes to branch visibility and tile traversal. Preserve direct original contiguous Q/K/V, correct branch-local positions and same public semantics as CUDA. No gathered/paged K/V conversion or dense-mask production path. Native Metal source (not Torch composition called a kernel). Hardware-specific tiling/scheduling and supported dtype dimensions allowed; clearly report unsupported features. Keep shared API independent of backend-specific mechanics.
- First isolate attention correctness against L1 Torch oracle, using tiny inputs and actual supported M2 dtype/head dimensions. Support required native scale, softcap, windows, MHA/GQA where available or reject explicitly. No speculative multi-platform framework. Use official builder Metal support for eventual export (K5); development compile allowed once outside timings. Do not add an MPS-specific evaluator.

**Acceptance:** reviewed source, verified actual native Metal operation invoked where local toolchain allows, isolated numerical checks against independent causal attention including sibling perturbation. If local build unsupported, record exact blocker and leave unqualified. K4b performs controlled measurement, not a comparison with Hopper.

### K4b — Isolated Metal qualification

**Owns:** only necessary corrections to K4a Metal paths/test family, with K5 build artifact available; no concurrent writer. **Depends:** K4a and relevant K5 local build support. Reserve exclusive local performance slot.

- Same Q/K/V/layout/precision: native MPS SDPA, stock Metal FlashAttention where supported, gathered packed reference, dedicated direct Metal. Compare actual numeric outputs, isolated attention latency, metadata cost, memory allocation/peak and supported shapes. Use matched warm repeats and identical synchronization boundaries; separate compile/JIT/cold setup. Record actual backend invocation, not only import availability. No simultaneous compute-heavy agents during timings.
- Isolated parity first; if it fails correct only owning Metal defect or mark blocker. Q-METAL later evaluates end-to-end. Results stay under ignored `.tmp/codex/benchmarks/m2/`, reproduction commands only in tracked docs. MPS results assess MPS only; do not infer H100 utility, remove CUDA source, or label a transfer-order microbenchmark as custom-kernel acceleration.

## 10. Custom output-scoring kernel tasks

### S2a — Candidate-only CUDA projection

**Owns:** output_scoring-specific source and isolated tests; common build/exports coordinated by K5. **Depends:** S1. **Deliverable:** tensor-only operation selecting candidate weight rows, no full vocabulary normalization/projection. Use actual selected hidden states from runtime (I2 later), not a full head hidden behind hooks.

- Batch variable choice counts across questions using approved mapping to unique hidden rows; correct shapes, device and dtype (e.g. repeat counts must be a tensor/int if using repeat_interleave). Preserve valid vocabulary bounds, optional bias, actual native compute/rounding and softcap. Respect supported mixed-dtype contract rather than silently casting incompatibly. Do not project padded vocab rows or calculate a full LSE in rank-only mode. Avoid per-option synchronization/launch when batching suffices. Use existing optimized operations where sufficient; don't write two equivalent candidate kernels.
- Compare against S1 candidate-only Torch/native full-head candidate columns. Prepare small deterministic GPU tests with real matching CUDA devices, valid target bounds, ties, different choice counts, BF16 and softcap. CPU test dispatch/composition where possible. Record candidate-dot FLOPs and row count for benchmarks.

**Acceptance:** source and API verified, prepared numerical tests, actual no-LSE path demonstrated by CPU routing tests or source; hardware results pending. No new exact kernel, attention or data work in this task.

### S2b — Exact conditional NLL / streamed normalization

**Owns:** same output kernel paths/tests after S2a merge. **Depends:** S2a. **Deliverable:** exact normalization at selected positions, shared-state LSE reuse.

- Exact single-token shared state: one full trimmed-vocab logsumexp per unique state, reuse across all candidate targets. Do not repeat LSE for expanded choices; one launch with many blocks is not automatically one normalization. Prefer reusing existing candidate and LSE operations before fusing new math. Arbitrary predictor positions need exact conditional NLL; no canceling normalizers across differing states.
- Stream vocabulary reduction without materializing giant full logits only if appropriate to the experiment. Use numerically stable online LSE, native bias/trimmed vocab, actual projection dtype rounding then native softcap semantics then FP32 loss as appropriate. For GPT-Lab BF16 softcap operations occur before FP32 loss upcast; other models may differ and must declare supported semantics. Native selected GEMM+CE is the baseline. Scalar streamed-vocab loops may be slower than optimized GEMM: preserve the hypothesis, do not claim throughput until measured. LM argmax from native selected projection or validated equivalent with no repeated transformer pass.
- Keep small public operations; no duplicated rank-only mode inside exact API unless a real consumer requires it. No Metal output kernel in this task unless separately approved; Metal attention is already explicitly in scope.

**Acceptance:** compare native per-token NLL, candidate winner, first ties, exact shared-state reuse, trim/bias/softcap and BF16 cases; test real nonzero softcap numerical values, not just shape. Prepared tests can load locally built artifacts, not require published artifact first. Actual GPU execution pending. Count actual full-vocab reductions and selected rows. No new test file solely for each variation.

## 11. Kernel distribution and runtime integration (incremental, coordinator owned)

### K5 — Official HF Kernels projects and loading

**Owner:** coordinator or a specifically assigned single integration worker for a small PR per artifact/variant. Backend agents own distinct source/test files; do not allow concurrent changes to common build.toml, flake/lock, registration bindings, Python exports or runtime loaders. K5 may prepare shared configuration after approved source/API design, then qualify actual build after source merges; no all-backend barrier.

- Use official docs `https://huggingface.co/docs/kernels/builder/writing-kernels` and current working examples in `huggingface/kernels-community` (`relu` compiled multi-backend, `flash-attn4` noarch/CuTe DSL, `metal-flash-sdpa`, actual FA3 layout). Verify schema with supported official tooling, not only `tomllib` or `kernels info` on another project. Follow actual required edition/version/license/backends, source paths, generated registration/export conventions, dependency pins, lockfiles, card/provenance/license notices. Choose common project and backend variants where supported; if noarch vs compiled backends require separate projects, obtain decision without duplicating public evaluator API.
- Pin actual upstream commits, dependency artifact revisions, build environment/toolchain and supported Torch/CUDA/Metal variants. Build reproducibly with official commands. Verify native includes and dependencies actually exist in build context; a Hub kernel dependency is not automatically a source/header dependency. No hand-written copying `.so` into site-packages, private brittle packaging infrastructure or local module names pretending to be Hub exports.
- Use official local artifact loading (`get_local_kernel` or supported `LOCAL_KERNELS` mechanism) to run tests **before publication**, including evaluator integration. Provide actual executable build/test commands. No requirement to publish first just to exercise strict dispatch. If toolchain or GPU absent, state separate source-schema/build/ABI/import/execution/parity status. `kernels info`, TOML parsing and skipped tests do not establish ABI or executable kernels. CUDA compile may be possible without physical GPU; do not provision one simply to build.
- Runtime consumes immutable `get_kernel(owner/repo, revision=commit_sha)` for qualified artifacts. Verify authorized Hub namespace, actual revision and hardware-appropriate variant. Use existing stock pinned kernel artifacts/APIs for comparator backends where applicable. Explicit Torch must not load a CUDA kernel or contact Hub for it. Strict explicit backend must surface original load/unsupported/exec errors, unknown names rejected; automatic fallback only when explicitly part of the agreed contract, with actual used backend/reason. No device mismatch, unqualified support claim or silent substitutions. Avoid elaborate dispatch framework; reuse library selection. No unapproved publication or compilation of our custom binaries in evaluation/package installation. Report upstream DSL JIT separately.

**Acceptance:** actual local builder/config validation where possible, exported callable signatures and imports on applicable target, artifact provenance and exact immutable production loading contract; isolated test path for unpublished build. Record unsupported variants and pending hardware checks. Merge source-only experimental variants with explicit qualification status when appropriate; do not advertise performance. Do not let absence of CUDA block Metal or runtime work.

### I1 — Integrate reviewed attention backend (one small PR per backend)

**Owns:** attention.py, model.py/evaluator.py only as needed and scoped existing tests, after explicit coordinator handoff. **Depends:** E2 + relevant K5. No simultaneous I2/R2 edits to shared modules.

- Plug the actual backend into E2's single attention call, preserving existing common layout/model/scoring; no extra evaluator. Metadata device transfer once per batch/required layer config, actual native parameters passed, no repeated allocations or probes in every layer/forward. Dedicated direct path must consume original contiguous unique K/V; stock paged/gathered/prefix-prefill remain separate comparator paths, never silent fallback claimed as direct kernel.
- Verify exact native operation invocation and shape/dtype/device, sibling isolation and selected-token parity where locally possible; unsupported hardware/config rejected or explicit known fallback. Separate 'entered Python function', 'kernel imported', 'kernel executed', 'numerically qualified'. Backend version or config name alone is not dispatch proof. Preserve eval/training restoration. Avoid loader duplication.

**Acceptance:** tiny local end-to-end parity for available backend and public evaluator path; prepared real Hopper test commands for CUDA; truthful unqualified status. Report actual execution counts. Keep generic runtime model-independent. No dataset or output math changes.

### I2 — Integrate reviewed output-scoring backend

**Owns:** scoring/model/evaluator modules only where needed, after exclusive handoff. **Depends:** E1 and relevant reviewed S2 + K5. Packed path must use same scoring operation when E2 available; don't fork it.

- Connect kernel to actual selected hidden states without full projection or second trunk forward. Deduplicate shared predictor states, exact one LSE/state, rank no LSE, arbitrary conditional NLL and native LM argmax. Preserve explicit native fallback/reference and strict selection semantics. Reuse E1/E2 result assembly and audit option. Count actual projected rows/candidate pairs/normalizations/forwards, not theoretical intent. No unrelated attention redesign.

**Acceptance:** native/reference vs integrated selected scoring on identical inputs, actual skipped full head and one trunk forward, proxy/normalized labeling and correct MC/schema/LM behavior. Prepare GPU parity/benchmark commands without CUDA execution. Keep runtime simple; no duplicate adapters.

## 12. Independent stratified sampling and population weighting

These tasks are opt-in and developed in **a separate worktree**, not mixed into kernel/data tasks. R1 can run as soon as D1 exists; R2 waits for exclusive runtime ownership, not hardware qualification. No adaptive Neyman allocation in initial implementation (future experiment only).

### R1 — Embedding-based nested sampling ranks

**Owns:** dataset/rank.py and rank tests. **Depends:** D1. **Deliverable:** independently versioned ranking metadata over the stock full rendered dataset; not new prompt rendering.

- Agree default embedding model and minimal clustering strategy before implementation; pin model revision, actual embedding/preprocessing settings, clustering seed/parameters. Embed question/context only, without gold labels or answer leakage. Allow another user-preferred embedding model or supplied matrix aligned by stable question IDs; validate exact ID coverage, dimensions and provenance. Do not add a provider framework or a heavy embedding dependency to runtime. Use small supplied embeddings for local tests, no large encoder without approval.
- Within each task form a small number of semantic strata. Seeded random permutation without replacement inside each stratum; deterministic proportionally interleaved nested sampling rank. A cap n selects ranks <=min(n,N_t); every larger cap includes smaller cap. Choose and document allocation/rounding and small-stratum coverage rules. Avoid too many strata for cap16. Sampling within strata stays random (not deterministic nearest-centroid representatives); changing embedding model changes rank identity. Fixed rank makes training monitoring reproducible. Different seeds enable later estimation experiments.
- Freeze demonstration selection independently of cap using full-population stock-rendered prompts; preserve original stock full sample/prompt identity. Do not reuse cap-specific stock prompts and label them stratified. Stock cap16/cap500/full configurations unchanged, because stock caps affect few-shot draws. No per-cap duplicated prompts, per-cap boolean column proliferation or rerendering/re-tokenization solely for a rank change.
- Sidecar keyed by stable question IDs/task: stratum ID, sampling rank, N_t, N_{t,h}, seed, embedding model/revision/text preprocessing/clustering configuration, dataset fingerprint and rank content hash. Rank artifact independent of rendered dataset. Provide one reproducible offline generation command, allow user-supplied alternative ranks, validation that ranks are a complete permutation and strata/population counts match source. Do not publish without rights/authorization.

**Acceptance:** small deterministic embeddings/fixtures; seeded reproducibility, changed embedding matrix generates valid alternative ranks, nesting at caps 16/128/500/full (use a sufficiently sized synthetic population), no duplicate/missing IDs, coverage and population counts, identical full prompts. Rank sidecar can be rebuilt without rendering/tokenization. No evaluator/attention modifications in R1.

### R2 — Stratified selection, estimators and uncertainty

**Owns:** data.py/evaluator.py and existing evaluator tests by exclusive handoff; no concurrent I1/I2/E2. **Depends:** R1, D3, E2. **Deliverable:** opt-in stratified cap and population weighting computed from same per-task results. No new inference pipeline.

- Select nested ranks from full rendered/prepared rows by stable ID, preserving required row/option/score identity and cache reuse. Use full task/stratum population sizes from verified metadata, not observed sample counts or packed token counts. Do not reorder or modify native stock evaluation behavior unless opt-in. Track selected protocol, rank artifact fingerprint, cap, seed, actual sample/population/coverage counts and any crop/skip. Report missing strata explicitly; do not silently estimate their means from other strata. If requested cap is too small for full stratum coverage, expose the limitation (invalid/incomplete estimate or agreed explicit fallback), not a falsely unbiased metric.
- For task t, stratum h, estimate accuracy `a_hat_t = sum_h (N_th/N_t) * a_hat_th`. This corrects disproportionate allocations/rounding when all required strata are represented. Center with stock random baseline `c_t = (a_hat_t-b_t)/(1-b_t)`. Standard equal-task aggregation remains default. Optional `w_t(alpha)=N_t^alpha / sum_j(N_j^alpha)` and `C_alpha=sum_t w_t*c_t`; alpha=0 equal-task, alpha=1 population-weighted centered CORE, intermediate alpha optional. Label weighted metric separately; task size does not define capability importance. Recompute from same task results for another alpha without inference. Weights normalize over the explicitly evaluated task set; never substitute sample counts for N_t. Opt-in weighting can also be applied to valid stock task results without altering their sampling protocol.
- When sampling without replacement with fixed stratum counts, finite-population variance for a task: `sum_h (N_th/N_t)^2 * (1-n_th/N_th) * s_th^2/n_th`, where `s_th^2` is the sample variance (binary correctness), with census strata contributing zero. For independent task samples, aggregate variance `sum_t (w_t/(1-b_t))^2 * Var(a_hat_t)`. Report standard error and clearly labeled approximate interval only when estimable/appropriate; n=0 or noncensus n=1 lacks variance/coverage information, degenerate small samples are not proof of certainty. Account for actual sampling design; no invalid uncertainty estimates when selection is outcome-dependent or additional examples skipped. Full population alpha=0 matches stock full CORE for same inputs/demos. Distinguish estimation uncertainty from numerical kernel drift and from model-to-model paired change; do not imply nested evaluation scores are independent.

**Acceptance:** deterministic hand-calculated strata, proportional/disproportionate sample weights, missing/singleton/census cases, alpha=0/1/intermediate, no extra forward for aggregation, rank selection/cache reuse, full-population equivalence. Standard stock protocol unchanged. No adaptive allocation or unrelated runtime refactoring.

### R3 — Compare sampling estimators (later research evaluation)

**Owns:** analysis using existing outputs; if runner changes needed, exclusive benchmark handoff after B1. **Depends:** R2, suitable full-checkpoint results and applicable benchmark support. Compare ordinary seeded random sampling with nested embedding-stratified sampling at matched per-task caps and/or matched compute, multiple independent seeds and trained checkpoints. Use the same frozen full-population prompts for fair comparison of sampling estimators; report stock cap-dependent few-shot protocol separately. Estimate error relative to full population, bias/variance/RMSE, interval coverage when estimable, runtime/cost and task-level behavior. No claim stratification improves accuracy until measured. Do not add adaptive allocation without separate decision. Larger GPU experiments pending authorization.

## 13. Benchmarking and qualification — one runner, not a suite of step scripts

### B0 — Minimal common benchmark runner

**Owns:** benchmarks/run.py, optional benchmarks/reference.py if needed. **Depends:** E1. GPT-Lab glue remains A1-owned unless handed off. **Deliverable:** one runner with configurable arms, caps, checkpoint/model, device, row/token budget, warm repeats and audit/timing mode. Avoid one file per experiment; share CLI and result/measurement code. Model benchmarks use an already-loaded model in evaluator; runner may construct tiny local model or load authorized checkpoint. No extra production dependencies just for reporting.

- Stock reference and ordinary cross-question batching; prepared vs cold data loading (Python/Rust), native full vs selected head, candidate rank/exact as applicable. Compare same exact inputs, tokenizer, stock config, cap, precision, crop, answer order and model state. Validate actual token IDs, logical positions and score spans before parity claims. Report per-task counts, CORE, per-token/option NLL drift for exact modes, winner/margin agreement for rank proxy, LM decisions. Missing/duplicate IDs fail audit; don't compare just lengths or intersection of result sets. Audit detailed outputs separate from timed execution.
- Include actual warm/cold timing definitions, synchronize device at measurement boundaries, separate setup/JIT/compile from warm runs; multiple matched repetitions, report median and individual times/variation. Avoid always comparing cold first arm vs warm second. No unrealistic laptop settings or local full checkpoint. Keep one measurement helper only when reused. All results ignored. B1 expands same runner incrementally as implementations arrive.

**Acceptance:** executable tiny CPU smoke and appropriate small MPS check, matched reference/results and actual bounded layouts; basic timings and counts. No claim untested hardware support. Provide reproduction command, not checked-in JSON or result summaries.

### B1 — Incremental experiment arms and accounting

**Owns:** same B0 paths; serialize worker ownership. **Depends:** B0, E2 and each applicable reviewed integration; not all GPU backends. Deliver distinct arms using existing APIs/reference helpers. Do not recreate whole legacy benchmark suite. Experimental comparators may remain archived/pending if not yet runnable; record exact qualification limitations and commands instead of treating a note as execution evidence.

Required matched comparisons (include only supported/runnable arms in actual timing, prepare unavailable ones explicitly):

| Arm | Hypothesis / representation |
|---|---|
| Stock independent / ordinary batched FA3 and FA4 | Duplicate prompt states, native actual attention. Verify correct native API, not HF flash_attention_2 mislabeled FA3. |
| Cross-question ordinary batching | Less dispatch overhead at same semantic work. |
| Gathered varlen packed Torch/FA3/FA4 | Prompt computed once, branch K/V gathered; not direct custom attention. |
| Stock paged shared-prefix FA3 | Temporary pages per layer, complete prompt-page sharing and correct partial-boundary copies. Use public API, not a duplicate private CUDA launcher. |
| Original PR #63 paged prototype | Distinct historical approach, preserve its research reference and run only if qualified/available; don't silently replace it or port broken infrastructure. |
| Prefix prefill + parallel teacher-forced suffix | One prompt prefill, batched suffix branches (bounded chunks), temporary K/V discarded; not persistent generation cache or serial per-answer decode. |
| Direct FA4 mask-only | Correct contiguous branch mask, may compute masked tiles. |
| Direct FA4 sparse | Same unique tensors, skip wholly masked tiles. |
| Direct FA3 | Approved contiguous branch tile traversal. |
| Native/custom scoring | Native selected GEMM+CE, shared candidate-only rank, exact shared LSE, exact arbitrary selected NLL; one trunk pass. |
| MPS native SDPA / stock Metal / gathered / direct Metal | Independent M2 experiment; no comparison against H100. |

Comparator correctness: construct independent ordinary attention from actual valid row lengths/padding, not the first causal mask row; use correct native Q/K/V axes and scale/window/softcap. For paged comparator, page table follows actual branch path (never sibling range); share complete pages, copy partial prompt boundary then suffix contiguously, correct per-sequence used lengths and bottom-right causal suffix alignment; verify logical reconstruction and native supported page sizes. This work belongs only to comparator, not dedicated path. Avoid reintroducing old paged launcher bugs or making an unnecessary custom implementation to benchmark stock attention. For prefix-prefill compare matched output semantics and count all prefill/suffix forwards, including repeated projection. GPU-only comparators stay unqualified until actually tested.

**Measurement contract:**

- Matched checkpoint, input IDs/example IDs, scored spans, task cap, batch/width constraints, precision/autocast, windows and crop policy. Compare cumulative improvements and isolated components at identical workload: batching, offline rendering/Rust, selected head, candidate rank/exact, packed layout, direct kernel, real overlap. Use actual completed questions for throughput and correct denominators. Never declare a faster incomplete run a win.
- Separate dataset fetch/render/tokenization, prepared cold/warm loading, collation, layout/device metadata construction, transfer, trunk/attention, output head/normalization, reduction/readback and end-to-end trainer pause. Avoid per-token Python synchronization in timed path. Count actual model forwards, executed real/padded/unique tokens, actual query/key tiles, K/V storage/duplication, actual head rows and candidate dot products, full-vocab LSE/argmax rows, peak allocated memory. Record padding, crops/skips, fallback and what actually executed. Compare allocation/storage and traffic separately; sharing K/V values does not imply identical queries or zero repeated reads.
- FLOP accounting: explicit convention per operation and actual layout. Trunk excludes output head if head counted separately; do not add padded full-head work to selected rows. Include all repeated forwards and actual attention tile work (distinguish theoretical valid pairs from tiles actually executed; if unavailable label estimate). Candidate-only costs reflect candidate dots, exact full-vocab normalization reflects actual projected rows/reductions. Achieved TFLOP/s = estimated/observed executed FLOPs / timed seconds / 1e12; disclose what is modeled vs profiled. Forward MFU uses clearly stated theoretical hardware peak for appropriate dtype/device, not measured GEMM throughput as if theoretical peak. Measured GEMM efficiency a separate diagnostic. Do not claim precise MFU from unknown work or mix different model/device settings.
- Real overlap: compare synchronous loading/transfer/compute with genuine asynchronous scheduling, matched inputs and sync boundaries; verify actual overlap with profiler/traces, events/streams/nonblocking transfer where supported. No assumption that ordering a copy before forward causes concurrency. The earlier 1.015x MPS transfer-order experiment did not establish genuine overlap or custom-kernel speedup. MPS unified memory differs; report MPS findings only. Serialize MPS timing, prepare Hopper overlap experiment without executing it until authorized.
- Correctness: exact scores use normalized NLL drift and near-tie analysis; rank proxies use winner agreement and additive-invariant gaps/margins. Compare actual per-token values, input and score identities, per-task centered CORE and full rank coverage. Unsupported settings fail or explicitly recorded fallback, never counted as custom speed. Record source/build/exec qualification separately. If a kernel changes winners/CORE outside agreed tolerance, investigate native semantics before performance claims. No performance threshold invented without user agreement.
- CPU BF16 qualification uses the canonical native reference for strict winner, LM greedy prediction, per-task accuracy and CORE agreement. Compare exact token and option NLL against independent shape-matched native forwards with the existing `1e-3` threshold for each. Preserve canonical token IDs, positions, visibility and scored spans. Report arm-to-canonical drift, arm-to-shape-matched drift and native shape-to-canonical drift separately. Missing or invalid shape-matched evidence fails qualification. Keep these diagnostic forwards outside timing and retain four-row MHA and GQA checks at seeds 125 and 1234. FP32 and other backend qualification retain their existing criteria.

**Acceptance:** runnable common runner for available arms; exact comparison and actual work reports, cold/warm separation, reproducible commands, no local result files in Git. Prepared commands for remaining supported CUDA arms; no fake timings. B1 remains incremental: add only distinct reviewed hypotheses; no numbered scripts or duplicated reporting framework.

### Q-METAL — End-to-end M2 qualification (independent experiment)

**Depends:** I1 Metal + applicable B1 arms, K4b isolated correctness. Reserve a quiet local timing slot. Use only permitted tiny models/contexts/rows. Compare identical checkpoints/questions in native MPS SDPA, stock Metal if supported, gathered packed and direct Metal (plus native selected scoring as appropriate). Report actual kernel execution, numerical parity, layout/transfer overhead, allocated/peak memory, latency and variation. Separate compilation and warm timings. No claim about H100; do not abandon CUDA hypothesis based on these results. Store results outside Git. Only fix demonstrated owning-module defects through a new scoped assignment; don't edit source during timing.

### Q-H100 — Hopper qualification (prepare now, execute only when authorized)

**Depends for each prepared command:** relevant reviewed I1/I2/K5 and B1 arm. **Execution additionally requires explicit GPU authorization.** No provisioning, running CUDA tests, publication or cost commitments in initial rewrite. Record hardware/toolchain blockers separately. GPU absence is not a reason to block all other PRs or remove research code.

- Build/check ABI/load actual local artifacts on target Torch/CUDA/SM90a, verify actual supported BF16 dims 64/128, MHA/GQA, native full/sliding attention, scale/softcap, unequal lengths and partial tile boundaries. Validate isolated numerical parity, then tiny and trained-model end-to-end parity (HF SmolLM2 and GPT-Lab checkpoints subject to access/approval). No source-only or skipped test counted as pass. Include original historical comparator only if actually recovered and valid.
- Prepare cap16, cap500, full CORE commands, matched native stock and cumulative/isolated optimized arms; multiple warm repeats, actual task coverage, NLL/winner/LM/CORE drift, memory, actual executed work and achieved throughput, profiler overlap. Use approved GPU budget and benchmark sizes only after authorization. Do not use M2 tiny timing as predictive speedup. Native selected GEMM+CE vs streamed exact output kernel may favor native; let measured evidence determine default. Keep original hypotheses accessible until evaluated; no automatic deletion based on missing data.
- Publication is separate: after source/build/import/isolated/model parity qualification, verify rights/namespace and obtain authorization, publish via standard HF tooling and pin actual immutable commit. Do not require publication to qualify. If a backend is unqualified, it stays experimental or unavailable by default, with transparent status.

## 14. Definition of completion and live record

A worker task is complete only when its agreed implementation scope and scoped tests are verified, full diff is reviewed, and remaining hardware/rights limitations are explicitly identified. A source-only kernel PR can be merged as experimental; that is not a successful kernel benchmark. Do not report the entire package complete until the actual requested workflows and applicable integrations are satisfied. Independent research experiments may remain blocked on hardware/access without blocking completed runtime tasks.

Coordinator: keep one live handoff record per assigned task (not another orchestration database). At each review/merge, update table status and append actual evidence below. Record the approved P1 contracts and later design decisions here so each worker has sufficient context. Summarize current ready tasks, exclusive owners, blocked dependencies and next user decision if needed. Do not create additional goals or perform unrelated cleanup.

### Approved contract/decision records (coordinator fills)

- Contract / task ID: P1 / C1 — Rendered row (tokenizer-independent dataset artifact)
- Decision, exact agreed signature/schema and constraints: one HF Datasets row per example, configs `cap16`, `cap500`, `full`. Columns: `task` (str), `question_id` (str, `"{task}/{source_index}"`, assigned before shuffle/cap), `source_index` (int), `type` (`"mc"|"schema"|"lm"`), `prompt` (str, fully rendered incl. few-shot demos), `choices` (Sequence[str], mc/schema, original order), `gold` (int, mc/schema), `full` (str, lm continuation), `demo_ids` (Sequence[str]), `delimiter` (str). Per-config `manifest.json`: `schema_version`, source repo + revision + content hash, `cap`, `tasks` ([{`task`,`type`,`N_t`,`random_baseline`}]), per-file sha256, HF datasets fingerprint (content fingerprint, distinct from Hub commit SHA). Transport: Parquet + manifest, consumable via `datasets` / `snapshot_download(repo_type="dataset", revision=...)`.
- User approval or already-settled requirement: settled by TODO §1.4 and §6 D1; frozen by coordinator per session goal revision 1 ("start P1 immediately").
- Commit SHA and affected workers: P1 commit on master (see git log); D1, D2, R1.

- Contract / task ID: P1 / C2 — Prepared records (tokenized runtime format)
- Decision: one binary format `corebin` v1 (magic + version header; flat int32 `token_ids`; int64 `row_offsets` of length n_rows+1; per row: string-table index for `question_id`/`task`, int32 `score_start`/`score_end` = scored token span within the row, predictor of token i is i-1 and `score_start >= 1` is enforced, int32 `gold`, uint8 `cropped`). Python reader `core_eval.data.read_prepared`; Rust reader in `rust/` reading the same bytes. Prepared-cache filename embeds fingerprint = sha256(dataset content hash + config + revision + tokenizer identity + context/crop policy + format version); cache lookup happens before any parsing/tokenization.
- Commit SHA / affected workers: P1 commit; D2, L1.

- Contract / task ID: P1 / C3 — Layout
- Decision: `src/core_eval/layout.py` exposes `plan_ordinary(rows, max_rows, max_tokens)` and `pack_shared_prefix(rows, ...) -> PackedBatch` with fields `input_ids` (int32, 1D contiguous unique tokens), `positions` (int32, branch-local logical positions), `segments` (int32 `(R,3)` = [start, end, prefix_len)), `score_map` (per row packed (predictor, target) positions), `row_meta`. Limits: <=4 rows per forward including expanded options, logical context <=258, packed physical width bounded and recorded separately from logical context.
- Commit SHA / affected workers: P1 commit; L1, A1, K1–K4.

- Contract / task ID: P1 / C4 — Model adapter
- Decision: `src/core_eval/model.py` `ModelAdapter` wraps an already-in-memory model + tokenizer: one native trunk forward per batch returning selected-position hidden states, native selected-head projection, attention call substitutable with guaranteed restoration on normal and exceptional exit; declared capability flags (native scale, softcap, sliding window, GQA, head bias/dtype/softcap semantics). GPT-Lab glue lives only in `benchmarks/gptlab.py`.
- Commit SHA / affected workers: P1 commit; A1, S1, E1/E2.

- Contract / task ID: P1 / C5 — Attention op
- Decision: `src/core_eval/attention.py` `shared_prefix_attn(q, k, v, *, segments, positions, scale, softcap=None, window=None)`; `q` `(T,Hq,D)`, `k`/`v` `(T,Hkv,D)` on the single contiguous T axis (no batch dim, no page/gather API); visibility = same root-to-branch path (shared prefix segment + own segment) plus logical causal/window condition on `positions`; output `(T,Hq,D)` in query order. Torch oracle (L1) may gather K/V or use a dense mask in tests only; that never enters the dedicated kernel contract.
- Commit SHA / affected workers: P1 commit; L1, K1–K4, K5.

- Contract / task ID: P1 / C6 — Scoring
- Decision: `src/core_eval/scoring.py` `candidate_logits(hidden, weight, bias=None, rows=None)` (rank-only candidate weight rows), `exact_lse(hidden, head)` = one full-vocab LSE per unique predictor state, `token_nll` exact conditional NLL, `lm_argmax`; reduction to decisions: mc/schema winner = lowest mean conditional NLL over actual scored tokens, first option wins an exact tie; lm = greedy argmax. Result kinds explicitly labeled `nll` vs `ranking_proxy`.
- Commit SHA / affected workers: P1 commit; S1, S2, E1/E2.

- Contract / task ID: P1 / C7 — Public evaluator
- Decision: `src/core_eval/evaluator.py` `evaluate(model, tokenizer, dataset, *, device, cap=None, max_rows=4, max_context=258, strategy="ordinary"|"packed", attention_backend="torch", scoring="exact", strict=True, audit=False, rank_id=0, world_size=1) -> EvalResult`; `EvalResult` = `core`, `per_task` ({`a_t`,`b_t`,`c_t`,`n_evaluated`}), execution counts (forwards, rows, crops/skips), optional audit records kept separate from the timed path.
- Commit SHA / affected workers: P1 commit; E1/E2, B0.

- Deferred micro-choices (decide only when the dependent task needs them; not blocking): exact Parquet column serialization details (D1, within C1); Rust crate name and build tool with coordinator-approved deps (D2, within C2); HF kernels project arrangement noarch vs compiled (K5); rank sidecar schema details (R1).

- K3a design record (read-only, agent `k3a`, no files changed; pinned Dao-AILab/flash-attention @ `0816ef12f424c6ec94b057a72c275b14f6e6edb2` hopper/, vendored byte-identical in kernels-community flash-attn3 @ `4003e9f…`): RECOMMENDED option A = minimal runtime-gated two-range patch (~250 LOC, forward-only): call stock varlen fwd with b=1, cu_seqlens=[0,T], is_causal=true over original contiguous (T,H,D) K/V; new non-null metadata pointers (pos, seg bounds/prefix) in Flash_fwd_params gate a branch mode that computes per-m_block two K-block intervals (own segment + shared prefix), iterates them in one online-softmax mainloop loop, and applies a per-element C5 predicate in mask.h; scheduler/TMA/WGMMA/PDL unchanged; root tiles collapse to the stock path; sibling tiles skipped. Touch points: flash.h, flash_api_stable.cpp (new stable op `fwd_packed`, stock `fwd` schema untouched), flash_fwd_launch_template.h, mainloop_fwd_sm90_tma_gmma_ws.hpp, block.h, mask.h. Alternatives: B = zero-kernel-change two-call LSE-merge over views (stock wheel today, exact, 2x launches); C = stock paged comparator via flash_attn_with_kvcache (non-TMA page_size=1 or page copies). Envelope: SM90a, bf16/fp16, d=dv in {64,128}, GQA non-PackGQA, num_splits=1, scale/softcap/logical window supported; else TORCH_CHECK reject.
- NEXT USER DECISION (blocks K3b only): approve option A as the K3b target + the new `fwd_packed` stable op + the restricted envelope above? B/C remain comparators from the stock wheel either way.

- External review of master @ `00b1146` — two integration findings, coordinator assessment (2026-12-10):
  1. **Single shared-prefix group per packed batch.** Confirmed against C3/L1: `PackedBatch` has one shared prefix anchored at `[0, prefix_len)`; other questions ride as independent rows (`prefix_len=0`) in the same batch, so cross-question batching is NOT blocked — it just never shares K/V across questions (semantically correct). Supporting MULTIPLE prefix groups per buffer would reduce forward count under many-question batches but requires amending C3/C5 to per-segment prefix spans, touching L1 + K1/K2a/K4a metadata (FA3 multi-range, FA4 aux, Metal shader). DECISION: keep single-group for the E2 baseline and all merged kernel arms; treat multi-group as an opt-in extension to decide BEFORE K3b/FA3 finalization (present to user together with the K3a approval). Not blocking E1/E2; do not reopen L1 now.
  2. **Window interface mismatch — CONFIRMED at the adapter→C5 boundary.** A1 `model.py:448-450` (HF) and `benchmarks/gptlab.py:212-213` (GPT-Lab) pass `window` as a native `(left, right)` tuple into the C5 op, whose validator (`attention.py:45-46`) accepts only `None` or a positive int — a tuple raises at runtime in the packed path. COORDINATOR CLARIFICATION (settled): C5 `window` is the LEFT-only logical window (`pos_q - pos_k < window`); under bottom-right causality right is always 0. Adapters MUST normalize native `(left, right)` before calling the C5 op: `right != 0` → reject with `UnsupportedModelError` before forward; `left < 0` → `None`. For finite windows, HF supplies a width that is passed through. GPT-Lab supplies an inclusive distance, so its C5 width is `left + 1`. FOLLOW-UP (ownership: A1 files `model.py` + `benchmarks/gptlab.py`, explicit handoff at E2): implement the normalization in both wrappers; E2 acceptance must include HF `sliding_window` and GPT-Lab `window_sizes` with `right==0` through the packed path, and `right!=0` rejected. Verify at E2/I1 — do not edit A1 files outside that handoff.
  3. Deferred per user: substantial code-compression/simplification of data loading, scoring, kernel wrappers and tests — only AFTER a working end-to-end baseline exists to verify against. Not started.
- K5 schema finding (PR #17, kernels 0.19.1 `Build.open` probes + `kernels-common/src/config/v6.rs` @ huggingface/kernels@`cc2f64b…`): at edition 6 a project has exactly ONE framework section and `[general].backends` accepts only hardware backends — a compiled (cuda/metal) and `torch-noarch` (FA4 DSL) project CANNOT be mixed. RECOMMENDATION (pending user decision): keep root `kernels/shared_prefix_attn/` as the compiled Metal project; put the FA4 arm in a separate `[torch-noarch]` project `shared-prefix-attn-fa4` wrapping the merged `fa4/` glue. CORRECTION from Q-H100 prep (PR #25): the edition-6 key is `cuda_capabilities` INSIDE `[torch-noarch]` (fields `pyext`/`cuda_capabilities`/`rocm_archs`), not `cuda-capabilities` under `[general]`. One logical op across two Hub repos, runtime selects via `get_kernel` per backend — no evaluator API duplication.
- Q-H100 prep (PR #25) uses the common runner's `--device cuda` and kernel arms from B1 (PR #27). H100 execution awaits hardware authorization. K3b retains its separate K3a design checkpoint.

### Task handoff and review records (coordinator fills)

- ID / owner / worktree / branch / base SHA: K0-FA3, K0-FA4, K0-METAL — read-only child agents `k0-fa3`, `k0-fa4`, `k0-metal` (no repo writes, no worktree), base = P1 commit on master; status `in_progress`; deliverable = concise source-based feasibility note returned to coordinator (not a PR, not a tracked file).
- ID / owner / worktree / branch / base SHA: D1 — implementation worker `d1`, worktree `~/.vibe/worktrees/gpt-core-eval-4d0a4dff1f76/rewrite-d1`, branch `rewrite/d1`, base = P1 commit; owns `dataset/build.py`, `tests/test_dataset.py`; status `in_progress`; PR pending review.
- ID / owner / worktree / branch / base SHA: L1 — worker `l1`, worktree `.../rewrite-l1`, branch `rewrite/l1`, base `8b2b45e`; owns `src/core_eval/layout.py`, `src/core_eval/attention.py`, `tests/test_layout.py`.
- Owned paths / prerequisite SHAs / status / PR: exactly the 3 owned files changed (+1259 LOC); PR #3 (head `3a7c2ce`), merged via squash as `3cdddea` on master after coordinator review.
- Implementation and scope verification: full diff inspected; branch positions continue at `prefix_len + local` (reset after shared prompt, not after sibling — matches spec); oracle visibility = same segment OR shared prefix + logical causal/window, GQA, native scale, softcap pre-softmax; dense mask confined to oracle/tests.
- Tests/commands actually executed and outcomes: coordinator re-ran `PYTHONPATH=src python3.10 -m pytest tests/test_layout.py -q` → 16 passed (torch 2.9.1 CPU); worker reported the same.
- Net LOC / complete diff review / independent reviewer: +1259/−0 across 3 files; complete diff reviewed by coordinator against base `8b2b45e`.
- Pending hardware/build/rights checks / blockers / deviations: none blocking; no CUDA/Metal by design; anchor-at-0 single-root segment encoding documented by worker (consistent with C3/C5).
- Review decision / merge SHA / released paths / next ready tasks: merged `3cdddea`; paths released for A1/E1/K1-K4 consumers; next ready: S1, D2 (worker slots free as d1/a1 finish).
- ID / owner / worktree / branch / base SHA: A1 — worker `a1`, worktree `.../rewrite-a1`, branch `rewrite/a1`, base `8b2b45e`; owns `src/core_eval/model.py`, `benchmarks/gptlab.py`, `tests/test_model.py`.
- Owned paths / prerequisite SHAs / status / PR: exactly 3 owned files (+1319 LOC); PR #5 (head `4281ab3`, branch merged origin/master locally to clear a TODO.md conflict from the pre-push base), squash-merged as `8bc3216`.
- Implementation and scope verification: full diff inspected; `attention_override`/`forward_hidden` use try/finally restoration; backend is a Protocol with exactly two demonstrated backends (HF transformers 5.27.0 `(B,H,T,D)` registry, GPT-Lab @ `3a2b132` `(B,T,H,D)`), no speculative registry; capability flags + pre-forward rejections.
- Tests/commands actually executed and outcomes: coordinator re-ran `pytest tests/test_model.py` in the worker venv (torch 2.15 CPU, transformers 5.27.0, gpt-lab src) → 28 passed; worker reported native parity max |diff| 3.7e-9 (GPT-Lab selected logits), bitwise trunk hidden, 0.0 packed branch-local vs native rows, 5.2e-8 HF injected; 0 full-head calls during trunk, trunk_calls==1 instrumented.
- Pending / deviations: MPS not run; HF eager/logits_softcap/non-Llama declared-untested; GPT-Lab KV-cache path rejected by design; E2 integration out of scope.
- Review decision / merge SHA: merged `8bc3216`; paths released for E1/E2.
- ID / owner / worktree / branch / base SHA: S1 — worker `s1`, worktree `.../rewrite-s1`, branch `rewrite/s1`, base `f5c3e06` (origin/master); owns `src/core_eval/scoring.py`, `tests/test_scoring.py`; PR #4 head `6a45ce7`, squash-merged as `7c8ebdb`.
- Tests/commands actually executed and outcomes: coordinator re-ran `PYTHONPATH=src python3.10 -m pytest tests/ -q` → 30 passed (16 L1 + 14 S1); worker reported native CE parity 4.77e-7 fp32-ulp with BF16 compute/softcap/bias, exact_lse + lm_argmax bit-exact, n_lse instrumentation (1 per unique state exact, 0 rank), deterministic unnormalized-rank counterexample, no per-option host sync (0 tolist).
- Pending / deviations: token_nll is fp32-ulp (not bit-exact) vs per-row F.cross_entropy by design (single normalizer per state); softcap order `(x/sc).tanh()*sc` in compute dtype — A1 adapter implements the same order.
- ID / owner / worktree / branch / base SHA: D1 — worker `d1`, worktree `.../rewrite-d1`, branch `rewrite/d1`, base `8b2b45e`; owns `dataset/build.py`, `tests/test_dataset.py`; PR #6 head `141bc7f` (branch merged origin/master locally as `212c869` to settle mergeability), squash-merged as `a4f9b7b`.
- Tests/commands actually executed and outcomes: coordinator re-ran `pytest tests/test_dataset.py` in a FRESH venv (python 3.13, datasets 5.2.0 — the worker's venv was corrupted by a disk-full event) → 12 passed; worker reported full stock parity vs pinned nanochat @ `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd`: 101,333 rendered rows compared across cap16/cap500/full + 71 tiny-cap checks, 0 mismatches; counts 352/9,345/91,037 verified from source, not hard-coded; byte-identical deterministic rebuild; tamper detection OK; eval_bundle.zip sha256 pinned.
- Pending / deviations: publication blocked — per-task redistribution rights unverified, manifests record `redistribution_status: staged locally only`; `choices` holds rendered mc/schema alternatives; `gold=-1`/`choices=[]` for lm; baseline stored as fraction. Manifest at `manifests/<config>.json` (avoids datasets globbing a `manifest.json` inside a config dir).
- K0 results (read-only inspections, delivered to coordinator; no repo files changed):
  - K0-FA3: kernels-community `flash-attn3` pins Dao-AILab/flash-attention @ `0816ef12f424c6ec94b057a72c275b14f6e6edb2` (historical ref `71242fd3...` is a kernels-community commit, not Dao-AILab). Verified: stable API rejects `cu_seqlens_k`+`page_table` (`flash_api_stable.cpp` L823-824); `flash_attn_with_kvcache` supports `page_table`+`cache_seqlens`+varlen queries. Direct two-range traversal over original contiguous K/V is feasible with a small patch (~seqlen.h second per-batch range, block.h/mainloop two-interval K-loop sharing one online-softmax state, mask.h element predicate, host glue); two-call LSE-merge over views is the zero-kernel-change comparator. SM90a-only TMA/WGMMA path.
  - K0-FA4: kernels-community @ `4003e9fbc75c7c769d32ba85c3d3c3c677159ea3`; flash-attn4 vendored byte-identical from Dao-AILab @ `9d61d35ba876834539af7df369fbabef1ad1e5d7`, version `4.0.0.beta30`, Hub rev `6f0a3157b30853ce92fca25800538a57d82383cc`. DSL is JIT (no AOT artifact) — must be disclosed and timed separately from warm execution. On SM90: mask_mod (per-element scalar; forces causal=False so the mod must encode causal from logical q_idx/kv_idx + seqlen_info + aux_tensors), score_mod/softcap, and block sparsity (`block_size[1]==tile_n` on SM90) are all supported; mask-only AND block-sparse both usable; branch mask expressible via varlen packing (per-question sequences) or single packed sequence + branch-id aux tensors. Nothing Blackwell exists on SM90.
  - K0-METAL: kernels-community @ `4003e9f...` `metal-flash-sdpa` (kernel-builder pinned @ `cc2f64bb00ee6ba65331972d9adf8e31c941c985`, kernels lib @ `271f68358d0036626c7c15dfecd636ff62217bcd`): genuine AOT-embedded metallib via official builder (macOS 26+/Xcode 26+), M2 supports fp32/fp16/bf16 x head_dim {32,64,72,80,96,128,192,256}, GQA, varlen, bottom-right causal, window, softcap, online softmax; dev/qualification loop via `torch.mps.compile_shader`/`load_metallib` (dev only). Recommended: new minimal `cpp-metal` kernel-builder project following `relu.mm` host pattern + `attention_varlen` online-softmax core; reuse upstream machinery, no runtime compiler in shipped artifacts.
- Worker base SHA: `rewrite/d1`, `rewrite/l1`, `rewrite/a1` all branch from P1 commit `8b2b45e6df7b7a7f97f5df3c48d62a76c3d22ef2`.
- Implementation and scope verification / tests / LOC / review decision: to be filled at each PR review.
