# CORE Eval — Agent instructions

## Scope and design
- Read TODO.md and the assigned task before work. Implement only that task. The coordinator owns task assignment, integration and shared decisions.
- Build the smallest working implementation. Inspect existing code and archived references before writing. Reuse proven algorithms and upstream APIs; do not port whole legacy modules by default.
- Before an unresolved behavior, API, dependency, kernel design or testing decision, present the next concrete options, tradeoffs and recommendation. Wait for the user's decision; continue independent inspection. Do not reopen settled choices.
- Keep `src/core_eval/` model-agnostic. GPT-Lab-specific code lives in `benchmarks/`. No provider, compatibility, dispatch or workflow framework without a demonstrated need.
- Dataset rendering and kernel builds are independent preparation workflows, never part of evaluation or package installation. Load immutable artifact revisions; qualify locally before publishing.
- Direct shared-prefix attention consumes contiguous unique Q/K/V and branch metadata. No paged repacking, gathered copies or generation cache in the dedicated operation. Preserve native attention semantics. Paged/gathered/prefix-prefill paths are experimental comparators, not substitutes.
- Preserve stock CORE semantics. Experimental sampling/metrics are opt-in. Prefer one simple path per distinct hypothesis. Do not delete unqualified experiments because H100 is unavailable; preserve them in archival Git references or focused comparators.

## Parallel development
- One task, one branch, one worktree, one PR. Check the assigned base SHA and path ownership. Do not write outside the assigned worktree/files. Never edit shared contracts, dependencies, README, TODO.md or exports unless assigned by the coordinator.
- No direct changes to master by workers; no merges, rebases, force pushes or changes to another worker's branch/worktree. Commit only task-owned changes. Ask the coordinator for an interface change or additional ownership; do not invent a local workaround.
- Coordinator alone updates TODO.md, checks prerequisites, assigns ownership and reviews all integrations. Delegate the full relevant requirements, exclusions and settled decisions, not just a task title.

## Testing and verification
- Use small, deterministic behavioral tests; extend existing tests where appropriate. No source-presence tests, redundant fixtures or unsupported claims. Run the scoped checks actually available; skipped tests are not passing hardware checks.
- Local model limits: <=2 layers, d_model/depth aspect <=32, <=2 query heads, logical context <=258, <=4 input rows per forward including expanded options. Bound padded/packed widths explicitly and respect actual model capacity; record crops/skips. Do not silently relax limits. Larger models/batches need separate GPU authorization.
- No GPU provisioning/execution or unapproved publication. MPS is an independent hardware experiment, not evidence about Hopper. Serialize MPS timing runs and avoid concurrent compute-heavy tests during them.
- Store disposable scripts, logs, build outputs and results in `.tmp/codex/<task>/` (M2 results: `.tmp/codex/benchmarks/m2/`), ignored by Git. Clean only files you created when no longer needed. Use isolated environments or non-editable shared dependencies; avoid sharing editable installs across worktrees.
- Before completion, inspect the entire diff against the assigned base and check every requirement. Report changed files, net LOC, commands and actual results, unsupported/pending checks, and any deviation. Coordinator independently reviews substantive changes before merging. Passing tests alone is not completion.
