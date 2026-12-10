# Q-METAL — end-to-end M2 (MPS) qualification (TODO §13 Q-METAL)

Scope: local qualification ONLY on Apple M2, using the merged I1 Metal attention
backend (`attention_backend="metal"`) and the B1 runner arms/fixtures. **MPS
results assess MPS only — no H100 claims.** No source edits during timing; the
metal arm runs through the K4a dev-JIT binding (`torch.mps.compile_shader`,
disclosed as `impl=dev-binding(jit)`); the AOT `.metallib` cannot be built on
this host (no Xcode 26/metal toolchain), so no AOT arm is run.

Comparison set (identical in-code tiny checkpoint — seed 1234, 2 layers,
d_model 32, 2 heads, head_dim 16, vocab 128, max_context 258 — identical tiny
staged `cap16` artifact built with the real merged D1 builder, identical 14
questions/28 rows, device `mps`, fp32 compute, `scoring="exact"`):

| arm | strategy | attention_backend |
|---|---|---|
| reference-native | ordinary (one question per batch, sharded + `combine_results`) | native (MPS SDPA) |
| ordinary-native | ordinary | native (MPS SDPA) |
| ordinary-torch | ordinary | torch (L1 oracle) |
| ordinary-metal | ordinary | metal (dev-binding(jit)) |
| packed-torch | packed | torch (L1 oracle) |
| packed-metal | packed | metal (dev-binding(jit)) |

plus a driver-level native FULL-HEAD stock scoring pass (full forward + full
`lm_head` per row) compared against the evaluator's exact selected-position
scoring on the same questions.

Reproduction (run from the repo root, serialized MPS timing slot — nothing else
compute-heavy running; read-only reuse of an existing venv with torch+MPS+
transformers+datasets, e.g. a D3 worktree venv):

```sh
CORE_EVAL_METAL_DEV_JIT=1 <venv>/bin/python .tmp/codex/qmetal/qmetal_driver.py
# merged I1/K4a metal tests (supporting evidence):
CORE_EVAL_METAL_DEV_JIT=1 PYTHONPATH=src <venv>/bin/python -m pytest tests/test_evaluator.py -q -k metal
CORE_EVAL_METAL_DEV_JIT=1 PYTHONPATH=src:. <venv>/bin/python -m pytest kernels/shared_prefix_attn/tests/test_metal_attn.py -q
```

The driver (disposable, git-ignored `.tmp/codex/qmetal/qmetal_driver.py`) phases:
setup (untimed) → cold first `packed-metal` evaluate (includes one-time shader
JIT) → parity/audit (`audit=True`, untimed: per-token NLL drift, winner/LM
agreement, CORE, ID coverage, native full-head comparison, kernel execution
evidence from `attention_backend_detail`/`kernel_stats`) → isolated attention
microbench on one real planned packed batch (metal vs torch oracle vs native
MPS SDPA, metadata `op_for_batch` cost, warmups separated, interleaved repeats,
`torch.mps.synchronize()` at every boundary, median+individuals, MPS memory
samples) → final end-to-end timed repeats (untimed warmups, repetition-outer/
arm-inner interleaving, sync boundaries, median+individuals) → isolated shader
JIT compile cost.

All result JSON goes to the git-ignored `.tmp/codex/benchmarks/m2/` and is never
committed; only this README is tracked.
