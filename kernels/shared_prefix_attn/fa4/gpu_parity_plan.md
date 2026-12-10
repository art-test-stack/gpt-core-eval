# K1 — prepared GPU parity plan (PREPARED, NOT EXECUTED in this task)

Status: **PREPARED — not executed**. This task ran on a CPU-only laptop; no CUDA
execution was performed or authorized. Everything below that requires hardware
is marked `pending GPU`.

## Pins (TODO.md §14, K0-FA4 record)

| Item | Value |
|---|---|
| kernels-community | `4003e9fbc75c7c769d32ba85c3d3c3c677159ea3` (flash-attn4 project) |
| Dao-AILab/flash-attention (vendored byte-identical) | `9d61d35ba876834539af7df369fbabef1ad1e5d7` |
| FA4 version | `4.0.0.beta30` |
| HF Hub rev (`kernels/kernels-community`, flash-attn4) | `6f0a3157b30853ce92fca25800538a57d82383cc` |

The DSL is **JIT** (CuTe DSL; `nvidia-cutlass-dsl==4.2.0` per the pinned
`flash_attn/cute/interface.py` header). There is no AOT artifact: first-call JIT
compile time must be recorded separately from warm execution in any later timing.

## Verified source capability (pinned source, read at the commits above)

- `flash_attn/cute/mask.py::call_mask_mod` — user `mask_mod` is invoked as
  `mask_mod(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors)` (plus trailing
  `aux_scalars` when provided) and its Boolean result maps to
  `acc_S = acc_S if cond else -inf` per element. Scalar per-element on SM90
  (`mask_vec_size > 1` is rejected on Sm80/90/120 in `flash_fwd.py`).
- `flash_attn/cute/interface.py::_resolve_causal_local_window` — setting
  `mask_mod` forces `causal=False, local=False`; the mod must encode logical
  causal + window itself. We pass `causal=False` and no `window_size`.
- `flash_attn/cute/interface.py::_flash_attn_fwd` — `pack_gqa=None` →
  `qhead_per_kvhead > 1` (GQA native, no K/V expansion); `softcap` handled via
  `utils.create_softcap_scoremod` = `softcap * tanh(score / softcap)` applied to
  the pre-mask score (same order as the L1 oracle: scale → softcap → mask →
  softmax); arch 9.x supported; `softmax_scale=None` defaults to `1/sqrt(D)`.
- `flash_attn/cute/utils.py::compute_fastdiv_mods` +
  `flash_attn/cute/pack_gqa.py::pack_gqa_layout` — with `aux_tensors` present,
  `q_idx`/`kv_idx` passed to `mask_mod` are wrapped to **token indices**
  (PackGQA folds `qhead_per_kvhead` into the seqlen mode; divmod by seqlen).
  For our single packed sequence (b=1, no cu_seqlens) they are physical indices
  in `[0, T)`.
- `tests/cute/mask_mod_definitions.py` (same pin) — aux indexing idiom
  `aux[batch[0], head[0], m_idx[0]]`, clamped reads `read_aux_clamped` via
  `seqlen_info.offset_q/offset_k/seqlen_q/seqlen_k` for padded tile lanes;
  `tests/cute/test_mask_mod.py::scalar_limit_mask` — `aux_scalars` idiom
  `cutlass.Int32(aux_scalars[0])`.

## Chosen packing

**Single packed sequence + branch-id aux tensors**: pinned `flash_attn_func`
with batch size 1 over the original contiguous unique `(T, H, D)` Q/K/V
(`unsqueeze(0)` view — no copy, no expansion, no pages), `mask_mod=branch_mask_mod`,
`aux_tensors=[seg_id, seg_prefix_len, positions]` (3 × `T` int32, built once per
batch by `build_metadata`), `aux_scalars=(window,)`. The alternative (per-question
varlen via `flash_attn_varlen_func` + `cu_seqlens`) was verified expressible too,
but either duplicates the shared prefix K/V per branch (forbidden) or still needs
per-segment aux inside each question sequence; the single packed sequence matches
the C5 single contiguous T axis directly. Mask-only: masked tiles still execute
(comparator); sparse scheduling is K2a/K2b, out of scope here.

## Prepared parity procedure (pending GPU — H100 / SM90)

Environment: CUDA 12.x H100 (cc 9.0), torch with CUDA, `nvidia-cutlass-dsl==4.2.0`,
pinned FA4 importable (`from flash_attn.cute.interface import flash_attn_func`
from the Hub rev above or the Dao-AILab pin).

Command (from repo root, on the H100 runner):

```bash
PYTHONPATH=src:. python -m pytest kernels/shared_prefix_attn/tests/test_fa4_attn.py -q
# GPU test included: -k fa4_gpu_parity_prepared ; CPU-only run skips it automatically
```

Checks in `test_fa4_gpu_parity_prepared` (all pending GPU):

1. BF16 Q/K/V `(T, H, D)` on the original packed batch (q1 3-branch + q2 + q3 rows
   from `pack_shared_prefix`), head dims **64 and 128**, **MHA** (Hq=Hkv=2) and
   **GQA** (Hq=2/Hkv=1, Hq=4/Hkv=2), explicit `scale=0.17`, `softcap` ∈ {None, 30.0},
   `window` ∈ {None, 3}; `shared_prefix_attn_fa4` vs L1 oracle
   `core_eval.attention.shared_prefix_attn` (fp32 compute) with
   `atol=2e-2, rtol=2e-2` on the `(T, Hq, D)` output.
2. Sibling/cross-question perturbation on GPU: perturb V at keys masked for a
   q1-branch query → that query's FA4 output unchanged (`atol=1e-5`).
3. Record JIT compile time of the first `mask_mod` call separately from warm calls.

Also verify on GPU (source-level expectation, executable check): with `pack_gqa`
auto-on, the `q_idx` handed to `mask_mod` is the token index (source:
`compute_fastdiv_mods` + `mask.py` divmod wrap); the numeric parity above is the
executable proof.

## Explicitly unsupported / rejected here

- No dense production mask, no expanded branch K/V, no pages, no gathered copies.
- No sparse scheduling (K2b), no new MMA/softmax/scheduler.
- SM90 only for this arm (cc 9.x); no Blackwell/SM100 claims.
- bf16/fp16 Q/K/V only; head dim multiple of 8, ≤ 256; fp8 rejected (SM100-only).
- fp32/other dtypes, non-CUDA devices, missing FA4 install → explicit errors.

## K2a — sparse tile metadata (CPU-verified in this branch; GPU execution is K2b)

`sparse_tiles.py` builds the compact `BlockSparseTensorsTorch` metadata for the
same single packed sequence (b=1, `cu_seqlens=None`, fixed-length path):
`mask_block_cnt (1,1,M)` / `mask_block_idx (1,1,M,E)` int32 (partial tiles, the
kernel applies the K1 `branch_mask_mod` per element), `full_block_cnt` /
`full_block_idx` (fully visible tiles, run with `mask_mod=None`),
`block_size == (tile_m, tile_n)` (SM90: `block_size[1]==tile_n`,
`block_size[0]` a multiple of `tile_m`; tile sizes from
`interface.py::_tile_size_fwd_sm90` with causal/local forced off by `mask_mod`),
head dim 1 (broadcast; required for `pack_gqa`, so GQA needs no per-head
metadata), index lists ascending so the tail KV block gets the kernel's
`mask_seqlen` masking, `cu_total_m_blocks`/`cu_block_idx_offsets` left `None`
(varlen-only). CPU tests prove the expanded full/partial/skipped tiles equal
the L1 `build_visibility` / K1 `expand_visibility` exactly (no allowed pair
skipped, no forbidden pair admitted) across adversarial layouts, windows and
tile sizes, and that metadata is compact vs a dense mask. Cached per
(batch, tile, window) config via `SparseMetadataCache`, not per layer.

## K2b — sparse tile scheduling connected to the ACTUAL FA4 op (PREPARED, not executed)

Status: **PREPARED — not executed** (CPU-only task; no CUDA run authorized).
`sparse_attn.py` implements the sparse arm and the CPU routing/metadata tests
executed here; the three-way GPU comparison below is pending GPU.

Invocation (one call, original contiguous unique Q/K/V, batch size 1):

```python
flash_attn_func(
    q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),   # (1,T,H,D) views, no copy
    softmax_scale=scale, softcap=softcap,             # native params preserved
    causal=False, pack_gqa=None,                      # mask_mod forces causal/local off; native GQA
    mask_mod=branch_mask_mod,                         # K1 element predicate (mask-list tiles)
    aux_tensors=[seg_id, seg_prefix_len, positions],  # K1 batch metadata, built once per batch
    aux_scalars=(window_scalar(window),),             # per-layer logical window
    block_sparse_tensors=meta.as_block_sparse_tensors_torch(),  # K2a BlockSparseTensorsTorch
)
```

On SM90 the kernel runs full-list blocks with `mask_mod=None`, mask-list
blocks with `branch_mask_mod`, and skips fully masked tiles
(`block_sparse_utils.py::consume_block_sparse_loads`, `flash_fwd_sm90.py` at the
Dao-AILab pin). SM90 constraints enforced before any call
(`validate_sparse_for_invocation`): `block_size[1] == tile_n`,
`block_size[0] % tile_m == 0` (tile sizes from `interface.py::_tile_size_fwd_sm90`
with the `block_size[0]` feedback, mirrored by `sm90_fwd_tile_size`), block-sparse
head dim 1 (broadcast; required with `pack_gqa`), ascending compact lists,
varlen fields `None` on the fixed-length path. Device metadata (K1 aux tensors +
K2a sparse tensors) is built/uploaded once per `(batch, head_dim, window, device)`
via `sparse_attn.get_device_metadata` — no per-layer CPU tensor creation.
The K1 mask-only arm (`branch_mask.shared_prefix_attn_fa4`) is preserved as a
separate hypothesis sharing the same `_fa4_invoke` path with
`block_sparse_tensors=None`.

### Exact K2b commands

CPU (executed in this task, torch 2.15.0 CPU venv):

```bash
# from repo root, read-only reuse of an existing CPU venv:
PYTHONPATH=src:. <venv>/bin/python -m pytest kernels/shared_prefix_attn/tests/test_fa4_attn.py -q
# -> 630 passed, 2 skipped (the two PREPARED GPU tests)
# PREPARED tile metrics (executed tile counts vs theoretical allowed pairs):
PYTHONPATH=src:. <venv>/bin/python -m pytest kernels/shared_prefix_attn/tests/test_fa4_attn.py -q -s -k k2b_prepared
```

H100 / SM90 (pending GPU — run only when authorized):

```bash
PYTHONPATH=src:. python -m pytest kernels/shared_prefix_attn/tests/test_fa4_attn.py -q
# the two GPU tests now execute:
#   test_fa4_gpu_parity_prepared            (K1 mask-only vs L1 oracle)
#   test_fa4_sparse_gpu_parity_prepared     (K2b three-way: sparse vs mask-only vs L1 oracle
#                                            on the SAME Q/K/V, BF16, D in {64,128},
#                                            MHA Hq=Hkv=2 + GQA (2,1),(4,2), scale=0.17,
#                                            softcap in {None,30.0}, window in {None,3},
#                                            sibling perturbation isolation, tile metrics)
PYTHONPATH=src:. python -m pytest "kernels/shared_prefix_attn/tests/test_fa4_attn.py::test_fa4_sparse_gpu_parity_prepared" -q -s
# record first-call JIT compile time separately from warm calls (DSL is JIT, no AOT)
```

### PREPARED metrics (CPU-computed this task; re-print with the `-s -k k2b_prepared` command above)

Executed tile counts vs theoretical allowed pairs (exact K1/L1 predicate), e.g.
`packed-q1-3branches-plus-lm`, window=None, tile (4,4): T=14, total_tiles=16,
executed=8 (full=1, partial=7), skipped=8, allowed_pairs=55,
executed_tile_pairs=128, metadata_int32=24 vs dense_mask_entries=196. SM90 tiles
on a synthetic 16x16 independent-row layout (T=256), head_dim=64 tile (192,128):
total=4, executed=3 (partial=3), skipped=1, allowed_pairs=2176,
metadata_int32=10 vs dense 65536; head_dim=128 tile (128,128): executed=2,
skipped=2. Every allowed pair sits in an executed (full/partial) tile — exact
equality of the sparse expansion with `build_visibility` is asserted in the tests.

### K2b source-evidence basis (pins above; TODO.md §14 K0-FA4 record)

`interface.py::_flash_attn_fwd` accepts `block_sparse_tensors` together with
`mask_mod` on arch 9.x; `block_sparsity.normalize_block_sparse_config` /
`infer_block_sparse_expected_shapes` define the `(B,H,M[,E])` int32 shapes
(`E <= N`, compact) and the SM90 `block_size` rules; `block_sparse_utils.py`
defines full-list (no element mod) vs mask-list (element mod) execution and the
ascending-list/`mask_seqlen` tail handling; `mask.py::call_mask_mod` and
`_resolve_causal_local_window` define the mask_mod contract used by K1. No
source evidence indicates an SM90 blocker for this combination; the numerical
proof on hardware remains pending GPU.
