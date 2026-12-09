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

K2b (pending GPU) should call the pinned `flash_attn_func` with
`block_sparse_tensors=meta.as_block_sparse_tensors_torch()` **plus**
`mask_mod=branch_mask_mod` (partial tiles still need the element predicate) and
compare mask-only vs sparse vs the L1 oracle on H100/SM90.
