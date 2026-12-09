"""Tests for the S2a candidate-only CUDA output projection (TODO §10).

CPU-runnable tests (executed here, no CUDA needed) cover dispatch/composition:
variable choice counts mapped to unique hidden rows (``repeat_interleave``
with tensor repeat counts), the metadata-only plan (candidate-dot FLOPs and
row count recorded for benchmarks, ``n_lse == 0`` — the rank-only path never
computes a full-vocab LSE), routing (CPU tensors rejected with a clear error,
no dispatch), the C4/C6 mixed-dtype/bounds contract, and equivalence of the
flat (state, target) pair mapping with the S1 rank path
(``core_eval.scoring`` ``candidate_logits`` / ``NativeHead.project``
candidate columns).

GPU tests are PREPARED, not executed here (no CUDA device / nvcc on this
host, and no CUDA execution is authorized): real matching CUDA device, parity
vs the S1 full-head candidate columns, valid target bounds incl. the padded
row boundary, exact ties, different choice counts per question, BF16 compute
with FP32 loss output, and real nonzero softcap values.  They skip with an
explicit hardware-toolchain reason; a skip is NOT a pass.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_eval.scoring import NativeHead, OptionEvents, QuestionSpec, score_questions  # noqa: E402
from kernels.output_scoring.cuda import output_scoring as os_cuda  # noqa: E402
from kernels.output_scoring.cuda import (  # noqa: E402
    CandidateBatchPlan,
    CandidateBoundsError,
    OutputScoringError,
    UnsupportedBackendError,
    build_candidate_pairs,
    candidate_scores,
    check_pair_bounds,
    cuda_available,
    kernel_stats,
    plan_candidate_scores,
    reset_kernel_stats,
)

CUDA_PRESENT = cuda_available()
requires_cuda = pytest.mark.skipif(
    not CUDA_PRESENT,
    reason="no CUDA device on this host (hardware skip, NOT a correctness result; "
    "no CUDA execution is authorized for S2a)",
)


def load_ext_or_skip():
    """Load the CUDA extension for the prepared GPU tests; skip cleanly when
    no local nvcc exists to build the .cu (build-only would still need nvcc)."""
    try:
        return os_cuda._get_extension()
    except RuntimeError as exc:
        pytest.skip(f"CUDA extension not loadable on this host (no nvcc / no prebuilt .so): {exc}")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_weight(vocab_pad=11, d=8, valid=7, bias=True, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(vocab_pad, d, generator=g).to(dtype)
    if vocab_pad > valid:
        w[valid:] = float("nan")  # padded rows must never be read
    b = torch.randn(vocab_pad, generator=g).to(dtype) if bias else None
    if b is not None and vocab_pad > valid:
        b[valid:] = float("nan")
    return w, b


def variable_count_batch():
    """4 questions with variable choice counts [1, 3, 2, 4], each sharing one
    unique predictor state; returns (state_of_question, counts, targets)."""
    state_of_question = torch.tensor([0, 2, 1, 3], dtype=torch.long)  # non-monotonic on purpose
    counts = torch.tensor([1, 3, 2, 4], dtype=torch.long)
    targets = torch.tensor([0, 5, 2, 6, 1, 3, 4, 0, 2, 6], dtype=torch.long)  # sum = 10
    return state_of_question, counts, targets


# ---------------------------------------------------------------------------
# CPU: pair building with variable choice counts (repeat counts as tensor)
# ---------------------------------------------------------------------------

def test_build_candidate_pairs_variable_counts():
    soq, counts, targets = variable_count_batch()
    states, tgt = build_candidate_pairs(soq, counts, targets)
    assert states.dtype == torch.long and tgt.dtype == torch.long
    # repeat_interleave with the counts tensor: question 1 (state 2) repeated 3x etc.
    assert states.tolist() == [0, 2, 2, 2, 1, 1, 3, 3, 3, 3]
    assert tgt.tolist() == targets.tolist()
    # list inputs and tensor repeat counts agree
    s2, t2 = build_candidate_pairs(soq.tolist(), counts.tolist(), targets.tolist())
    assert torch.equal(s2, states) and torch.equal(t2, tgt)
    # explicit repeat_interleave with a tensor repeats matches
    assert torch.equal(states, torch.repeat_interleave(soq, counts))


def test_build_candidate_pairs_zero_count_question():
    soq = torch.tensor([0, 1, 2])
    counts = torch.tensor([2, 0, 1])  # middle question has no options
    targets = torch.tensor([4, 5, 6])
    states, tgt = build_candidate_pairs(soq, counts, targets)
    assert states.tolist() == [0, 0, 2]
    assert tgt.tolist() == [4, 5, 6]


def test_build_candidate_pairs_rejects_bad_shapes():
    with pytest.raises(OutputScoringError):
        build_candidate_pairs([0, 1], [1], [0])  # length mismatch
    with pytest.raises(OutputScoringError):
        build_candidate_pairs([0], [2], [0])  # sum(counts) != len(targets)
    with pytest.raises(OutputScoringError):
        build_candidate_pairs([0], [-1], [])  # negative count
    with pytest.raises(OutputScoringError):
        build_candidate_pairs([0], [1], [[0]])  # targets must be 1D


# ---------------------------------------------------------------------------
# CPU: metadata-only plan — FLOPs/row accounting and the no-LSE rank-only path
# ---------------------------------------------------------------------------

def test_plan_records_flops_rows_and_zero_lse():
    soq, counts, targets = variable_count_batch()
    states, tgt = build_candidate_pairs(soq, counts, targets)
    w, b = make_weight()
    hidden = torch.randn(4, 8)
    plan = plan_candidate_scores(hidden, w, states, tgt, bias=b, valid_vocab=7)
    assert isinstance(plan, CandidateBatchPlan)
    assert plan.n_pairs == 10 and plan.n_states == 4 and plan.hidden_dim == 8
    assert plan.candidate_dot_flops == 2 * 10 * 8  # one MAC = 2 flops per pair row
    assert plan.n_lse == 0  # rank-only: no full-vocab LSE
    assert plan.n_launches == 1  # one launch for the whole batch
    assert plan.ops == ("candidate_dot",)  # no logsumexp op in the plan
    assert plan.valid_vocab == 7 and plan.has_bias
    assert plan.backend == "unsupported"  # CPU tensors here
    # empty batch: zero launches, zero flops, still zero LSE
    plan0 = plan_candidate_scores(hidden, w, torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))
    assert plan0.n_pairs == 0 and plan0.n_launches == 0 and plan0.candidate_dot_flops == 0 and plan0.n_lse == 0


def test_rank_only_routing_never_touches_logsumexp(monkeypatch):
    """The CPU-routable composition of the rank-only path (pair building +
    planning + bounds) must not invoke any full-vocab normalization."""
    def boom(*a, **k):
        raise AssertionError("logsumexp must not be called in rank-only mode")

    monkeypatch.setattr(torch, "logsumexp", boom)
    monkeypatch.setattr(torch, "softmax", boom)
    soq, counts, targets = variable_count_batch()
    states, tgt = build_candidate_pairs(soq, counts, targets)
    w, b = make_weight()
    hidden = torch.randn(4, 8)
    plan = plan_candidate_scores(hidden, w, states, tgt, bias=b, valid_vocab=7, softcap=30.0)
    check_pair_bounds(states, tgt, plan.n_states, plan.valid_vocab)
    assert plan.n_lse == 0 and plan.ops == ("candidate_dot",)


# ---------------------------------------------------------------------------
# CPU: routing / dispatch
# ---------------------------------------------------------------------------

def test_candidate_scores_rejects_cpu_tensors_without_dispatch(monkeypatch):
    monkeypatch.delenv("CORE_EVAL_OUTPUT_SCORING_SO", raising=False)
    reset_kernel_stats()
    soq, counts, targets = variable_count_batch()
    states, tgt = build_candidate_pairs(soq, counts, targets)
    w, b = make_weight()
    hidden = torch.randn(4, 8)
    with pytest.raises(UnsupportedBackendError, match="CUDA"):
        candidate_scores(hidden, w, states, tgt, bias=b, valid_vocab=7)
    assert kernel_stats()["kernel_calls"] == 0  # nothing was dispatched


def test_extension_load_error_is_clear_without_toolchain(monkeypatch):
    monkeypatch.delenv("CORE_EVAL_OUTPUT_SCORING_SO", raising=False)
    monkeypatch.setattr(os_cuda, "_ext", None)
    monkeypatch.setattr(os_cuda, "_ext_key", None)
    if shutil.which("nvcc") is not None:
        pytest.skip("nvcc present; build path would be exercised instead")
    with pytest.raises(RuntimeError, match="nvcc|CORE_EVAL_OUTPUT_SCORING_SO"):
        os_cuda._get_extension()


# ---------------------------------------------------------------------------
# CPU: bounds + mixed-dtype contract
# ---------------------------------------------------------------------------

def test_check_pair_bounds_valid_and_pad_boundary():
    states = torch.tensor([0, 3, 1])
    targets = torch.tensor([0, 6, 3])  # 6 == valid_vocab - 1 is the last valid row
    check_pair_bounds(states, targets, n_states=4, valid_vocab=7)
    with pytest.raises(CandidateBoundsError, match="trimmed valid vocab"):
        check_pair_bounds(states, torch.tensor([0, 7, 3]), 4, 7)  # first padded row
    with pytest.raises(CandidateBoundsError):
        check_pair_bounds(states, torch.tensor([0, 10, 3]), 4, 7)  # deep in the pad
    with pytest.raises(CandidateBoundsError):
        check_pair_bounds(torch.tensor([0, 4, 1]), targets, 4, 7)  # state == n_states
    with pytest.raises(CandidateBoundsError):
        check_pair_bounds(torch.tensor([0, -1, 1]), targets, 4, 7)


def test_plan_mixed_dtype_contract():
    w, b = make_weight(dtype=torch.bfloat16)
    hidden = torch.randn(4, 8)  # fp32 hidden, bf16 weight -> promote to fp32 compute
    states = torch.tensor([0, 1])
    targets = torch.tensor([0, 1])
    plan = plan_candidate_scores(hidden, w, states, targets, compute_dtype=None, output_dtype=torch.float32)
    assert plan.compute_dtype == torch.float32  # promoted, not silently downcast
    plan = plan_candidate_scores(hidden, w, states, targets, compute_dtype=torch.bfloat16, output_dtype=torch.float32)
    assert plan.compute_dtype == torch.bfloat16 and plan.output_dtype == torch.float32
    # loss-downcast mixed precision is rejected, never silently cast
    with pytest.raises(OutputScoringError, match="lower precision"):
        plan_candidate_scores(hidden, w, states, targets, compute_dtype=torch.float32, output_dtype=torch.bfloat16)
    # unsupported precision
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, w, states, targets, compute_dtype=torch.int32)


def test_plan_validation_rejects_bad_inputs():
    w, b = make_weight()
    hidden = torch.randn(4, 8)
    s = torch.tensor([0])
    t = torch.tensor([0])
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(torch.randn(4), w, s, t)  # hidden not 2D
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, torch.randn(7), s, t)  # weight not 2D
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, torch.randn(7, 9), s, t)  # dim mismatch
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, w, s, t, bias=torch.randn(5))  # bias length
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, w, s, t, valid_vocab=0)
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, w, s, t, valid_vocab=12)  # > V_pad
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, w, s, t, valid_vocab=2.5)
    for bad in (0.0, -1.0, float("nan"), float("inf"), "30", True):
        with pytest.raises(OutputScoringError):
            plan_candidate_scores(hidden, w, s, t, softcap=bad)
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, w, torch.tensor([0, 1]), t)  # numel mismatch
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, w, torch.tensor([[0]]), t)  # states not 1D
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, w, torch.tensor([0.5]), t)  # states not integer
    # quantized weight is rejected explicitly
    wq = torch.quantize_per_tensor(torch.randn(11, 8), 0.1, 0, torch.qint8)
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, wq, s, t)
    # device mismatch
    with pytest.raises(OutputScoringError, match="same device"):
        plan_candidate_scores(hidden, w.to("meta"), s, t)


# ---------------------------------------------------------------------------
# CPU: the flat pair mapping equals the S1 rank path (candidate columns)
# ---------------------------------------------------------------------------

def test_pair_mapping_matches_s1_rank_candidate_columns():
    """The (states, targets) pairs this op consumes must select exactly the
    same candidate logits as the S1 rank-only path: one projection of the
    unique states against the unique candidate weight rows (full-head
    candidate columns), gathered at the pairs."""
    g = torch.Generator().manual_seed(7)
    U, d, V_pad, valid = 4, 8, 11, 7
    hidden = torch.randn(U, d, generator=g)
    w, b = make_weight(vocab_pad=V_pad, d=d, valid=valid, seed=3)
    head = NativeHead(weight=w, bias=b, valid_vocab=valid, compute_dtype=torch.float32,
                      output_dtype=torch.float32, softcap=None)
    soq, counts, targets = variable_count_batch()
    states, tgt = build_candidate_pairs(soq, counts, targets)

    # S1 reference: rank-mode score_questions over the same questions.
    questions = []
    off = 0
    for qi, n in enumerate(counts.tolist()):
        opts = tuple(
            OptionEvents(option=j, events=torch.tensor([[int(soq[qi]), int(targets[off + j])]]))
            for j in range(n)
        )
        questions.append(QuestionSpec(question_id=f"q{qi}", options=opts))
        off += n
    ref = score_questions(hidden, head, questions, mode="rank")
    assert ref.audit.n_lse == 0  # S1 rank mode: no LSE either

    # Full-head candidate columns (S1 candidate projection over unique rows),
    # gathered at our flat pairs — this is exactly what the CUDA kernel
    # computes per pair.
    used_states, s_inv = torch.unique(states, return_inverse=True)
    uniq_cands, c_inv = torch.unique(tgt, return_inverse=True)
    cols = head.project(hidden[used_states], rows=uniq_cands)  # (S, K) candidate columns
    pair_logits = cols[s_inv, c_inv]  # (E,)
    assert torch.allclose(pair_logits, -ref.audit.event_scores.to(torch.float32), atol=1e-6)

    # And the S1 raw primitive candidate_logits over candidate rows agrees too.
    from core_eval.scoring import candidate_logits
    raw = candidate_logits(hidden, head.weight[:valid], head.bias[:valid], rows=uniq_cands)
    assert torch.allclose(raw[s_inv, c_inv], pair_logits, atol=1e-6)


def test_pair_mapping_ties_and_variable_counts():
    """Composition-level tie check: duplicated candidate rows map to the same
    column, hence identical logits (first-wins-tie is the consumer's rule)."""
    d, V_pad, valid = 8, 6, 6
    g = torch.Generator().manual_seed(11)
    w = torch.randn(V_pad, d, generator=g)
    w[4] = w[1]  # duplicate candidate row -> exact tie
    b = torch.zeros(V_pad)
    hidden = torch.randn(2, d, generator=g)
    head = NativeHead(weight=w, bias=b, valid_vocab=valid)
    soq = torch.tensor([0, 1])
    counts = torch.tensor([3, 1])  # variable choice counts
    targets = torch.tensor([1, 4, 2, 0])  # question 0 ties between options 0 and 1
    states, tgt = build_candidate_pairs(soq, counts, targets)
    uniq_cands, c_inv = torch.unique(tgt, return_inverse=True)
    cols = head.project(hidden[states], rows=uniq_cands)
    pair_logits = cols[torch.arange(len(states)), c_inv]
    assert pair_logits[0] == pair_logits[1]  # bitwise tie, same column values
    plan = plan_candidate_scores(hidden, w, states, tgt, bias=b, valid_vocab=valid)
    assert plan.n_pairs == 4 and plan.candidate_dot_flops == 2 * 4 * d


# ---------------------------------------------------------------------------
# Prepared GPU tests — NOT executed here (no CUDA device/nvcc, no CUDA
# execution authorized).  Each asserts real device dispatch via kernel_stats.
# ---------------------------------------------------------------------------

@requires_cuda
def test_gpu_parity_vs_s1_candidate_columns_fp32():
    ext = load_ext_or_skip()
    reset_kernel_stats()
    g = torch.Generator().manual_seed(0)
    U, d, V_pad, valid = 5, 64, 12, 9
    hidden = torch.randn(U, d, generator=g, device="cuda")
    w, b = make_weight(vocab_pad=V_pad, d=d, valid=valid, seed=1)
    w, b = w.cuda(), b.cuda()
    head = NativeHead(weight=w, bias=b, valid_vocab=valid)
    soq, counts, targets = variable_count_batch()
    states, tgt = build_candidate_pairs(soq, counts, targets)
    states, tgt = states.cuda(), tgt.cuda()

    res = candidate_scores(hidden, w, states, tgt, bias=b, valid_vocab=valid,
                           compute_dtype=torch.float32, output_dtype=torch.float32)
    assert res.logits.device.type == "cuda" and res.logits.dtype == torch.float32
    assert res.logits.shape == (10,)
    assert res.n_lse == 0 and res.n_rows == 10 and res.candidate_dot_flops == 2 * 10 * d
    assert kernel_stats()["kernel_calls"] == 1  # exactly one launch for the batch

    used_states, s_inv = torch.unique(states, return_inverse=True)
    uniq_cands, c_inv = torch.unique(tgt, return_inverse=True)
    ref = head.project(hidden[used_states], rows=uniq_cands)[s_inv, c_inv]
    assert torch.allclose(res.logits, ref, atol=1e-5, rtol=1e-5)


@requires_cuda
def test_gpu_padded_vocab_rows_never_projected():
    ext = load_ext_or_skip()
    U, d, V_pad, valid = 3, 32, 10, 6
    g = torch.Generator().manual_seed(2)
    hidden = torch.randn(U, d, generator=g, device="cuda")
    w, b = make_weight(vocab_pad=V_pad, d=d, valid=valid, seed=5)  # pad rows are NaN
    w, b = w.cuda(), b.cuda()
    targets = torch.tensor([0, 5, 3, 5, 1], device="cuda")  # only valid rows
    states = torch.tensor([0, 0, 1, 2, 2], device="cuda")
    res = candidate_scores(hidden, w, states, targets, bias=b, valid_vocab=valid)
    assert torch.isfinite(res.logits).all()  # NaN pad rows were never read


@requires_cuda
def test_gpu_bounds_error_flag_single_sync():
    ext = load_ext_or_skip()
    U, d, V_pad, valid = 2, 16, 8, 5
    hidden = torch.randn(U, d, device="cuda")
    w, b = make_weight(vocab_pad=V_pad, d=d, valid=valid, seed=6)
    w = w.cuda()
    states = torch.tensor([0, 1], device="cuda")
    bad = torch.tensor([0, valid], device="cuda")  # first padded row -> reject
    with pytest.raises(CandidateBoundsError):
        candidate_scores(hidden, w, states, bad, valid_vocab=valid)
    bad_state = torch.tensor([U, 0], device="cuda")
    ok_t = torch.tensor([0, 1], device="cuda")
    with pytest.raises(CandidateBoundsError):
        candidate_scores(hidden, w, bad_state, ok_t, valid_vocab=valid)


@requires_cuda
def test_gpu_exact_ties_and_variable_choice_counts():
    ext = load_ext_or_skip()
    d, V_pad, valid = 32, 8, 8
    g = torch.Generator().manual_seed(3)
    w = torch.randn(V_pad, d, generator=g, device="cuda")
    w[6] = w[2]  # duplicated candidate row
    hidden = torch.randn(3, d, generator=g, device="cuda")
    soq = torch.tensor([0, 1, 2], device="cuda")
    counts = torch.tensor([4, 1, 2], device="cuda")  # different choice counts
    targets = torch.tensor([2, 6, 0, 5, 1, 3, 7], device="cuda")
    states, tgt = build_candidate_pairs(soq, counts, targets)
    states, tgt = states.cuda(), tgt.cuda()
    res = candidate_scores(hidden, w, states, tgt, valid_vocab=valid)
    assert res.logits.shape == (7,)
    assert res.logits[0] == res.logits[1]  # bitwise tie from the duplicate row
    assert kernel_stats()["kernel_calls"] >= 1


@requires_cuda
@pytest.mark.parametrize("compute", [torch.bfloat16, torch.float16, torch.float32])
def test_gpu_mixed_dtype_bf16_softcap_bias_parity(compute):
    ext = load_ext_or_skip()
    U, d, V_pad, valid, softcap = 4, 48, 13, 10, 30.0
    g = torch.Generator().manual_seed(4)
    hidden = torch.randn(U, d, generator=g).cuda()  # fp32 hidden, reduced compute
    w, b = make_weight(vocab_pad=V_pad, d=d, valid=valid, seed=8, dtype=compute)
    w, b = w.cuda(), b.cuda()
    head = NativeHead(weight=w, bias=b, valid_vocab=valid, compute_dtype=compute,
                      output_dtype=torch.float32, softcap=softcap)
    soq, counts, targets = variable_count_batch()
    states, tgt = build_candidate_pairs(soq, counts, targets)
    states, tgt = states.cuda(), tgt.cuda()
    res = candidate_scores(hidden, w, states, tgt, bias=b, valid_vocab=valid,
                           compute_dtype=compute, output_dtype=torch.float32, softcap=softcap)
    assert res.logits.dtype == torch.float32
    used_states, s_inv = torch.unique(states, return_inverse=True)
    uniq_cands, c_inv = torch.unique(tgt, return_inverse=True)
    ref = head.project(hidden[used_states], rows=uniq_cands)[s_inv, c_inv]
    atol = 2e-2 if compute in (torch.bfloat16, torch.float16) else 1e-5
    assert torch.allclose(res.logits, ref, atol=atol, rtol=atol)
    # real nonzero softcap semantics: |logit| <= softcap and finite
    assert torch.isfinite(res.logits).all()
    assert bool((res.logits.abs() <= softcap + 1e-3).all())
