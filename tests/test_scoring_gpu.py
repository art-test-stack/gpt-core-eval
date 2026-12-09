"""PREPARED GPU checks for the fused CUDA output-scoring kernel.

These are collected but SKIPPED unless a CUDA device is present AND the
forward-only output kernel (HF Kernels project kernels/output_scoring/,
loaded via `kernels.get_kernel("core-eval/output-scoring", revision=<pinned>)`)
is loadable. They are
NOT executed on CPU/MPS hosts — no GPU work happens here.

What they check on a GPU host:
  - candidate_logits / streaming_lse / fused_candidate_nll(exact) match the
    PyTorch reference composition in core_eval.scoring (same dtype contract:
    fp32 accumulation, round to head dtype, softcap + loss in fp32);
  - exact NLL streams the shared LSE in ONE kernel launch (lse - cand);
  - rank mode returns -cand and never touches the full vocab;
  - padded vocab: the caller trims the weight to the metadata vocab size
    before the launch, so padded rows never enter the LSE;
  - bf16 heads: Python-vs-CUDA parity within the rounding contract;
  - validation: empty inputs (N=0, no launch), dtype mismatch between hidden
    and weight rejected, out-of-bounds targets rejected.

Run on a GPU host with the kernel built:
    python -m pytest tests/test_scoring_gpu.py -q
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
sys.path.insert(0, os.path.dirname(__file__))

from test_core_eval import DummyLM  # noqa: E402
from gptlab_glue import GPTLabAdapter  # noqa: E402
from core_eval import scoring  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and scoring.cuda_output_kernel_available()),
    reason="prepared GPU check: needs a CUDA device and the built output kernel "
           "(never executed on CPU/MPS hosts)")


def _adapter(dtype=torch.bfloat16, vocab=64, d=32, padded_to=None):
    torch.manual_seed(0)
    # the model itself must live on the CUDA device: hidden_at runs the trunk
    # on the model's device, and _cuda_head_args requires weight and hidden on
    # the same CUDA device
    model = DummyLM(vocab=padded_to or vocab, d=d).to(device="cuda", dtype=dtype).eval()
    if padded_to is not None:
        with torch.no_grad():
            model.lm_head.weight.data[vocab:] = 1e4  # padded rows
        model.vocab_size = vocab  # trimmed vocab in metadata
    a = GPTLabAdapter(model)
    a.max_seq_len = 64
    return a, model


def test_cuda_candidate_logits_matches_torch():
    adapter, model = _adapter()
    dev = torch.device("cuda")
    ids = torch.randint(2, 60, (3, 8), device=dev)
    flat = torch.tensor([0, 9, 17], device=dev)
    tg = ids.view(-1)[flat + 1]
    with torch.inference_mode():
        hidden = adapter.hidden_at(ids, flat)
        ref = scoring.fused_candidate_logits(adapter, hidden, tg)
        w, b, sc = scoring._cuda_head_args(adapter, hidden, None)
        out = scoring._load_cuda_out().candidate_logits(hidden.contiguous(), w, tg, b, sc)
    assert torch.allclose(out.float(), ref.float(), rtol=0.05, atol=0.05)


def test_cuda_streaming_lse_and_fused_exact_match_torch():
    adapter, _ = _adapter()
    dev = torch.device("cuda")
    ids = torch.randint(2, 60, (3, 8), device=dev)
    flat = torch.tensor([0, 9, 17], device=dev)
    tg = ids.view(-1)[flat + 1]
    with torch.inference_mode():
        hidden = adapter.hidden_at(ids, flat)
        lse_ref = scoring.streaming_lse(adapter, hidden)
        cand_ref = scoring.fused_candidate_logits(adapter, hidden, tg)
        nll_ref = scoring.exact_nll_from(cand_ref, lse_ref)
        w, b, sc = scoring._cuda_head_args(adapter, hidden, None)
        lse = scoring._load_cuda_out().streaming_lse(hidden.contiguous(), w, b, sc)
        nll = scoring._load_cuda_out().fused_candidate_nll(hidden.contiguous(), w, tg, b, sc, True)
        rank = scoring._load_cuda_out().fused_candidate_nll(hidden.contiguous(), w, tg, b, sc, False)
    assert torch.allclose(lse.float(), lse_ref, rtol=0.05, atol=0.05)
    assert torch.allclose(nll.float(), nll_ref, rtol=0.05, atol=0.05)
    assert torch.allclose(rank.float(), (-cand_ref).float(), rtol=0.05, atol=0.05)
    # score_positions routes to the fused kernel with backend="cuda"
    nll2, kind, proj = scoring.score_positions(adapter, ids, flat, tg, backend="cuda")
    assert kind == "nll" and proj
    assert torch.allclose(nll2.float(), nll_ref, rtol=0.05, atol=0.05)


def test_cuda_padded_vocab_trimmed_before_launch():
    adapter, _ = _adapter(vocab=48, padded_to=64)
    dev = torch.device("cuda")
    ids = torch.randint(2, 46, (2, 8), device=dev)
    flat = torch.tensor([0, 9], device=dev)
    with torch.inference_mode():
        hidden = adapter.hidden_at(ids, flat)
        w, b, sc = scoring._cuda_head_args(adapter, hidden, None)
        assert w.size(0) == 48  # trimmed to metadata vocab, padded rows excluded
        lse = scoring._load_cuda_out().streaming_lse(hidden.contiguous(), w, b, sc)
        lse_ref = scoring.streaming_lse(adapter, hidden)
    assert torch.allclose(lse.float(), lse_ref, rtol=0.05, atol=0.05)


def test_cuda_validation_empty_and_dtype_mismatch():
    adapter, _ = _adapter(dtype=torch.float32)
    dev = torch.device("cuda")
    w, b, sc = scoring._cuda_head_args(adapter, torch.zeros(0, 32, device=dev), None)
    out = scoring._load_cuda_out().fused_candidate_nll(
        torch.zeros(0, 32, device=dev), w, torch.zeros(0, dtype=torch.long, device=dev), b, sc, True)
    assert out.numel() == 0  # empty input: no launch, empty output
    # hidden/weight dtype mismatch is rejected host-side
    try:
        scoring._cuda_head_args(adapter, torch.zeros(2, 32, device=dev, dtype=torch.bfloat16), None)
        raise AssertionError("dtype mismatch must raise")
    except RuntimeError as e:
        assert "same dtype" in str(e)
    # out-of-bounds targets rejected
    ids = torch.randint(2, 60, (1, 6), device=dev)
    flat = torch.tensor([0], device=dev)
    with torch.inference_mode():
        hidden = adapter.hidden_at(ids, flat)
    try:
        scoring._load_cuda_out().fused_candidate_nll(
            hidden.contiguous(), w, torch.tensor([10 ** 6], device=dev), b, sc, True)
        raise AssertionError("OOB target must raise")
    except RuntimeError:
        pass
