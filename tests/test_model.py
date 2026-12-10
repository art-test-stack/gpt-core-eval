"""A1 tests for the C4 model adapter (src/core_eval/model.py + benchmarks/gptlab.py).

Real tiny causal transformers within laptop limits (<=2 layers, d_model/depth
<= 32, <=2 query heads, context <= 258, <=4 rows per forward), on CPU:

- HF transformers 5.27 (bench extra): tiny LlamaForCausalLM, attention registry
  layout (B,H,T,D) in / (B,T,H,D) out, scaling supplied by the module.
- GPT-Lab @ 3a2b132 (read-only reference, path via CORE_EVAL_GPTLAB_SRC): tiny
  DenseTransformer, attention layout (B,T,H,D) both ways.

Verified against the native full forward for identical inputs/positions, with
instrumentation of full-head call count/shape and trunk count, exception
restoration, and ordinary + injected (C5) attention contracts.
"""

import math
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from core_eval.attention import (  # noqa: E402
    UnsupportedBackendError,
    get_attention_backend,
    shared_prefix_attn as oracle_attn,
)
from core_eval.model import (  # noqa: E402
    ModelAdapter,
    UnsupportedModelError,
    hf_backend,
)

transformers = pytest.importorskip("transformers", reason="bench extra: transformers not installed")

_gptlab_src = os.environ.get("CORE_EVAL_GPTLAB_SRC")
if _gptlab_src:
    sys.path.insert(0, _gptlab_src)

import benchmarks.gptlab as gptlab_glue  # noqa: E402


class DummyTokenizer:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.bos_token_id = 0
        self.eos_token_id = 1


# ---------------------------------------------------------------------- #
# C5 reference attention op (torch math) used as the injected op         #
# ---------------------------------------------------------------------- #

def torch_shared_prefix_attn(q, k, v, *, segments, positions, scale, softcap=None, window=None):
    """C5 op: q (T,Hq,D), k/v (T,Hkv,D) -> (T,Hq,D).

    Visibility = shared root prefix [0, prefix_len) + own segment, plus logical
    causal/window condition on positions (bottom-right aligned).
    """
    T, Hq, D = q.shape
    Hkv = k.shape[1]
    assert Hq % Hkv == 0, "GQA: Hq must be divisible by Hkv"
    rep = Hq // Hkv
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    pos = positions.detach().to(torch.long).cpu()
    seg = segments.detach().to(torch.long).cpu()
    visible = torch.zeros(T, T, dtype=torch.bool)
    for s, e, p in seg.tolist():
        visible[s:e, s:e] = True   # own segment
        visible[s:e, :p] = True    # shared root prefix
    causal = pos[:, None] >= pos[None, :]
    if window is not None:
        # C5 contract (settled in TODO section 14): window is None or a positive
        # int = LEFT-only logical window; right is always 0 (adapters reject
        # right != 0 before the op is called).
        left = int(window)
        causal &= pos[None, :] >= (pos[:, None] - left)
    mask = visible & causal
    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * scale
    if softcap is not None:
        scores = softcap * torch.tanh(scores / softcap)
    scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
    w = torch.softmax(scores, dim=-1)
    out = torch.einsum("hqk,khd->qhd", w, v.float())
    return out.to(q.dtype)


# ---------------------------------------------------------------------- #
# tiny model fixtures                                                     #
# ---------------------------------------------------------------------- #

def _hf_config(**kw):
    from transformers import LlamaConfig
    base = dict(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=32,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        attention_bias=False, tie_word_embeddings=False,
    )
    base.update(kw)
    return LlamaConfig(**base)


def make_hf_model(**kw):
    from transformers import LlamaForCausalLM
    torch.manual_seed(1234)
    cfg = _hf_config(**kw)
    model = LlamaForCausalLM(cfg).to("cpu").eval()
    return model, DummyTokenizer(cfg.vocab_size)


def _gptlab():
    return pytest.importorskip(
        "gpt_lab.model.gpt", reason="gpt-lab source not available; set CORE_EVAL_GPTLAB_SRC")


def make_gptlab_model(**overrides):
    gpt = _gptlab()
    from gpt_lab.model.gpt import DenseTransformer
    from gpt_lab.utils.schemas import TransformerConfig
    torch.manual_seed(1234)
    base = dict(
        vocab_size=100, max_context=32, d_model=32, d_ffn=64,
        n_heads=2, n_kv_heads=2, n_layers=2, d_head=16,
        window_pattern="L", attn_impl="sdpa", softcap=18.0,
    )
    base.update(overrides)
    cfg = TransformerConfig(**base)
    model = DenseTransformer(cfg).to("cpu")
    model.init_weights()
    model.eval()
    return model, DummyTokenizer(cfg.vocab_size)


def make_gptlab_adapter(**overrides):
    model, tok = make_gptlab_model(**overrides)
    return gptlab_glue.gptlab_adapter(model, tok), model


def make_hf_adapter(**kw):
    model, tok = make_hf_model(**kw)
    return ModelAdapter(model, tok), model


def _ids(B, T, vocab, seed=7):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (B, T), generator=g)


def _select(B, T, cols):
    rows = torch.arange(B).repeat_interleave(len(cols))
    c = torch.tensor(cols).repeat(B)
    return torch.stack([rows, c], dim=1)


# ---------------------------------------------------------------------- #
# capability flags                                                        #
# ---------------------------------------------------------------------- #

def test_capabilities_hf():
    adapter, model = make_hf_adapter(num_key_value_heads=1)
    cap = adapter.capabilities
    attn0 = model.model.layers[0].self_attn
    assert cap.attn_layout == "BHTD"           # HF registry 5.27: (B,H,T,D) in
    assert cap.positional == "rope" and cap.rope_type == "default"
    assert cap.native_scale == attn0.scaling == 16 ** -0.5   # supplied scale, not guessed
    assert cap.gqa is True
    assert cap.sliding_window is False
    assert cap.logits_softcap is None and cap.attention_softcap is None
    assert cap.head_bias is False
    assert cap.head_dtype == model.lm_head.weight.dtype
    assert cap.tied_embeddings is False
    assert cap.max_context == 32
    assert cap.attn_impl == "sdpa"


def test_capabilities_hf_sliding_window():
    adapter, _ = make_hf_adapter(sliding_window=8, layer_types=["sliding_attention", "full_attention"])
    assert adapter.capabilities.sliding_window is True


def test_capabilities_gptlab():
    adapter, model = make_gptlab_adapter()
    cap = adapter.capabilities
    assert cap.attn_layout == "BTHD"           # GPT-Lab @3a2b132: (B,T,H,D)
    assert cap.positional == "rope" and cap.rope_type == "default"
    assert cap.native_scale is None            # native passes softmax_scale=None -> 1/sqrt(d_head)
    assert cap.logits_softcap == 18.0
    assert cap.attention_softcap is None
    assert cap.gqa is False and cap.qk_norm is True
    assert cap.sliding_window is False
    assert cap.head_bias is False
    assert cap.tied_embeddings is False        # default "embs;value_embs;head" has no multi-name group
    assert cap.max_context == 32
    assert cap.attn_impl == "sdpa"


def test_capabilities_gptlab_gqa_window_tied_softcap():
    adapter, model = make_gptlab_adapter(
        n_kv_heads=1, window_pattern="SS", window_size=4, softcap=12.0,
        tie_embeddings="embs,head",
    )
    cap = adapter.capabilities
    assert cap.gqa is True
    assert cap.sliding_window is True
    assert model.window_sizes == [(4, 0), (-1, 0)]
    assert cap.logits_softcap == 12.0
    assert cap.tied_embeddings is True         # lm_head.weight IS embeds.weight
    assert model.lm_head.weight is model.embeds.weight


# ---------------------------------------------------------------------- #
# selected-output parity vs native full forward                           #
# ---------------------------------------------------------------------- #

def test_hf_selected_parity_and_trunk_hidden():
    adapter, model = make_hf_adapter()
    ids = _ids(2, 6, adapter.vocab_size)
    select = _select(2, 6, [1, 3, 5])

    ref = model(input_ids=ids)  # logits_to_keep=0 -> full (B,T,V)
    trunk_ref = model.model(input_ids=ids, use_cache=False).last_hidden_state

    out = adapter.forward_selected(ids, select=select)
    assert out.stats.trunk_calls == 1
    # trunk hidden equals native trunk exactly (same native modules, one call)
    hidden = adapter.forward_hidden(ids).hidden
    assert torch.equal(hidden, trunk_ref)
    # selected logits equal native full-forward logits at the same positions
    assert out.logits.shape == (select.shape[0], adapter.vocab_size)
    ref_sel = ref.logits[select[:, 0], select[:, 1]]
    assert torch.allclose(out.logits, ref_sel, atol=1e-6, rtol=1e-6)


def test_gptlab_selected_parity_and_trim_softcap():
    adapter, model = make_gptlab_adapter()  # vocab 100, padded head 128
    assert model.lm_head.weight.shape[0] == 128  # padded
    ids = _ids(2, 6, adapter.vocab_size)
    select = _select(2, 6, [0, 2, 5])

    ref = model(ids, labels=ids)  # labels path: all positions, compute dtype, softcapped, trimmed
    assert ref.logits.shape == (2, 6, 100)

    out = adapter.forward_selected(ids, select=select)
    assert out.stats.trunk_calls == 1
    assert out.logits.shape == (select.shape[0], 100)
    ref_sel = ref.logits[select[:, 0], select[:, 1]]
    assert torch.allclose(out.logits, ref_sel, atol=1e-6, rtol=1e-6)

    # trunk hidden equals native trunk (final norm applied) bitwise on CPU.
    # Reference-side capture: hook on the last block; its output is the
    # post-last-layer hidden, so apply the native final norm to compare.
    captured = []
    handle = model.blocks[-1].register_forward_hook(lambda m, inp, out: captured.append(out[0].detach()))
    try:
        model(ids, labels=ids)
    finally:
        handle.remove()
    final_hidden = model.norm(captured[-1])
    hidden = adapter.forward_hidden(ids).hidden
    assert torch.equal(hidden, final_hidden)

    # generation-path (labels=None) semantics: last position only, fp32 upcast
    gen_ref = model(ids).logits  # (B, 1, V) float32
    last = adapter.head(adapter.forward_hidden(ids).hidden[:, -1, :], upcast=True)
    assert last.dtype == torch.float32
    assert torch.allclose(last, gen_ref[:, 0, :], atol=1e-6)


def test_gptlab_loss_semantics_parity():
    adapter, model = make_gptlab_adapter()
    ids = _ids(2, 6, adapter.vocab_size)
    ref = model(ids, labels=ids)
    hidden = adapter.forward_hidden(ids).hidden
    full_logits = adapter.head(hidden.reshape(-1, hidden.shape[-1])).reshape(2, 6, -1)
    loss = adapter.native_loss(full_logits, ids)
    assert loss.dtype == torch.float32  # native upcasts logits to fp32 before CE
    assert torch.allclose(loss, ref.loss, atol=1e-6)


def test_hf_loss_semantics_parity():
    adapter, model = make_hf_adapter()
    ids = _ids(2, 6, adapter.vocab_size)
    ref = model(input_ids=ids, labels=ids)
    hidden = adapter.forward_hidden(ids).hidden
    full_logits = adapter.head(hidden.reshape(-1, hidden.shape[-1])).reshape(2, 6, -1)
    loss = adapter.native_loss(full_logits, ids)
    assert torch.allclose(loss, ref.loss, atol=1e-6)


# ---------------------------------------------------------------------- #
# instrumentation: trunk skips the full head                              #
# ---------------------------------------------------------------------- #

def _head_hook(model):
    calls = []
    handle = model.lm_head.register_forward_hook(lambda m, inp, out: calls.append(tuple(inp[0].shape)))
    return calls, handle


def test_head_not_called_during_trunk_gptlab():
    adapter, model = make_gptlab_adapter()
    ids = _ids(2, 6, adapter.vocab_size)
    select = _select(2, 6, [1, 4])
    calls, handle = _head_hook(model)
    try:
        out = adapter.forward_hidden(ids)
        assert calls == []                       # ZERO full-head calls in the trunk forward
        assert out.stats.trunk_calls == 1        # exactly one trunk forward
        sel = adapter.forward_selected(ids, select=select)
        assert len(calls) == 1 and calls[0] == (select.shape[0], model.config.d_model)  # selected rows only
        ref = model(ids, labels=ids)            # native full forward: one head call over (B,T,D)
        assert calls[-1] == (2, 6, model.config.d_model)
    finally:
        handle.remove()


def test_head_not_called_during_trunk_hf():
    adapter, model = make_hf_adapter()
    ids = _ids(2, 6, adapter.vocab_size)
    select = _select(2, 6, [2, 5])
    calls, handle = _head_hook(model)
    try:
        adapter.forward_hidden(ids)
        assert calls == []
        adapter.forward_selected(ids, select=select)
        assert len(calls) == 1 and calls[0] == (select.shape[0], 32)
        model(input_ids=ids)
        assert calls[-1] == (2, 6, 32)
    finally:
        handle.remove()


# ---------------------------------------------------------------------- #
# attention substitution: ordinary mode, shapes, scale, restoration      #
# ---------------------------------------------------------------------- #

def test_gptlab_injected_attention_ordinary_parity_and_scale():
    adapter, model = make_gptlab_adapter()
    ids = _ids(2, 6, adapter.vocab_size)
    select = _select(2, 6, [1, 3, 5])
    ref = model(ids, labels=ids).logits[select[:, 0], select[:, 1]]

    orig = [b.attention.flash_attn.flash_attn_func for b in model.blocks]
    out = adapter.forward_selected(ids, select=select, attention_op=torch_shared_prefix_attn)
    # one injected call per layer, flattened (B*T, H, D), actual scale = 1/sqrt(d_head) (native supplies None)
    assert len(out.stats.attention_calls) == 2
    for call in out.stats.attention_calls:
        assert call["native_shape"] == (2, 6, 2, 16)   # (B,T,Hq,D) GPT-Lab layout
        assert call["T"] == 12 and call["Hq"] == 2 and call["Hkv"] == 2
        assert call["scale"] == pytest.approx(1.0 / math.sqrt(16))
        assert call["window"] == (-1, 0)
    assert torch.allclose(out.logits, ref, atol=1e-5, rtol=1e-5)
    # native callables restored after normal exit (identity)
    for block, o in zip(model.blocks, orig):
        assert block.attention.flash_attn.flash_attn_func is o


def test_gptlab_injected_attention_window_and_gqa():
    adapter, model = make_gptlab_adapter(n_kv_heads=1, window_pattern="SS", window_size=3, max_context=16)
    ids = _ids(1, 6, adapter.vocab_size, seed=11)
    select = _select(1, 6, [2, 4, 5])
    ref = model(ids, labels=ids).logits[select[:, 0], select[:, 1]]
    out = adapter.forward_selected(ids, select=select, attention_op=torch_shared_prefix_attn)
    windows = [c["window"] for c in out.stats.attention_calls]
    assert windows == [(3, 0), (-1, 0)]        # per-layer native windows passed through
    assert all(c["Hq"] == 2 and c["Hkv"] == 1 for c in out.stats.attention_calls)  # GQA shapes
    assert torch.allclose(out.logits, ref, atol=1e-5, rtol=1e-5)


def test_hf_injected_attention_ordinary_parity_and_scale():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    adapter, model = make_hf_adapter(num_key_value_heads=1)
    ids = _ids(2, 6, adapter.vocab_size)
    select = _select(2, 6, [0, 2, 5])
    ref = model(input_ids=ids).logits[select[:, 0], select[:, 1]]

    assert "sdpa" not in ALL_ATTENTION_FUNCTIONS._local_mapping
    out = adapter.forward_selected(ids, select=select, attention_op=torch_shared_prefix_attn)
    assert len(out.stats.attention_calls) == 2
    for call in out.stats.attention_calls:
        assert call["native_shape"] == (2, 2, 6, 16)   # (B,H,T,D) HF registry layout
        assert call["T"] == 12
        # actual supplied scale from the module (scaling=head_dim**-0.5=0.25), never overridden
        assert call["scale"] == pytest.approx(model.model.layers[0].self_attn.scaling)
        assert call["scale"] == pytest.approx(0.25)
        assert call["Hq"] == 2 and call["Hkv"] == 1
    assert torch.allclose(out.logits, ref, atol=1e-5, rtol=1e-5)
    # registry restored: local mapping empty again
    assert "sdpa" not in ALL_ATTENTION_FUNCTIONS._local_mapping


def test_attention_override_restored_on_exception_gptlab():
    adapter, model = make_gptlab_adapter()
    ids = _ids(1, 5, adapter.vocab_size)
    orig = [block.attention.flash_attn.flash_attn_func for block in model.blocks]
    model.train()  # adapter must restore train state too
    assert model.training

    calls = {"n": 0}

    def boom(q, k, v, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected failure")
        return torch_shared_prefix_attn(q, k, v, **kw)

    with pytest.raises(RuntimeError, match="injected failure"):
        adapter.forward_hidden(ids, attention_op=boom)
    assert calls["n"] == 2
    for block, o in zip(model.blocks, orig):
        assert block.attention.flash_attn.flash_attn_func is o   # original callable restored
    assert model.training is True                                 # train state restored


def test_attention_override_restored_on_exception_hf():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    adapter, model = make_hf_adapter()
    ids = _ids(1, 5, adapter.vocab_size)
    model.train()
    reg = ALL_ATTENTION_FUNCTIONS
    assert "sdpa" not in reg._local_mapping

    def boom(q, k, v, **kw):
        raise RuntimeError("injected failure")

    with pytest.raises(RuntimeError, match="injected failure"):
        adapter.forward_hidden(ids, attention_op=boom)
    assert "sdpa" not in reg._local_mapping      # local registry entry removed
    assert model.training is True


def test_eval_train_state_restored_normal_exit():
    adapter, model = make_gptlab_adapter()
    model.train()
    ids = _ids(1, 4, adapter.vocab_size)
    adapter.forward_hidden(ids)
    assert model.training is True
    adapter.forward_hidden(ids, attention_op=torch_shared_prefix_attn)
    assert model.training is True
    model.eval()
    adapter.forward_hidden(ids)
    assert model.training is False


# ---------------------------------------------------------------------- #
# packed shared-prefix: branch-local positions through the adapter       #
# ---------------------------------------------------------------------- #

def _packed_case(vocab, seed=5):
    g = torch.Generator().manual_seed(seed)
    prefix = torch.randint(0, vocab, (5,), generator=g)
    b1 = torch.randint(0, vocab, (4,), generator=g)
    b2 = torch.randint(0, vocab, (3,), generator=g)
    packed = torch.cat([prefix, b1, b2])                      # T = 12
    segments = torch.tensor([[0, 5, 5], [5, 9, 5], [9, 12, 5]], dtype=torch.int32)
    positions = torch.cat([torch.arange(5), torch.arange(5, 9), torch.arange(5, 8)]).unsqueeze(0)
    return prefix, b1, b2, packed, segments, positions


def test_gptlab_packed_positions_parity():
    adapter, model = make_gptlab_adapter()
    vocab = adapter.vocab_size
    prefix, b1, b2, packed, segments, positions = _packed_case(vocab)
    T = packed.numel()

    # selected packed positions: all branch tokens (predictors of scored spans)
    sel_cols = torch.cat([torch.arange(5, 9), torch.arange(9, T)])
    select = torch.stack([torch.zeros_like(sel_cols), sel_cols], dim=1)

    out = adapter.forward_selected(
        packed.unsqueeze(0), select=select,
        positions=positions, segments=segments,
        attention_op=torch_shared_prefix_attn,
    )
    assert out.stats.trunk_calls == 1
    assert len(out.stats.attention_calls) == 2
    assert out.stats.attention_calls[0]["T"] == T  # single flattened axis, B=1

    # native reference: each branch as its own full row (prefix + branch), arange positions
    ref1 = model(torch.cat([prefix, b1]).unsqueeze(0), labels=torch.cat([prefix, b1]).unsqueeze(0)).logits[0, 5:]
    ref2 = model(torch.cat([prefix, b2]).unsqueeze(0), labels=torch.cat([prefix, b2]).unsqueeze(0)).logits[0, 5:]
    ref = torch.cat([ref1, ref2], dim=0)
    assert torch.allclose(out.logits, ref, atol=1e-5, rtol=1e-5)

    # prefix states also match the native rows (shared prefix computed once)
    sel_pre = torch.stack([torch.zeros(5, dtype=torch.long), torch.arange(5)], dim=1)
    out_pre = adapter.forward_selected(
        packed.unsqueeze(0), select=sel_pre,
        positions=positions, segments=segments,
        attention_op=torch_shared_prefix_attn,
    )
    ref_pre = model(torch.cat([prefix, b1]).unsqueeze(0),
                    labels=torch.cat([prefix, b1]).unsqueeze(0)).logits[0, :5]
    assert torch.allclose(out_pre.logits, ref_pre, atol=1e-5, rtol=1e-5)


def test_hf_packed_positions_parity():
    adapter, model = make_hf_adapter()
    vocab = adapter.vocab_size
    prefix, b1, b2, packed, segments, positions = _packed_case(vocab)
    T = packed.numel()
    sel_cols = torch.cat([torch.arange(5, 9), torch.arange(9, T)])
    select = torch.stack([torch.zeros_like(sel_cols), sel_cols], dim=1)

    out = adapter.forward_selected(
        packed.unsqueeze(0), select=select,
        positions=positions, segments=segments,
        attention_op=torch_shared_prefix_attn,
    )
    ref1 = model(input_ids=torch.cat([prefix, b1]).unsqueeze(0)).logits[0, 5:]
    ref2 = model(input_ids=torch.cat([prefix, b2]).unsqueeze(0)).logits[0, 5:]
    ref = torch.cat([ref1, ref2], dim=0)
    assert torch.allclose(out.logits, ref, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------- #
# dtype / autocast                                                         #
# ---------------------------------------------------------------------- #

def test_gptlab_autocast_bf16_dtype_parity():
    adapter, model = make_gptlab_adapter()
    ids = _ids(2, 6, adapter.vocab_size)
    select = _select(2, 6, [1, 4])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ref = model(ids, labels=ids)  # labels path keeps autocast compute dtype
        assert ref.logits.dtype == torch.bfloat16
        out = adapter.forward_selected(ids, select=select)
        assert out.hidden.dtype == torch.bfloat16
        assert out.logits.dtype == torch.bfloat16   # projection compute dtype follows autocast, not weight storage
        ref_sel = ref.logits[select[:, 0], select[:, 1]]
        assert torch.allclose(out.logits.float(), ref_sel.float(), atol=5e-2, rtol=2e-2)
        # loss semantics: fp32 upcast inside, same call as native _forward
        hidden = adapter.forward_hidden(ids).hidden
        full = adapter.head(hidden.reshape(-1, hidden.shape[-1])).reshape(2, 6, -1)
        loss = adapter.native_loss(full, ids)
        assert loss.dtype == torch.float32
        assert torch.allclose(loss, model.loss_fn(full.float(), ids, reduction="mean"), atol=1e-6)
        assert abs(float(loss.detach()) - float(ref.loss.detach())) < 0.2  # bf16 head GEMM row-block difference only


def test_hf_autocast_bf16_dtype_parity():
    adapter, model = make_hf_adapter()
    ids = _ids(2, 6, adapter.vocab_size)
    select = _select(2, 6, [2, 5])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ref = model(input_ids=ids)
        assert ref.logits.dtype == torch.bfloat16
        out = adapter.forward_selected(ids, select=select)
        assert out.logits.dtype == torch.bfloat16
        ref_sel = ref.logits[select[:, 0], select[:, 1]]
        assert torch.allclose(out.logits.float(), ref_sel.float(), atol=5e-2, rtol=2e-2)


# ---------------------------------------------------------------------- #
# rejection of unsupported semantics BEFORE forward + capacity            #
# ---------------------------------------------------------------------- #

def test_reject_gptlab_absolute_positions():
    with pytest.raises(UnsupportedModelError, match="positional_encoding"):
        make_gptlab_adapter(positional_encoding="positional")


def test_reject_gptlab_rope_type_variants():
    with pytest.raises(UnsupportedModelError, match="rope_type"):
        make_gptlab_adapter(rope_params={"rope_type": "yarn", "factor": 8.0})
    with pytest.raises(UnsupportedModelError, match="rope_type"):
        make_gptlab_adapter(rope_params={"type": "dynamic", "factor": 8.0})  # legacy "type" key handled


def test_reject_hf_dynamic_rope():
    model, tok = make_hf_model(rope_parameters={"rope_type": "dynamic", "factor": 8.0})
    with pytest.raises(UnsupportedModelError, match="rope_type"):
        ModelAdapter(model, tok)


def test_reject_hf_attn_softcap_sdpa():
    model, tok = make_hf_model()
    model.config.attn_softcap = 30.0  # native sdpa registry raises for softcap
    with pytest.raises(UnsupportedModelError, match="attn_softcap"):
        ModelAdapter(model, tok)


def test_reject_packed_width_over_capacity():
    adapter, model = make_gptlab_adapter()  # max_context = 32
    ids = _ids(1, 40, adapter.vocab_size)    # physical width 40 > 32
    with pytest.raises(UnsupportedModelError, match="capacity"):
        adapter.forward_hidden(ids)
    # logical position reuse does not lift the physical width limit
    positions = torch.zeros(1, 40, dtype=torch.long)
    with pytest.raises(UnsupportedModelError, match="capacity"):
        adapter.forward_hidden(ids, positions=positions)


def test_reject_positions_out_of_range():
    adapter, _ = make_gptlab_adapter()
    ids = _ids(1, 6, adapter.vocab_size)
    bad = torch.full((1, 6), 40, dtype=torch.long)  # >= max_context
    with pytest.raises(UnsupportedModelError, match="positions"):
        adapter.forward_hidden(ids, positions=bad)


def test_reject_bad_segments_and_select():
    adapter, _ = make_gptlab_adapter()
    ids = _ids(1, 6, adapter.vocab_size)
    bad_seg = torch.tensor([[0, 9, 0]], dtype=torch.int32)  # end > T
    with pytest.raises(ValueError, match="segments"):
        adapter.forward_hidden(ids, segments=bad_seg)
    with pytest.raises(ValueError, match="select"):
        adapter.forward_selected(ids, select=torch.tensor([[0, 6]]))


def test_non_hf_model_requires_explicit_backend():
    class Toy(torch.nn.Module):
        pass
    with pytest.raises(UnsupportedModelError, match="backend"):
        ModelAdapter(Toy(), DummyTokenizer(8))
    assert hf_backend.__name__ == "hf_backend"


# ---------------------------------------------------------------------- #
# I1 — attention backend dispatch (core_eval.attention) + Metal op       #
# ---------------------------------------------------------------------- #

_MPS = torch.backends.mps.is_available()


def _packed_case_c3(vocab, seed=5):
    """C3-valid packed case: root prefix segment [0, 5, 0) listed first, two
    sharing branches with branch-local positions reset after the prefix."""
    g = torch.Generator().manual_seed(seed)
    prefix = torch.randint(0, vocab, (5,), generator=g)
    b1 = torch.randint(0, vocab, (4,), generator=g)
    b2 = torch.randint(0, vocab, (3,), generator=g)
    packed = torch.cat([prefix, b1, b2])                      # T = 12
    segments = torch.tensor([[0, 5, 0], [5, 9, 5], [9, 12, 5]], dtype=torch.int32)
    positions = torch.cat([torch.arange(5), torch.arange(5, 9), torch.arange(5, 8)]).unsqueeze(0)
    return prefix, b1, b2, packed, segments, positions


def test_attention_backend_dispatch_and_rejections():
    # known names resolve; unknown names are rejected
    assert get_attention_backend("torch").name == "torch"
    assert callable(get_attention_backend("torch").op_for_batch(
        segments=None, positions=None, n_rows=2, row_width=3))
    assert get_attention_backend("native").op_for_batch(
        segments=None, positions=None, n_rows=2, row_width=3) is None
    with pytest.raises(ValueError, match="unknown attention_backend"):
        get_attention_backend("flash-attn-2")
    # metal on non-MPS hardware is rejected (no silent fallback)
    with pytest.raises(UnsupportedBackendError, match="MPS"):
        get_attention_backend("metal", device="cpu")
    if _MPS:
        with pytest.raises(UnsupportedBackendError, match="dtype"):
            get_attention_backend("metal", device="mps", dtype=torch.float64)


def test_metal_load_error_surfaces_without_toolchain_env(monkeypatch):
    if not _MPS:
        pytest.skip("MPS not available on this host")
    for var in ("CORE_EVAL_METAL_DEV_JIT", "CORE_EVAL_METAL_METALLIB", "CORE_EVAL_LOCAL_KERNELS"):
        monkeypatch.delenv(var, raising=False)
    # strict: the original binding load error is surfaced (chained), not swallowed
    with pytest.raises(UnsupportedBackendError, match="load/exec probe") as ei:
        get_attention_backend("metal", device="mps", allow_metal_jit=False)
    assert ei.value.__cause__ is not None
    assert "no Metal shader library" in str(ei.value.__cause__)


def test_hf_metal_packed_injected_mps_if_available():
    """I1: the K4a Metal op substituted into the HF native forward on a packed
    batch (original contiguous unique Q/K/V) matches independent native
    teacher-forced rows; kernel_stats proves actual dispatch; metadata is
    transferred once per batch; registry + train state restored."""
    if not _MPS:
        pytest.skip("MPS not available on this host")
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    adapter, model = make_hf_adapter()
    model.to("mps")
    vocab = adapter.vocab_size
    prefix, b1, b2, packed, segments, positions = _packed_case_c3(vocab)
    T = packed.numel()
    sel_cols = torch.arange(5, T)  # all branch tokens
    select = torch.stack([torch.zeros_like(sel_cols), sel_cols], dim=1)

    backend = get_attention_backend("metal", device="mps", allow_metal_jit=True, dtype=torch.float32)
    op = backend.op_for_batch(
        segments=segments, positions=positions.reshape(-1), n_rows=1, row_width=T, device="mps"
    )
    # native reference (eval mode): each branch as its own full row (prefix + branch)
    ref1 = model(input_ids=torch.cat([prefix, b1]).unsqueeze(0).to("mps")).logits[0, 5:]
    ref2 = model(input_ids=torch.cat([prefix, b2]).unsqueeze(0).to("mps")).logits[0, 5:]
    ref = torch.cat([ref1, ref2], dim=0)
    model.train()  # adapter must restore the train state on exit
    out = adapter.forward_selected(
        packed.unsqueeze(0), select=select,
        positions=positions, segments=segments, attention_op=op,
    )
    max_d = (out.logits - ref).abs().max().item()
    assert max_d < 1e-4, f"metal packed vs native rows max logit diff {max_d}"

    # execution evidence: entered python op == substituted attention calls;
    # every call dispatched the Metal kernel (kernel_stats of the K4a binding);
    # metadata transferred exactly once for this single batch/forward
    st = backend.stats()
    assert out.stats.trunk_calls == 1
    assert len(out.stats.attention_calls) == 2  # 2 layers
    assert st["backend"] == "metal" and st["impl"].startswith("dev-binding")
    assert st["kernel_imported"] and st["kernel_executed"]
    assert st["python_calls"] == 2
    assert st["kernel_calls"] == st["warmup_kernel_calls"] + 2  # 1 load probe + 2 layer dispatches
    assert st["metadata_transfers"] == 1 and st["batches"] == 1
    ld = st["last_dispatch"]
    assert ld["kernel"] == "sp_attn_f32" and ld["device"].startswith("mps")
    assert (ld["T"], ld["Hq"], ld["Hkv"], ld["D"]) == (T, 2, 2, 16)
    assert ld["scale"] == pytest.approx(0.25)  # native supplied scale, never overridden
    for call in out.stats.attention_calls:
        assert call["T"] == T and call["scale"] == pytest.approx(0.25)
    # registry + train state restored on normal exit
    assert "sdpa" not in ALL_ATTENTION_FUNCTIONS._local_mapping
    assert model.training is True
    print(f"HF metal packed injected: max logit diff vs native rows {max_d:.2e}; "
          f"kernel_calls {st['kernel_calls']} (warmup {st['warmup_kernel_calls']}), "
          f"python_calls {st['python_calls']}, metadata_transfers {st['metadata_transfers']}")


def test_metal_packed_sibling_isolation_mps_if_available():
    """I1: perturbing one sibling branch must not change another branch's (or
    the shared prefix's) selected states through the Metal packed path."""
    if not _MPS:
        pytest.skip("MPS not available on this host")
    adapter, model = make_hf_adapter()
    model.to("mps")
    vocab = adapter.vocab_size
    prefix, b1, b2, packed, segments, positions = _packed_case_c3(vocab)
    T = packed.numel()
    g = torch.Generator().manual_seed(99)
    b2p = torch.randint(0, vocab, b2.shape, generator=g)  # perturbed sibling
    packed_p = torch.cat([prefix, b1, b2p])
    sel_cols = torch.arange(0, T)  # all positions: rows 0..4 prefix, 5..8 b1, 9..11 b2
    select = torch.stack([torch.zeros_like(sel_cols), sel_cols], dim=1)

    backend = get_attention_backend("metal", device="mps", allow_metal_jit=True)
    op = backend.op_for_batch(
        segments=segments, positions=positions.reshape(-1), n_rows=1, row_width=T, device="mps"
    )
    out1 = adapter.forward_selected(packed.unsqueeze(0), select=select,
                                    positions=positions, segments=segments, attention_op=op)
    out2 = adapter.forward_selected(packed_p.unsqueeze(0), select=select,
                                    positions=positions, segments=segments, attention_op=op)
    # prefix (rows 0..4) and sibling b1 (rows 5..8) states must be unchanged
    d = (out1.logits[:9] - out2.logits[:9]).abs().max().item()
    assert d <= 1e-7, f"sibling perturbation leaked into prefix/b1: max diff {d}"
    d_b2 = (out1.logits[9:] - out2.logits[9:]).abs().max().item()  # b2 rows: must differ
    assert d_b2 > 0.0, "perturbed sibling states should change"
    print(f"metal sibling isolation: prefix+b1 states unchanged under sibling perturbation "
          f"(max diff {d:.2e}); perturbed branch changed (max diff {d_b2:.2e})")


def test_metal_override_restored_on_exception_hf_mps_if_available(monkeypatch):
    """I1: an exec error inside the Metal op propagates unchanged and the
    native attention registry + train state are restored (exceptional exit)."""
    if not _MPS:
        pytest.skip("MPS not available on this host")
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    adapter, model = make_hf_adapter()
    model.to("mps")
    vocab = adapter.vocab_size
    prefix, b1, b2, packed, segments, positions = _packed_case_c3(vocab)
    T = packed.numel()
    backend = get_attention_backend("metal", device="mps", allow_metal_jit=True)
    op = backend.op_for_batch(
        segments=segments, positions=positions.reshape(-1), n_rows=1, row_width=T, device="mps"
    )
    calls = {"n": 0}
    real = backend.module.shared_prefix_attn

    def boom(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected metal exec failure")
        return real(*a, **k)

    monkeypatch.setattr(backend.module, "shared_prefix_attn", boom)
    model.train()
    with pytest.raises(RuntimeError, match="injected metal exec failure"):
        adapter.forward_hidden(packed.unsqueeze(0), positions=positions, segments=segments,
                               attention_op=op)
    assert calls["n"] == 2  # the error surfaced from the 2nd layer call, unaltered
    assert "sdpa" not in ALL_ATTENTION_FUNCTIONS._local_mapping  # registry restored
    assert model.training is True                                 # train state restored


# ---------------------------------------------------------------------- #
# I2 — selected-hidden-state dedup (TODO §11 I2)                          #
# ---------------------------------------------------------------------- #

def test_select_hidden_deduplicates_predictor_states_without_head():
    """ModelAdapter.select_hidden: one trunk forward's hidden states, flat-indexed
    by predictor keys, are deduplicated to unique states (first occurrence) with an
    inverse map — the same op for ordinary (row*W+col) and packed (flat) keys —
    and NO head call is executed (the full projection stays skipped)."""
    adapter, model = make_hf_adapter()
    B, T, D = 2, 6, 32
    ids = _ids(B, T, adapter.vocab_size)
    out = adapter.forward_hidden(ids)
    assert out.stats.trunk_calls == 1
    hidden = out.hidden  # (B, T, D)
    # keys: row 0 cols {1,3}, row 1 cols {1,3,5}, with a REPEATED key (shared
    # predictor, e.g. the final shared-prompt token serving several options)
    keys = torch.tensor([0 * T + 3, 1 * T + 3, 0 * T + 3, 1 * T + 1, 0 * T + 1, 1 * T + 5], dtype=torch.long)
    head_calls_before = len(adapter.stats.head_calls)
    hidden_u, inverse = adapter.select_hidden(hidden, keys)
    assert len(adapter.stats.head_calls) == head_calls_before  # full head skipped
    uniq, _ = torch.unique(keys, return_inverse=True)
    assert hidden_u.shape == (int(uniq.numel()), D)  # (U, D) unique states
    assert inverse.shape == keys.shape
    # inverse maps back: selected states reconstruct via first occurrence
    sel = hidden.reshape(-1, D)[keys]
    assert torch.equal(hidden_u[inverse], sel)
    # the repeated key maps to ONE state (deduplicated, projected once)
    assert int((inverse == inverse[0]).sum()) == 2
    assert torch.equal(hidden_u[inverse[0]], sel[0])
    # packed-style flat keys through the same op
    keys_flat = torch.tensor([5, 2, 5, 9], dtype=torch.long)
    hu2, inv2 = adapter.select_hidden(hidden.reshape(1, B * T, D), keys_flat)
    assert hu2.shape == (3, D) and torch.equal(hu2[inv2], hidden.reshape(1, B * T, D)[0][keys_flat])
    # bad inputs rejected
    with pytest.raises(ValueError, match="3D"):
        adapter.select_hidden(torch.zeros(4, 4), keys)
    with pytest.raises(ValueError, match="1D"):
        adapter.select_hidden(hidden, torch.zeros(2, 2, dtype=torch.long))
