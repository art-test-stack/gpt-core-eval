"""Benchmark-only wiring of the packed shared-prefix layout into a native
GPT-Lab model. The core_eval package never imports gpt_lab; this runner does,
and is intended for the GPU benchmark machines (it also runs on CPU/MPS with a
tiny checkpoint for smoke tests).

All packed scoring goes through core_eval.hopper.score_packed (the single
generic implementation); this module only provides the adapter capability it
needs: attention_override swaps each block's ``flash_attn.flash_attn_func``
(B, H, T, D) -> (B, T, H, D) for the layout's varlen attention fn, and wraps
``gpt_lab.model.layers.apply_rope`` so RoPE uses the layout's logical
branch-local positions instead of packed offsets. The original functions are
restored after every forward (also on exceptions).
"""

from contextlib import contextmanager

import torch

from core_eval.hopper import score_packed  # the single packed-scoring implementation


def install_gptlab_varlen(model, layout, varlen_fn):
    """Patch the model's attention + RoPE for one packed forward; returns a
    restore() callable. varlen_fn is the (1, T, H, D) packed attention built by
    core_eval.hopper.make_varlen_attention_fn."""
    import gpt_lab.model.layers as layers_mod

    pos = torch.as_tensor(layout.positions, dtype=torch.long,
                          device=next(model.parameters()).device)

    orig_apply_rope = layers_mod.apply_rope

    def apply_rope_positions(x, rope_cache, pairwise_split=True):
        return orig_apply_rope(x, rope_cache[pos], pairwise_split)

    def flash_attn_packed(q, k, v, **kwargs):
        # gpt-lab passes Q/K/V as (B, T, H, D) straight into flash_attn_func and
        # expects (B, T, H, D) back — the packed varlen fn uses exactly that
        # layout (with B=1), so NO transpose. Forward the native per-layer
        # window (gpt-lab passes model-style window_size + causal=True) and
        # softmax_scale; attention softcap does not exist in gpt-lab (only the
        # logits softcap), so softcap stays None unless layer params say so.
        return varlen_fn(q, k, v,
                         window_size=kwargs.get("window_size"),
                         softmax_scale=kwargs.get("softmax_scale"),
                         n_kv_heads=k.size(-2))

    layers_mod.apply_rope = apply_rope_positions
    originals = []
    for block in model.blocks:
        attn = block.attention
        originals.append((attn, attn.flash_attn.flash_attn_func))
        attn.flash_attn.flash_attn_func = flash_attn_packed

    def restore():
        layers_mod.apply_rope = orig_apply_rope
        for attn, orig in originals:
            attn.flash_attn.flash_attn_func = orig

    return restore


class GPTLabPackedAdapter:
    """Minimal adapter-capability wrapper so benchmark-side GPT-Lab models run
    through the generic core_eval.hopper.score_packed (no duplicate scoring
    logic here). GPT-Lab glue stays in benchmarks/."""

    def __init__(self, adapter, layout):
        self._adapter = adapter
        self.model = adapter.model
        self._layout = layout

    def layer_attention_params(self):
        lap = getattr(self._adapter, "layer_attention_params", None)
        return lap() if callable(lap) else None

    @contextmanager
    def attention_override(self, layer_params, attention_fn):
        restore = install_gptlab_varlen(self.model, self._layout, attention_fn)
        try:
            yield
        finally:
            restore()

    def project_logits_with_positions(self, input_ids, position_ids, flat_positions):
        # gpt-lab applies RoPE from the patched apply_rope (layout positions);
        # position_ids is accepted for interface parity and unused here.
        return self._adapter.project_logits(input_ids, flat_positions)

    def loss_from_logits(self, logits, targets):
        return self._adapter.loss_from_logits(logits, targets)


def score_packed_gptlab(adapter, prepared_batch, layout, pad_token_id, device, backend="torch"):
    """Packed shared-prefix forward through a gpt-lab model + selected-position
    head, via the single generic scorer in core_eval.hopper."""
    return score_packed(GPTLabPackedAdapter(adapter, layout), prepared_batch, layout,
                        pad_token_id, device, backend=backend)
