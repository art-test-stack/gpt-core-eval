"""GPT-Lab glue for the benchmark runners (NOT part of the src/ package).

Everything repo-specific lives here under benchmarks/: the adapter for
GPT-Lab's DenseTransformer call signature, pinned revisions, and comparisons
against GPT-Lab PRs / TRL. `src/core_eval/` never imports this module.

Pinned references (recorded with every result):
  - stock CORE scorer: gpt-lab src/gpt_lab/evaluate/core.py @
    3a2b132a442c0896edd6c2f976c3ca43e885bf5c (see REVISIONS in common.py)
  - PR #63 (paged shared-K/V FA3): 9267733befd2139f25ac581ea741f850860db94d
  - PR #61 b4ec6bd6…, PR #62 69f2d1d9… (HF scorer + single-token shortcut)
  - TRL PR #7328 (gathered varlen FA3 / tree attention)
"""

from contextlib import contextmanager

import torch


def _nan_last(losses):
    losses = losses.clone()
    losses[:, -1] = float("nan")
    return losses


def install_gptlab_varlen(model, layout, varlen_fn):
    """Patch a GPT-Lab DenseTransformer for ONE packed forward; returns a
    restore() callable (also used on exceptions by attention_override).

    Two patches, both reverted by restore():
      - every block's ``attention.flash_attn.flash_attn_func`` is replaced by a
        wrapper around the packed varlen attention fn. GPT-Lab passes Q/K/V as
        (B, T, H, D) natively and expects (B, T, H, D) back — no transpose.
        Native per-layer window_size / softmax_scale kwargs are forwarded;
        Q/K normalization happens in the layer BEFORE this call and is
        untouched.
      - ``gpt_lab.model.layers.apply_rope`` is wrapped so RoPE uses the layout's
        logical branch-local positions instead of packed offsets.
    """
    import gpt_lab.model.layers as layers_mod

    pos = torch.as_tensor(layout.positions, dtype=torch.long,
                          device=next(model.parameters()).device)

    orig_apply_rope = layers_mod.apply_rope

    def apply_rope_positions(x, rope_cache, pairwise_split=True):
        return orig_apply_rope(x, rope_cache[pos], pairwise_split)

    def flash_attn_packed(q, k, v, **kwargs):
        # (B, T, H, D) in, (B, T, H, D) out — the packed varlen fn's native layout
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


class GPTLabAdapter:
    """Adapter for models with GPT-Lab's forward signature
    model(input_ids, labels, reduction='none') -> namespace(logits, loss),
    with a native `lm_head`, `loss_fn` and `max_seq_len` (DenseTransformer)."""

    def __init__(self, model):
        self.model = model
        self.max_seq_len = getattr(model, "max_seq_len", None)

    def forward_full(self, input_ids):
        batch_size, seq_len = input_ids.size()
        target_ids = torch.roll(input_ids, shifts=-1, dims=1)
        outputs = self.model(input_ids, target_ids, reduction="none")
        losses = outputs.loss.view(batch_size, seq_len)
        losses = _nan_last(losses)
        predictions = outputs.logits.argmax(dim=-1)
        return losses, predictions

    def _head_at(self, input_ids, flat_positions, capture=False, labels=None):
        """One lm_head pre-hook for all selected-position head ops: gather the
        selected rows as the head input (logits), or capture them as hidden
        states and empty the head input (projection skipped). Labels must
        match the gathered logits shape (1, N) — or (1, 0) when capturing."""
        model = self.model
        lm_head = getattr(model, "lm_head", None)
        if lm_head is None:
            raise AttributeError("GPTLabAdapter head ops require model.lm_head")
        b, t = input_ids.shape
        flat = flat_positions.to(torch.long)
        captured = {}
        if labels is None:
            labels = torch.zeros(1, 0 if capture else flat.numel(), dtype=torch.long,
                                 device=input_ids.device)

        def pre_hook(module, args):
            x = args[0]
            rows = x.reshape(b * t, -1)[flat]
            if capture:
                captured["h"] = rows.contiguous()
                return (x.new_empty((0, x.size(-1))),)
            return (rows.unsqueeze(0),)

        handle = lm_head.register_forward_pre_hook(pre_hook)
        try:
            outputs = model(input_ids, labels, reduction="none")
        finally:
            handle.remove()
        if capture:
            return captured["h"]
        return outputs.logits.view(-1, outputs.logits.size(-1))

    def forward_selected(self, input_ids, flat_positions):
        """Project only selected positions through model.lm_head (native head)."""
        flat = flat_positions.to(torch.long)
        targets = input_ids.view(-1)[flat + 1].contiguous()
        logits = self._head_at(input_ids, flat, labels=targets.view(1, -1))
        # native loss at float32 over the gathered logits, per position
        losses = self.model.loss_fn(logits.float(), targets, reduction="none").view(-1)
        return losses, logits.argmax(dim=-1).view(-1)

    def project_logits(self, input_ids, flat_positions):
        """Selected positions -> logits (N, V) through the native head."""
        return self._head_at(input_ids, flat_positions)

    # Adapter capability: hidden_at skips the full-vocab projection.
    hidden_at_skips_projection = True

    def hidden_at(self, input_ids, flat_positions):
        """Hidden states (N, d) at flat positions WITHOUT projecting the vocab."""
        return self._head_at(input_ids, flat_positions, capture=True)

    def loss_from_logits(self, logits, targets):
        """The model's own loss function at float32 precision, per-position."""
        return self.model.loss_fn(logits.float(), targets, reduction="none").view(-1)

    def head_metadata(self):
        """Explicit output-head metadata for core_eval.scoring, matching the
        pinned GPT-Lab native forward (gpt_lab @ 3a2b132, model/gpt.py):
        logits = lm_head(x) in the head dtype -> trimmed to config.vocab_size
        -> softcap * tanh(logits / softcap) with softcap = config.softcap (NOT
        logits_softcap) applied IN the head dtype (before the conditional fp32
        upcast) -> loss_fn(logits.float(), ...) in fp32. core_eval.scoring's
        contract (round to head dtype, softcap per-op in head dtype, then fp32
        loss) reproduces exactly this."""
        model = self.model
        lm_head = getattr(model, "lm_head", None)
        if lm_head is None:
            raise AttributeError("GPTLabAdapter.head_metadata requires model.lm_head")
        cfg = getattr(model, "config", None)
        vocab = getattr(cfg, "vocab_size", None)
        if vocab is None:
            vocab = getattr(model, "vocab_size", None)
        softcap = getattr(cfg, "softcap", None)
        if softcap is None:
            softcap = getattr(model, "softcap", None)
        return {"weight": lm_head.weight, "bias": getattr(lm_head, "bias", None),
                "vocab_size": int(vocab) if vocab is not None else None,
                "softcap": float(softcap) if softcap is not None else None}

    # ------------------------------------------------------------------
    # Packed shared-prefix capabilities: this makes the benchmark-side adapter
    # usable through CoreEvaluator(strategy="packed", backend=...) — the single
    # generic scorer in core_eval.hopper, no separate pipeline.
    # ------------------------------------------------------------------

    def layer_attention_params(self):
        """Per-layer windows are passed by GPT-Lab itself (model.window_sizes ->
        the flash_attn_func call kwargs), so no inferred per-layer params are
        needed here; attention scaling stays the native FA default."""
        return None

    @contextmanager
    def attention_override(self, layer_params, attention_fn, layout=None):
        """Install the packed varlen attention + branch-local RoPE for one
        packed forward; restores every patched function afterwards (also on
        exceptions)."""
        if layout is None:
            raise ValueError("GPTLabAdapter.attention_override needs the packed layout "
                             "(branch-local RoPE positions)")
        restore = install_gptlab_varlen(self.model, layout, attention_fn)
        try:
            yield
        finally:
            restore()

    def project_logits_with_positions(self, input_ids, position_ids, flat_positions):
        """Selected-position logits (N, V); RoPE positions come from the
        patched apply_rope (layout positions), so position_ids is unused here."""
        return self.project_logits(input_ids, flat_positions)
