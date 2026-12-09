"""
Model/tokenizer adapters. (core_eval.model)

The package stays model-agnostic: it never imports any specific training
repo or transformers. HFAdapter wraps a HuggingFace causal LM with the
pinned reference scorer semantics (float32 loss, ignore_index=-1).
Adapters for other model families (e.g. a specific training repo's
DenseTransformer) live in the benchmark runners under benchmarks/.
"""

import math
import sys
from contextlib import contextmanager

import torch
import torch.nn.functional as F


def _nan_last(losses):
    losses = losses.clone()
    losses[:, -1] = float("nan")
    return losses


class HFAdapter:
    """Adapter for HuggingFace causal LMs (pinned reference scorer semantics)."""

    def __init__(self, hf_model, max_seq_len=None):
        self.model = hf_model
        if max_seq_len is None:
            max_seq_len = getattr(getattr(hf_model, "config", None), "max_position_embeddings", None)
        self.max_seq_len = max_seq_len

    @staticmethod
    def _loss_from_logits(logits, labels, reduction="none"):
        return F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=-1,
            reduction=reduction,
        )

    def forward_full(self, input_ids):
        batch_size, seq_len = input_ids.size()
        logits = self.model(input_ids=input_ids, use_cache=False).logits
        target_ids = torch.roll(input_ids, shifts=-1, dims=1)
        losses = self._loss_from_logits(logits, target_ids, "none").view(batch_size, seq_len)
        losses = _nan_last(losses)
        predictions = logits.argmax(dim=-1)
        return losses, predictions

    def _head_at(self, input_ids, flat_positions, position_ids=None, capture=False):
        """One lm_head pre-hook mechanism for all selected-position head ops.

        capture=False: the head input is replaced by the gathered rows, so
        only those rows are projected -> (N, V) logits. capture=True: the
        selected hidden rows are captured and the head input is swapped for an
        empty tensor, so the full-vocab projection is genuinely skipped ->
        (N, d) hidden states.
        """
        lm_head = getattr(self.model, "lm_head", None)
        if lm_head is None:
            raise AttributeError("HFAdapter selected-position head ops require hf_model.lm_head")
        flat = flat_positions.to(torch.long)
        captured = {}

        def pre_hook(module, args):
            x = args[0]
            rows = x.reshape(-1, x.size(-1))[flat]
            if capture:
                captured["h"] = rows.contiguous()
                return (x.new_empty((0, x.size(-1))),)
            return (rows.unsqueeze(0),)  # (1, N, d)

        handle = lm_head.register_forward_pre_hook(pre_hook)
        try:
            kwargs = {"use_cache": False}
            if position_ids is not None:
                kwargs["position_ids"] = position_ids
            out = self.model(input_ids=input_ids, **kwargs)
        finally:
            handle.remove()
        if capture:
            return captured["h"]
        return out.logits.view(-1, out.logits.size(-1))

    def forward_selected(self, input_ids, flat_positions):
        """Selected-position losses + argmax predictions via the native head."""
        flat = flat_positions.to(torch.long)
        targets = input_ids.view(-1)[flat + 1].contiguous()
        logits = self._head_at(input_ids, flat)
        losses = self._loss_from_logits(logits, targets.view(1, -1), "none").view(-1)
        return losses, logits.argmax(dim=-1).view(-1)

    def project_logits(self, input_ids, flat_positions):
        """Selected-position logits (N, V) through the native head."""
        return self._head_at(input_ids, flat_positions)

    def project_logits_with_positions(self, input_ids, position_ids, flat_positions):
        """Selected-position logits (N, V) with explicit position_ids (shared-prefix)."""
        return self._head_at(input_ids, flat_positions, position_ids=position_ids)

    # Adapter capability: hidden_at captures the selected hidden rows AND
    # skips the full-vocab projection (the head input is emptied).
    hidden_at_skips_projection = True

    def hidden_at(self, input_ids, flat_positions):
        """Hidden states (N, d) at flat positions WITHOUT projecting the vocab."""
        return self._head_at(input_ids, flat_positions, capture=True)

    def loss_from_logits(self, logits, targets):
        return self._loss_from_logits(logits, targets, "none").view(-1)

    def head_metadata(self):
        """Explicit output-head metadata for core_eval.scoring — never guessed
        from attribute names: the native lm_head weight/bias, the TRIMMED vocab
        size the model actually scores over (HF trims logits[..., :vocab_size];
        the head weight may have more padded rows), and the logits softcap.

        Returns {"weight": (V_pad, d) tensor, "bias": (V_pad,) | None,
                 "vocab_size": int | None, "softcap": float | None}.
        """
        lm_head = getattr(self.model, "lm_head", None)
        if lm_head is None:
            raise AttributeError("HFAdapter.head_metadata requires hf_model.lm_head")
        cfg = getattr(self.model, "config", None)
        vocab = getattr(cfg, "vocab_size", None)
        softcap = getattr(cfg, "logits_softcap", None)
        return {"weight": lm_head.weight, "bias": getattr(lm_head, "bias", None),
                "vocab_size": int(vocab) if vocab is not None else None,
                "softcap": float(softcap) if softcap else None}

    # ------------------------------------------------------------------
    # Packed shared-prefix capabilities (used by core_eval.hopper.score_packed)
    # ------------------------------------------------------------------

    def layer_attention_params(self):
        """Per-layer attention params for the packed forward, from the HF
        config (duck-typed): [{"window": (left, right) | None, "softcap": float
        | None, "scale": float}]. window None or (-1, -1) = full causal.
        NOTE: "scale" here is INFERRED (1/sqrt(head_dim)) and used only as a
        fallback — the layer module's native ``scaling`` argument takes
        precedence in attention_override."""
        cfg = self.model.config
        n = getattr(cfg, "num_hidden_layers", 0)
        d_head = getattr(cfg, "head_dim", None)
        if d_head is None:
            d_head = cfg.hidden_size // cfg.num_attention_heads
        scale = 1.0 / math.sqrt(d_head)
        sw = getattr(cfg, "sliding_window", None)
        layer_types = getattr(cfg, "layer_types", None)
        softcap = getattr(cfg, "attn_logit_softcapping", None)
        params = []
        for i in range(n):
            window = None
            sliding = bool(layer_types) and i < len(layer_types) and \
                layer_types[i] == "sliding_attention"
            if sw and (sliding or not layer_types):
                window = (sw - 1, 0)
            params.append({"window": window, "softcap": softcap, "scale": scale})
        return params

    @contextmanager
    def attention_override(self, layer_params, attention_fn, layout=None):
        """Swap every decoder layer's attention math for ``attention_fn`` (a
        callable q,k,v in (1, T, H, D) -> (1, T, H, D), receiving per-layer
        window_size/softcap/softmax_scale) for the duration of the packed
        forward; restores the original implementation afterwards. ``layout`` is
        passed through for non-HF adapters that need branch-local positions
        (HF gets them via position_ids, so it ignores it).

        Uses the attention-function registry of the already-loaded
        transformers package (looked up in sys.modules, never imported here),
        so this module stays importable without transformers installed. The
        HF-provided attention_mask is ignored on purpose: the packed layout
        applies its own per-segment causal/window masks in branch-local
        positions, which a packed-sequence mask cannot express.

        Native semantics are preserved because only the attention INTERFACE is
        swapped: q/k projections, Q/K normalization (applied inside the layer
        module before the interface call), RoPE (applied in the module from
        position_ids — branch-local in the packed forward) and the module's
        native ``scaling`` all stay in the model's own code. The native
        ``scaling`` argument takes precedence over any inferred per-layer scale
        (layer_params["scale"] is only a fallback when the module passes none).
        """
        modeling_utils = sys.modules.get("transformers.modeling_utils")
        if modeling_utils is None:
            raise RuntimeError(
                "HFAdapter.attention_override needs the transformers package that provided "
                "the wrapped model to be loaded (looked up in sys.modules; core_eval never "
                "imports it). For non-HF models, implement attention_override in a "
                "benchmark-side adapter")
        registry = modeling_utils.ALL_ATTENTION_FUNCTIONS
        name = f"core_eval_packed_{id(self):x}_{id(attention_fn):x}"

        def packed_attn(module, q, k, v, attention_mask, *, scaling, dropout, **kwargs):
            if q.size(0) != 1:
                raise RuntimeError("packed attention expects batch size 1")
            # q,k,v arrive as (B, H, S, D); the packed layout wants (1, S, H, D)
            q_ = q.transpose(1, 2)
            k_ = k.transpose(1, 2)
            v_ = v.transpose(1, 2)
            layer_idx = getattr(module, "layer_idx", None)
            params = layer_params[layer_idx] if layer_params and layer_idx is not None \
                and layer_idx < len(layer_params) else {}
            out = attention_fn(
                q_, k_, v_,
                window_size=params.get("window"),
                softcap=params.get("softcap"),
                # NATIVE module scaling wins; the inferred per-layer scale is
                # only a fallback (it must never override the model's own value)
                softmax_scale=scaling if scaling is not None else params.get("scale"),
                n_kv_heads=k_.size(2),
            )  # (1, S, H, D)
            return out, None  # interface returns (B, S, H, D); the layer reshapes

        old = self.model.config._attn_implementation
        registry[name] = packed_attn
        self.model.config._attn_implementation = name
        try:
            yield
        finally:
            self.model.config._attn_implementation = old
            registry.pop(name, None)


class HFTokenizerAdapter:
    """Tokenizer adapter for HuggingFace tokenizers.

    Matches the pinned reference convention: encode with
    add_special_tokens=False and prepend BOS manually, so tokenization is
    identical to tokenizer(prompts, prepend=bos) on the same vocab.
    """

    def __init__(self, hf_tokenizer):
        self.tokenizer = hf_tokenizer

    def get_bos_token_id(self):
        return self.tokenizer.bos_token_id

    def __call__(self, texts, *, prepend=None):
        rows = self.tokenizer(texts, add_special_tokens=False)["input_ids"]
        if prepend is not None:
            rows = [[prepend, *row] for row in rows]
        return rows


@contextmanager
def inference_eval_mode(model):
    """Run under inference mode with eval() semantics, restoring prior state.

    The trainer's evaluation call runs the model in eval mode; this context
    makes the standalone entry point do the same and then restore whatever
    training state the model had before the call.
    """
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            yield
    finally:
        model.train(was_training)
