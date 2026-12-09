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

import torch


def _nan_last(losses):
    losses = losses.clone()
    losses[:, -1] = float("nan")
    return losses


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
