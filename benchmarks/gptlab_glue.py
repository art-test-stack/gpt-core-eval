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

    def forward_selected(self, input_ids, flat_positions):
        """Project only selected positions through model.lm_head (native head)."""
        model = self.model
        lm_head = getattr(model, "lm_head", None)
        if lm_head is None:
            raise AttributeError("GPTLabAdapter.forward_selected requires model.lm_head")
        b, t = input_ids.shape
        flat = flat_positions.to(torch.long)
        targets = input_ids.view(-1)[flat + 1].contiguous()

        def pre_hook(module, args):
            x = args[0]
            gathered = x.reshape(b * t, -1)[flat].unsqueeze(0)  # (1, N, d)
            return (gathered,)

        handle = lm_head.register_forward_pre_hook(pre_hook)
        try:
            outputs = model(input_ids, targets.view(1, -1), reduction="none")
        finally:
            handle.remove()
        losses = outputs.loss.view(-1)
        predictions = outputs.logits.argmax(dim=-1).view(-1)
        return losses, predictions

    def project_logits(self, input_ids, flat_positions):
        """Selected positions -> logits (N, V) through the native head."""
        model = self.model
        lm_head = model.lm_head
        b, t = input_ids.shape
        flat = flat_positions.to(torch.long)
        dummy = torch.zeros(1, flat.numel(), dtype=torch.long, device=input_ids.device)

        def pre_hook(module, args):
            x = args[0]
            gathered = x.reshape(b * t, -1)[flat].unsqueeze(0)
            return (gathered,)

        handle = lm_head.register_forward_pre_hook(pre_hook)
        try:
            outputs = model(input_ids, dummy, reduction="none")
        finally:
            handle.remove()
        return outputs.logits.view(-1, outputs.logits.size(-1))

    def loss_from_logits(self, logits, targets):
        """The model's own loss function at float32 precision, per-position."""
        return self.model.loss_fn(logits.float(), targets, reduction="none").view(-1)

    # Adapter capability: hidden_at skips the full-vocab projection (the
    # capture hook swaps the lm_head input for an empty tensor).
    hidden_at_skips_projection = True

    def hidden_at(self, input_ids, flat_positions):
        """Hidden states (N, d) at flat positions WITHOUT projecting the vocab:
        a capture hook on lm_head records the selected rows and replaces the
        head input with an empty tensor (labels matched to the empty logits)."""
        model = self.model
        lm_head = model.lm_head
        b, t = input_ids.shape
        flat = flat_positions.to(torch.long)
        captured = {}
        empty_labels = torch.zeros(1, 0, dtype=torch.long, device=input_ids.device)

        def pre_hook(module, args):
            x = args[0]
            captured["h"] = x.reshape(b * t, -1)[flat].contiguous()
            return (x.new_empty((0, x.size(-1))),)  # skip the full-vocab projection

        handle = lm_head.register_forward_pre_hook(pre_hook)
        try:
            model(input_ids, empty_labels, reduction="none")
        finally:
            handle.remove()
        return captured["h"]
