"""
Model/tokenizer adapters. (core_eval.model)

The package stays model-agnostic: it never imports any specific training
repo or transformers. HFAdapter wraps a HuggingFace causal LM with the
pinned reference scorer semantics (float32 loss, ignore_index=-1).
Adapters for other model families (e.g. a specific training repo's
DenseTransformer) live in the benchmark runners under benchmarks/.
"""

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

    def forward_selected(self, input_ids, flat_positions):
        hf = self.model
        lm_head = getattr(hf, "lm_head", None)
        if lm_head is None:
            raise AttributeError("HFAdapter.forward_selected requires hf_model.lm_head")
        b, t = input_ids.shape
        flat = flat_positions.to(torch.long)
        targets = input_ids.view(-1)[flat + 1].contiguous()

        def pre_hook(module, args):
            x = args[0]
            gathered = x.reshape(-1, x.size(-1))[flat].unsqueeze(0)  # (1, N, d)
            return (gathered,)

        handle = lm_head.register_forward_pre_hook(pre_hook)
        try:
            logits = hf(input_ids=input_ids, use_cache=False).logits  # (1, N, V)
        finally:
            handle.remove()
        losses = self._loss_from_logits(logits, targets.view(1, -1), "none").view(-1)
        predictions = logits.argmax(dim=-1).view(-1)
        return losses, predictions

    def project_logits(self, input_ids, flat_positions):
        hf = self.model
        lm_head = hf.lm_head
        flat = flat_positions.to(torch.long)

        def pre_hook(module, args):
            x = args[0]
            gathered = x.reshape(-1, x.size(-1))[flat].unsqueeze(0)
            return (gathered,)

        handle = lm_head.register_forward_pre_hook(pre_hook)
        try:
            logits = hf(input_ids=input_ids, use_cache=False).logits
        finally:
            handle.remove()
        return logits.view(-1, logits.size(-1))

    def loss_from_logits(self, logits, targets):
        return self._loss_from_logits(logits, targets, "none").view(-1)

    def hidden_at(self, input_ids, flat_positions):
        """Hidden states (N, d) at flat positions, via a capture hook on lm_head."""
        hf = self.model
        lm_head = hf.lm_head
        flat = flat_positions.to(torch.long)
        captured = {}

        def pre_hook(module, args):
            x = args[0]
            captured["h"] = x.reshape(-1, x.size(-1))[flat].contiguous()
            return args

        handle = lm_head.register_forward_pre_hook(pre_hook)
        try:
            hf(input_ids=input_ids, use_cache=False)
        finally:
            handle.remove()
        return captured["h"]

    def project_logits_with_positions(self, input_ids, position_ids, flat_positions):
        """Selected-position logits (N, V) with explicit position_ids (shared-prefix)."""
        hf = self.model
        lm_head = hf.lm_head
        flat = flat_positions.to(torch.long)

        def pre_hook(module, args):
            x = args[0]
            gathered = x.reshape(-1, x.size(-1))[flat].unsqueeze(0)
            return (gathered,)

        handle = lm_head.register_forward_pre_hook(pre_hook)
        try:
            logits = hf(input_ids=input_ids, position_ids=position_ids, use_cache=False).logits
        finally:
            handle.remove()
        return logits.view(-1, logits.size(-1))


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
