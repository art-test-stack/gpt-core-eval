"""Benchmark-only wiring of the packed shared-prefix layout into a native
GPT-Lab model. The core_eval package never imports gpt_lab; this runner does,
and is intended for the GPU benchmark machines (it also runs on CPU/MPS with a
tiny checkpoint for smoke tests).

Two patches are applied during the packed forward:
  - each block's attention `flash_attn.flash_attn_func` is replaced by the
    layout's varlen attention (core_eval.hopper.make_varlen_attention_fn)
  - `gpt_lab.model.layers.apply_rope` is wrapped so RoPE uses the layout's
    logical branch-local positions instead of packed offsets
"""

import torch

from core_eval.hopper import make_varlen_attention_fn
from core_eval.strategies import first_argmin


def install_gptlab_varlen(model, layout, positions, backend="torch"):
    import gpt_lab.model.layers as layers_mod

    varlen_fn = make_varlen_attention_fn(layout, backend=backend)
    pos = torch.as_tensor(positions, dtype=torch.long, device=next(model.parameters()).device)

    orig_apply_rope = layers_mod.apply_rope

    def apply_rope_positions(x, rope_cache, pairwise_split=True):
        return orig_apply_rope(x, rope_cache[pos], pairwise_split)

    layers_mod.apply_rope = apply_rope_positions

    originals = []
    for block in model.blocks:
        attn = block.attention
        originals.append((attn, attn.flash_attn.flash_attn_func))
        attn.flash_attn.flash_attn_func = varlen_fn

    def restore():
        layers_mod.apply_rope = orig_apply_rope
        for attn, orig in originals:
            attn.flash_attn.flash_attn_func = orig

    return restore


@torch.no_grad()
def score_packed_gptlab(adapter, prepared_batch, layout, pad_token_id, device, backend="torch"):
    """Packed shared-prefix forward through a gpt-lab model + selected-position head."""
    model = adapter.model
    ids = torch.tensor([layout.tokens], dtype=torch.long, device=device)
    restore = install_gptlab_varlen(model, layout, layout.positions, backend=backend)
    try:
        with torch.inference_mode():
            flat, span_of = [], {}
            for qi, opts in layout.score_map:
                for oi, preds, tgts in opts:
                    span_of[(qi, oi)] = (len(flat), len(flat) + len(preds))
                    flat.extend(preds)
            flat_t = torch.tensor(flat, dtype=torch.long, device=device)
            logits = adapter.project_logits(ids, flat_t)
            tgts = torch.tensor([layout.tokens[t] for _, opts in layout.score_map
                                 for _, _, ts in opts for t in ts],
                                dtype=torch.long, device=device)
            nll = adapter.loss_from_logits(logits, tgts)
    finally:
        restore()

    results = [None] * len(prepared_batch)
    for qi, opts in layout.score_map:
        p = prepared_batch[qi]
        if p.task_type == "language_modeling":
            b, e = span_of[(qi, 0)]
            preds = logits[b:e].argmax(-1)
            correct = bool(torch.all(preds == tgts[b:e]).item())
            results[qi] = {"correct": correct, "mean_nll": [float(nll[b:e].mean())],
                           "winner": 0, "gold": p.gold}
        else:
            means = torch.stack([nll[b:e].mean() for (b, e) in
                                 (span_of[(qi, oi)] for oi, _, _ in opts)])
            winner = first_argmin(means)
            results[qi] = {"correct": winner == p.gold, "mean_nll": [float(m) for m in means],
                           "winner": winner, "gold": p.gold}
    return results
