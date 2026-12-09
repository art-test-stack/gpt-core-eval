---
library_name: kernels
{% if license %}license: {{ license }}{% endif %}---

This is the repository card of {{ repo_id }} that has been pushed on the Hub. It was built to be used with the [`kernels` library](https://github.com/huggingface/kernels). This card was automatically generated.

## How to use
{% if functions %}

```python
# make sure `kernels` is installed: `pip install -U kernels`
from kernels import get_kernel

kernel_module = get_kernel("{{ repo_id }}", version={{ version }})
{{ functions[0] }} = kernel_module.{{ functions[0] }}

{{ functions[0] }}(...)
```
{% else %}

Usage example not available.
{% endif %}

## Available functions
{% if functions %}
{% for func in functions %}
- `{{ func }}`
{% endfor %}
{% else %}
Usage example not available.
{% endif %}

## What this kernel is

Dedicated packed shared-prefix attention for CORE multiple-choice evaluation on
Hopper (SM90a, BF16, head dims 64/128, MHA/GQA): each shared prompt is computed
once through the transformer and its K/V pages are reused by every answer
branch through a per-branch page table — no gathered duplicate prompt tensors.

`forward(q, k, v, page_table, cache_seqlens, cu_seqlens_q, max_seqlen_q,
max_seqlen_k, softmax_scale, causal, window_size_left, softcap)` runs the stock
FlashAttention-3 SM90a paged-TMA forward (pinned
`kernels-community/flash-attn3` @ `71242fd3e91e5b51a70b75d7b8f418e25d881336`,
see PROVENANCE.md) over unique packed queries `q (total_q, h, d)` and unique
paged K/V `k/v (num_pages, page_size, h_k, d)`. Branch-layout metadata
(`page_table`, `cache_seqlens`, `cu_seqlens_q`) is constructed once per batch
by `core_eval.hopper.build_page_layout`; per-branch logical KV lengths go
through `cache_seqlens` (seqused_k — the pinned FA3 rejects `cu_seqlens_k`
together with `page_table`) and mask the partial last pages. Complete prompt
pages are shared by all branches; only the partial boundary is copied into
branch-private pages. See `example.py`.
