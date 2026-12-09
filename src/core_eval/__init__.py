"""core_eval: fast, numerically faithful CORE evaluation for in-memory LLMs.

Compatibility target: the pinned stock CORE scorer (nanochat-derived); the
exact revision pins and cross-checks live under benchmarks/. Stock order of
rendering, tokenization and cropping is preserved; all three scoring modes
follow the reference decisions, including first-option tie handling and
centered CORE aggregation.

The package is model-agnostic (deps: torch + jinja2 + pyyaml only); adapters
for specific model families live in the benchmark runners under benchmarks/.

Package layout:
  core_eval.data           -- bundle, stock-order prepare, fingerprinted cache
  core_eval.dataset        -- versioned HF dataset of tokenizer-independent
                              preprocessing (cap16/cap500/full configs, CETX
                              blobs for the Rust loader, stock parity checks)
  core_eval.model          -- HF model/tokenizer adapters, inference-mode context
  core_eval.strategies     -- reference / batched / selected / single-token scorers
  core_eval.evaluator      -- CoreEvaluator entry point + workload measurement
  core_eval.scoring        -- output-scoring modes (PyTorch reference + optional
                              forward-only CUDA kernel when built)
  core_eval.hopper         -- shared-prefix layouts, batched suffix scoring and
                              attention backends (public API)
  core_eval.kernel_loader  -- guarded loader for the optional precompiled Hopper
                              kernel (kernels/ holds the CUDA sources; Hopper only)
"""

from .data import (EVAL_BUNDLE_SHA256, EVAL_BUNDLE_URL, BundleHashes, PreparedExample,
                   derive_tokenizer_fingerprint, ensure_bundle, prepare_example, prepare_task)
from .model import HFAdapter, HFTokenizerAdapter, inference_eval_mode
from .evaluator import CoreEvaluator, evaluate_core, measure_slice, STRATEGIES, SCORE_MODES
from .strategies import (LayoutStats, discover_rank_world, reduce_correct_total,
                         shard_indices)
from . import dataset, hopper, scoring
from .dataset import (CONFIGS as DATASET_CONFIGS, build_hf_dataset,
                      config_cap, load_dataset_rows, load_hf_dataset_rows,
                      manifest_tasks, stock_parity_check, verify_dataset_integrity)
from .kernel_loader import capability_report as kernel_capability_report
from .kernel_loader import (hopper_ready, load_fa3_varlen, load_fa4_masked,
                            load_fa4_varlen, load_paged_fa3)

__version__ = "0.4.0"

__all__ = [
    "CoreEvaluator", "evaluate_core", "measure_slice", "STRATEGIES", "SCORE_MODES",
    "HFAdapter", "HFTokenizerAdapter", "inference_eval_mode",
    "PreparedExample", "prepare_example", "prepare_task",
    "ensure_bundle", "EVAL_BUNDLE_URL", "EVAL_BUNDLE_SHA256",
    "BundleHashes", "derive_tokenizer_fingerprint",
    "LayoutStats", "discover_rank_world", "shard_indices", "reduce_correct_total",
    "hopper", "scoring", "dataset", "DATASET_CONFIGS", "build_hf_dataset",
    "load_dataset_rows", "load_hf_dataset_rows", "manifest_tasks", "config_cap",
    "verify_dataset_integrity", "stock_parity_check",
    "hopper_ready", "load_fa3_varlen", "load_fa4_masked", "load_fa4_varlen",
    "load_paged_fa3", "kernel_capability_report", "__version__",
]
