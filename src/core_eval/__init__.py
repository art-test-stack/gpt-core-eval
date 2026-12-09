"""core_eval: fast, numerically faithful CORE evaluation for in-memory causal LMs.

Stock order of rendering, tokenization and cropping is preserved; scoring
follows the reference decisions incl. first-option ties and centered CORE
aggregation. Model-agnostic (torch + jinja2 + pyyaml only): models are driven
through adapters (HFAdapter / HFTokenizerAdapter here; repo-specific adapters
live under benchmarks/).

  data.py        bundle, stock-order prepare, fingerprinted prepared cache
  dataset.py     versioned HF dataset of tokenizer-independent preprocessing
  model.py       HF model/tokenizer adapters, inference-mode context
  strategies.py  batch planning + the row-based scorers (full / selected / single-token)
  evaluator.py   CoreEvaluator entry point (stock-shaped results)
  scoring.py     output-scoring modes (PyTorch reference + optional CUDA kernel)
  hopper.py      packed shared-prefix layout + attention backends + KV-cache comparator
  kernel_loader.py  guarded loader for the optional precompiled Hopper kernel
  rust_loader.py guarded loader for the optional Rust prepared-cache reader
"""

from .data import (EVAL_BUNDLE_SHA256, EVAL_BUNDLE_URL, BundleHashes, PreparedExample,
                   derive_tokenizer_fingerprint, ensure_bundle, prepare_example, prepare_task)
from .model import HFAdapter, HFTokenizerAdapter, inference_eval_mode
from .evaluator import CoreEvaluator, STRATEGIES, SCORE_MODES
from .strategies import (LayoutStats, discover_rank_world, reduce_correct_total,
                         shard_indices)
from . import dataset, hopper, scoring
from .dataset import (CONFIGS as DATASET_CONFIGS, build_hf_dataset,
                      config_cap, load_dataset_rows, load_hf_dataset_rows,
                      manifest_tasks, stock_parity_check, verify_dataset_integrity)
from .kernel_loader import capability_report as kernel_capability_report
from .kernel_loader import hopper_ready, load_fa3_varlen, load_fa4_varlen

__version__ = "0.4.0"

__all__ = [
    "CoreEvaluator", "STRATEGIES", "SCORE_MODES",
    "HFAdapter", "HFTokenizerAdapter", "inference_eval_mode",
    "PreparedExample", "prepare_example", "prepare_task",
    "ensure_bundle", "EVAL_BUNDLE_URL", "EVAL_BUNDLE_SHA256",
    "BundleHashes", "derive_tokenizer_fingerprint",
    "LayoutStats", "discover_rank_world", "shard_indices", "reduce_correct_total",
    "hopper", "scoring", "dataset", "DATASET_CONFIGS", "build_hf_dataset",
    "load_dataset_rows", "load_hf_dataset_rows", "manifest_tasks", "config_cap",
    "verify_dataset_integrity", "stock_parity_check",
    "hopper_ready", "load_fa3_varlen", "load_fa4_varlen",
    "kernel_capability_report", "__version__",
]
