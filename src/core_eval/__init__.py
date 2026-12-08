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
  core_eval.model          -- HF model/tokenizer adapters, inference-mode context
  core_eval.strategies     -- reference / batched / selected / single-token scorers
  core_eval.evaluator      -- CoreEvaluator entry point + workload measurement
  core_eval.hopper         -- shared-prefix layouts + attention backends (public API)
  core_eval.kernel_loader  -- guarded loader for the optional precompiled Hopper
                              kernel (kernels/ holds the CUDA sources; Hopper only)
"""

from .data import (EVAL_BUNDLE_SHA256, EVAL_BUNDLE_URL, PreparedExample,
                   ensure_bundle, prepare_example, prepare_task)
from .model import HFAdapter, HFTokenizerAdapter, inference_eval_mode
from .evaluator import CoreEvaluator, evaluate_core, measure_slice, STRATEGIES
from .strategies import (LayoutStats, discover_rank_world, reduce_correct_total,
                         shard_indices)
from . import hopper, scoring
from .kernel_loader import capability_report as kernel_capability_report
from .kernel_loader import hopper_ready, load_fa3_varlen, load_fa4_masked

__version__ = "0.2.0"

__all__ = [
    "CoreEvaluator", "evaluate_core", "measure_slice", "STRATEGIES",
    "HFAdapter", "HFTokenizerAdapter", "inference_eval_mode",
    "PreparedExample", "prepare_example", "prepare_task",
    "ensure_bundle", "EVAL_BUNDLE_URL", "EVAL_BUNDLE_SHA256",
    "LayoutStats", "discover_rank_world", "shard_indices", "reduce_correct_total",
    "hopper", "scoring", "hopper_ready", "load_fa3_varlen", "load_fa4_masked",
    "kernel_capability_report", "__version__",
]
