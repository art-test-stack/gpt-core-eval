"""core_eval: fast, numerically faithful CORE evaluation for in-memory LLMs.

Compatibility target: GPT-Lab's evaluate_core at commit
3a2b132a442c0896edd6c2f976c3ca43e885bf5c (adapted from nanochat's core_eval.py,
MIT Andrej Karpathy). Stock order of rendering, tokenization and cropping is
preserved; all three scoring modes follow the reference decisions, including
first-option tie handling and centered CORE aggregation.

Package layout (minimal; deps: torch + jinja2 + pyyaml only):
  core_eval.data        -- bundle, stock-order prepare, fingerprinted cache
  core_eval.model       -- model/tokenizer adapters (no gpt-lab/transformers import)
  core_eval.strategies  -- reference / batched / selected / single-token scorers
  core_eval.evaluator   -- CoreEvaluator entry point + workload measurement
  core_eval.hopper      -- step-4 shared-prefix strategies (torch oracle, FA3/FA4)
  core_eval.kernels     -- guarded loader + kernels/ CUDA sources (Hopper only)
"""

from .data import (EVAL_BUNDLE_SHA256, EVAL_BUNDLE_URL, PreparedExample,
                   ensure_bundle, prepare_example, prepare_task)
from .model import GPTLabAdapter, HFAdapter, HFTokenizerAdapter, inference_eval_mode
from .evaluator import CoreEvaluator, evaluate_core, measure_slice, STRATEGIES

__version__ = "0.1.0"

__all__ = [
    "CoreEvaluator", "evaluate_core", "measure_slice", "STRATEGIES",
    "GPTLabAdapter", "HFAdapter", "HFTokenizerAdapter", "inference_eval_mode",
    "PreparedExample", "prepare_example", "prepare_task",
    "ensure_bundle", "EVAL_BUNDLE_URL", "EVAL_BUNDLE_SHA256", "__version__",
]
