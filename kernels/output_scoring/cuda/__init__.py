"""Native CUDA backend for the candidate-only output projection (S2a).

CUDA kernel + torch-extension host source in ``candidate_scores.cu``
(kernel-builder compiled backend; build.toml/flake/lockfiles/registration are
K5-owned) with the Python host binding in ``output_scoring.py``: batched
variable-choice-count candidate projection over unique hidden rows — one
kernel launch, no full-vocab projection, no LSE in rank-only mode.
"""

from .output_scoring import (
    CandidateBatchPlan,
    CandidateBoundsError,
    CandidateScores,
    OutputScoringError,
    UnsupportedBackendError,
    build_candidate_pairs,
    candidate_scores,
    check_pair_bounds,
    cuda_available,
    kernel_stats,
    plan_candidate_scores,
    reset_kernel_stats,
)

__all__ = [
    "CandidateBatchPlan",
    "CandidateBoundsError",
    "CandidateScores",
    "OutputScoringError",
    "UnsupportedBackendError",
    "build_candidate_pairs",
    "candidate_scores",
    "check_pair_bounds",
    "cuda_available",
    "kernel_stats",
    "plan_candidate_scores",
    "reset_kernel_stats",
]
