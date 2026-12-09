#pragma once

#include <torch/extension.h>

// Forward-only output-scoring entry points (implemented in
// output_scoring_cuda/output_scoring.cu, registered as torch ops in
// torch_binding.cpp). Public tensor-only interface of the kernel.

at::Tensor candidate_logits(at::Tensor hidden, at::Tensor weight, at::Tensor targets,
                            c10::optional<at::Tensor> bias, double softcap);

at::Tensor streaming_lse(at::Tensor hidden, at::Tensor weight,
                         c10::optional<at::Tensor> bias, double softcap);

at::Tensor fused_candidate_nll(at::Tensor hidden, at::Tensor weight, at::Tensor targets,
                               c10::optional<at::Tensor> bias, double softcap, bool exact);
