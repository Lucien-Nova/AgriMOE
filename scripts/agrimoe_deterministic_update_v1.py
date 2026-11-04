"""Opt-in, reversible deterministic policy and observation of the real optimizer path."""

from __future__ import annotations

import os
from contextlib import contextmanager

import torch

from scripts.agrimoe_accumulated_step_v1 import AccumulatedStepAudit
from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint


@contextmanager
def strict_determinism():
    # CUBLAS reads this before CUDA initialization; changing it afterwards is unreliable.
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")
    before = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled(),
    )
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        yield
    finally:
        torch.use_deterministic_algorithms(before[0], warn_only=before[1])
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = before[2:4]
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before[4:6]
        torch.backends.cuda.enable_flash_sdp(before[6])
        torch.backends.cuda.enable_mem_efficient_sdp(before[7])
        torch.backends.cuda.enable_math_sdp(before[8])


def grad_fingerprint(model, names):
    params = dict(model.named_parameters())
    return fingerprint({n: params[n].grad.detach() for n in names if params[n].grad is not None})


def observing_stepper(records):
    """Keep the production loss/backward/clip/AdamW path and observe its boundaries."""

    class ObservedStep(AccumulatedStepAudit):
        def step(self, losses, micro_count=4):
            def before_optimizer(optimizer, args, kwargs):
                records.append(
                    {
                        "kind": "post_clip",
                        "step": self.completed + 1,
                        "gradient_sha256": grad_fingerprint(self.model, self.names),
                    }
                )

            def after_optimizer(optimizer, args, kwargs):
                params = dict(self.model.named_parameters())
                records.append(
                    {
                        "kind": "post_update",
                        "step": self.completed + 1,
                        "bank_sha256": fingerprint({n: params[n].detach() for n in self.names}),
                        "optimizer_sha256": fingerprint(
                            {
                                n + "/" + k: v
                                for n in self.names
                                for k, v in optimizer.state.get(params[n], {}).items()
                                if isinstance(v, torch.Tensor)
                            }
                        ),
                    }
                )

            def observed_losses():
                for index, loss in enumerate(losses()):
                    # The caller resumes this iterator only after backward has completed.
                    yield loss
                    records.append(
                        {
                            "kind": "post_micro_backward",
                            "step": self.completed + 1,
                            "micro": index,
                            "gradient_sha256": grad_fingerprint(self.model, self.names),
                        }
                    )

            pre = self.optimizer.register_step_pre_hook(before_optimizer)
            post = self.optimizer.register_step_post_hook(after_optimizer)
            try:
                return super().step(observed_losses, micro_count=micro_count)
            finally:
                pre.remove()
                post.remove()

    return ObservedStep
