"""Synaptic Intelligence (Zenke et al., 2017).

During training, each parameter's contribution to the loss decrease is
tracked online as the path integral ``w_i = -sum_t g_i(t) * delta_theta_i(t)``
over optimizer steps. After a task, :meth:`SIMixin.consolidate` turns it into
importance ``Omega_i += w_i / (Delta_i ** 2 + epsilon)``, where ``Delta_i`` is
the total change of the parameter over the task. The penalty is
``si_lambda * sum_i Omega_i * (theta_i - theta*_i) ** 2``.
"""

from __future__ import annotations

from typing import Any

from ._base import ParamDict, quadratic_penalty, snapshot_params, torch, unwrap
from ._trainers import Seq2SeqTrainer, Trainer, penalty_scale


class SIMixin:
    """Adds Synaptic Intelligence to any ``transformers.Trainer`` subclass.

    Workflow::

        trainer = SITrainer(model=model, args=args, train_dataset=task_1, si_lambda=1.0)
        trainer.train()
        trainer.consolidate()          # fold the path integral into Omega
        trainer.train_dataset = task_2
        trainer.train()                # trained with the SI penalty

    The path integral is accumulated with optimizer step hooks, so it uses the
    actual parameter update of every optimizer step (after gradient
    accumulation, clipping, and AMP unscaling). Gradients include the SI
    penalty itself, a common simplification of the original method.
    Negative per-task importance contributions are clipped to zero so the
    penalty never rewards drift.
    """

    def __init__(self, *args: Any, si_lambda: float = 1.0, epsilon: float = 0.1, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.si_lambda = si_lambda
        self.epsilon = epsilon
        self.prev_params: ParamDict = {}
        self.omega: ParamDict = {}
        self.w: ParamDict = {}
        self.consolidated_tasks = 0
        self._si_hooked_optimizer = None
        self._si_handles: list[Any] = []
        self._si_step_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if self.model is not None:
            self._init_si_state()

    def _si_params(self) -> dict[str, torch.nn.Parameter]:
        model = unwrap(self, self.model)
        return {n: p for n, p in model.named_parameters() if p.requires_grad and n in self.prev_params}

    def _init_si_state(self) -> None:
        self.prev_params = snapshot_params(unwrap(self, self.model))
        self.omega = {n: torch.zeros_like(p) for n, p in self.prev_params.items()}
        self.w = {n: torch.zeros_like(p) for n, p in self.prev_params.items()}

    def _register_si_hooks(self) -> None:
        optimizer = getattr(self.optimizer, "optimizer", self.optimizer)
        if optimizer is None or optimizer is self._si_hooked_optimizer:
            return
        for handle in self._si_handles:
            handle.remove()
        params = self._si_params()
        cache = self._si_step_cache

        def before_step(*_: Any) -> None:
            cache.clear()
            for name, param in params.items():
                if param.grad is not None:
                    cache[name] = (param.grad.detach().clone(), param.detach().clone())

        def after_step(*_: Any) -> None:
            for name, (grad, old) in cache.items():
                param = params[name]
                if self.w[name].device != param.device:
                    self.w[name] = self.w[name].to(param.device)
                self.w[name] -= grad * (param.detach() - old)
            cache.clear()

        self._si_handles = [
            optimizer.register_step_pre_hook(before_step),
            optimizer.register_step_post_hook(after_step),
        ]
        self._si_hooked_optimizer = optimizer

    def training_step(self, model, inputs, *args, **kwargs):
        if not self.prev_params:
            self._init_si_state()
        self._register_si_hooks()
        return super().training_step(model, inputs, *args, **kwargs)

    def regularization_loss(self, model: torch.nn.Module) -> torch.Tensor | None:
        """Return the SI penalty before ``si_lambda`` scaling, or ``None``."""
        if not self.consolidated_tasks or not self.si_lambda:
            return None
        return quadratic_penalty(unwrap(self, model), self.omega, self.prev_params)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kwargs)
        penalty = self.regularization_loss(model) if model.training else None
        if penalty is not None:
            loss = loss + self.si_lambda * penalty * penalty_scale(self, kwargs)
        return (loss, outputs) if return_outputs else loss

    @torch.no_grad()
    def consolidate(self) -> ParamDict:
        """Update ``omega`` from the current task's path integral and re-anchor."""
        if not self.prev_params:
            self._init_si_state()
        for name, param in self._si_params().items():
            delta = param.detach() - self.prev_params[name].to(param.device)
            contribution = self.w[name].to(param.device) / (delta.pow(2) + self.epsilon)
            self.omega[name] = self.omega[name].to(param.device) + contribution.clamp(min=0)
            self.prev_params[name] = param.detach().clone()
            self.w[name] = torch.zeros_like(param)
        self.consolidated_tasks += 1
        return self.omega

    def update_omega(self) -> ParamDict:
        """Alias of :meth:`consolidate`, kept for backwards compatibility."""
        return self.consolidate()


class SITrainer(SIMixin, Trainer):
    """``transformers.Trainer`` with Synaptic Intelligence."""


class SISeq2SeqTrainer(SIMixin, Seq2SeqTrainer):
    """``transformers.Seq2SeqTrainer`` with Synaptic Intelligence."""


__all__ = ["SIMixin", "SITrainer", "SISeq2SeqTrainer"]
