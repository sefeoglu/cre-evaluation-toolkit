"""Shared utilities for parameter-regularization continual learning methods."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

try:
    import torch
except ImportError as exc:  # pragma: no cover - exercised only without torch
    raise ImportError(
        "CREvaluator.cl_regularizers requires PyTorch and transformers. "
        'Install them with: pip install "crevaluator[huggingface]"'
    ) from exc

ParamDict = dict[str, "torch.Tensor"]


def snapshot_params(model: torch.nn.Module) -> ParamDict:
    """Return detached copies of the model's trainable parameters.

    The snapshot is the anchor that regularizers pull parameters back toward.
    """
    return {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


# Backwards-compatible name used by earlier versions of these modules.
freeze_old_params = snapshot_params


def accumulate_importance(
    previous: ParamDict | None,
    current: ParamDict,
    decay: float = 1.0,
) -> ParamDict:
    """Combine importance estimates across tasks: ``decay * previous + current``.

    ``decay=1`` sums importance over all tasks (standard multi-task EWC/MAS);
    ``decay<1`` gives an online variant that slowly forgets old importance.
    """
    if previous is None:
        return {name: value.clone() for name, value in current.items()}
    merged = {name: decay * value for name, value in previous.items()}
    for name, value in current.items():
        if name in merged:
            merged[name] = merged[name] + value.to(merged[name].device)
        else:
            merged[name] = value.clone()
    return merged


def _move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_move_to_device(item, device) for item in value)
    return value


def estimate_importance(
    model: torch.nn.Module,
    dataloader: Iterable[Mapping[str, Any]],
    objective: Callable[[torch.nn.Module, Mapping[str, Any]], torch.Tensor],
    transform: Callable[[torch.Tensor], torch.Tensor],
    max_batches: int | None = None,
) -> ParamDict:
    """Average ``transform(grad)`` of ``objective`` over batches, per parameter.

    Only parameters with ``requires_grad=True`` are considered, and their
    ``requires_grad`` flags are never modified. The model's train/eval mode
    is restored and gradients are cleared afterwards.
    """
    params = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if not params:
        raise ValueError("Model has no trainable parameters")
    importance = {name: torch.zeros_like(param) for name, param in params.items()}
    device = next(iter(params.values())).device
    was_training = model.training
    model.eval()
    batches = 0
    try:
        for batch in dataloader:
            if max_batches is not None and batches >= max_batches:
                break
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                objective(model, _move_to_device(batch, device)).backward()
            for name, param in params.items():
                if param.grad is not None:
                    importance[name] += transform(param.grad.detach())
            batches += 1
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)
    if batches == 0:
        raise ValueError("dataloader yielded no batches")
    for name in importance:
        importance[name] /= batches
    return importance


def quadratic_penalty(
    model: torch.nn.Module,
    importance: ParamDict,
    anchor: ParamDict,
) -> torch.Tensor:
    """Return ``sum_i importance_i * (theta_i - anchor_i) ** 2``.

    Importance and anchor tensors are moved to the parameter's device on the
    fly (and cached there), so estimates computed before ``Trainer`` moved the
    model still work.
    """
    penalty = None
    for name, param in model.named_parameters():
        if name not in importance or name not in anchor:
            continue
        if importance[name].device != param.device:
            importance[name] = importance[name].to(param.device)
        if anchor[name].device != param.device:
            anchor[name] = anchor[name].to(param.device)
        term = (importance[name] * (param - anchor[name]).pow(2)).sum()
        penalty = term if penalty is None else penalty + term
    if penalty is None:
        return torch.zeros((), device=next(model.parameters()).device)
    return penalty


def unwrap(trainer: Any, model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying model so parameter names match the snapshots."""
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is not None:
        return accelerator.unwrap_model(model)
    return getattr(model, "module", model)
