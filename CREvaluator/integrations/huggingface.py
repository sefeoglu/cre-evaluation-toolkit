"""Hugging Face ``transformers`` helpers for continual learning evaluation.

Supports sequence classifiers, encoder-decoder (Seq2Seq) models such as T5 or
BART, and decoder-only causal language models such as GPT-2 or Llama.

Two evaluation styles are available:

* **Teacher-forced accuracy** from ``Trainer.predict`` logits
  (:func:`trainer_accuracy`, :func:`evaluate_tasks`). For causal LMs, logits
  are shifted so position ``t`` is compared with label ``t + 1``.
* **Generation accuracy** from ``model.generate`` outputs
  (:func:`generation_accuracy`, :func:`evaluate_generation_tasks`), comparing
  decoded text with reference strings. This is usually the right score for
  generative tasks such as relation extraction.

Requires ``transformers`` (and PyTorch); install with
``pip install "crevaluator[huggingface]"``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np

try:
    import torch
    import transformers  # noqa: F401
except ImportError as exc:  # pragma: no cover - exercised only without transformers
    raise ImportError(
        "CREvaluator.integrations.huggingface requires transformers and PyTorch. "
        'Install them with: pip install "crevaluator[huggingface]"'
    ) from exc

from ..metrics.precision import precision
from ..metrics.recall import recall
from .tracker import ContinualEvaluator

TaskType = Literal["auto", "classification", "seq2seq", "causal_lm"]
Level = Literal["token", "sequence"]


# --------------------------------------------------------------------------- model type


def _base_model(model: Any) -> Any:
    get_base = getattr(model, "get_base_model", None)  # PEFT models
    return get_base() if callable(get_base) else model


def resolve_task_type(model: Any, task_type: TaskType = "auto") -> str:
    """Return ``"classification"``, ``"seq2seq"``, or ``"causal_lm"``.

    With ``task_type="auto"`` the type is inferred from the model:
    ``config.is_encoder_decoder`` means Seq2Seq; a ``*ForCausalLM`` /
    ``*LMHeadModel`` class (or one registered as a causal LM) means
    decoder-only; anything else is treated as classification.
    """
    if task_type != "auto":
        if task_type not in ("classification", "seq2seq", "causal_lm"):
            raise ValueError(f"Unknown task_type: {task_type!r}")
        return task_type
    model = _base_model(model)
    config = getattr(model, "config", None)
    if getattr(config, "is_encoder_decoder", False):
        return "seq2seq"
    name = type(model).__name__
    try:
        from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

        causal_names = set(MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values())
    except ImportError:  # pragma: no cover - very old transformers
        causal_names = set()
    if name in causal_names or name.endswith(("ForCausalLM", "LMHeadModel")):
        return "causal_lm"
    return "classification"


# --------------------------------------------------------------------------- teacher-forced scoring


def argmax_logits(logits: Any, labels: Any = None) -> Any:
    """``preprocess_logits_for_metrics`` that keeps only predicted ids.

    Passing this to ``Trainer`` avoids accumulating full ``(batch, seq,
    vocab)`` logits during evaluation of language models.
    """
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    return logits.argmax(dim=-1)


def _labels_and_predictions(
    predictions: Any,
    label_ids: Any,
    ignore_index: int | None,
    shift: bool = False,
    level: Level = "token",
) -> tuple[list, list]:
    preds = predictions[0] if isinstance(predictions, (tuple, list)) else predictions
    preds = np.asarray(preds)
    labels = np.asarray(label_ids)
    if preds.ndim == labels.ndim + 1:
        preds = preds.argmax(axis=-1)
    if preds.shape != labels.shape:
        raise ValueError(
            f"Prediction shape {preds.shape} does not match label shape {labels.shape}. "
            "If the trainer uses predict_with_generate=True, use generation_accuracy instead."
        )
    if shift:
        if labels.ndim < 2:
            raise ValueError("shift=True needs (batch, sequence) labels")
        preds, labels = preds[..., :-1], labels[..., 1:]
    keep = np.ones(labels.shape, dtype=bool) if ignore_index is None else labels != ignore_index

    if level == "sequence":
        if labels.ndim < 2:
            raise ValueError("level='sequence' needs (batch, sequence) labels")
        rows = keep.reshape(len(labels), -1).any(axis=1)
        correct = ((preds == labels) | ~keep).reshape(len(labels), -1).all(axis=1)
        if not rows.any():
            raise ValueError("No labelled examples found")
        return [True] * int(rows.sum()), correct[rows].tolist()

    labels, preds = labels[keep], preds[keep]
    if labels.size == 0:
        raise ValueError("No labelled examples found")
    return labels.tolist(), preds.tolist()


def _accuracy(y_true: list, y_pred: list) -> float:
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)


def compute_metrics_fn(
    average: str = "macro",
    ignore_index: int | None = -100,
    task_type: Literal["classification", "seq2seq", "causal_lm"] = "classification",
) -> Callable[[Any], dict[str, float]]:
    """Return a ``compute_metrics`` callable for ``transformers.Trainer``.

    * ``classification``: ``accuracy``, ``precision``, and ``recall``.
    * ``seq2seq`` / ``causal_lm``: teacher-forced ``token_accuracy`` and
      ``sequence_accuracy`` (every labelled token correct). Labels are
      shifted for ``causal_lm``. Combine with
      ``preprocess_logits_for_metrics=argmax_logits`` to save memory::

        trainer = Trainer(..., compute_metrics=compute_metrics_fn(task_type="causal_lm"),
                          preprocess_logits_for_metrics=argmax_logits)
    """
    if task_type not in ("classification", "seq2seq", "causal_lm"):
        raise ValueError("compute_metrics_fn needs task_type 'classification', 'seq2seq', or 'causal_lm'")
    shift = task_type == "causal_lm"

    def compute_metrics(eval_prediction: Any) -> dict[str, float]:
        predictions, label_ids = eval_prediction.predictions, eval_prediction.label_ids
        if task_type == "classification":
            y_true, y_pred = _labels_and_predictions(predictions, label_ids, ignore_index)
            return {
                "accuracy": _accuracy(y_true, y_pred),
                "precision": precision(y_true, y_pred, average=average),
                "recall": recall(y_true, y_pred, average=average),
            }
        tokens = _labels_and_predictions(predictions, label_ids, ignore_index, shift=shift)
        sequences = _labels_and_predictions(predictions, label_ids, ignore_index, shift=shift, level="sequence")
        return {"token_accuracy": _accuracy(*tokens), "sequence_accuracy": _accuracy(*sequences)}

    return compute_metrics


def trainer_accuracy(
    trainer: Any,
    dataset: Any,
    ignore_index: int | None = -100,
    *,
    task_type: TaskType = "auto",
    level: Level = "token",
) -> float:
    """Return teacher-forced accuracy of ``trainer.model`` on ``dataset``.

    For classifiers this is ordinary accuracy. For Seq2Seq and causal LMs it is
    token accuracy over labelled positions (``level="token"``) or the share of
    sequences whose labelled tokens are all correct (``level="sequence"``).
    """
    resolved = resolve_task_type(trainer.model, task_type)
    previous = getattr(trainer, "preprocess_logits_for_metrics", None)
    if previous is None and resolved != "classification":
        trainer.preprocess_logits_for_metrics = argmax_logits
    try:
        output = trainer.predict(dataset)
    finally:
        if previous is None and resolved != "classification":
            trainer.preprocess_logits_for_metrics = None
    if output.label_ids is None:
        raise ValueError("Dataset must provide labels to compute accuracy")
    if level == "sequence" and resolved == "classification":
        level = "token"  # one label per example: both levels coincide
    y_true, y_pred = _labels_and_predictions(
        output.predictions, output.label_ids, ignore_index, shift=resolved == "causal_lm", level=level
    )
    return _accuracy(y_true, y_pred)


def evaluate_tasks(
    trainer: Any,
    datasets: Sequence[Any],
    *,
    evaluator: ContinualEvaluator | None = None,
    checkpoint: int | None = None,
    ignore_index: int | None = -100,
    task_type: TaskType = "auto",
    level: Level = "token",
) -> list[float]:
    """Evaluate a ``Trainer``'s current model on every task's eval dataset.

    If ``evaluator`` and ``checkpoint`` are given, the scores are recorded as
    row ``checkpoint`` of the evaluator's accuracy matrix.
    """
    if (evaluator is None) != (checkpoint is None):
        raise ValueError("Pass both evaluator and checkpoint, or neither")

    def score(task: int) -> float:
        return trainer_accuracy(
            trainer, datasets[task], ignore_index=ignore_index, task_type=task_type, level=level
        )

    if evaluator is not None:
        if len(datasets) != evaluator.number_of_tasks:
            raise ValueError("Provide one dataset per task")
        return evaluator.evaluate(checkpoint, score)
    return [score(task) for task in range(len(datasets))]


# --------------------------------------------------------------------------- generation


def normalize_text(text: str) -> str:
    """Lowercase, strip, and collapse whitespace."""
    return re.sub(r"\s+", " ", text.strip().lower())


def exact_match(prediction: str, reference: str) -> float:
    """1.0 if the normalized strings are equal, else 0.0."""
    return float(normalize_text(prediction) == normalize_text(reference))


def generate_predictions(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    batch_size: int = 8,
    max_new_tokens: int = 32,
    task_type: TaskType = "auto",
    **generate_kwargs: Any,
) -> list[str]:
    """Generate one completion per prompt and return the decoded text.

    Works for Seq2Seq and decoder-only models. For decoder-only models the
    prompts are left-padded and the prompt tokens are removed from the
    output, so only the newly generated continuation is returned. Greedy
    decoding is used unless overridden through ``generate_kwargs``.
    """
    resolved = resolve_task_type(model, task_type)
    if resolved == "classification":
        raise ValueError("generate_predictions needs a Seq2Seq or causal language model")
    decoder_only = resolved == "causal_lm"
    device = next(model.parameters()).device

    padding_side = getattr(tokenizer, "padding_side", "right")
    pad_token = tokenizer.pad_token
    if decoder_only:
        tokenizer.padding_side = "left"
    if pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer needs a pad_token or eos_token")
        tokenizer.pad_token = tokenizer.eos_token
    generate_kwargs.setdefault("do_sample", False)
    generate_kwargs.setdefault("pad_token_id", tokenizer.pad_token_id)

    was_training = model.training
    model.eval()
    texts: list[str] = []
    try:
        for start in range(0, len(prompts), batch_size):
            batch = tokenizer(list(prompts[start : start + batch_size]), return_tensors="pt", padding=True)
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.no_grad():
                output = model.generate(**batch, max_new_tokens=max_new_tokens, **generate_kwargs)
            if decoder_only:
                output = output[:, batch["input_ids"].shape[1] :]
            texts.extend(text.strip() for text in tokenizer.batch_decode(output, skip_special_tokens=True))
    finally:
        model.train(was_training)
        tokenizer.padding_side = padding_side
        if pad_token is None:
            tokenizer.pad_token = None
    return texts


def generation_accuracy(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    references: Sequence[str],
    *,
    score_fn: Callable[[str, str], float] = exact_match,
    **generation_kwargs: Any,
) -> float:
    """Mean ``score_fn(prediction, reference)`` over generated completions.

    The default ``score_fn`` is normalized exact match. Supply your own (for
    example, one that parses a predicted relation triple) to score structured
    outputs; it must return a value in ``[0, 1]``.
    """
    if len(prompts) != len(references):
        raise ValueError("prompts and references must have the same length")
    if not prompts:
        raise ValueError("prompts must not be empty")
    predictions = generate_predictions(model, tokenizer, prompts, **generation_kwargs)
    return sum(float(score_fn(p, r)) for p, r in zip(predictions, references)) / len(references)


def evaluate_generation_tasks(
    model: Any,
    tokenizer: Any,
    tasks: Sequence[tuple[Sequence[str], Sequence[str]]],
    *,
    evaluator: ContinualEvaluator | None = None,
    checkpoint: int | None = None,
    **generation_kwargs: Any,
) -> list[float]:
    """Score generation on every task's ``(prompts, references)`` pair.

    Pass ``trainer.model`` as ``model`` when training with a ``Trainer``.
    Extra keyword arguments go to :func:`generation_accuracy` (``score_fn``,
    ``batch_size``, ``max_new_tokens``, ``num_beams``, ...).
    """
    if (evaluator is None) != (checkpoint is None):
        raise ValueError("Pass both evaluator and checkpoint, or neither")

    def score(task: int) -> float:
        prompts, references = tasks[task]
        return generation_accuracy(model, tokenizer, prompts, references, **generation_kwargs)

    if evaluator is not None:
        if len(tasks) != evaluator.number_of_tasks:
            raise ValueError("Provide one (prompts, references) pair per task")
        return evaluator.evaluate(checkpoint, score)
    return [score(task) for task in range(len(tasks))]


__all__ = [
    "resolve_task_type",
    "argmax_logits",
    "compute_metrics_fn",
    "trainer_accuracy",
    "evaluate_tasks",
    "normalize_text",
    "exact_match",
    "generate_predictions",
    "generation_accuracy",
    "evaluate_generation_tasks",
]
