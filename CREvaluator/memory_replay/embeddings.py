"""Sentence embeddings from Hugging Face models for memory selection."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

try:
    import torch
except ImportError as exc:  # pragma: no cover - exercised only without torch
    raise ImportError(
        "CREvaluator.memory_replay.embeddings requires PyTorch. "
        'Install it with: pip install "crevaluator[huggingface]"'
    ) from exc


def _mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


def embed_texts(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    batch_size: int = 16,
    max_length: int = 512,
) -> np.ndarray:
    """Return one mean-pooled embedding per text (``len(texts) x hidden``).

    * Encoder-decoder models (T5, BART): mean of the encoder's last hidden
      states.
    * Decoder-only models (GPT-2, Llama, Mistral) and encoders (BERT): mean of
      the last-layer hidden states.

    Padding tokens are excluded from the mean, so results do not depend on
    batch composition. Works with PEFT-wrapped and quantized models; runs
    without gradients and restores the model's train/eval mode.
    """
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    device = next(model.parameters()).device
    config = getattr(model, "config", None)
    encoder_decoder = getattr(config, "is_encoder_decoder", False)
    encoder = model.get_encoder() if encoder_decoder else None

    # Right padding keeps real tokens at their natural positions; pads are masked out of the mean.
    padding_side, pad_token = tokenizer.padding_side, tokenizer.pad_token
    tokenizer.padding_side = "right"
    if pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer needs a pad_token or eos_token")
        tokenizer.pad_token = tokenizer.eos_token

    was_training = model.training
    model.eval()
    chunks = []
    try:
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = tokenizer(
                    list(texts[start : start + batch_size]),
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                batch = {key: value.to(device) for key, value in batch.items() if key in ("input_ids", "attention_mask")}
                if encoder is not None:
                    hidden = encoder(**batch).last_hidden_state
                else:
                    hidden = model(**batch, output_hidden_states=True).hidden_states[-1]
                chunks.append(_mean_pool(hidden.float(), batch["attention_mask"]).cpu().numpy())
    finally:
        model.train(was_training)
        tokenizer.padding_side = padding_side
        if pad_token is None:
            tokenizer.pad_token = None
    return np.concatenate(chunks, axis=0)


def select_samples(
    model: Any,
    tokenizer: Any,
    examples: Sequence[dict],
    per_label: int,
    *,
    labels: Sequence[str] | None = None,
    prompt_key: str = "prompt",
    label_key: str = "relation",
    template: str | None = None,
    seed: int = 0,
    **embed_kwargs: Any,
) -> list[dict]:
    """Embed ``examples`` with ``model`` and pick ``per_label`` k-means
    representatives for each relation label.

    ``template`` formats the prompts before embedding (use the same one as
    in training for decoder-only models).
    """
    from .data import format_prompt
    from .selection import select_memory

    if not examples or per_label <= 0:
        return []
    texts = [format_prompt(example[prompt_key], template) for example in examples]
    embeddings = embed_texts(model, tokenizer, texts, **embed_kwargs)
    return select_memory(
        examples, per_label, embeddings=embeddings, label_key=label_key, labels=labels, strategy="kmeans", seed=seed
    )


__all__ = ["embed_texts", "select_samples"]
