"""Data helpers for generative relation extraction with Seq2Seq or decoder-only models.

Examples are dicts with a prompt (``"prompt"``) and a target relation label
(``"relation"``), as stored in the CRE task JSON files.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

#: Instruction format used by Mistral/Llama-2 chat models. The answer follows the marker.
INSTRUCTION_TEMPLATE = "[INST] {prompt} [/INST] ### Answer:"
ANSWER_MARKER = "### Answer:"


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json(data: Any, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=4, ensure_ascii=False)
    return destination


def format_prompt(prompt: str, template: str | None = INSTRUCTION_TEMPLATE) -> str:
    """Wrap ``prompt`` in ``template`` (``None`` returns it unchanged)."""
    return prompt if template is None else template.format(prompt=prompt)


def tokenize_seq2seq(
    examples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_source_length: int = 512,
    max_target_length: int = 32,
    prompt_key: str = "prompt",
    target_key: str = "relation",
    template: str | None = None,
) -> list[dict]:
    """Tokenize examples for an encoder-decoder model (T5, BART, ...).

    Returns unpadded features; pad batches with
    ``transformers.DataCollatorForSeq2Seq`` (labels are padded with ``-100``).
    """
    features = []
    for example in examples:
        source = tokenizer(
            format_prompt(example[prompt_key], template), max_length=max_source_length, truncation=True
        )
        target = tokenizer(text_target=example[target_key], max_length=max_target_length, truncation=True)
        features.append(
            {
                "input_ids": source["input_ids"],
                "attention_mask": source["attention_mask"],
                "labels": target["input_ids"],
            }
        )
    return features


def tokenize_causal_lm(
    examples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_length: int = 1024,
    prompt_key: str = "prompt",
    target_key: str = "relation",
    template: str | None = INSTRUCTION_TEMPLATE,
    answer_prefix: str = " ",
) -> list[dict]:
    """Tokenize examples for a decoder-only model with completion-only labels.

    The prompt and answer are tokenized separately and concatenated, so the
    prompt tokens can be masked exactly (``labels = -100``); the loss is
    computed only on the answer and the final EOS token. This replaces trl's
    removed ``DataCollatorForCompletionOnlyLM``. If the sequence exceeds
    ``max_length`` the prompt is truncated from the left so the answer is
    kept. Pad batches with ``transformers.DataCollatorForSeq2Seq``.
    """
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer needs an eos_token for causal-LM training")
    features = []
    for example in examples:
        prompt_ids = tokenizer(format_prompt(example[prompt_key], template), add_special_tokens=True)["input_ids"]
        answer_ids = tokenizer(answer_prefix + str(example[target_key]), add_special_tokens=False)["input_ids"]
        answer_ids = answer_ids + [tokenizer.eos_token_id]
        if len(answer_ids) >= max_length:
            raise ValueError("max_length is too small to fit the answer")
        prompt_ids = prompt_ids[-(max_length - len(answer_ids)) :]
        input_ids = prompt_ids + answer_ids
        features.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": [-100] * len(prompt_ids) + answer_ids,
            }
        )
    return features


def generation_prompts(
    examples: Sequence[Mapping[str, Any]],
    *,
    prompt_key: str = "prompt",
    target_key: str = "relation",
    template: str | None = None,
) -> tuple[list[str], list[str]]:
    """Return ``(prompts, references)`` for generation-based evaluation.

    Use the same ``template`` as in training (``INSTRUCTION_TEMPLATE`` for
    decoder-only models, usually ``None`` for Seq2Seq). The result plugs into
    :func:`CREvaluator.integrations.huggingface.evaluate_generation_tasks`.
    """
    prompts = [format_prompt(example[prompt_key], template) for example in examples]
    references = [str(example[target_key]) for example in examples]
    return prompts, references


__all__ = [
    "INSTRUCTION_TEMPLATE",
    "ANSWER_MARKER",
    "read_json",
    "write_json",
    "format_prompt",
    "tokenize_seq2seq",
    "tokenize_causal_lm",
    "generation_prompts",
]
