"""Memory replay for continual relation extraction (CRE) with generative models.

Building blocks for experience-replay experiments with Seq2Seq (T5, BART) and
decoder-only (Llama, Mistral, GPT) models:

* :mod:`~CREvaluator.memory_replay.selection`: k-means / random memory
  selection per relation, :class:`EpisodicMemory`, and replay mixing
  (NumPy and scikit-learn only).
* :mod:`~CREvaluator.memory_replay.embeddings`: mean-pooled model embeddings
  and :func:`select_samples` (requires PyTorch).
* :mod:`~CREvaluator.memory_replay.data`: JSON I/O, prompt templates, and
  tokenization for Seq2Seq and completion-only causal-LM training.
* :mod:`~CREvaluator.memory_replay.metrics`: relation-label accuracy and
  micro precision/recall/F1 for generated answers.

See ``examples/memory_replay_cre.py`` for a complete training script.

Reference: S. Efeoglu, A. Paschke, and S. Schimmler. "Large Language Models
for Continual Relation Extraction." IEEE Access, 2026.
https://doi.org/10.1109/ACCESS.2026.3682652
"""

from .data import (
    ANSWER_MARKER,
    INSTRUCTION_TEMPLATE,
    format_prompt,
    generation_prompts,
    read_json,
    tokenize_causal_lm,
    tokenize_seq2seq,
    write_json,
)
from .metrics import postprocess_answer, relation_match, relation_metrics
from .selection import EpisodicMemory, kmeans_select, mix_with_memory, select_memory

_TORCH_EXPORTS = {"embed_texts", "select_samples"}


def __getattr__(name):
    if name in _TORCH_EXPORTS:
        from . import embeddings

        return getattr(embeddings, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ANSWER_MARKER",
    "INSTRUCTION_TEMPLATE",
    "EpisodicMemory",
    "embed_texts",
    "format_prompt",
    "generation_prompts",
    "kmeans_select",
    "mix_with_memory",
    "postprocess_answer",
    "read_json",
    "relation_match",
    "relation_metrics",
    "select_memory",
    "select_samples",
    "tokenize_causal_lm",
    "tokenize_seq2seq",
    "write_json",
]
