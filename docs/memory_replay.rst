Memory replay
=============

:mod:`CREvaluator.memory_replay` provides building blocks for
experience-replay experiments in continual relation extraction (CRE) with
generative models, both Seq2Seq (Flan-T5, BART) and decoder-only (Llama,
Mistral, GPT). Examples are dicts with a ``"prompt"`` and a target
``"relation"`` label.

After each task, a few representative training examples per relation are
stored in an :class:`~CREvaluator.memory_replay.EpisodicMemory` and replayed
while learning later tasks:

.. code-block:: python

    from CREvaluator.integrations import ContinualEvaluator
    from CREvaluator.integrations.huggingface import generate_predictions
    from CREvaluator.memory_replay import (
        EpisodicMemory, INSTRUCTION_TEMPLATE, generation_prompts, mix_with_memory,
        relation_metrics, select_samples, tokenize_causal_lm,
    )

    template = INSTRUCTION_TEMPLATE        # None for Seq2Seq models
    memory = EpisodicMemory()
    evaluator = ContinualEvaluator(len(train_sets))

    for task, examples in enumerate(train_sets):
        data = mix_with_memory(examples, memory.samples())
        train(model, tokenize_causal_lm(data, tokenizer, template=template))   # your Trainer loop

        for seen in range(task + 1):
            prompts, refs = generation_prompts(test_sets[seen], template=template)
            preds = generate_predictions(model, tokenizer, prompts, max_new_tokens=16)
            evaluator.record(task, seen, relation_metrics(preds, refs, labels=relations[seen])["accuracy"])

        memory.add(task, select_samples(model, tokenizer, examples, per_label=10,
                                        labels=relations[task], template=template))

A complete command-line script that handles both model types, optional LoRA
and 4-bit loading, and ``mixed`` or ``sequential`` (train on the task, then on
memory) replay is in
`examples/memory_replay_cre.py <https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/examples/memory_replay_cre.py>`_.

Baselines
~~~~~~~~~

The same script runs two baselines, selected with ``--method``:

* ``--method seqrun`` (SeqRun): sequential fine-tuning on one task after
  another with no memory, the usual lower bound.
* ``--method joint`` (JointTraining): at every checkpoint the pretrained model
  is reloaded and trained on the data of all tasks seen so far, the usual upper
  bound. Training cost grows with every task.

Results go to ``results/seqrun`` and ``results/joint`` unless ``--output-dir``
is given. The memory and replay options are ignored for both baselines.

Reference
---------

This memory-replay setup (k-means selection of examples per relation, with
Flan-T5 and decoder-only LLMs) comes from:

    S. Efeoglu, A. Paschke, and S. Schimmler. "Large Language Models for Continual Relation Extraction."
    *IEEE Access*, 2026. `doi:10.1109/ACCESS.2026.3682652 <https://doi.org/10.1109/ACCESS.2026.3682652>`_

See :doc:`citation` for BibTeX.

Notes
-----

* **Selection.** :func:`~CREvaluator.memory_replay.select_samples` embeds
  prompts (mean-pooled encoder states for Seq2Seq, last-layer states for
  decoder-only models, padding excluded) and runs k-means within each
  relation, keeping the example closest to each centroid. Use
  :func:`~CREvaluator.memory_replay.select_memory` with
  ``strategy="random"`` for a random-replay baseline.
* **Decoder-only training.** :func:`~CREvaluator.memory_replay.tokenize_causal_lm`
  masks the prompt tokens with ``-100`` so the loss covers only the answer
  and EOS. Pad batches with ``transformers.DataCollatorForSeq2Seq``.
* **Prompt format.** ``INSTRUCTION_TEMPLATE`` is
  ``"[INST] {prompt} [/INST] ### Answer:"``. Use the same template for
  training, memory selection, and evaluation.
* **Scoring.** :func:`~CREvaluator.memory_replay.relation_metrics` extracts
  the label after ``### Answer:`` and reports accuracy and micro
  precision/recall/F1 over the task's relation types.

API
---

.. automodule:: CREvaluator.memory_replay.selection
    :members:

.. automodule:: CREvaluator.memory_replay.embeddings
    :members:

.. automodule:: CREvaluator.memory_replay.data
    :members: format_prompt, tokenize_seq2seq, tokenize_causal_lm, generation_prompts, read_json, write_json

.. automodule:: CREvaluator.memory_replay.metrics
    :members:
