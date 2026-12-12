PyTorch and Hugging Face integration
====================================

CREvaluator works with any training loop. The :mod:`CREvaluator.integrations`
package adds helpers that build the accuracy matrix for you while a model
trains.

Install the extra you need::

    pip install "crevaluator[torch]"          # PyTorch helpers
    pip install "crevaluator[huggingface]"    # transformers.Trainer helpers

.. seealso::

    These evaluation helpers pair with the library's continual learning
    methods, which run on the same Hugging Face models:

    * :doc:`cl_regularizers`: EWC, MAS, and SI as drop-in ``Trainer`` /
      ``Seq2SeqTrainer`` replacements (Journal of Web Semantics, 2026).
    * :doc:`memory_replay`: k-means memory replay for continual relation
      extraction with Seq2Seq and decoder-only models (IEEE Access, 2026).
    * :doc:`knowledge_graph`: KG embedding models (TransE, RotatE, R-GCN,
      GAT, any PyKEEN model) evaluated with link-prediction metrics, via
      :mod:`CREvaluator.integrations.pykeen`.

Framework-agnostic tracker
--------------------------

:class:`~CREvaluator.integrations.ContinualEvaluator` records one row of the
accuracy matrix per learning checkpoint and needs no extra dependencies.

.. code-block:: python

    from CREvaluator.integrations import ContinualEvaluator

    evaluator = ContinualEvaluator(number_of_tasks=3, baseline_accuracies=baselines)
    for task_id, train_data in enumerate(tasks):
        train(model, train_data)
        evaluator.evaluate(task_id, lambda t: my_accuracy(model, test_sets[t]))

    evaluator.summary()
    evaluator.save_json("results/run.json")

.. autoclass:: CREvaluator.integrations.ContinualEvaluator
    :members:

PyTorch
-------

.. code-block:: python

    from CREvaluator.integrations import ContinualEvaluator
    from CREvaluator.integrations.pytorch import evaluate_tasks

    baselines = evaluate_tasks(model, test_loaders)  # untrained model
    evaluator = ContinualEvaluator(len(test_loaders), baseline_accuracies=baselines)

    for task_id, loader in enumerate(train_loaders):
        train(model, loader)
        evaluate_tasks(model, test_loaders, evaluator=evaluator, checkpoint=task_id, device="cuda")

Batches can be ``(inputs, labels)`` tuples or mappings with a ``labels``,
``label``, ``targets``, ``target``, or ``y`` key (set ``label_key`` to
override). Mapping inputs are passed to the model as keyword arguments. Model
outputs can be tensors, or objects or dicts exposing ``logits``. Labels equal
to ``-100`` are ignored.

.. automodule:: CREvaluator.integrations.pytorch
    :members: predict, accuracy, evaluate_tasks

Hugging Face transformers
-------------------------

.. code-block:: python

    from transformers import Trainer
    from CREvaluator.integrations import ContinualEvaluator
    from CREvaluator.integrations.huggingface import compute_metrics_fn, evaluate_tasks

    trainer = Trainer(model=model, args=args, compute_metrics=compute_metrics_fn())

    baselines = evaluate_tasks(trainer, eval_datasets)
    evaluator = ContinualEvaluator(len(eval_datasets), baseline_accuracies=baselines)

    for task_id, train_dataset in enumerate(train_datasets):
        trainer.train_dataset = train_dataset
        trainer.train()
        evaluate_tasks(trainer, eval_datasets, evaluator=evaluator, checkpoint=task_id)

Seq2Seq and decoder-only models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The same helpers work for encoder-decoder models (T5, BART, ...) and
decoder-only causal language models (GPT-2, Llama, ...). The model type is
detected automatically (override with ``task_type="seq2seq"`` or
``"causal_lm"``).

**Teacher-forced accuracy.** ``evaluate_tasks`` scores token accuracy over
labelled positions (``-100`` labels, such as prompt tokens, are skipped). For
causal LMs, predictions are shifted so position ``t`` is compared with label
``t + 1``. Pass ``level="sequence"`` to count a sequence as correct only if all
its labelled tokens are. For ``compute_metrics`` during training, pass the task
type explicitly and keep memory low with ``argmax_logits``:

.. code-block:: python

    from CREvaluator.integrations.huggingface import argmax_logits, compute_metrics_fn

    trainer = Trainer(
        model=model, args=args,
        compute_metrics=compute_metrics_fn(task_type="causal_lm"),  # or "seq2seq"
        preprocess_logits_for_metrics=argmax_logits,
    )

**Generation accuracy.** For generative tasks (for example, producing a
relation label or triple as text), score what the model actually generates.
Each task is a ``(prompts, references)`` pair:

.. code-block:: python

    from CREvaluator.integrations.huggingface import evaluate_generation_tasks

    eval_tasks = [(prompts_task1, references_task1), (prompts_task2, references_task2)]
    evaluate_generation_tasks(
        trainer.model, tokenizer, eval_tasks,
        evaluator=evaluator, checkpoint=task_id,
        max_new_tokens=16, batch_size=16,
    )

Decoder-only prompts are left-padded and the prompt is stripped from the
decoded output. The default score is normalized exact match; pass
``score_fn=lambda prediction, reference: ...`` (returning a value in ``[0, 1]``)
for custom matching.

For plain PyTorch loops with causal LMs, use
``CREvaluator.integrations.pytorch.evaluate_tasks(..., shift_labels=True)``.

.. automodule:: CREvaluator.integrations.huggingface
    :members: resolve_task_type, argmax_logits, compute_metrics_fn, trainer_accuracy, evaluate_tasks, generate_predictions, generation_accuracy, evaluate_generation_tasks, exact_match, normalize_text
