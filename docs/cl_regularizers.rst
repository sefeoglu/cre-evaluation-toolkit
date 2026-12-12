Continual learning regularizers
===============================

:mod:`CREvaluator.cl_regularizers` provides three regularization-based
continual learning methods as drop-in replacements for Hugging Face
``Trainer`` and ``Seq2SeqTrainer``. They work with sequence classifiers,
encoder-decoder (Seq2Seq) models such as T5 or BART, and decoder-only causal
language models such as GPT-2 or Llama, including PEFT/LoRA models (only
trainable parameters are regularized).

Install with::

    pip install "crevaluator[huggingface]"

.. list-table::
    :header-rows: 1
    :widths: 22 28 50

    * - Method
      - Trainers
      - Importance of each parameter
    * - EWC (Kirkpatrick et al., 2017)
      - ``EWCTrainer``, ``EWCSeq2SeqTrainer``
      - Diagonal empirical Fisher: mean squared gradient of the loss.
    * - MAS (Aljundi et al., 2018)
      - ``MASTrainer``, ``MASSeq2SeqTrainer``
      - Mean absolute gradient of the squared L2 norm of the outputs; needs
        no labels. Padding positions are ignored.
    * - SI (Zenke et al., 2017)
      - ``SITrainer``, ``SISeq2SeqTrainer``
      - Online path integral of gradient times parameter update, collected
        during training.

All of them add ``lambda * sum_i importance_i * (theta_i - theta*_i) ** 2`` to
the training loss, where ``theta*`` are the weights after the previous task.
The penalty is applied only in training mode, so evaluation losses stay
comparable, and it is counted once per optimizer step under gradient
accumulation.

Reference
---------

These regularizers were used for continual relation extraction in:

    S. Efeoglu and A. Paschke. "SHACL-Based Symbolic Memory for Continual Relation Extraction and
    Hallucination Resolution." *Journal of Web Semantics*, 2026.
    `doi:10.1016/j.websem.2026.100892 <https://doi.org/10.1016/j.websem.2026.100892>`_

See :doc:`citation` for BibTeX.

Workflow
--------

Every trainer follows the same loop: ``train()`` on a task, then
``consolidate()`` before the next one.

.. code-block:: python

    from CREvaluator.cl_regularizers import EWCTrainer
    from CREvaluator.integrations import ContinualEvaluator
    from CREvaluator.integrations.huggingface import evaluate_generation_tasks

    trainer = EWCTrainer(model=model, args=args, ewc_lambda=0.4)
    evaluator = ContinualEvaluator(len(train_sets))

    for task_id, train_set in enumerate(train_sets):
        trainer.train_dataset = train_set
        trainer.train()
        trainer.consolidate()              # Fisher on this task + new anchor
        evaluate_generation_tasks(trainer.model, tokenizer, eval_tasks,
                                  evaluator=evaluator, checkpoint=task_id)

For decoder-only models use ``EWCTrainer`` / ``MASTrainer`` / ``SITrainer``.
For Seq2Seq models that need ``predict_with_generate`` use the
``*Seq2SeqTrainer`` variants with ``Seq2SeqTrainingArguments``.

``consolidate()`` for EWC and MAS estimates importance on the current train
dataloader by default; pass ``dataloader=...`` and ``max_batches=...`` to use a
subset. Importance is summed over tasks; set ``fisher_decay`` /
``importance_decay`` below 1 for an online variant. To combine a regularizer
with your own ``Trainer`` subclass, use the mixins::

    class MyTrainer(EWCMixin, MyCustomTrainer):
        pass

Lower-level functions such as :func:`~CREvaluator.cl_regularizers.compute_fisher`,
:func:`~CREvaluator.cl_regularizers.compute_mas_importance`, and
:func:`~CREvaluator.cl_regularizers.snapshot_params` are available for custom
training loops. Their results can be passed to the trainers as ``fisher=`` /
``importance=`` and ``old_params=``.

.. note::

    ``Trainer`` reuses its optimizer (including Adam moment estimates) across
    ``train()`` calls. Set ``trainer.optimizer = None`` and
    ``trainer.lr_scheduler = None`` between tasks if you want a fresh optimizer
    per task.

API
---

.. automodule:: CREvaluator.cl_regularizers.ewc
    :members: compute_fisher, EWCMixin, EWCTrainer, EWCSeq2SeqTrainer

.. automodule:: CREvaluator.cl_regularizers.mas
    :members: compute_mas_importance, MASMixin, MASTrainer, MASSeq2SeqTrainer

.. automodule:: CREvaluator.cl_regularizers.si
    :members: SIMixin, SITrainer, SISeq2SeqTrainer

.. autofunction:: CREvaluator.cl_regularizers.snapshot_params
.. autofunction:: CREvaluator.cl_regularizers.accumulate_importance
