Integrations
============

CREvaluator works with any training loop. The :mod:`CREvaluator.integrations`
package adds helpers that build the accuracy matrix for you while a model
trains.

Install the extra you need::

    pip install "crevaluator[torch]"          # PyTorch helpers
    pip install "crevaluator[huggingface]"    # transformers.Trainer helpers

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

.. automodule:: CREvaluator.integrations.huggingface
    :members: compute_metrics_fn, trainer_accuracy, evaluate_tasks
