<div align="center">
    <img src="https://raw.githubusercontent.com/sefeoglu/cre-evaluation-toolkit/master/docs/assets/crevaluator-logo.svg" width="120" height="60" alt="CREvaluator: Continual learning">
    <h1>CREvaluator</h1>
    <p>Continual learning evaluation metrics for Python</p>
    <p>
        <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-%3E%3D3.10-3776AB?logo=python&logoColor=white"></a>
        <a href="https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-2A7A62.svg"></a>
        <img alt="Version 0.1.1" src="https://img.shields.io/badge/version-0.1.1-426A8C.svg">
        <img alt="Development status: alpha" src="https://img.shields.io/badge/status-alpha-C47A32.svg">
        <a href="https://crevaluator-continual-learning-evaluation-metrics-for-python.readthedocs.io/en/latest/"><img alt="Documentation Status" src="https://readthedocs.org/projects/crevaluator-continual-learning-evaluation-metrics-for-python/badge/?version=latest"></a>
    </p>
    <p><a href="https://crevaluator-continual-learning-evaluation-metrics-for-python.readthedocs.io/en/latest/"><b>Documentation</b></a></p>
</div>

CREvaluator is a lightweight library for measuring performance across sequential learning tasks. It provides a unified API for accuracy trajectories, transfer, forgetting, and additional classification and regression metrics.

📖 **Full documentation:** <https://crevaluator-continual-learning-evaluation-metrics-for-python.readthedocs.io/en/latest/>

## Contents

- [Installation](#installation)
- [Quickstart](#quickstart)
- [Visualization](#visualization)
- [PyTorch and Hugging Face integration](#pytorch-and-hugging-face-integration)
- [Continual-learning regularizers](#continual-learning-regularizers)
- [Tutorials](#tutorials)
- [Metric conventions](#metric-conventions)
- [Citation](#citation)
- [License](#license)

## Installation

Requires Python 3.10 or newer.

```bash
pip install crevaluator
```

To get the latest development version straight from GitHub:

```bash
pip install "git+https://github.com/sefeoglu/cre-evaluation-toolkit.git"
```

## Quickstart

Pass a square matrix to `ContinualLearningMetrics`. Each row is an evaluation checkpoint after learning a task; each column is an evaluation task. Scores are fractions from 0 to 1.

```python
from CREvaluator.metrics import ContinualLearningMetrics

accuracies = [
        [0.80, 0.35, 0.25],  # after task 1; future-task scores support FWT
        [0.68, 0.75, 0.40],  # after task 2
        [0.61, 0.70, 0.82],  # after task 3
]
baselines = [0.10, 0.20, 0.30]

metrics = ContinualLearningMetrics(
        accuracies,
        baseline_accuracies=baselines,
)
report = metrics.summary()
print(report["average_accuracy"])
print(report["backward_transfer"])
print(report["forward_transfer"])
```

The summary includes final and per-checkpoint average accuracy, normalized AUC, learning accuracy, backward transfer, average forgetting, and forward transfer. Forward transfer requires one baseline accuracy per task. A one-task sequence has no transfer, forgetting, or multi-checkpoint AUC; those summary values are `None`.

Standalone metrics remain available from their modules:

```python
from CREvaluator.metrics.precision import precision
from CREvaluator.metrics.recall import recall

macro_precision = precision(y_true, y_pred)
macro_recall = recall(y_true, y_pred)
```

The original JSON-backed BWT workflow is also supported:

```python
from CREvaluator.metrics import backward_transfer

bwt = backward_transfer.bwt("results", "data", number_of_tasks=10)
```

## Visualization

The optional plotting helpers visualize accuracy matrices, learning curves, and aggregate summaries:

```python
import matplotlib.pyplot as plt

from CREvaluator.viz import (
    plot_accuracy_matrix,
    plot_average_accuracy_curve,
    plot_summary,
    save_figure,
)

fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
plot_accuracy_matrix(accuracies, ax=left)
plot_average_accuracy_curve(metrics, ax=right)
plt.tight_layout()
save_figure(right, "results/average_accuracy.png", dpi=200)

plot_summary(report)
plt.show()
```

Matplotlib is included in the package requirements. Passing an existing Matplotlib `Axes` object lets you compose plots into custom layouts.

## PyTorch and Hugging Face integration

`ContinualEvaluator` fills the accuracy matrix while you train, one checkpoint at a time. Framework helpers are optional extras:

```bash
pip install "crevaluator[torch]"        # PyTorch
pip install "crevaluator[huggingface]"  # transformers.Trainer
```

**PyTorch**: score a model on every task's `DataLoader` after each training stage:

```python
from CREvaluator.integrations import ContinualEvaluator
from CREvaluator.integrations.pytorch import evaluate_tasks

baselines = evaluate_tasks(model, test_loaders)          # untrained model, for FWT
evaluator = ContinualEvaluator(len(test_loaders), baseline_accuracies=baselines)

for task_id, train_loader in enumerate(train_loaders):
    train(model, train_loader)
    evaluate_tasks(model, test_loaders, evaluator=evaluator, checkpoint=task_id)

print(evaluator.summary())
evaluator.save_json("results/run.json")
```

Batches may be `(inputs, labels)` tuples or dicts with a `labels` key; model outputs may be tensors or objects exposing `.logits`.

**Hugging Face**: use a `transformers.Trainer` directly:

```python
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
```

**Seq2Seq and decoder-only models**: the same `evaluate_tasks` gives teacher-forced token accuracy for T5/BART-style and GPT/Llama-style models (causal-LM labels are shifted automatically). To score generated text instead, use `evaluate_generation_tasks` with `(prompts, references)` per task:

```python
from CREvaluator.integrations.huggingface import evaluate_generation_tasks

evaluate_generation_tasks(
    trainer.model, tokenizer,
    [(prompts_task1, refs_task1), (prompts_task2, refs_task2)],
    evaluator=evaluator, checkpoint=task_id, max_new_tokens=16,
)
```

## Continual-learning regularizers

`CREvaluator.cl_regularizers` provides **EWC**, **MAS**, and **SI** as drop-in replacements for Hugging Face `Trainer` (classifiers, decoder-only LMs) and `Seq2SeqTrainer` (encoder-decoder models). Train on a task, then call `consolidate()` before the next one:

```python
from CREvaluator.cl_regularizers import EWCTrainer   # or MASTrainer, SITrainer, EWCSeq2SeqTrainer, ...

trainer = EWCTrainer(model=model, args=args, ewc_lambda=0.4)
for task_id, train_set in enumerate(train_sets):
    trainer.train_dataset = train_set
    trainer.train()
    trainer.consolidate()
```

Only trainable parameters are regularized, so PEFT/LoRA models work too. `EWCMixin`, `MASMixin`, and `SIMixin` add the same behaviour to your own `Trainer` subclasses.

## Tutorials

Jupyter notebooks in [`notebooks/`](notebooks/) run on CPU with no downloads:

| Notebook | Topic |
| --- | --- |
| [01_getting_started](notebooks/01_getting_started.ipynb) | Accuracy matrix, metrics, plots, `ContinualEvaluator` |
| [02_pytorch_continual_learning](notebooks/02_pytorch_continual_learning.ipynb) | Fine-tuning vs. experience replay in PyTorch |
| [03_huggingface_trainer](notebooks/03_huggingface_trainer.ipynb) | Evaluating a `transformers.Trainer` across tasks |

```bash
pip install -e ".[notebooks]"
jupyter notebook notebooks/
```

## Metric conventions

| Metric | Definition |
| --- | --- |
| Average accuracy | Mean accuracy on tasks learned at each checkpoint; the final value is the final average accuracy. |
| Learning accuracy | Mean diagonal score, measured immediately after each task is learned. |
| Backward transfer (BWT) | Mean final accuracy minus accuracy immediately after learning, over all earlier tasks. |
| Forward transfer (FWT) | Mean pre-learning accuracy minus task baseline for each later task. |
| Forgetting | Best prior post-learning accuracy minus final accuracy, reported per task and averaged. |
| AUC | Trapezoidal area under the average-accuracy trajectory; normalized by default in the aggregate API. |
| Additional metrics | Precision, recall, whole/seen/unseen-class accuracy, average error, RMSE, reward, and elapsed time. |

For FWT, provide pre-learning scores in the matrix cells for future tasks and pass the corresponding baseline scores as `baseline_accuracies`. Use `None` only for matrix cells that were not evaluated.

## Citation

If you use CREvaluator in research, cite the software and include the version used. No DOI or separate publication is currently assigned.

```bibtex
@software{efeoglu2025crevaluator,
    author  = {Efeoglu, Sefika},
    title   = {CREvaluator: Continual Learning Evaluation Metrics},
    year    = {2025},
    version = {0.1.1},
    url     = {https://github.com/sefeoglu/cre-evaluation-toolkit}
}
```

## License

CREvaluator is distributed under the [MIT License](https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/LICENSE). Copyright (c) 2025 Sefika Efeoglu. See the license file for the complete terms.

