<div align="center">
    <img src="https://raw.githubusercontent.com/sefeoglu/cre-evaluation-toolkit/master/docs/assets/crevaluator-logo.svg" width="120" height="60" alt="CREvaluator: Continual learning">
    <h1>CREvaluator</h1>
    <p>Evaluation and tooling for continual learning in Python</p>
    <p><em>Intended for submission to the ACL 2027 System Demonstrations track</em></p>
    <p>
        <a href="https://pypi.org/project/crevaluator/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/crevaluator?color=426A8C"></a>
        <a href="https://pypi.org/project/crevaluator/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/crevaluator?logo=python&logoColor=white"></a>
        <a href="https://github.com/sefeoglu/cre-evaluation-toolkit/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/sefeoglu/cre-evaluation-toolkit/actions/workflows/tests.yml/badge.svg"></a>
        <a href="https://crevaluator-continual-learning-evaluation-metrics-for-python.readthedocs.io/en/latest/"><img alt="Documentation Status" src="https://readthedocs.org/projects/crevaluator-continual-learning-evaluation-metrics-for-python/badge/?version=latest"></a>
        <a href="https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-2A7A62.svg"></a>
        <img alt="Development status: alpha" src="https://img.shields.io/badge/status-alpha-C47A32.svg">
    </p>
    <p><a href="https://crevaluator-continual-learning-evaluation-metrics-for-python.readthedocs.io/en/latest/"><b>Documentation</b></a></p>
</div>

CREvaluator is a general-purpose library for **continual learning**: measuring how a model performs across a sequence of tasks, and training it so it forgets less. It does not depend on a domain or framework. Any model that can be scored on a set of tasks works, whether it classifies images, processes text, or predicts links in a knowledge graph.

| Layer | What you get | Works with |
| --- | --- | --- |
| **Core metrics** | Average accuracy, backward and forward transfer, forgetting, AUC, plus precision, recall, RMSE and more, from one accuracy matrix | Any model or framework; needs only NumPy, scikit-learn, Matplotlib |
| **Training integrations** | `ContinualEvaluator` tracker, PyTorch and Hugging Face helpers, plots | PyTorch, `transformers.Trainer` (classifiers, Seq2Seq, decoder-only LMs) |
| **Continual learning methods** | EWC, MAS, SI regularizers as drop-in `Trainer` replacements; k-means memory replay | Hugging Face models; replay is built for relation extraction |
| **Knowledge graph and reliability** | Link-prediction metrics (MR, MRR, Hits@k), KG embedding and GNN models, SHACL validation, calibration | Optional modules for graph and LLM-output evaluation |

Start with the core metrics and add the rest only when you need it. The memory-replay and regularization components implement methods from our papers in [IEEE Access](https://doi.org/10.1109/ACCESS.2026.3682652) (memory replay) and the [Journal of Web Semantics](https://doi.org/10.1016/j.websem.2026.100892) (EWC/MAS/SI regularizers); see [Related publications](#related-publications).

📖 **Full documentation:** <https://crevaluator-continual-learning-evaluation-metrics-for-python.readthedocs.io/en/latest/>

## Contents

- [Installation](#installation)
- [Quickstart](#quickstart)
- [Visualization](#visualization)
- [PyTorch and Hugging Face integration](#pytorch-and-hugging-face-integration)
- [Continual learning regularizers](#continual-learning-regularizers)
- [Memory replay](#memory-replay)
- [Data sampler](#data-sampler)
- [CRE benchmark](#cre-benchmark)
- [Knowledge graph evaluation](#knowledge-graph-evaluation)
- [Semantic reliability](#semantic-reliability)
- [Tutorials](#tutorials)
- [Metric conventions](#metric-conventions)
- [Development](#development)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [License](#license)

## Installation

Requires Python 3.10 or newer. The core install needs only NumPy, scikit-learn, and Matplotlib:

```bash
pip install crevaluator
```

The package is published on [PyPI](https://pypi.org/project/CREvaluator/). The wheel includes the vendored benchmark code (see [CRE benchmark](#cre-benchmark)), but not its datasets or each method's own requirements.

Heavier features are optional extras, so you install only what you use:

| Command | Adds | Use it for |
| --- | --- | --- |
| `pip install "crevaluator[torch]"` | PyTorch | `integrations.pytorch`, pure-PyTorch KG models (TransE, RotatE, GCN, GAT, ...) |
| `pip install "crevaluator[huggingface]"` | PyTorch, `transformers`, `accelerate` | `Trainer` integration, EWC/MAS/SI regularizers, memory replay |
| `pip install "crevaluator[kge]"` | PyTorch, PyKEEN | Any PyKEEN KG embedding model with CREvaluator metrics |
| `pip install "crevaluator[semantic]"` | `rdflib`, `pyshacl` | SHACL validation in semantic reliability |
| `pip install "crevaluator[notebooks]"` | Jupyter and the Hugging Face stack | Running the [tutorials](#tutorials) |

Install several at once with `pip install "crevaluator[huggingface,semantic,kge]"`. To get the latest development version from GitHub:

```bash
pip install "git+https://github.com/sefeoglu/cre-evaluation-toolkit.git"
```

## Quickstart

Everything below runs as written after `pip install crevaluator`.

**1. Compute metrics from an accuracy matrix.** Each row is an evaluation checkpoint after learning a task; each column is an evaluation task. Scores are fractions from 0 to 1.

```python
from CREvaluator.metrics import ContinualLearningMetrics

accuracies = [
    [0.80, 0.35, 0.25],  # after task 1; future-task scores support FWT
    [0.68, 0.75, 0.40],  # after task 2
    [0.61, 0.70, 0.82],  # after task 3
]
baselines = [0.10, 0.20, 0.30]   # untrained-model score per task, needed for FWT

report = ContinualLearningMetrics(accuracies, baseline_accuracies=baselines).summary()
print(report["average_accuracy"])    # 0.71
print(report["backward_transfer"])   # -0.12  (negative = forgetting)
print(report["forward_transfer"])    # 0.125
```

The summary also has `average_accuracy_curve`, `area_under_curve`, `learning_accuracy`, and `average_forgetting`. A one-task sequence has no transfer, forgetting, or multi-checkpoint AUC; those values are `None`. Definitions are in [Metric conventions](#metric-conventions).

**2. Fill the matrix while you train.** `ContinualEvaluator` records one checkpoint at a time and saves to JSON, with any framework:

```python
from CREvaluator.integrations import ContinualEvaluator

evaluator = ContinualEvaluator(number_of_tasks=3, baseline_accuracies=baselines)
for checkpoint in range(3):
    # ... train on task `checkpoint`, then score the model on every task ...
    evaluator.record_checkpoint(checkpoint, accuracies[checkpoint])

print(evaluator.summary()["average_accuracy"])
evaluator.save_json("results/run.json")              # ContinualEvaluator.load_json(...) restores it
```

Ready-made loops for PyTorch and Hugging Face are in [PyTorch and Hugging Face integration](#pytorch-and-hugging-face-integration).

Standalone metrics remain available from their modules:

```python
from CREvaluator.metrics.precision import precision
from CREvaluator.metrics.recall import recall

y_true, y_pred = ["a", "b", "a", "c"], ["a", "b", "c", "c"]
macro_precision = precision(y_true, y_pred)
macro_recall = recall(y_true, y_pred)
```

Knowledge-graph link-prediction metrics (MR, MRR, Hits@1/3/10, raw and filtered, for head, tail, and relation prediction) are in `CREvaluator.metrics.link_prediction`:

```python
from CREvaluator.metrics.link_prediction import evaluate_link_prediction

report = evaluate_link_prediction(
    test_triples, score_fn=model_score, entities=entities, relations=relations,
    known_triples=train + valid + test, targets=("head", "tail", "relation"),
)
print(report["tail"]["filtered_mrr"], report["entity"]["filtered_hits@10"])
```

For generative models that return ranked answer lists, use `evaluate_ranked_predictions`.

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

## Continual learning regularizers

`CREvaluator.cl_regularizers` provides **EWC**, **MAS**, and **SI**, usable for any task a Hugging Face model handles (classification, Seq2Seq, language modeling), as drop-in replacements for Hugging Face `Trainer` (classifiers, decoder-only LMs) and `Seq2SeqTrainer` (encoder-decoder models). Train on a task, then call `consolidate()` before the next one:

```python
from CREvaluator.cl_regularizers import EWCTrainer   # or MASTrainer, SITrainer, EWCSeq2SeqTrainer, ...

trainer = EWCTrainer(model=model, args=args, ewc_lambda=0.4)
for task_id, train_set in enumerate(train_sets):
    trainer.train_dataset = train_set
    trainer.train()
    trainer.consolidate()
```

Only trainable parameters are regularized, so PEFT/LoRA models work too. These regularizers were used in the [Journal of Web Semantics paper](https://doi.org/10.1016/j.websem.2026.100892) (see [Related publications](#related-publications)). `EWCMixin`, `MASMixin`, and `SIMixin` add the same behaviour to your own `Trainer` subclasses.

## Memory replay

This is a task-specific method for **continual relation extraction**; the rest of the library does not require it. `CREvaluator.memory_replay` provides experience replay for continual relation extraction with Seq2Seq (Flan-T5) and decoder-only (Llama, Mistral) models. It includes k-means selection of representative examples per relation, an episodic memory, completion-only tokenization for decoder-only models, and relation-label metrics:

```python
from CREvaluator.memory_replay import EpisodicMemory, mix_with_memory, select_samples

memory = EpisodicMemory()
for task, examples in enumerate(train_sets):
    train(model, mix_with_memory(examples, memory.samples()))
    memory.add(task, select_samples(model, tokenizer, examples, per_label=10, labels=relations[task]))
```

[`examples/memory_replay_cre.py`](https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/examples/memory_replay_cre.py) is a complete script (LoRA, 4-bit, mixed or sequential replay) that writes predictions, per-task metrics, and the CREvaluator accuracy matrix for each run. The same script runs two baselines for comparison: `--method seqrun` (SeqRun: sequential fine-tuning without memory, the usual lower bound) and `--method joint` (JointTraining: retrain the pretrained model on all tasks seen so far, the usual upper bound). This memory-replay setup comes from the [IEEE Access paper](https://doi.org/10.1109/ACCESS.2026.3682652) (see [Related publications](#related-publications)).

## Data sampler

`CREvaluator.samplers` splits a relation extraction dataset into tasks of new relations (adapted from the [RP-CRE sampler](https://github.com/fd2014cl/RP-CRE/blob/master/sampler.py)):

```python
from CREvaluator.samplers.cre_full_sampler import data_sampler

sampler = data_sampler()  # settings from cre_full_config.ini
for train, valid, test, current, history_test, seen in sampler:
    ...
```

See [docs/samplers.rst](https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/docs/samplers.rst) for the settings, data format, and train/test split.

For few-shot continual relation extraction, `erda_sampler` provides the tasks of the ERDA baseline. It is adapted from the [CFRL sampler](https://github.com/qcwthu/Continual_Fewshot_Relation_Learning) (Qin and Joty, ACL 2022):

```python
from CREvaluator.samplers.erda_sampler import data_sampler

sampler = data_sampler()  # settings from erda_config.ini
for train, valid, test_per_task, all_test, seen, current in sampler:
    ...
```

`sckd_sampler` provides the tasks of the SCKD baseline ([Wang et al., Findings of ACL 2023](https://github.com/nju-websoft/SCKD)) with BERT tokens and marked entities. It needs `transformers` (`pip install "crevaluator[huggingface]"`):

```python
from CREvaluator.samplers.sckd_sampler import data_sampler

sampler = data_sampler()  # settings from sckd_config.ini
for train, valid, test, current, history_test, seen in sampler:
    ...
```

## CRE benchmark

`CREvaluator.benchmark` lists the prior continual relation extraction methods used in the benchmark (RP-CRE, CRL, ACA, KIP-Framework, CEAR, CREST, DP-CRE) with their repositories and random-seed configuration (2021), and lets you run the original implementations from Python:

```python
from CREvaluator.benchmark import get_tool, list_methods, to_latex

list_methods()                                   # repositories and seeds
get_tool("RPCRE").run(data_dir="/path/to/data")  # name matching ignores case and hyphens
get_tool("DP-CRE").run(["--task_name", "FewRel"], seed=2021, data_dir="/path/to/data")
print(to_latex())                                # the table as LaTeX
```

The code of RP-CRE, CRL, ACA, KIP-Framework, and DP-CRE is vendored under `CREvaluator/benchmark/_vendor/` (code only; datasets, BERT weights, and checkpoints are not included, so pass your own `data_dir` and install each method's own `requirements.txt`). Each run happens in a scratch copy of the method's folder, with `data_dir` linked in as `data/` and `datasets/`.

| Method | Source | Seed |
| --- | --- | --- |
| RP-CRE, KIP-Framework | vendored | 2021, read from the config file (`seed=` is not accepted) |
| CRL, ACA, DP-CRE | vendored | 2021 by default, `seed=` maps to `--seed` |
| CEAR | fetched on first use (GPL-3.0, pinned commit, cached in `~/.cache/crevaluator/benchmark`, override with `CREVALUATOR_CACHE`) | its `main.py` defaults to **2022**; pass `seed=2021` to match the table |
| CREST | none, no public repository | follows Cui et al. (2021) |

ACA runs `main/rp_cre.py` (the EMAR variant is `main/emar.py`). The vendored code is the authors' code, not covered by this package's MIT license, and the upstream repositories had no license file when it was vendored; see [`_vendor/NOTICE.md`](https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/CREvaluator/benchmark/_vendor/NOTICE.md) and confirm redistribution terms before a release. The methods write results in their own formats, so they are not yet converted into a `ContinualLearningMetrics` accuracy matrix automatically.

## Knowledge graph evaluation

An optional module for knowledge-graph completion; the metrics need only NumPy. `CREvaluator.knowledge_graph` covers link prediction (MR, MRR, Hits@1/3/10, raw and filtered, for head, tail, and relation prediction) and entity learning, i.e. results split by seen, emerging, and unseen entities:

```python
from CREvaluator.knowledge_graph import entity_learning_metrics, evaluate_link_prediction

report = evaluate_link_prediction(
    test_triples, score_fn=model_score, entities=entities, relations=relations,
    known_triples=train + valid + test, targets=("head", "tail", "relation"), return_ranks=True,
)
split = entity_learning_metrics(test_triples, report["tail"]["filtered_ranks"], seen_entities=train_entities)
print(report["entity"]["filtered_mrr"], split["unseen"]["mrr"])
```

### KG embedding models

Train a model and rank with the same metrics. `PyKEENLinkPredictor` wraps any [PyKEEN](https://github.com/pykeen/pykeen) model by name (TransE, TransH, DistMult, ComplEx, RotatE, HolE, TuckER, ConvE, QuatE, R-GCN, CompGCN, ...; see `available_models()`) and keeps training across tasks for continual learning:

```python
from CREvaluator.integrations import ContinualEvaluator
from CREvaluator.integrations.pykeen import PyKEENLinkPredictor, build_vocabulary, evaluate_tasks  # pip install "crevaluator[kge]"

entity_to_id, relation_to_id = build_vocabulary(*train_tasks, *test_tasks)   # one id space for all tasks
predictor = PyKEENLinkPredictor("RotatE", train_tasks[0], entity_to_id=entity_to_id, relation_to_id=relation_to_id,
                                model_kwargs={"embedding_dim": 64}, random_seed=0)
evaluator = ContinualEvaluator(number_of_tasks=len(train_tasks))
for task, triples in enumerate(train_tasks):
    predictor.fit(triples, epochs=50)
    evaluate_tasks(predictor, test_tasks, evaluator=evaluator, checkpoint=task, known_triples=all_triples)
print(evaluator.summary())          # average accuracy, BWT, forgetting on filtered MRR
```

Without PyKEEN, `CREvaluator.knowledge_graph.models` offers pure-PyTorch `TransE`, `DistMult`, `ComplEx`, `RotatE` and the graph neural networks `GCN`, `RGCN`, and `GAT` (`pip install "crevaluator[torch]"`):

```python
from CREvaluator.knowledge_graph.models import GAT, TripleIndex, evaluate_kg_model, train_link_predictor

index = TripleIndex.from_triples(train, test)
train_ids = index.encode(train)
gat = index.create_model(GAT, 64, decoder="distmult", heads=4)
gat.set_graph(train_ids)
train_link_predictor(gat, train_ids, epochs=200, lr=0.02, seed=0)
report = evaluate_kg_model(gat, index, test, known_triples=train + test, targets=("head", "tail"))
```

## Semantic reliability

An optional module for structured model outputs such as extracted triples or LLM answers. `CREvaluator.semantic_reliability` checks whether predictions can be trusted beyond accuracy:

```python
from CREvaluator.semantic_reliability import (
    expected_calibration_error, hallucination_report, self_consistency, validate_triples,
)

shacl = validate_triples(predicted_triples, "shapes.ttl", entity_types=types)   # pip install "crevaluator[semantic]"
cats = hallucination_report(predictions, references, schema=relations,
                            canonical={"founder": "founded by"}, inverse={"parent of": "child of"})
print(shacl.violation_rate, cats["resolved_accuracy"], cats["hallucination_rate"])
print(expected_calibration_error(confidences, correct), self_consistency(sampled_answers))
```

It includes SHACL validation, schema categories (correct, canonical synonym, inverse, in-schema error, out-of-schema hallucination), consistency (agreement, self-consistency, checkpoint stability, functional and inverse constraints), and uncertainty (ECE, Brier score, entropy, mutual information). `plot_ranking_metrics`, `plot_reliability_diagram`, and `plot_prediction_categories` in `CREvaluator.viz` visualize the results.

## Tutorials

Jupyter notebooks in [`notebooks/`](https://github.com/sefeoglu/cre-evaluation-toolkit/tree/master/notebooks) run on CPU. Notebooks 01 to 04 need no downloads; notebook 05 needs the DRKG data from a separate repository:

| Notebook | Topic |
| --- | --- |
| [01_getting_started](https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/notebooks/01_getting_started.ipynb) | Accuracy matrix, metrics, plots, `ContinualEvaluator` |
| [02_pytorch_continual_learning](https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/notebooks/02_pytorch_continual_learning.ipynb) | Fine-tuning vs. experience replay in PyTorch |
| [03_huggingface_trainer](https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/notebooks/03_huggingface_trainer.ipynb) | Evaluating a `transformers.Trainer` across tasks |
| [04_kg_embeddings_link_prediction](https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/notebooks/04_kg_embeddings_link_prediction.ipynb) | KG embeddings (TransE, RotatE, ...), GCN/R-GCN/GAT link prediction, PyKEEN (`kge` extra) |
| [05_rdf2vec_memory_replay_drift](https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/notebooks/05_rdf2vec_memory_replay_drift.ipynb) | Task-incremental RDF2Vec on DRKG (typed tasks T1 to T5 from [evolving-kg-biomedical](https://github.com/sefeoglu/evolving-kg-biomedical)): fine-tuning vs. walk replay vs. embedding replay, with drift measures |

```bash
pip install -e ".[notebooks]"
jupyter notebook notebooks/
```

## Metric conventions

| Metric | Definition |
| --- | --- |
| Average accuracy | Mean accuracy on tasks learned at each checkpoint; the final value is the final average accuracy. |
| Learning accuracy | Mean diagonal score, measured immediately after each task is learned. |
| Learning curve area (LCA) | Mean over mini-batches `b = 0..beta` of `Z_b`, the mean accuracy on each task after its `b`-th mini-batch (Chaudhry et al., 2019); higher means faster learning. `CREvaluator.metrics.learning_curve_area`. |
| Backward transfer (BWT) | Mean final accuracy minus accuracy immediately after learning, over all earlier tasks. |
| Forward transfer (FWT) | Mean pre-learning accuracy minus task baseline for each later task. |
| Forgetting | Best prior post-learning accuracy minus final accuracy, reported per task and averaged. |
| AUC | Trapezoidal area under the average-accuracy trajectory; normalized by default in the aggregate API. |
| Additional metrics | Precision, recall, whole/seen/unseen-class accuracy, average error, RMSE, reward, and elapsed time. |
| Mean Rank (MR) | Average rank of the correct entity among all candidates (lower is better). |
| Mean Reciprocal Rank (MRR) | Average of `1 / rank` (higher is better). |
| Hits@1 / @3 / @10 | Share of correct answers ranked first, or within the top three or ten predictions. |
| Filtered MRR (and filtered MR, Hits@k) | Ranking after removing other known true triples from the candidates. |
| Head / tail / relation prediction | Predicting the subject, object, or predicate of a triple. |

For FWT, provide pre-learning scores in the matrix cells for future tasks and pass the corresponding baseline scores as `baseline_accuracies`. Use `None` only for matrix cells that were not evaluated.

## Development

```bash
git clone https://github.com/sefeoglu/cre-evaluation-toolkit.git
cd cre-evaluation-toolkit
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test,huggingface,semantic,kge]"
python -m pytest tests
```

Tests for an optional dependency are skipped when its extra is not installed, so `pip install -e ".[test]"` runs the core suite. CI runs it on Python 3.10 to 3.14, plus a job with PyTorch, `transformers`, SHACL, and PyKEEN.

| Path | Contents |
| --- | --- |
| `CREvaluator/metrics/` | Accuracy-matrix metrics, standalone metrics, link-prediction metrics |
| `CREvaluator/integrations/` | `ContinualEvaluator`, PyTorch, Hugging Face, and PyKEEN helpers |
| `CREvaluator/cl_regularizers/` | EWC, MAS, SI trainers |
| `CREvaluator/memory_replay/` | Sample selection, episodic memory, replay data and metrics |
| `CREvaluator/benchmark/` | Prior CRE methods: registry, vendored code, runners |
| `CREvaluator/knowledge_graph/` | Entity learning and KG embedding/GNN models |
| `CREvaluator/semantic_reliability/` | SHACL, schema categories, consistency, calibration |
| `CREvaluator/viz/` | Matplotlib plots |
| `tests/`, `docs/`, `notebooks/`, `examples/` | Tests, Sphinx docs, tutorials, runnable scripts |

Guidelines for changes:

- Add tests in `tests/` next to the feature, and skip them with `unittest.skipUnless` when they need an optional package.
- Keep optional dependencies out of the core import path: import them inside the submodule that needs them and raise an `ImportError` that names the extra to install.
- Update the matching page in `docs/` and check it builds without warnings:

```bash
pip install -e ".[docs]"
python -m sphinx -W -b html docs docs/_build/html
```

**Releasing.** Bump `__version__` in `CREvaluator/__init__.py` and the version in `CITATION.cff`, `docs/citation.rst`, and the BibTeX entry below; commit; tag that commit `vX.Y.Z`; then publish a GitHub release. The PyPI workflow refuses to publish if the tag does not match `__version__`.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `ImportError` mentioning `crevaluator[...]` | Install the named extra, e.g. `pip install "crevaluator[kge]"`. |
| `forward_transfer` is `None` | Pass `baseline_accuracies` (one score per task) and fill the future-task cells of the matrix. |
| Matrix rejected | It must be square: one row per checkpoint, one column per task. Use `None` only for cells you did not evaluate. |
| Accuracy above 1 | Scores are fractions in [0, 1], not percentages. |
| Mean rank in a `ContinualEvaluator` | Record MRR or Hits@k instead; mean rank is not bounded by 1. |
| PyKEEN continual training | Build one `build_vocabulary(...)` over all tasks (train and test) so every task shares an id space. |

## Citation

If you use CREvaluator in research, cite the software and include the version used. The software itself has no DOI yet.

```bibtex
@software{efeoglu2026crevaluator,
    author  = {Efeoglu, Sefika},
    title   = {CREvaluator: Continual Learning Evaluation Metrics},
    year    = {2026},
    version = {0.4.0},
    url     = {https://github.com/sefeoglu/cre-evaluation-toolkit}
}
```

### Related publications

The continual learning methods in this library come from the following papers. Please also cite them if you use these components:

- **Memory replay** (`CREvaluator.memory_replay`, `examples/memory_replay_cre.py`): S. Efeoglu, A. Paschke, and S. Schimmler. "Large Language Models for Continual Relation Extraction." *IEEE Access*, 2026. [doi:10.1109/ACCESS.2026.3682652](https://doi.org/10.1109/ACCESS.2026.3682652)
- **Regularizers** (`CREvaluator.cl_regularizers`: EWC, MAS, SI): S. Efeoglu and A. Paschke. "SHACL-Based Symbolic Memory for Continual Relation Extraction and Hallucination Resolution." *Journal of Web Semantics*, 2026. [doi:10.1016/j.websem.2026.100892](https://doi.org/10.1016/j.websem.2026.100892)

```bibtex
@article{efeoglu2026llmcre,
    author  = {Efeoglu, Sefika and Paschke, Adrian and Schimmler, Sonja},
    title   = {Large Language Models for Continual Relation Extraction},
    journal = {IEEE Access},
    year    = {2026},
    doi     = {10.1109/ACCESS.2026.3682652}
}

@article{efeoglu2026shacl,
    author  = {Efeoglu, Sefika and Paschke, Adrian},
    title   = {{SHACL}-Based Symbolic Memory for Continual Relation Extraction and Hallucination Resolution},
    journal = {Journal of Web Semantics},
    year    = {2026},
    pages   = {100892},
    doi     = {10.1016/j.websem.2026.100892}
}
```

## License

CREvaluator is distributed under the [MIT License](https://github.com/sefeoglu/cre-evaluation-toolkit/blob/master/LICENSE). Copyright (c) 2025-2026 Sefika Efeoglu. See the license file for the complete terms.

