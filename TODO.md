# Testing TODO

Tests live in [`tests/`](tests). A checked box means a test file references the
module, not that every function or edge case in it is covered.

## Missing tests

### Samplers (`CREvaluator.samplers`)

Use small temporary data files and a stub or tiny tokenizer, so the tests need
no downloads.

- [ ] `cre_full_sampler`: relations per task, train/valid/test split for FewRel
  and other datasets, same seed gives the same tasks, one-time iteration
- [ ] `erda_sampler`: base task comes first, candidates restricted to seen
  relations, iterating again restarts at the first task
- [ ] `sckd_sampler`: entity markers, padding and truncation, `get_id2sent()`
  order, `data_sampler(seed=s)` and `set_seed(s)` task orders

### Baselines (`CREvaluator.cl_regularizers.baselines`)

- [ ] `SeqRunTrainer` and `SeqRunSeq2SeqTrainer`: `consolidate()` keeps nothing
- [ ] `JointTrainer` and `JointSeq2SeqTrainer`: trains on all seen tasks,
  restores the initial weights, `reset_model=False` keeps the current weights
- [ ] `JointTrainer` errors: missing `train_dataset`, `optimizers` passed with
  `reset_model=True`

### Standalone metrics (`CREvaluator.metrics`)

Check a known result and invalid input for each.

- [ ] `precision` and `recall`, including `average=None`
- [ ] `whole_accuracy`
- [ ] `seen_class_accuracy` and `unseen_class_accuracy`, including no matching
  examples
- [ ] `average_error`, including values outside [0, 1]
- [ ] `root_mean_square_error`
- [ ] `reward`
- [ ] `time_evaluator`, including an end time before the start time

## Modules with tests (review for gaps)

- [x] `benchmark`
- [x] `cl_regularizers`: EWC, MAS, SI
- [x] `integrations`: PyTorch, Hugging Face, PyKEEN, tracker
- [x] `knowledge_graph`: entity learning and models
- [x] `memory_replay`
- [x] `metrics`: continual learning, link prediction, resource usage
- [x] `semantic_reliability`
- [x] `viz`

## Running the tests

```bash
pip install ".[test,huggingface,semantic,kge]"
python -m pytest tests
```

Without the optional dependencies, many of the tests that need them are skipped.
