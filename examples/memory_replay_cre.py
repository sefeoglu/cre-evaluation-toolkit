"""Continual relation extraction with k-means memory replay.

Trains a Seq2Seq (e.g. Flan-T5) or decoder-only (e.g. Mistral, Llama) model on
a sequence of relation-extraction tasks. After each task, k-means picks
representative training examples per relation into an episodic memory that is
replayed while learning later tasks. Every checkpoint is scored with
generation accuracy, filling a CREvaluator accuracy matrix.

Two baselines can be run on the same data with ``--method``:

* ``seqrun`` (SeqRun): fine-tune on one task after another with no memory, the
  usual lower bound.
* ``joint`` (JointTraining): for each checkpoint, reload the pretrained model
  and train it on the data of all tasks seen so far, the usual upper bound.
  Training cost grows with every task.

The default, ``replay``, is the memory-replay method. The memory and replay
options apply only to it.

Expected data layout (override with the ``--*-pattern`` options; ``{run}`` and
``{task}`` are 1-based)::

    {data_root}/train/run_{run}/task{task}/train_1.json   [{"prompt": ..., "relation": ...}, ...]
    {test_root}/run_{run}/task{task}/test_1.json
    {data_root}/relations/run_{run}/task{task}.json       ["relation a", "relation b", ...]

Examples::

    # Flan-T5 with LoRA
    python examples/memory_replay_cre.py --model-id google/flan-t5-base --data-root data/fewrel \\
        --test-root data/fewrel/test --num-tasks 10 --runs 1 2 3 4 5 --memory-size 10 --lora

    # SeqRun and JointTraining baselines (written to results/seqrun and results/joint)
    python examples/memory_replay_cre.py --model-id google/flan-t5-base --data-root data/fewrel \\
        --test-root data/fewrel/test --method seqrun --lora
    python examples/memory_replay_cre.py --model-id google/flan-t5-base --data-root data/fewrel \\
        --test-root data/fewrel/test --method joint --lora

    # Mistral-7B in 4-bit with LoRA
    python examples/memory_replay_cre.py --model-id mistralai/Mistral-7B-Instruct-v0.2 \\
        --data-root data/fewrel --test-root data/fewrel/test --load-in-4bit --lora --bf16

Method reference: S. Efeoglu, A. Paschke, and S. Schimmler. "Large Language
Models for Continual Relation Extraction." IEEE Access, 2026.
https://doi.org/10.1109/ACCESS.2026.3682652

Requires ``pip install "crevaluator[huggingface]"``; ``--lora`` needs ``peft``
and ``--load-in-4bit`` needs ``bitsandbytes`` and a CUDA GPU.
"""

from __future__ import annotations

import argparse
import gc
import logging
import tempfile
from pathlib import Path

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

from CREvaluator.integrations import ContinualEvaluator
from CREvaluator.metrics import ResourceMonitor
from CREvaluator.integrations.huggingface import generate_predictions, resolve_task_type
from CREvaluator.memory_replay import (
    INSTRUCTION_TEMPLATE,
    EpisodicMemory,
    generation_prompts,
    mix_with_memory,
    read_json,
    relation_metrics,
    select_memory,
    select_samples,
    tokenize_causal_lm,
    tokenize_seq2seq,
    write_json,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--test-root", required=True)
    parser.add_argument(
        "--output-dir", default=None, help="default: results/memory_replay, results/seqrun, or results/joint"
    )
    parser.add_argument(
        "--method",
        choices=["replay", "seqrun", "joint"],
        default="replay",
        help="replay: memory replay; seqrun: sequential fine-tuning without memory; "
             "joint: retrain from the pretrained model on all tasks seen so far",
    )
    parser.add_argument("--train-pattern", default="{data_root}/train/run_{run}/task{task}/train_1.json")
    parser.add_argument("--test-pattern", default="{test_root}/run_{run}/task{task}/test_1.json")
    parser.add_argument("--relations-pattern", default="{data_root}/relations/run_{run}/task{task}.json")
    parser.add_argument("--num-tasks", type=int, default=10)
    parser.add_argument("--runs", type=int, nargs="+", default=[1])
    parser.add_argument("--memory-size", type=int, default=10, help="examples kept per relation (0 = no replay)")
    parser.add_argument("--selection", choices=["kmeans", "random"], default="kmeans")
    parser.add_argument(
        "--replay-mode",
        choices=["mixed", "sequential"],
        default="mixed",
        help="mixed: train on current task + memory together; sequential: train on the task, then on memory",
    )
    parser.add_argument("--template", default=None, help="prompt template with {prompt}; default depends on model type")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-source-length", type=int, default=512)
    parser.add_argument("--max-target-length", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--eval-future", action="store_true", help="also score unseen tasks (enables forward transfer)")
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = f"results/{'memory_replay' if args.method == 'replay' else args.method}"
    return args


def load_model_and_tokenizer(args):
    config = AutoConfig.from_pretrained(args.model_id)
    model_cls = AutoModelForSeq2SeqLM if getattr(config, "is_encoder_decoder", False) else AutoModelForCausalLM
    kwargs = {}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        )
        kwargs["device_map"] = {"": 0}
    model = model_cls.from_pretrained(args.model_id, **kwargs)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    if args.load_in_4bit and not args.lora:
        raise SystemExit("--load-in-4bit requires --lora (quantized weights cannot be fine-tuned directly)")
    if args.lora:
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

        if args.load_in_4bit:
            model = prepare_model_for_kbit_training(model)
        task_type = TaskType.SEQ_2_SEQ_LM if model.config.is_encoder_decoder else TaskType.CAUSAL_LM
        model = get_peft_model(
            model,
            LoraConfig(task_type=task_type, r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout),
        )
        model.print_trainable_parameters()
    return model, tokenizer


def tokenize(examples, tokenizer, model_type, template, args):
    if model_type == "seq2seq":
        return tokenize_seq2seq(
            examples, tokenizer, template=template,
            max_source_length=args.max_source_length, max_target_length=args.max_target_length,
        )
    return tokenize_causal_lm(
        examples, tokenizer, template=template, max_length=args.max_source_length + args.max_target_length
    )


def train(model, tokenizer, examples, model_type, template, args, output_dir):
    """Fine-tune on ``examples`` with a fresh optimizer and scheduler."""
    if not examples:
        return
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        bf16=args.bf16,
        fp16=args.fp16,
        save_strategy="no",
        logging_strategy="epoch",
        report_to=[],
        remove_unused_columns=False,
        seed=args.seed,
    )
    collator = DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100, pad_to_multiple_of=8)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenize(examples, tokenizer, model_type, template, args),
        data_collator=collator,
    )
    trainer.train()


def evaluate(model, tokenizer, test_sets, relations, checkpoint, evaluator, run_dir, args):
    """Score every task that should be evaluated at ``checkpoint``; write predictions and metrics."""
    last = len(test_sets) if args.eval_future else checkpoint + 1
    report = {}
    for task in range(last):
        prompts, references = test_sets[task]
        predictions = generate_predictions(
            model, tokenizer, prompts, batch_size=args.eval_batch_size, max_new_tokens=args.max_new_tokens
        )
        metrics = relation_metrics(predictions, references, labels=relations[task])
        evaluator.record(checkpoint, task, metrics["accuracy"])
        report[f"task{task + 1}"] = metrics
        write_json(
            [{"prediction": p, "reference": r} for p, r in zip(predictions, references)],
            run_dir / f"predictions/after_task{checkpoint + 1}/task{task + 1}.json",
        )
    write_json(report, run_dir / f"metrics/after_task{checkpoint + 1}.json")
    return report


def run_experiment(run, args):
    torch.manual_seed(args.seed)
    run_dir = Path(args.output_dir) / f"run_{run}"
    use_memory = args.method == "replay" and args.memory_size > 0
    model, tokenizer = load_model_and_tokenizer(args)
    model_type = resolve_task_type(model)
    template = args.template if args.template is not None else (
        None if model_type == "seq2seq" else INSTRUCTION_TEMPLATE
    )

    paths = {"data_root": args.data_root, "test_root": args.test_root, "run": run}
    tasks = range(1, args.num_tasks + 1)
    train_sets = [read_json(args.train_pattern.format(task=t, **paths)) for t in tasks]
    relations = [read_json(args.relations_pattern.format(task=t, **paths)) for t in tasks]
    test_sets = [
        generation_prompts(read_json(args.test_pattern.format(task=t, **paths)), template=template) for t in tasks
    ]

    memory = EpisodicMemory()
    evaluator = ContinualEvaluator(args.num_tasks, task_names=[f"task{t}" for t in tasks])
    log = []

    with tempfile.TemporaryDirectory() as scratch:
        for index, train_examples in enumerate(train_sets):
            replay = memory.samples()  # stays empty for the seqrun and joint baselines
            current = train_examples
            if args.method == "joint":
                current = [example for task_examples in train_sets[: index + 1] for example in task_examples]
                if index > 0:  # start again from the pretrained weights
                    del model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    torch.manual_seed(args.seed)
                    model, _ = load_model_and_tokenizer(args)
            with ResourceMonitor(f"run {run} train task {index + 1}") as train_monitor:
                if args.replay_mode == "mixed":
                    train(model, tokenizer, mix_with_memory(current, replay, seed=args.seed + index),
                          model_type, template, args, scratch)
                else:
                    train(model, tokenizer, current, model_type, template, args, scratch)
                    train(model, tokenizer, replay, model_type, template, args, scratch)

            with ResourceMonitor(f"run {run} evaluate after task {index + 1}") as eval_monitor:
                report = evaluate(model, tokenizer, test_sets, relations, index, evaluator, run_dir, args)
            print(f"run {run} | after task {index + 1}: "
                  + ", ".join(f"{name}={m['accuracy']:.3f}" for name, m in report.items()))

            if use_memory and index + 1 < len(train_sets):
                if args.selection == "kmeans":
                    selected = select_samples(model, tokenizer, train_examples, args.memory_size,
                                              labels=relations[index], template=template, seed=args.seed)
                else:
                    selected = select_memory(train_examples, args.memory_size, labels=relations[index],
                                             strategy="random", seed=args.seed)
                memory.add(f"task{index + 1}", selected)
                memory.save_json(run_dir / "memory.json")

            if args.save_checkpoints:
                model.save_pretrained(run_dir / f"checkpoints/task{index + 1}")
            log.append({"task": index + 1, "train_seconds": round(train_monitor.report["seconds"], 2),
                        "train_examples": len(current), "replayed_examples": len(replay),
                        "train_resources": train_monitor.report, "eval_resources": eval_monitor.report})
            write_json(log, run_dir / "log.json")

    evaluator.save_json(run_dir / "accuracy_matrix.json")
    if evaluator.completed_checkpoints() == args.num_tasks:
        write_json(evaluator.summary(), run_dir / "summary.json")
        print(f"run {run} | summary: {evaluator.summary()}")
    return evaluator


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")  # shows the CREvaluator.resources lines
    return [run_experiment(run, args) for run in args.runs]


if __name__ == "__main__":
    main()
