import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune GPT-2 on a custom dataset for prompt-based text generation."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to a .txt, .jsonl, or .json dataset.",
    )
    parser.add_argument(
        "--model-name",
        default="gpt2",
        help="Base model to fine-tune.",
    )
    parser.add_argument(
        "--output-dir",
        default="model_output",
        help="Directory where the fine-tuned model will be saved.",
    )
    parser.add_argument(
        "--epochs",
        type=float,
        default=3,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Per-device batch size.",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=8,
        help="Gradient accumulation steps.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=5e-5,
        help="Learning rate.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=256,
        help="Maximum sequence length used during training.",
    )
    parser.add_argument(
        "--eval-ratio",
        type=float,
        default=0.1,
        help="Fraction of data reserved for evaluation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Push the trained checkpoint to Hugging Face Hub.",
    )
    parser.add_argument(
        "--hub-model-id",
        default=None,
        help="Destination Hub repo id, for example username/my-gpt2-model.",
    )
    return parser.parse_args()


def read_examples(dataset_path: Path):
    suffix = dataset_path.suffix.lower()
    if suffix == ".txt":
        text = dataset_path.read_text(encoding="utf-8")
        return [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]

    if suffix == ".jsonl":
        records = [
            json.loads(line)
            for line in dataset_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        examples = [format_record(record) for record in records]
        return [example for example in examples if example]

    if suffix == ".json":
        payload = json.loads(dataset_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("data", [])
        examples = [format_record(record) for record in payload]
        return [example for example in examples if example]

    raise ValueError("Unsupported dataset format. Use .txt, .jsonl, or .json.")


def format_record(record):
    if not isinstance(record, dict):
        return None

    if record.get("text"):
        return str(record["text"]).strip()

    prompt = str(record.get("prompt", "")).strip()
    completion = str(record.get("completion", "")).strip()
    if not prompt and not completion:
        return None

    parts = [part for part in [prompt, completion] if part]
    return "\n".join(parts).strip()


def tokenize_batch(batch, tokenizer, block_size):
    tokenized = tokenizer(
        batch["text"],
        truncation=True,
        max_length=block_size,
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized


def main():
    args = parse_args()
    if args.push_to_hub and not args.hub_model_id:
        raise ValueError("--hub-model-id is required when using --push-to-hub.")

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    examples = read_examples(dataset_path)
    if not examples:
        raise ValueError("No valid examples were found in the dataset.")

    print(f"Loaded {len(examples)} training examples from {dataset_path}.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(args.model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id

    dataset = Dataset.from_dict(
        {"text": [f"{text}{tokenizer.eos_token}" for text in examples]}
    )

    use_eval = len(examples) > 3 and args.eval_ratio > 0
    if use_eval:
        split_dataset = dataset.train_test_split(
            test_size=args.eval_ratio,
            seed=args.seed,
        )
        train_dataset = split_dataset["train"]
        eval_dataset = split_dataset["test"]
    else:
        train_dataset = dataset
        eval_dataset = None

    tokenized_train = train_dataset.map(
        lambda batch: tokenize_batch(batch, tokenizer, args.block_size),
        batched=True,
        remove_columns=["text"],
    )
    tokenized_eval = (
        eval_dataset.map(
            lambda batch: tokenize_batch(batch, tokenizer, args.block_size),
            batched=True,
            remove_columns=["text"],
        )
        if eval_dataset is not None
        else None
    )

    training_arguments = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        warmup_ratio=0.1,
        logging_steps=10,
        save_strategy="epoch",
        evaluation_strategy="epoch" if tokenized_eval is not None else "no",
        load_best_model_at_end=tokenized_eval is not None,
        save_total_limit=2,
        report_to="none",
        fp16=torch.cuda.is_available(),
        seed=args.seed,
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
    )

    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        tokenizer=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print(f"Fine-tuned model saved to {args.output_dir}")

    if args.push_to_hub:
        trainer.push_to_hub()
        print(f"Model pushed to Hugging Face Hub: {args.hub_model_id}")


if __name__ == "__main__":
    main()
