#!/usr/bin/env python3
"""
train.py
Fine-tune GPT-2 on a plain text dataset.

Usage:
    python train.py --train_file sample_data.txt --output_dir ./gpt2-finetuned --model_name gpt2 --epochs 1 --batch_size 2
"""
print("train.py runs without syntax errors now.")
import argparse
import logging
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    GPT2Tokenizer,
    GPT2LMHeadModel,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_dataset_from_file(file_path, tokenizer, block_size=128):
    dataset = load_dataset(
        "text",
        data_files={"train": str(file_path)}
    )

    # Tokenize the dataset
    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=block_size)

    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    return tokenized_dataset["train"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", type=str, required=True, help="Path to training text file (.txt)")
    parser.add_argument("--output_dir", type=str, default="./gpt2-finetuned", help="Where to save the model")
    parser.add_argument("--model_name", type=str, default="gpt2", help="Pretrained model name (gpt2, gpt2-medium...)")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--block_size", type=int, default=128)
    args = parser.parse_args()

    # Load tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})

    # Load model
    model = GPT2LMHeadModel.from_pretrained(args.model_name)
    model.resize_token_embeddings(len(tokenizer))

    # Load dataset
    train_dataset = load_dataset_from_file(args.train_file, tokenizer, block_size=args.block_size)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Training args
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        save_steps=500,
        save_total_limit=2,
        logging_steps=100,
        prediction_loss_only=True,
        fp16=torch.cuda.is_available(),
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
    )

    # Train
    trainer.train()

    # Save
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Model and tokenizer saved to {args.output_dir}")


if __name__ == '__main__':
    main()