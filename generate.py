#!/usr/bin/env python3
"""
train.py
Fine-tune GPT-2 on a plain text dataset.

Usage:
    python train.py --train_file sample_data.txt --output_dir ./gpt2-finetuned --model_name gpt2 --epochs 1 --batch_size 2
"""
import argparse
from transformers import GPT2Tokenizer, GPT2LMHeadModel

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True, help="Path to the fine-tuned model directory")
    parser.add_argument("--prompt", type=str, required=True, help="Prompt to generate from")
    parser.add_argument("--max_length", type=int, default=100)
    parser.add_argument("--num_return_sequences", type=int, default=1)
    args = parser.parse_args()

    tokenizer = GPT2Tokenizer.from_pretrained(args.model_dir)
    model = GPT2LMHeadModel.from_pretrained(args.model_dir)

    input_ids = tokenizer.encode(args.prompt, return_tensors="pt")
    outputs = model.generate(
        input_ids,
        max_length=args.max_length,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=1.0,
        num_return_sequences=args.num_return_sequences,
        pad_token_id=tokenizer.eos_token_id
    )
    for i, out in enumerate(outputs):
        text = tokenizer.decode(out, skip_special_tokens=True)
        print(f"=== GENERATED {i+1} ===\\n{text}\\n")


if __name__ == '__main__':
    main()
