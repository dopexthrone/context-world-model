#!/usr/bin/env python3
"""
Context World Model — Training Script

LoRA fine-tune on Qwen2.5-1.5B-Instruct using the generated trajectory data.
Runs on RunPod A100 or locally on RTX 3060.

Usage:
    # RunPod / A100
    python train.py --config train/config.yaml

    # Local / RTX 3060 (override batch size)
    python train.py --config train/config.yaml --batch-size 1 --grad-accum 16
"""

import json
import yaml
import argparse
import os
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_jsonl(filepath: str) -> list[dict]:
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def format_chat(example: dict, tokenizer) -> dict:
    """Convert messages array to tokenized input using the model's chat template."""
    messages = example["messages"]

    # Apply chat template
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    # Tokenize
    tokenized = tokenizer(
        text,
        truncation=True,
        max_length=4096,
        padding=False,
        return_tensors=None,
    )

    # For causal LM, labels = input_ids (shifted internally by the model)
    tokenized["labels"] = tokenized["input_ids"].copy()

    # Mask system + user tokens (only train on assistant responses)
    # Find where assistant response starts
    assistant_marker = tokenizer.encode("assistant", add_special_tokens=False)
    input_ids = tokenized["input_ids"]

    # Simple approach: find last occurrence of assistant role marker
    # and mask everything before it
    # More sophisticated masking can be added later
    last_assistant_pos = 0
    for i in range(len(input_ids) - len(assistant_marker)):
        if input_ids[i:i + len(assistant_marker)] == assistant_marker:
            last_assistant_pos = i + len(assistant_marker)

    # Mask pre-assistant tokens with -100 (ignored in loss)
    for i in range(min(last_assistant_pos, len(tokenized["labels"]))):
        tokenized["labels"][i] = -100

    return tokenized


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train/config.yaml")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_config(args.config)

    model_name = config["model"]["name"]
    output_dir = args.output_dir or config["training"]["output_dir"]

    print(f"Model: {model_name}")
    print(f"Output: {output_dir}")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB" if torch.cuda.is_available() else "")

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=config["model"]["trust_remote_code"],
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load and tokenize data
    print("Loading training data...")
    train_raw = load_jsonl(config["data"]["train_file"])
    val_raw = load_jsonl(config["data"]["val_file"])
    print(f"  Train: {len(train_raw)} examples")
    print(f"  Val: {len(val_raw)} examples")

    train_dataset = Dataset.from_list(train_raw)
    val_dataset = Dataset.from_list(val_raw)

    print("Tokenizing...")
    train_dataset = train_dataset.map(
        lambda x: format_chat(x, tokenizer),
        remove_columns=train_dataset.column_names,
        num_proc=4,
    )
    val_dataset = val_dataset.map(
        lambda x: format_chat(x, tokenizer),
        remove_columns=val_dataset.column_names,
        num_proc=4,
    )

    # Filter out examples that are too long
    max_len = config["model"]["max_seq_length"]
    before = len(train_dataset)
    train_dataset = train_dataset.filter(lambda x: len(x["input_ids"]) <= max_len)
    val_dataset = val_dataset.filter(lambda x: len(x["input_ids"]) <= max_len)
    print(f"  Filtered: {before} → {len(train_dataset)} train (dropped {before - len(train_dataset)} too-long)")

    # Load model
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if config["training"]["bf16"] else torch.float16,
        trust_remote_code=config["model"]["trust_remote_code"],
        device_map="auto",
    )
    model.config.use_cache = False  # Required for gradient checkpointing

    # Configure LoRA
    print("Configuring LoRA...")
    lora_config = LoraConfig(
        r=config["lora"]["r"],
        lora_alpha=config["lora"]["lora_alpha"],
        lora_dropout=config["lora"]["lora_dropout"],
        target_modules=config["lora"]["target_modules"],
        bias=config["lora"]["bias"],
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Training arguments
    batch_size = args.batch_size or config["training"]["per_device_train_batch_size"]
    grad_accum = args.grad_accum or config["training"]["gradient_accumulation_steps"]
    epochs = args.epochs or config["training"]["num_train_epochs"]

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=config["training"]["per_device_eval_batch_size"],
        gradient_accumulation_steps=grad_accum,
        learning_rate=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        warmup_ratio=config["training"]["warmup_ratio"],
        lr_scheduler_type=config["training"]["lr_scheduler_type"],
        logging_steps=config["training"]["logging_steps"],
        eval_strategy=config["training"]["eval_strategy"],
        eval_steps=config["training"]["eval_steps"],
        save_strategy=config["training"]["save_strategy"],
        save_steps=config["training"]["save_steps"],
        save_total_limit=config["training"]["save_total_limit"],
        bf16=config["training"]["bf16"],
        gradient_checkpointing=config["training"]["gradient_checkpointing"],
        dataloader_num_workers=config["training"]["dataloader_num_workers"],
        report_to=config["training"]["report_to"],
        remove_unused_columns=False,
    )

    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        return_tensors="pt",
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    # Train
    print(f"\nStarting training: {epochs} epochs, batch {batch_size} x {grad_accum} accum = {batch_size * grad_accum} effective")
    print(f"Total steps: ~{len(train_dataset) * epochs // (batch_size * grad_accum)}")
    trainer.train()

    # Save
    print(f"\nSaving to {output_dir}...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save merged model (LoRA + base) for easier inference
    merged_dir = output_dir + "-merged"
    print(f"Merging LoRA weights → {merged_dir}...")
    merged_model = model.merge_and_unload()
    merged_model.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)

    print("\nDone. Next: run eval/evaluate.py")


if __name__ == "__main__":
    main()
