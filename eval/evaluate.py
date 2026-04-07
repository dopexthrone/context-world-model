#!/usr/bin/env python3
"""
Context World Model — Evaluation Script

Tests the fine-tuned model on held-out validation data.
Measures: postcode accuracy, content faithfulness, task completion.

Usage:
    python eval/evaluate.py --model checkpoints/cwm-v1-merged --val data/generated/trajectories_val.jsonl
"""

import json
import argparse
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_jsonl(filepath: str) -> list[dict]:
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def extract_postcodes(text: str) -> set[str]:
    """Extract postcode references from text (e.g., RS.01, PF.03, DEV.05)."""
    return set(re.findall(r'\b[A-Z]{2,4}\.\d{2}\b', text))


def evaluate_navigate(model, tokenizer, examples: list[dict], device: str) -> dict:
    """Evaluate NAVIGATE task: does the model return correct postcodes?"""
    correct = 0
    total = 0
    partial = 0

    for ex in examples:
        messages = ex["messages"][:2]  # system + user only
        expected = ex["messages"][2]["content"]  # expected assistant response

        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.1,
                do_sample=False,
            )

        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        # Check postcode accuracy
        expected_postcodes = extract_postcodes(expected)
        generated_postcodes = extract_postcodes(response)

        if expected_postcodes and expected_postcodes == generated_postcodes:
            correct += 1
        elif expected_postcodes and expected_postcodes & generated_postcodes:
            partial += 1

        total += 1

    return {
        "exact_match": correct / total if total else 0,
        "partial_match": (correct + partial) / total if total else 0,
        "total": total,
    }


def evaluate_retrieve(model, tokenizer, examples: list[dict], device: str) -> dict:
    """Evaluate RETRIEVE task: does the model return correct content?"""
    correct = 0
    total = 0

    for ex in examples:
        messages = ex["messages"][:2]
        expected = ex["messages"][2]["content"]

        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.1,
                do_sample=False,
            )

        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        # Check if key content elements are present
        # Extract first line of expected (usually the title)
        expected_lines = [l for l in expected.split("\n") if l.strip()]
        if expected_lines:
            title_match = expected_lines[0].lower() in response.lower()
            postcode_match = bool(extract_postcodes(expected) & extract_postcodes(response))
            if title_match and postcode_match:
                correct += 1

        total += 1

    return {
        "content_accuracy": correct / total if total else 0,
        "total": total,
    }


def evaluate_ingest(model, tokenizer, examples: list[dict], device: str) -> dict:
    """Evaluate INGEST task: does the model allocate correct postcode and follow format?"""
    correct_postcode = 0
    correct_format = 0
    total = 0

    for ex in examples:
        messages = ex["messages"][:2]
        expected = ex["messages"][2]["content"]

        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.1,
                do_sample=False,
            )

        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        # Check postcode allocation
        expected_postcodes = extract_postcodes(expected)
        generated_postcodes = extract_postcodes(response)
        if expected_postcodes & generated_postcodes:
            correct_postcode += 1

        # Check format compliance (has key sections)
        has_domain = "domain:" in response.lower() or "Domain:" in response
        has_confidence = "confidence:" in response.lower()
        has_title = "title:" in response.lower()
        if has_domain and has_confidence and has_title:
            correct_format += 1

        total += 1

    return {
        "postcode_accuracy": correct_postcode / total if total else 0,
        "format_compliance": correct_format / total if total else 0,
        "total": total,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to merged model")
    parser.add_argument("--val", default="data/generated/trajectories_val.jsonl")
    parser.add_argument("--max-examples", type=int, default=50, help="Max examples per task type")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}")

    # Load model
    print(f"Loading model from {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
    )
    model.eval()

    # Load validation data
    print(f"Loading validation data from {args.val}...")
    val_data = load_jsonl(args.val)
    print(f"  Total: {len(val_data)} examples")

    # Split by task type
    by_task = {}
    for ex in val_data:
        task = ex.get("task_type", "unknown")
        by_task.setdefault(task, []).append(ex)

    for task, examples in by_task.items():
        print(f"  {task}: {len(examples)}")

    # Evaluate each task type
    results = {}

    if "navigate" in by_task:
        examples = by_task["navigate"][:args.max_examples]
        print(f"\nEvaluating NAVIGATE ({len(examples)} examples)...")
        results["navigate"] = evaluate_navigate(model, tokenizer, examples, device)
        print(f"  Exact match: {results['navigate']['exact_match']:.1%}")
        print(f"  Partial match: {results['navigate']['partial_match']:.1%}")

    if "retrieve" in by_task:
        examples = by_task["retrieve"][:args.max_examples]
        print(f"\nEvaluating RETRIEVE ({len(examples)} examples)...")
        results["retrieve"] = evaluate_retrieve(model, tokenizer, examples, device)
        print(f"  Content accuracy: {results['retrieve']['content_accuracy']:.1%}")

    if "ingest" in by_task:
        examples = by_task["ingest"][:args.max_examples]
        print(f"\nEvaluating INGEST ({len(examples)} examples)...")
        results["ingest"] = evaluate_ingest(model, tokenizer, examples, device)
        print(f"  Postcode accuracy: {results['ingest']['postcode_accuracy']:.1%}")
        print(f"  Format compliance: {results['ingest']['format_compliance']:.1%}")

    # Overall summary
    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    for task, metrics in results.items():
        print(f"\n{task.upper()}:")
        for metric, value in metrics.items():
            if isinstance(value, float):
                print(f"  {metric}: {value:.1%}")
            else:
                print(f"  {metric}: {value}")

    # Save results
    results_path = Path(args.model).parent / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
