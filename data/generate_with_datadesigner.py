#!/usr/bin/env python3
"""
Context World Model — Training Data Generation via NVIDIA DataDesigner

Uses DataDesigner to generate diverse, validated training trajectories
at scale. Replaces the hand-coded synthetic generation with LLM-generated
variations that are dependency-aware and quality-scored.

Prerequisites:
    pip install data-designer
    export NVIDIA_API_KEY=your_key  # or OPENAI_API_KEY / OPENROUTER_API_KEY
    data-designer config providers  # to configure

Usage:
    # Preview (2 records, cheap)
    python data/generate_with_datadesigner.py --preview

    # Full generation (default 5000 records)
    python data/generate_with_datadesigner.py --num-records 5000

    # Use OpenAI instead of NVIDIA
    python data/generate_with_datadesigner.py --provider openai --model gpt-4.1-mini
"""

import json
import argparse
import os
from pathlib import Path

import data_designer.config as dd
from data_designer.interface import DataDesigner

# ---------------------------------------------------------------------------
# Postcode domains and knowledge types
# ---------------------------------------------------------------------------

DOMAINS = {
    "RS": {
        "name": "Research Synthesis",
        "topics": [
            "agent skills and tool design",
            "context engineering and KV-cache optimization",
            "multi-agent orchestration patterns",
            "self-improving agent systems",
            "agent governance and reliability",
            "memory architectures for agents",
            "world models for AI reasoning",
            "compaction and compression strategies",
            "LLM evaluation and benchmarking",
            "prompt engineering and context assembly",
        ]
    },
    "PF": {
        "name": "Personal Profile",
        "topics": [
            "communication style and preferences",
            "aesthetic taste and design boundaries",
            "decision-making patterns under pressure",
            "validated working approaches",
            "rejected patterns and corrections",
            "core values and non-negotiables",
            "self-identified growth edges",
            "tools and workflow patterns",
        ]
    },
    "DEV": {
        "name": "Software Development",
        "topics": [
            "API design and versioning",
            "database migration strategies",
            "CI/CD pipeline architecture",
            "microservices communication patterns",
            "error handling best practices",
            "testing strategies and coverage",
            "code review processes",
            "dependency management",
            "logging and observability",
            "security hardening",
        ]
    },
    "BIZ": {
        "name": "Business Operations",
        "topics": [
            "customer onboarding workflows",
            "pricing strategy frameworks",
            "lead qualification processes",
            "invoice and payment automation",
            "client communication templates",
            "quarterly review structures",
            "churn prevention signals",
            "revenue forecasting methods",
            "competitive analysis frameworks",
            "partnership evaluation criteria",
        ]
    },
    "MKT": {
        "name": "Marketing",
        "topics": [
            "content calendar frameworks",
            "SEO audit processes",
            "email sequence architecture",
            "social media scheduling systems",
            "landing page conversion patterns",
            "ad copy and creative testing",
            "influencer outreach processes",
            "analytics dashboard setup",
            "brand voice guidelines",
            "community building playbooks",
        ]
    },
    "OPS": {
        "name": "Operations",
        "topics": [
            "server maintenance schedules",
            "backup and recovery procedures",
            "incident response playbooks",
            "cost monitoring and alerts",
            "vendor evaluation matrices",
            "team standup structures",
            "knowledge transfer processes",
            "onboarding checklists",
            "compliance audit preparation",
            "capacity planning methods",
        ]
    },
}

TASK_TYPES = ["navigate", "retrieve", "ingest", "lint", "predict"]

CONFIDENCE_LEVELS = ["PROVEN", "SINGLE", "INFERRED"]

# ---------------------------------------------------------------------------
# System prompt for all CWM tasks
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a context world model. You operate on a postcode-addressed knowledge base "
    "where every article has a semantic address (DOMAIN.TYPE.NN or DOMAIN.NN). "
    "You navigate, retrieve, ingest, and maintain this knowledge base. "
    "Always cite postcodes. Never hallucinate content — if you don't know, say so."
)

# ---------------------------------------------------------------------------
# Build DataDesigner config
# ---------------------------------------------------------------------------

def build_config(model_alias: str) -> dd.DataDesignerConfigBuilder:
    """Build the DataDesigner config for CWM training data."""

    # Flatten all domain-topic pairs
    all_domain_codes = list(DOMAINS.keys())
    all_topics_by_domain = {}
    for code, info in DOMAINS.items():
        all_topics_by_domain[code] = info["topics"]

    config = dd.DataDesignerConfigBuilder(model_configs=[])

    # --- Sampler columns (statistical diversity) ---

    # Task type distribution
    config.add_column(dd.SamplerColumnConfig(
        name="task_type",
        sampler_type=dd.SamplerType.CATEGORY,
        params=dd.CategorySamplerParams(
            values=TASK_TYPES,
            weights=[40, 15, 20, 10, 15],  # Navigate-heavy (primary task)
        ),
    ))

    # Domain distribution
    config.add_column(dd.SamplerColumnConfig(
        name="domain_code",
        sampler_type=dd.SamplerType.CATEGORY,
        params=dd.CategorySamplerParams(
            values=all_domain_codes,
            weights=[30, 15, 15, 15, 15, 10],  # RS and PF weighted higher
        ),
    ))

    # Postcode number
    config.add_column(dd.SamplerColumnConfig(
        name="postcode_number",
        sampler_type=dd.SamplerType.UNIFORM,
        params=dd.UniformSamplerParams(low=1, high=20),
        convert_to="int",
    ))

    # Confidence level
    config.add_column(dd.SamplerColumnConfig(
        name="confidence",
        sampler_type=dd.SamplerType.CATEGORY,
        params=dd.CategorySamplerParams(
            values=CONFIDENCE_LEVELS,
            weights=[50, 35, 15],
        ),
    ))

    # --- LLM columns (content generation) ---

    # Generate article title based on domain
    config.add_column(dd.LLMTextColumnConfig(
        name="article_title",
        prompt=(
            "Generate a concise, specific title for a knowledge base article in the "
            "'{{ domain_code }}' domain. The article should be a focused reference on a specific topic.\n\n"
            "Domain context:\n"
            + "\n".join(f"- {code}: {info['name']} — covers {', '.join(info['topics'][:3])}"
                       for code, info in DOMAINS.items())
            + "\n\nRespond with ONLY the title, no quotes, no extra text."
        ),
        model_alias=model_alias,
    ))

    # Generate article content
    config.add_column(dd.LLMTextColumnConfig(
        name="article_content",
        prompt=(
            "Write a knowledge base article with postcode {{ domain_code }}.{{ postcode_number | string | zfill(2) }}.\n\n"
            "Title: {{ article_title }}\n"
            "Domain: {{ domain_code }}\n"
            "Confidence: {{ confidence }}\n\n"
            "Write 3-5 paragraphs of specific, actionable content. Include:\n"
            "- Concrete patterns or procedures (not vague advice)\n"
            "- Specific numbers, thresholds, or benchmarks where relevant\n"
            "- Clear structure with ## headers\n\n"
            "End with these metadata lines:\n"
            "Sources: synthetic-training-data\n"
            "Related: (leave empty)\n"
            "Confidence: {{ confidence }}\n"
            "Compiled: 2026-04-07\n\n"
            "Respond with ONLY the article content in markdown."
        ),
        model_alias=model_alias,
        system_prompt="You write precise, technical knowledge base articles. No filler. No hedging. Specific and actionable.",
    ))

    # Generate a natural language query that would find this article
    config.add_column(dd.LLMTextColumnConfig(
        name="user_query",
        prompt=(
            "Given this knowledge base article:\n"
            "Postcode: {{ domain_code }}.{{ postcode_number | string | zfill(2) }}\n"
            "Title: {{ article_title }}\n\n"
            "Generate a natural language question that someone would ask if they needed "
            "the information in this article. Write it as a real person would type it — "
            "informal, maybe incomplete, like a search query or chat message.\n\n"
            "Respond with ONLY the query, no quotes."
        ),
        model_alias=model_alias,
    ))

    # Generate the model's response based on task type
    config.add_column(dd.LLMTextColumnConfig(
        name="model_response",
        prompt=(
            "You are a context world model responding to a task.\n\n"
            "Task type: {{ task_type }}\n"
            "User input: {{ user_query }}\n"
            "Relevant article postcode: {{ domain_code }}.{{ postcode_number | string | zfill(2) }}\n"
            "Article title: {{ article_title }}\n"
            "Article content: {{ article_content }}\n\n"
            "Respond according to the task type:\n\n"
            "If task_type is 'navigate': Return 'POSTCODES: {{ domain_code }}.{{ postcode_number | string | zfill(2) }}' "
            "followed by a 2-3 line summary of the article and its confidence level.\n\n"
            "If task_type is 'retrieve': Return the full article content.\n\n"
            "If task_type is 'ingest': Return an INGEST PLAN with: Domain, Allocated postcode, Title, "
            "Confidence, Related postcodes, and a brief draft.\n\n"
            "If task_type is 'lint': Identify 2-3 structural issues (orphan pages, missing cross-references, "
            "stale content) based on the article metadata.\n\n"
            "If task_type is 'predict': Based on the article's domain, predict what related articles "
            "are missing from the knowledge base.\n\n"
            "Respond with ONLY the appropriate response format."
        ),
        model_alias=model_alias,
        system_prompt=SYSTEM_PROMPT,
    ))

    return config


# ---------------------------------------------------------------------------
# Post-processing: convert to chat JSONL format
# ---------------------------------------------------------------------------

def row_to_trajectory(row: dict) -> dict:
    """Convert a DataDesigner row to CWM training trajectory format."""
    task_type = row.get("task_type", "navigate")

    # Build the user message based on task type
    if task_type == "navigate":
        user_content = f"QUERY: {row['user_query']}"
    elif task_type == "retrieve":
        postcode = f"{row['domain_code']}.{int(row['postcode_number']):02d}"
        user_content = f"RETRIEVE: {postcode}"
    elif task_type == "ingest":
        user_content = f"INGEST: New source about {row['article_title']}. Content covers {row['domain_code']} domain."
    elif task_type == "lint":
        postcode = f"{row['domain_code']}.{int(row['postcode_number']):02d}"
        user_content = f"LINT:\nCURRENT WIKI STATE:\n- {postcode} — {row['article_title']} | Confidence: {row['confidence']}"
    elif task_type == "predict":
        postcode = f"{row['domain_code']}.{int(row['postcode_number']):02d}"
        user_content = f"PREDICT: What knowledge is missing?\nPOPULATED POSTCODES:\n- {postcode} — {row['article_title']}"
    else:
        user_content = f"QUERY: {row['user_query']}"

    return {
        "task_type": task_type,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": row["model_response"]},
        ]
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate CWM training data with DataDesigner")
    parser.add_argument("--num-records", type=int, default=5000, help="Number of records to generate")
    parser.add_argument("--preview", action="store_true", help="Preview mode (2 records)")
    parser.add_argument("--output", default="data/generated/datadesigner.jsonl", help="Output JSONL")
    parser.add_argument("--provider", default="nvidia", help="Model provider (nvidia, openai, openrouter)")
    parser.add_argument("--model", default=None, help="Model ID override")
    parser.add_argument("--dataset-name", default="cwm-training-v1", help="Dataset name for DataDesigner")
    args = parser.parse_args()

    # Default models per provider
    default_models = {
        "nvidia": "nvidia/nemotron-3-nano-30b-a3b",
        "openai": "gpt-4.1-mini",
        "openrouter": "google/gemini-2.5-flash-preview",
    }

    model_id = args.model or default_models.get(args.provider, default_models["nvidia"])
    model_alias = "cwm-generator"

    # Initialize DataDesigner
    print(f"Provider: {args.provider}")
    print(f"Model: {model_id}")

    model_configs = [
        dd.ModelConfig(
            alias=model_alias,
            model=model_id,
            provider=args.provider,
            inference_parameters=dd.ChatCompletionInferenceParams(
                temperature=0.8,
                top_p=0.95,
                max_tokens=2048,
            ),
        )
    ]

    data_designer = DataDesigner()
    config_builder = dd.DataDesignerConfigBuilder(model_configs=model_configs)

    # Build the config
    config = build_config(model_alias)

    # Copy columns from our config to the builder
    # (The build_config function returns a builder we can use directly)
    config_builder = build_config(model_alias)
    config_builder._config.model_configs = {model_alias: model_configs[0]}

    if args.preview:
        print("\n--- PREVIEW MODE (2 records) ---\n")
        preview = data_designer.preview(config_builder, num_records=2)
        preview.display_sample_record()
        return

    # Full generation
    print(f"\nGenerating {args.num_records} records...")
    results = data_designer.create(
        config_builder,
        num_records=args.num_records,
        dataset_name=args.dataset_name,
    )

    # Load as DataFrame
    dataset = results.load_dataset()
    print(f"Generated {len(dataset)} records")

    # Convert to JSONL trajectory format
    trajectories = []
    for _, row in dataset.iterrows():
        try:
            traj = row_to_trajectory(row.to_dict())
            trajectories.append(traj)
        except Exception as e:
            print(f"  Skipped row: {e}")

    print(f"Converted {len(trajectories)} trajectories")

    # Task type distribution
    task_counts = {}
    for t in trajectories:
        task_counts[t["task_type"]] = task_counts.get(t["task_type"], 0) + 1
    for task, count in sorted(task_counts.items()):
        print(f"  {task}: {count}")

    # Write JSONL
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for t in trajectories:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    # Train/val split
    import random
    random.seed(42)
    random.shuffle(trajectories)
    split = int(len(trajectories) * 0.9)

    train_path = args.output.replace(".jsonl", "_train.jsonl")
    val_path = args.output.replace(".jsonl", "_val.jsonl")

    with open(train_path, "w") as f:
        for t in trajectories[:split]:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with open(val_path, "w") as f:
        for t in trajectories[split:]:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(f"\nTrain: {split} → {train_path}")
    print(f"Val:   {len(trajectories) - split} → {val_path}")
    print(f"Total size: {os.path.getsize(args.output) / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
