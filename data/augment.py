#!/usr/bin/env python3
"""
Context World Model — Data Augmentation

Takes the base trajectories and augments them through:
1. Query rephrasing (5x each NAVIGATE query)
2. Partial retrieval variants
3. Multi-postcode navigation (combine 2-3 articles)
4. Negative examples (wrong postcode → model says "not found")
5. More synthetic domains
6. Cross-domain reasoning queries

Usage:
    python data/augment.py --input data/generated/trajectories.jsonl --output data/generated/augmented.jsonl
"""

import json
import random
import argparse
import os
import re

SYSTEM_PROMPT = (
    "You are a context world model. You operate on a postcode-addressed knowledge base "
    "where every article has a semantic address (DOMAIN.TYPE.NN or DOMAIN.NN). "
    "You navigate, retrieve, ingest, and maintain this knowledge base. "
    "Always cite postcodes. Never hallucinate content — if you don't know, say so."
)


def load_jsonl(filepath: str) -> list[dict]:
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def rephrase_query(query: str) -> list[str]:
    """Generate rephrased versions of a query."""
    # Strip the "QUERY: " prefix
    q = query.replace("QUERY: ", "").strip()

    rephrases = []

    # Question forms
    if q.startswith("What"):
        rephrases.append(f"QUERY: Tell me about {q[5:].rstrip('?').strip()}")
        rephrases.append(f"QUERY: I need information on {q[5:].rstrip('?').strip()}")
    elif q.startswith("How"):
        rephrases.append(f"QUERY: Explain {q[4:].rstrip('?').strip()}")
        rephrases.append(f"QUERY: Walk me through {q[4:].rstrip('?').strip()}")
    elif q.startswith("Explain"):
        rephrases.append(f"QUERY: What is {q[8:].strip()}?")
        rephrases.append(f"QUERY: Help me understand {q[8:].strip()}")

    # Generic rephrases
    rephrases.append(f"QUERY: Find relevant articles about {q.rstrip('?').lower()}")
    rephrases.append(f"QUERY: Search the wiki for {q.rstrip('?').lower()}")
    rephrases.append(f"QUERY: {q.rstrip('?')} — what postcodes cover this?")

    return rephrases[:4]


def generate_negative_examples(trajectories: list[dict]) -> list[dict]:
    """Generate examples where the model should say 'not found'."""
    negatives = []

    fake_queries = [
        "QUERY: What is the quantum gravity equation for agent scheduling?",
        "QUERY: How does blockchain consensus apply to tattoo booking?",
        "QUERY: Explain the neuromorphic chip architecture for context models",
        "QUERY: Find articles about underwater robotics",
        "QUERY: What is the recipe for sourdough bread?",
        "QUERY: How do I build a rocket engine?",
        "QUERY: Explain photosynthesis in the context of agent memory",
        "QUERY: What postcodes cover nuclear fusion research?",
        "QUERY: Find articles about medieval sword fighting techniques",
        "QUERY: How does homeopathy relate to context engineering?",
    ]

    for query in fake_queries:
        negatives.append({
            "task_type": "navigate",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query},
                {"role": "assistant", "content": "NO MATCHING POSTCODES. The wiki does not contain articles on this topic. This query falls outside the current knowledge domains (RS, PF, DEV, BIZ, MKT, OPS)."},
            ]
        })

    # Wrong postcode retrievals
    fake_postcodes = ["RS.99", "ZZ.01", "PF.42", "DEV.99", "XYZ.01"]
    for pc in fake_postcodes:
        negatives.append({
            "task_type": "retrieve",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"RETRIEVE: {pc}"},
                {"role": "assistant", "content": f"POSTCODE NOT FOUND. {pc} does not exist in the current wiki. Check wiki/index.md for available postcodes."},
            ]
        })

    return negatives


def generate_multi_postcode_queries(trajectories: list[dict]) -> list[dict]:
    """Generate queries that should return multiple postcodes."""
    navigate_examples = [t for t in trajectories if t["task_type"] == "navigate"]

    multi = []

    # Group by response postcodes
    postcode_to_examples = {}
    for t in navigate_examples:
        response = t["messages"][2]["content"]
        postcodes = set(re.findall(r'\b[A-Z]{2,4}\.\d{2}\b', response))
        for pc in postcodes:
            postcode_to_examples.setdefault(pc, []).append(t)

    # Create combination queries
    combo_queries = [
        ("QUERY: Compare agent skills patterns with context engineering approaches", ["RS.01", "RS.08"]),
        ("QUERY: What are all the governance and reliability patterns?", ["RS.15", "RS.17"]),
        ("QUERY: How do I set up OpenClaw with proper cost control?", ["RS.04", "RS.23"]),
        ("QUERY: What are Alex's communication preferences and what approaches work best?", ["PF.01", "PF.04"]),
        ("QUERY: How do world models relate to agent memory?", ["RS.07", "RS.25"]),
        ("QUERY: What orchestration patterns exist and how do I schedule them?", ["RS.12", "RS.13"]),
        ("QUERY: How do self-improving systems stay governed?", ["RS.14", "RS.15"]),
        ("QUERY: What content system works for Instagram and how do I build skills for it?", ["RS.01", "RS.16"]),
    ]

    for query, expected_pcs in combo_queries:
        # Find matching examples
        summaries = []
        for pc in expected_pcs:
            for t in navigate_examples:
                if pc in t["messages"][2]["content"]:
                    # Extract the summary for this postcode
                    response = t["messages"][2]["content"]
                    lines = response.split("\n")
                    for i, line in enumerate(lines):
                        if pc in line:
                            summary = "\n".join(lines[i:i+3])
                            summaries.append(summary)
                            break
                    break

        if len(summaries) >= 2:
            response = f"POSTCODES: {', '.join(expected_pcs)}\n\n" + "\n\n".join(summaries)
            multi.append({
                "task_type": "navigate",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": query},
                    {"role": "assistant", "content": response},
                ]
            })

    return multi


def augment_navigates(trajectories: list[dict]) -> list[dict]:
    """Rephrase all NAVIGATE queries to create more training data."""
    augmented = []
    navigate_examples = [t for t in trajectories if t["task_type"] == "navigate"]

    for t in navigate_examples:
        query = t["messages"][1]["content"]
        response = t["messages"][2]["content"]

        for rephrased in rephrase_query(query):
            augmented.append({
                "task_type": "navigate",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": rephrased},
                    {"role": "assistant", "content": response},
                ]
            })

    return augmented


EXTRA_SYNTHETIC_DOMAINS = [
    ("HR", "Human Resources", [
        "Hiring Pipeline Stages", "Interview Evaluation Matrix", "Compensation Benchmarking",
        "Performance Review Framework", "Remote Work Policy Template", "Team Health Check",
        "Diversity Metrics Dashboard", "Employee Feedback Loops", "Training Budget Allocation",
        "Exit Interview Analysis",
    ]),
    ("FIN", "Finance", [
        "Cash Flow Forecasting", "Expense Categorization Rules", "Tax Preparation Checklist",
        "Invoice Processing Workflow", "Budget Variance Analysis", "Vendor Payment Terms",
        "Financial Reporting Schedule", "Audit Trail Requirements", "Revenue Recognition Rules",
        "Cost Center Allocation",
    ]),
    ("ENG", "Engineering", [
        "Architecture Decision Records", "Tech Debt Scoring System", "Incident Postmortem Template",
        "Deployment Checklist", "Load Testing Procedures", "API Versioning Strategy",
        "Database Schema Migration", "Feature Flag Management", "On-Call Rotation",
        "Service Level Objectives",
    ]),
    ("PRD", "Product", [
        "Feature Prioritization Framework", "User Story Template", "Sprint Retrospective Format",
        "A/B Test Design Checklist", "Competitive Analysis Template", "Release Notes Format",
        "Customer Feedback Triage", "Roadmap Communication", "Beta Testing Protocol",
        "Success Metrics Definition",
    ]),
]


def generate_extra_synthetic(system_prompt: str) -> list[dict]:
    """Generate more synthetic articles and trajectories."""
    trajectories = []

    for domain_code, domain_name, topics in EXTRA_SYNTHETIC_DOMAINS:
        for i, topic in enumerate(topics, 1):
            postcode = f"{domain_code}.{i:02d}"
            related = [f"{domain_code}.{j:02d}" for j in range(1, len(topics)+1) if j != i][:3]

            body = (
                f"Operational framework for {topic.lower()} in {domain_name.lower()}. "
                f"Covers standard processes, common pitfalls, and measurable outcomes."
            )

            full = (
                f"# {postcode} — {topic}\n\n{body}\n\n"
                f"Sources: synthetic-{domain_code.lower()}\n"
                f"Related: {', '.join(related)}\nConfidence: SYNTHETIC\nCompiled: 2026-04-06"
            )

            # NAVIGATE variants
            queries = [
                f"QUERY: How does {topic.lower()} work?",
                f"QUERY: What's the framework for {topic.lower()}?",
                f"QUERY: Find articles about {topic.lower()}",
                f"QUERY: {topic} best practices",
            ]

            for q in queries:
                trajectories.append({
                    "task_type": "navigate",
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": f"POSTCODES: {postcode}\n\n{postcode} — {topic}\n{body}\nConfidence: SYNTHETIC"},
                    ]
                })

            # RETRIEVE
            trajectories.append({
                "task_type": "retrieve",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"RETRIEVE: {postcode}"},
                    {"role": "assistant", "content": full},
                ]
            })

            # INGEST
            trajectories.append({
                "task_type": "ingest",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"INGEST: New document about {topic.lower()} in {domain_name.lower()}. Covers processes and outcomes."},
                    {"role": "assistant", "content": f"INGEST PLAN:\nDomain: {domain_code}\nAllocated postcode: {postcode}\nTitle: {topic}\nConfidence: SINGLE\nRelated: {', '.join(related)}\n\nDraft:\n{full[:500]}"},
                ]
            })

    return trajectories


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/generated/trajectories.jsonl")
    parser.add_argument("--output", default="data/generated/augmented.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    base = load_jsonl(args.input)
    print(f"Base trajectories: {len(base)}")

    augmented = list(base)

    # 1. Rephrase navigates (4x each)
    nav_rephrases = augment_navigates(base)
    augmented.extend(nav_rephrases)
    print(f"  + {len(nav_rephrases)} navigate rephrases")

    # 2. Negative examples
    negatives = generate_negative_examples(base)
    augmented.extend(negatives)
    print(f"  + {len(negatives)} negative examples")

    # 3. Multi-postcode queries
    multi = generate_multi_postcode_queries(base)
    augmented.extend(multi)
    print(f"  + {len(multi)} multi-postcode queries")

    # 4. Extra synthetic domains
    extra = generate_extra_synthetic(SYSTEM_PROMPT)
    augmented.extend(extra)
    print(f"  + {len(extra)} extra synthetic trajectories")

    # Shuffle
    random.shuffle(augmented)

    # Stats
    task_counts = {}
    for t in augmented:
        task_counts[t["task_type"]] = task_counts.get(t["task_type"], 0) + 1

    print(f"\nTotal: {len(augmented)} trajectories")
    for task, count in sorted(task_counts.items()):
        print(f"  {task}: {count}")

    # Write
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for t in augmented:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    # Train/val split
    split = int(len(augmented) * 0.9)
    train = augmented[:split]
    val = augmented[split:]

    train_path = args.output.replace(".jsonl", "_train.jsonl")
    val_path = args.output.replace(".jsonl", "_val.jsonl")

    with open(train_path, "w", encoding="utf-8") as f:
        for t in train:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for t in val:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(f"\nTrain: {len(train)} → {train_path}")
    print(f"Val:   {len(val)} → {val_path}")
    print(f"File size: {os.path.getsize(args.output) / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
