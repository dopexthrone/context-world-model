#!/usr/bin/env python3
"""
Context World Model - Training Data Generator

Reads wiki articles from ALEX WIKI and generates training trajectories
in JSONL chat format for fine-tuning.

Usage:
    python generate.py --wiki-path "~/Desktop/ALEX WIKI/wiki" --output data/generated/trajectories.jsonl
"""

import json
import os
import re
import random
import argparse
from pathlib import Path
from typing import Optional

SYSTEM_PROMPT = (
    "You are a context world model. You operate on a postcode-addressed knowledge base "
    "where every article has a semantic address (DOMAIN.TYPE.NN or DOMAIN.NN). "
    "You navigate, retrieve, ingest, and maintain this knowledge base. "
    "Always cite postcodes. Never hallucinate content — if you don't know, say so."
)

# ---------------------------------------------------------------------------
# Article parser
# ---------------------------------------------------------------------------

def parse_article(filepath: str) -> Optional[dict]:
    """Parse a wiki article into structured data."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception:
        return None

    if not content.strip():
        return None

    lines = content.strip().split("\n")

    # Extract title from first H1
    title = ""
    for line in lines:
        if line.startswith("# "):
            title = line[2:].strip()
            break

    # Extract postcode from title (e.g., "RS.01 — How to Build Agent Skills")
    postcode = ""
    if "—" in title:
        postcode = title.split("—")[0].strip()
        title = title.split("—", 1)[1].strip()
    elif " - " in title:
        postcode = title.split(" - ")[0].strip()
        title = title.split(" - ", 1)[1].strip()

    # Extract metadata from footer
    sources = ""
    related = ""
    confidence = ""
    compiled = ""

    for line in lines[-10:]:
        line_lower = line.lower().strip()
        if line_lower.startswith("sources:"):
            sources = line.split(":", 1)[1].strip()
        elif line_lower.startswith("related:"):
            related = line.split(":", 1)[1].strip()
        elif line_lower.startswith("confidence:"):
            confidence = line.split(":", 1)[1].strip()
        elif line_lower.startswith("compiled:"):
            compiled = line.split(":", 1)[1].strip()

    # Extract body (between title and metadata)
    body_lines = []
    in_body = False
    for line in lines:
        if line.startswith("# ") and not in_body:
            in_body = True
            continue
        if in_body:
            if line.lower().startswith(("sources:", "related:", "confidence:", "compiled:")):
                break
            body_lines.append(line)

    body = "\n".join(body_lines).strip()

    # Extract sections (## headers)
    sections = []
    current_section = None
    for line in body_lines:
        if line.startswith("## "):
            if current_section:
                sections.append(current_section)
            current_section = {"heading": line[3:].strip(), "content": ""}
        elif current_section is not None:
            current_section["content"] += line + "\n"
    if current_section:
        sections.append(current_section)

    # Extract key claims (lines starting with ** or containing specific patterns)
    claims = []
    for line in body_lines:
        line_stripped = line.strip()
        if line_stripped.startswith("**") and "**" in line_stripped[2:]:
            claims.append(line_stripped)
        elif line_stripped.startswith("- **") and "**" in line_stripped[4:]:
            claims.append(line_stripped)

    # Determine domain from postcode
    domain = postcode.split(".")[0] if "." in postcode else ""

    return {
        "filepath": filepath,
        "postcode": postcode,
        "title": title,
        "domain": domain,
        "body": body,
        "sections": sections,
        "claims": claims,
        "sources": sources,
        "related": [r.strip() for r in related.split(",") if r.strip()],
        "confidence": confidence,
        "compiled": compiled,
        "full_content": content,
    }


def load_wiki(wiki_path: str) -> list[dict]:
    """Load all wiki articles."""
    articles = []
    wiki = Path(wiki_path)

    for md_file in sorted(wiki.rglob("*.md")):
        # Skip non-article files
        if md_file.name in ("schema.md", "index.md", "log.md", "TEMPLATE.md"):
            continue

        article = parse_article(str(md_file))
        if article and article["postcode"]:
            articles.append(article)

    return articles


# ---------------------------------------------------------------------------
# Trajectory generators
# ---------------------------------------------------------------------------

def make_message(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def generate_navigate(article: dict, all_articles: list[dict]) -> list[dict]:
    """Generate NAVIGATE trajectories — query → relevant postcodes + summaries."""
    trajectories = []

    # Generate queries from the title
    query_templates = [
        f"What do you know about {article['title'].lower()}?",
        f"How does {article['title'].lower()} work?",
        f"Explain {article['title'].lower()}",
        f"Find articles about {article['title'].lower()}",
        f"What postcodes cover {article['title'].lower()}?",
    ]

    # Generate queries from section headings
    for section in article["sections"][:3]:
        heading = section["heading"].lower()
        query_templates.append(f"What does the wiki say about {heading}?")

    # Generate queries from claims
    for claim in article["claims"][:2]:
        # Strip markdown bold
        clean = re.sub(r'\*\*([^*]+)\*\*', r'\1', claim).strip("- ")
        if len(clean) > 20:
            query_templates.append(f"Is it true that {clean[:100]}?")

    # Build related postcodes string
    related_info = ""
    for rel_code in article["related"][:3]:
        for a in all_articles:
            if a["postcode"] == rel_code:
                related_info += f"\n\n{a['postcode']} — {a['title']}\nRelevant because: shares topic domain.\nConfidence: {a['confidence']}"
                break

    # First paragraph or first 200 chars of body as summary
    summary = article["body"][:500].split("\n\n")[0] if article["body"] else article["title"]

    for query in query_templates[:6]:  # Cap at 6 per article
        response = (
            f"POSTCODES: {article['postcode']}"
            + (f", {', '.join(article['related'][:2])}" if article['related'] else "")
            + f"\n\n{article['postcode']} — {article['title']}\n{summary}\nConfidence: {article['confidence']}"
            + related_info
        )

        trajectories.append({
            "task_type": "navigate",
            "messages": [
                make_message("system", SYSTEM_PROMPT),
                make_message("user", f"QUERY: {query}"),
                make_message("assistant", response),
            ]
        })

    return trajectories


def generate_retrieve(article: dict) -> list[dict]:
    """Generate RETRIEVE trajectories — postcode → full content."""
    trajectories = []

    # Full retrieval
    trajectories.append({
        "task_type": "retrieve",
        "messages": [
            make_message("system", SYSTEM_PROMPT),
            make_message("user", f"RETRIEVE: {article['postcode']}"),
            make_message("assistant", article["full_content"]),
        ]
    })

    # Section retrieval
    for section in article["sections"][:3]:
        trajectories.append({
            "task_type": "retrieve",
            "messages": [
                make_message("system", SYSTEM_PROMPT),
                make_message("user", f"RETRIEVE: {article['postcode']} section \"{section['heading']}\""),
                make_message("assistant",
                    f"## {section['heading']}\n\n{section['content'].strip()}\n\n"
                    f"Source: {article['postcode']} — {article['title']}\n"
                    f"Confidence: {article['confidence']}"
                ),
            ]
        })

    return trajectories


def generate_ingest(article: dict, all_articles: list[dict]) -> list[dict]:
    """Generate INGEST trajectories — simulate ingesting a source that would produce this article."""
    trajectories = []

    # Simulate: given a source description, allocate postcode and draft article
    source_desc = (
        f"New source: {article['sources']}\n"
        f"Content summary: {article['body'][:300]}"
    )

    # Get existing postcodes in same domain for context
    domain_postcodes = [a["postcode"] for a in all_articles if a["domain"] == article["domain"]]
    domain_postcodes_str = ", ".join(sorted(domain_postcodes))

    response = (
        f"INGEST PLAN:\n"
        f"Domain: {article['domain']}\n"
        f"Existing postcodes in domain: {domain_postcodes_str}\n"
        f"Allocated postcode: {article['postcode']}\n"
        f"Title: {article['title']}\n"
        f"Confidence: {article['confidence']}\n"
        f"Related: {', '.join(article['related'])}\n\n"
        f"Draft:\n{article['full_content'][:1000]}"
    )

    trajectories.append({
        "task_type": "ingest",
        "messages": [
            make_message("system", SYSTEM_PROMPT),
            make_message("user", f"INGEST: {source_desc}"),
            make_message("assistant", response),
        ]
    })

    return trajectories


def generate_lint(articles: list[dict]) -> list[dict]:
    """Generate LINT trajectories — given a subset of wiki, identify structural issues."""
    trajectories = []

    if len(articles) < 3:
        return trajectories

    # Take random subsets
    for _ in range(min(5, len(articles) // 3)):
        subset_size = random.randint(3, min(8, len(articles)))
        subset = random.sample(articles, subset_size)

        # Build state description
        state = "CURRENT WIKI STATE:\n"
        for a in subset:
            state += f"- {a['postcode']} — {a['title']} | Related: {', '.join(a['related']) or 'none'} | Confidence: {a['confidence']}\n"

        # Find actual issues
        issues = []
        all_postcodes = {a["postcode"] for a in subset}

        for a in subset:
            # Orphan check
            if not a["related"]:
                issues.append(f"ORPHAN: {a['postcode']} has no Related links")

            # Gap check — referenced postcodes not in subset
            for rel in a["related"]:
                if rel not in all_postcodes:
                    issues.append(f"GAP: {a['postcode']} references {rel} which is not in the current set")

            # Confidence check
            if a["confidence"] == "STALE":
                issues.append(f"STALE: {a['postcode']} is marked STALE — needs review")
            elif a["confidence"] == "INFERRED":
                issues.append(f"VERIFY: {a['postcode']} is INFERRED — check if corroborating sources exist")

        if not issues:
            issues.append("No structural issues found in this subset.")

        response = "LINT RESULTS:\n" + "\n".join(f"- {issue}" for issue in issues)

        trajectories.append({
            "task_type": "lint",
            "messages": [
                make_message("system", SYSTEM_PROMPT),
                make_message("user", f"LINT:\n{state}"),
                make_message("assistant", response),
            ]
        })

    return trajectories


def generate_predict(articles: list[dict]) -> list[dict]:
    """Generate PREDICT trajectories — given current state, predict what's missing."""
    trajectories = []

    if len(articles) < 5:
        return trajectories

    # Take subsets and predict gaps
    for _ in range(min(3, len(articles) // 5)):
        subset_size = random.randint(5, min(15, len(articles)))
        subset = random.sample(articles, subset_size)
        excluded = [a for a in articles if a not in subset]

        state = "POPULATED POSTCODES:\n"
        domains_present = set()
        for a in subset:
            state += f"- {a['postcode']} — {a['title']}\n"
            domains_present.add(a["domain"])

        # The "correct" prediction is the excluded articles
        predictions = []
        for a in excluded[:5]:
            predictions.append(
                f"- {a['domain']} domain: missing article on \"{a['title']}\" "
                f"(would connect to {', '.join(a['related'][:2]) or 'standalone'})"
            )

        if not predictions:
            predictions.append("- Coverage appears comprehensive for the current domain set.")

        response = "GAP ANALYSIS:\n" + "\n".join(predictions)

        trajectories.append({
            "task_type": "predict",
            "messages": [
                make_message("system", SYSTEM_PROMPT),
                make_message("user", f"PREDICT: What knowledge is missing?\n{state}"),
                make_message("assistant", response),
            ]
        })

    return trajectories


def generate_domain_queries(articles: list[dict]) -> list[dict]:
    """Generate cross-domain navigation queries."""
    trajectories = []

    # Group by domain
    domains = {}
    for a in articles:
        domains.setdefault(a["domain"], []).append(a)

    # Cross-domain queries
    cross_queries = [
        ("How do agent skills relate to context engineering?", ["RS"]),
        ("What governance patterns apply to multi-agent orchestration?", ["RS"]),
        ("How does Alex prefer to communicate?", ["PF"]),
        ("What are the rules for working with Alex?", ["PF"]),
        ("What memory architectures exist for agents?", ["RS"]),
        ("How should I schedule agent tasks?", ["RS"]),
        ("What are the self-improvement patterns?", ["RS"]),
        ("How do world models relate to agent reasoning?", ["RS"]),
        ("What is the Instagram content system?", ["RS"]),
        ("What cost control patterns exist for OpenClaw?", ["RS"]),
    ]

    for query, target_domains in cross_queries:
        matching = [a for a in articles if a["domain"] in target_domains]
        if not matching:
            continue

        # Find the best 1-3 matches (simple keyword overlap)
        query_words = set(query.lower().split())
        scored = []
        for a in matching:
            title_words = set(a["title"].lower().split())
            body_words = set(a["body"][:500].lower().split())
            overlap = len(query_words & (title_words | body_words))
            scored.append((overlap, a))

        scored.sort(key=lambda x: -x[0])
        top = [a for _, a in scored[:3] if _ > 0] or [scored[0][1]] if scored else []

        if not top:
            continue

        postcodes = ", ".join(a["postcode"] for a in top)
        summaries = "\n\n".join(
            f"{a['postcode']} — {a['title']}\n{a['body'][:200]}\nConfidence: {a['confidence']}"
            for a in top
        )

        trajectories.append({
            "task_type": "navigate",
            "messages": [
                make_message("system", SYSTEM_PROMPT),
                make_message("user", f"QUERY: {query}"),
                make_message("assistant", f"POSTCODES: {postcodes}\n\n{summaries}"),
            ]
        })

    return trajectories


# ---------------------------------------------------------------------------
# Synthetic article generator (for augmentation)
# ---------------------------------------------------------------------------

SYNTHETIC_DOMAINS = [
    ("DEV", "Software Development", [
        "API Design Patterns", "Database Migration Strategies", "CI/CD Pipeline Architecture",
        "Microservices Communication", "Error Handling Best Practices", "Testing Pyramid",
        "Code Review Checklist", "Dependency Management", "Logging and Observability",
        "Security Hardening Checklist",
    ]),
    ("BIZ", "Business Operations", [
        "Customer Onboarding Flow", "Pricing Strategy Framework", "Lead Qualification Process",
        "Invoice Automation", "Client Communication Templates", "Quarterly Review Structure",
        "Churn Prevention Signals", "Upsell Identification Patterns", "Support Ticket Triage",
        "Revenue Forecasting Methods",
    ]),
    ("MKT", "Marketing", [
        "Content Calendar Framework", "SEO Audit Checklist", "Email Sequence Architecture",
        "Social Media Posting Schedule", "Landing Page Conversion Patterns", "Ad Copy Templates",
        "Influencer Outreach Process", "Analytics Dashboard Setup", "Brand Voice Guidelines",
        "Community Building Playbook",
    ]),
    ("OPS", "Operations", [
        "Server Maintenance Schedule", "Backup and Recovery Procedures", "Incident Response Playbook",
        "Cost Monitoring Alerts", "Vendor Evaluation Matrix", "Team Standup Structure",
        "Knowledge Transfer Process", "Onboarding Checklist", "Offboarding Procedures",
        "Compliance Audit Preparation",
    ]),
]


def generate_synthetic_articles() -> list[dict]:
    """Generate synthetic articles for augmentation."""
    articles = []

    for domain_code, domain_name, topics in SYNTHETIC_DOMAINS:
        for i, topic in enumerate(topics, 1):
            postcode = f"{domain_code}.{i:02d}"

            # Generate plausible content
            body = (
                f"Operational patterns for {topic.lower()} in the {domain_name.lower()} domain.\n\n"
                f"## Key Principles\n\n"
                f"The {topic.lower()} follows established patterns from production systems. "
                f"Primary considerations include scalability, maintainability, and cost efficiency.\n\n"
                f"## Implementation\n\n"
                f"Standard implementation involves structured processes with clear ownership, "
                f"defined triggers, and measurable outcomes.\n\n"
            )

            # Build related (connect within domain)
            related_indices = [j for j in range(1, len(topics) + 1) if j != i][:3]
            related = [f"{domain_code}.{j:02d}" for j in related_indices]

            articles.append({
                "postcode": postcode,
                "title": topic,
                "domain": domain_code,
                "body": body,
                "sections": [
                    {"heading": "Key Principles", "content": f"The {topic.lower()} follows established patterns."},
                    {"heading": "Implementation", "content": "Standard implementation involves structured processes."},
                ],
                "claims": [],
                "sources": f"synthetic-{domain_code.lower()}-training-data",
                "related": related,
                "confidence": "SYNTHETIC",
                "compiled": "2026-04-06",
                "full_content": f"# {postcode} — {topic}\n\n{body}\n\nSources: synthetic\nRelated: {', '.join(related)}\nConfidence: SYNTHETIC\nCompiled: 2026-04-06",
            })

    return articles


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate context world model training data")
    parser.add_argument("--wiki-path", default=os.path.expanduser("~/Desktop/ALEX WIKI/wiki"),
                        help="Path to wiki directory")
    parser.add_argument("--output", default="data/generated/trajectories.jsonl",
                        help="Output JSONL file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no-synthetic", action="store_true", help="Skip synthetic augmentation")
    args = parser.parse_args()

    random.seed(args.seed)

    # Load real wiki articles
    print(f"Loading wiki from {args.wiki_path}...")
    real_articles = load_wiki(args.wiki_path)
    print(f"  Loaded {len(real_articles)} articles")

    # Generate synthetic articles for augmentation
    synthetic_articles = []
    if not args.no_synthetic:
        synthetic_articles = generate_synthetic_articles()
        print(f"  Generated {len(synthetic_articles)} synthetic articles")

    all_articles = real_articles + synthetic_articles

    # Generate trajectories
    all_trajectories = []

    # Per-article trajectories
    for article in all_articles:
        all_trajectories.extend(generate_navigate(article, all_articles))
        all_trajectories.extend(generate_retrieve(article))
        all_trajectories.extend(generate_ingest(article, all_articles))

    # Cross-article trajectories (real articles only for quality)
    all_trajectories.extend(generate_lint(real_articles))
    all_trajectories.extend(generate_predict(real_articles))
    all_trajectories.extend(generate_domain_queries(real_articles))

    # Also generate for synthetic
    if synthetic_articles:
        all_trajectories.extend(generate_lint(synthetic_articles))
        all_trajectories.extend(generate_predict(synthetic_articles))

    # Shuffle
    random.shuffle(all_trajectories)

    # Stats
    task_counts = {}
    for t in all_trajectories:
        task_counts[t["task_type"]] = task_counts.get(t["task_type"], 0) + 1

    print(f"\nGenerated {len(all_trajectories)} trajectories:")
    for task_type, count in sorted(task_counts.items()):
        print(f"  {task_type}: {count}")

    # Write output
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for trajectory in all_trajectories:
            f.write(json.dumps(trajectory, ensure_ascii=False) + "\n")

    print(f"\nWritten to {args.output}")
    print(f"File size: {os.path.getsize(args.output) / 1024 / 1024:.1f} MB")

    # Write train/val split
    split_point = int(len(all_trajectories) * 0.9)
    train_data = all_trajectories[:split_point]
    val_data = all_trajectories[split_point:]

    train_path = args.output.replace(".jsonl", "_train.jsonl")
    val_path = args.output.replace(".jsonl", "_val.jsonl")

    with open(train_path, "w", encoding="utf-8") as f:
        for t in train_data:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for t in val_data:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(f"Train: {len(train_data)} examples → {train_path}")
    print(f"Val:   {len(val_data)} examples → {val_path}")


if __name__ == "__main__":
    main()
