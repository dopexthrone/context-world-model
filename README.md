# Context World Model

Structured context can act as a world model for agents.

This repository is the thesis and prototype for a context-world-model training loop: a small model learns to navigate, retrieve, ingest, lint, and predict over a postcode-addressed knowledge base. The target domain is not physical simulation. The target domain is agent memory, planning, and verification over structured context.

## Abstract

Agents already operate inside structured context: repository files, notes, specs, memory ledgers, issue threads, run logs, and task artifacts. This project treats those structures as state, then trains and evaluates model behavior over explicit state transitions.

The central claim is narrow:

```text
context engineering becomes world-model engineering
when context has addressable state, typed actions, transition records,
planning queries, and verification boundaries.
```

The prototype uses postcode-addressed markdown as the state substrate. A model receives current state plus an action and must emit the next useful state view: relevant addresses, retrieved content, proposed ingestion slots, structural gaps, or missing knowledge.

## Repository Role

This repo owns the research claim and training prototype.

- `paper/THESIS.md` defines the thesis.
- `data/` generates trajectories from a postcode-addressed corpus.
- `train/` contains the LoRA fine-tuning path.
- `eval/` contains the held-out evaluation harness.
- `docs/ARCHITECTURE.md` maps the state/action/transition graph.

Related repos in the public spine:

- `mc-v2`: semantic compiler harness.
- `motherforge`: governed runtime-pack compiler kernel.
- `alex-station`: QRPT interface and prompt-tree proof surface.

## System Graph

```mermaid
flowchart TD
  A[Structured context corpus] --> B[Postcode state graph]
  B --> C[Trajectory generator]
  C --> D[Training JSONL]
  D --> E[LoRA fine-tune]
  E --> F[Context world model]
  F --> G[NAVIGATE]
  F --> H[RETRIEVE]
  F --> I[INGEST]
  F --> J[LINT]
  F --> K[PREDICT]
  G --> L[Agent planning support]
  H --> L
  I --> L
  J --> L
  K --> L
```

## State Model

```yaml
state:
  address:
    function: deterministic_coordinate
    example: RS.25
  content:
    function: knowledge_at_coordinate
  provenance:
    function: source_and_revision_trace
  confidence:
    function: trust_boundary
  relations:
    function: navigable_edges

action:
  navigate:
    input: natural_language_query
    output: ranked_addresses
  retrieve:
    input: postcode
    output: content_with_source
  ingest:
    input: source_or_note
    output: proposed_address_and_article
  lint:
    input: current_state
    output: structural_gaps
  predict:
    input: populated_state
    output: missing_or_next_useful_state
```

## Current Prototype

```text
base model: Qwen2.5-1.5B-Instruct
method: LoRA fine-tune
data: trajectory JSONL generated from postcode-addressed markdown
tasks: NAVIGATE, RETRIEVE, INGEST, LINT, PREDICT
eval: postcode accuracy, content faithfulness, format compliance
status: research prototype
```

## Quick Start

Generate trajectories:

```bash
pip install pyyaml
python data/generate.py --wiki-path /path/to/postcode-wiki
```

Train:

```bash
pip install -r train/requirements.txt
python train/train.py --config train/config.yaml
```

Evaluate:

```bash
python eval/evaluate.py --model checkpoints/cwm-v1-merged --val data/generated/trajectories_val.jsonl
```

## Claim Boundaries

This is:

- a research prototype
- a context-engineering thesis
- a training-data and evaluation scaffold
- a bridge between world models, agent memory, and semantic addressing

This is not yet:

- a general-purpose world model
- a finished benchmark result
- a production agent memory service
- a claim that vector retrieval is obsolete

## License

Source-available, all rights reserved. See `LICENSE`, `NOTICE`, and `PROVENANCE.md`.

The code and writing are public for reading, inspection, citation, and non-commercial evaluation. Commercial use, redistribution, model training on the contents, hosted-service reuse, and relicensing require written permission from Alex Roze / Motherlabs.
