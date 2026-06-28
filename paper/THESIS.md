# Context as World Model: Structured Semantic Addressing for Agent Reasoning

## Abstract

We propose that structured, postcode-addressed context can function as a world model for agents operating in knowledge-intensive domains. A context world model represents state as addressable context, receives typed actions, predicts useful next-state views, and preserves provenance for verification. The prototype in this repository trains a 1.5B parameter model via LoRA fine-tuning on trajectories generated from a postcode-addressed markdown corpus. The current result is a research scaffold, not a finished benchmark claim: evaluation targets include postcode navigation, content faithfulness, ingestion format compliance, structural linting, and missing-context prediction.

## 1. Introduction

### 1.1 The Gap

Three research lines have converged without being connected:

**World models** learn to predict future states from current observations and actions. The field has produced billion-dollar companies (AMI Labs, World Labs) and foundational architectures (JEPA, Dreamer, CWM). All current work targets physical simulation, video generation, or code execution.

**Context engineering** has emerged as the dominant paradigm for production AI agents. Manus treats the filesystem as external memory. Anthropic codifies structured note-taking as agentic memory. Karpathy's LLM Wiki compiles raw sources into an interlinked knowledge base. All treat structured documents as the substrate agents operate on.

**Semantic addressing** assigns deterministic coordinates to knowledge rather than relying on embedding-based retrieval. Postcode systems (LAYER.CONCERN.SCOPE.DIMENSION.DOMAIN) give every piece of knowledge an address that encodes what kind of knowledge lives there — unlike vector embeddings where slot 47 has no meaning, or URIs where the address carries no semantic information.

**The connection this thesis makes explicit:** A postcode-addressed wiki can satisfy the practical role of a world model for knowledge-work agents. It represents states, enables prediction over missing or relevant context, supports planning, and can track transitions with provenance.

### 1.2 Formal Justification

SimuRA (Deng et al., CMU/MBZUAI, 2025) formally proves that natural language constitutes a valid world model representation: "a discrete, hierarchical representation grounded in concepts for planning" that is "complete in general." World-model-based planning achieves up to 124% higher task completion rates than autoregressive baselines.

"From Word to World" (2025) demonstrates that a Qwen2.5-7B model fine-tuned on structured environment trajectories achieves 99.87% exact-match accuracy as a world model for ALFWorld. This proves small models can serve as near-perfect world models for structured domains when given the right training data format.

### 1.3 Biological Precedent

The brain's hippocampal grid cells — originally discovered for spatial navigation — also encode abstract conceptual spaces: social relationships, semantic similarity, temporal sequences (Peer et al., Trends in Cognitive Sciences 2020). The brain literally uses a coordinate system for non-spatial knowledge. Postcode addressing is convergent with biological intelligence.

## 2. The Postcode System

### 2.1 5-Axis Semantic Coordinates

Every article in the knowledge base has an address: `DOMAIN.TYPE.NN` (simplified) or `LAYER.CONCERN.SCOPE.DIMENSION.DOMAIN` (full 5-axis).

The address itself carries information:

- `RS.01` → Research Synthesis, article 1
- `PF.04` → Profile domain, article 4 (validated approaches)
- `AXM.POL.SYS.WHAT.D9` → Axiom layer, Policy concern, System scope, What question, D9 domain

Unlike vector embeddings (lossy, non-deterministic, no structural guarantees), postcodes are:

- **Deterministic** — same address always refers to same knowledge
- **Navigable** — agents can traverse by axis (all articles in RS domain, all articles about policy)
- **Meaningful** — the address encodes what kind of knowledge lives there
- **Composable** — addresses can be combined, filtered, grouped by any axis

### 2.2 Comparison with Existing Systems

| System                | Addressing                  | Semantic Content in Address          |
| --------------------- | --------------------------- | ------------------------------------ |
| Neural Turing Machine | Content + location slots    | No — slot 47 has no meaning          |
| Vector search         | Continuous embeddings       | No — similarity without structure    |
| Knowledge graphs      | URIs, entity IDs            | Minimal — IDs are arbitrary          |
| ByteRover (2026)      | Hierarchical tree           | Partial — tree topology, not grid    |
| **Postcodes**         | 5-axis semantic coordinates | Yes — address encodes knowledge type |

## 3. World Model Properties

A world model must satisfy three properties:

### 3.1 State Representation

The wiki state at time t is the set of populated postcodes and their content. Formally: `S_t = {(postcode_i, content_i, confidence_i, related_i) | i ∈ populated_cells}`.

### 3.2 Action-Conditioned Prediction

Given state S*t and action A (NAVIGATE, INGEST, LINT, QUERY), the model predicts the next state S*{t+1}. For INGEST: which postcodes are created or updated. For LINT: which structural issues are identified. For NAVIGATE: which postcodes are relevant to a query.

### 3.3 Planning Support

Given current state, the model can predict what's missing (PREDICT task), enabling planning of future ingestion. The gap detection capability — identifying which postcodes should exist but don't — is planning in the world model.

## 4. Training

### 4.1 Data Generation

Training data consists of (state, action, result) trajectories generated from a 34-article wiki covering AI agent research, personal profile data, and synthetic business domains. Five task types: NAVIGATE, RETRIEVE, INGEST, LINT, PREDICT. ~20K trajectories total.

### 4.2 Model

LoRA fine-tune on Qwen2.5-1.5B-Instruct. Rank 64, alpha 128. Trained on A100 80GB for ~2 hours. Total cost: ~$4 USD.

### 4.3 Evaluation

- **Navigate accuracy**: [TBD]% exact postcode match, [TBD]% partial match
- **Retrieve accuracy**: [TBD]% content faithfulness
- **Ingest compliance**: [TBD]% correct postcode allocation, [TBD]% format compliance
- **Lint accuracy**: [TBD]% structural issue identification
- **Predict accuracy**: [TBD]% gap identification

## 5. Discussion

### 5.1 What This Is

A proof of concept that structured context satisfies world model requirements and that a small model can learn to operate on it. The postcode system provides the addressing that makes context navigable by agents without embedding-based search.

### 5.2 What This Is Not

A general-purpose world model. A replacement for physical simulation. A competitor to JEPA/Dreamer/CWM in their respective domains. This is a domain-specific world model for structured knowledge — the same way DreamerV3 is a domain-specific world model for RL environments.

### 5.3 Implications

If structured context is a world model, then context engineering IS world model engineering. Every CLAUDE.md file, every agent workspace, every knowledge base is an implicit world model. Making this explicit — with semantic addressing and formal state transitions — opens the same planning and simulation capabilities that physical world models provide, but for knowledge work.

## References

- Ha & Schmidhuber, "World Models" (2018)
- LeCun, "A Path Towards Autonomous Machine Intelligence" (2022)
- Deng et al., "SimuRA" — ArXiv 2507.23773 (2025)
- "From Word to World" — ArXiv 2512.18832 (2025)
- Kahn et al., "CWM" — ArXiv 2510.02387 (Meta FAIR, 2025)
- Peer et al., "Structuring Knowledge with Cognitive Maps and Spaces" — Trends in Cognitive Sciences (2020)
- Karpathy, "LLM Wiki" — Gist (2026)
- Bardes et al., "V-JEPA 2" — ArXiv 2506.09985 (Meta, 2025)
- Hafner et al., "DreamerV3" — Nature (2025)
