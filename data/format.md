# Training Data Format

## The Core Insight

A world model learns: given state S and action A, predict next state S'.

For a context world model:

- **State** = which postcodes exist, what they contain, what's connected
- **Action** = a query, an ingest, a navigation, a gap detection
- **Result** = the correct response (content, new postcodes, identified gaps)

## Data Format

Each training example is a JSON object in JSONL format with a `messages` array following the chat template standard (compatible with Qwen, SmolLM, Llama fine-tuning).

```json
{
  "task_type": "navigate",
  "messages": [
    {
      "role": "system",
      "content": "You are a context world model. You operate on a postcode-addressed knowledge base where every article has a semantic address (DOMAIN.TYPE.NN). You navigate, retrieve, ingest, and maintain this knowledge base. Always cite postcodes. Never hallucinate content — if you don't know, say so."
    },
    {
      "role": "user",
      "content": "QUERY: How should I structure agent skills?"
    },
    {
      "role": "assistant",
      "content": "POSTCODES: RS.01, RS.02\n\nRS.01 — How to Build Agent Skills\nKey points: 11 rules (one skill per task, under 500 lines, gotchas over instructions, no persona, triggers must be loud). Folder structure: main.md + examples.md + context files. Three-level progressive disclosure (metadata → body → bundled references).\nConfidence: PROVEN\n\nRS.02 — First Principles of Agent Context\nRelevant principles: P6 (gotchas over instructions), P10 (one skill one task), P11 (dispatcher at scale).\nConfidence: PROVEN"
    }
  ]
}
```

## Five Task Types

### 1. NAVIGATE (query → postcodes + summaries)

Given a natural language question, return relevant postcodes with content summaries.

### 2. RETRIEVE (postcode → full content)

Given a specific postcode, return the article content.

### 3. INGEST (source description → postcode allocation + article draft)

Given a description of a new source, determine which domain it belongs to, allocate a postcode, draft the article structure.

### 4. LINT (current state → identified issues)

Given a set of populated postcodes, identify: orphans (no Related links), gaps (referenced but missing postcodes), stale articles, potential contradictions.

### 5. PREDICT (partial state → what's missing)

Given the current wiki state, predict what knowledge domains are underrepresented, what articles should exist but don't.

## Generation Strategy

Source data: wiki articles from ~/Desktop/ALEX WIKI/wiki/
Each article generates multiple training examples across task types.
Target: 15,000-25,000 examples total.

| Task Type | Examples per Article                    | Total (34 articles) | Augmentation                      |
| --------- | --------------------------------------- | ------------------- | --------------------------------- |
| NAVIGATE  | 5-10 queries per article                | ~250                | Rephrase queries 3x = ~750        |
| RETRIEVE  | 1 per article                           | ~34                 | Partial retrieval variants = ~100 |
| INGEST    | 2-3 per article (simulate re-ingestion) | ~90                 | Synthetic sources = ~5,000        |
| LINT      | 1 per 5-article subset                  | ~50                 | Permuted subsets = ~500           |
| PREDICT   | 1 per 10-article subset                 | ~20                 | Permuted subsets = ~200           |

Subtotal from wiki: ~6,650

Additional synthetic generation:

- Generate ~8,000 synthetic postcode articles across varied domains
- Generate ~5,000 cross-domain navigation queries
- Total target: ~20,000 examples

## Quality Requirements

- Every NAVIGATE response must cite real postcodes that exist in the training set
- Every RETRIEVE response must match the actual article content
- Every INGEST response must follow schema.md rules (postcode format, confidence tags, sources line)
- LINT responses must identify real structural issues
- No hallucinated postcodes, no invented content
