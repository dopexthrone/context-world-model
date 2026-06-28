# Architecture

Context World Model treats structured context as state.

## Kernel

```yaml
kernel:
  subject: context_as_world_model
  state: postcode_addressed_context
  action: typed_context_operation
  transition: proposed_next_state
  proof: provenance_and_eval_record
```

## Graph

```mermaid
flowchart LR
  S[State: postcode corpus] --> A[Action]
  A --> M[Model]
  M --> P[Prediction]
  P --> V[Verifier]
  V --> N[Next state candidate]
  N --> L[Ledger]
  L --> S
```

## Typed Actions

```yaml
actions:
  NAVIGATE:
    receives: query
    emits: ranked_postcodes
    checks: address_relevance
  RETRIEVE:
    receives: postcode
    emits: article_or_section
    checks: content_faithfulness
  INGEST:
    receives: source_material
    emits: target_address_and_draft
    checks: format_and_domain_fit
  LINT:
    receives: current_corpus
    emits: gaps_or_inconsistencies
    checks: structural_validity
  PREDICT:
    receives: populated_state
    emits: missing_next_state_candidates
    checks: usefulness_and_traceability
```

## Artifact Flow

```text
postcode corpus
  -> trajectory generator
  -> train/validation JSONL
  -> LoRA fine-tune
  -> context-world-model candidate
  -> evaluation report
  -> promoted model card
```

## Verification Boundary

The model may propose a next state.

The model may not promote that state to truth.

Promotion requires an external verifier:

- exact postcode match
- content-faithfulness check
- format-compliance check
- provenance present
- unresolved residue preserved
