# HANDOFF — Context World Model Training Session

_Read this file first in the new Claude Code session on the Ubuntu PC._

---

## What This Is

A training pipeline for the first context world model — a 1.5B parameter model fine-tuned to navigate, retrieve, ingest, and maintain a postcode-addressed knowledge base.

**Repo:** `alexrozex/context-world-model` (private)
**Wiki:** `alexrozex/alex-wiki` (private) — the source data for training trajectory generation

## What's Done

1. Training data format defined (5 task types: NAVIGATE, RETRIEVE, INGEST, LINT, PREDICT)
2. Trajectory generator built (`data/generate.py` + `data/augment.py`)
3. 2,803 trajectories generated from 34 wiki articles + 40 synthetic articles + augmentation
4. LoRA training script (`train/train.py`) — targets Qwen2.5-1.5B-Instruct
5. Eval script (`eval/evaluate.py`) — measures postcode accuracy, content faithfulness, format compliance
6. Training config (`train/config.yaml`) — ready for A100 or local RTX 3060
7. Thesis draft (`paper/THESIS.md`) — publishable with [TBD] result placeholders

## What Needs To Happen

### Step 1: Clone repos

```bash
git clone https://github.com/alexrozex/context-world-model.git
git clone https://github.com/alexrozex/alex-wiki.git
```

### Step 2: Generate fresh training data (uses wiki as source)

```bash
cd context-world-model
pip install pyyaml
python data/generate.py --wiki-path ../alex-wiki/wiki
python data/augment.py
```

### Step 3: Install training deps

```bash
pip install -r train/requirements.txt
```

### Step 4: Train locally (RTX 3060, ~8-12 hours) OR on RunPod

```bash
# Local
python train/train.py --config train/config.yaml --batch-size 1 --grad-accum 16

# RunPod A100 (~2 hours, ~$4 USD)
python train/train.py --config train/config.yaml
```

### Step 5: Evaluate

```bash
python eval/evaluate.py --model checkpoints/cwm-v1-merged --val data/generated/augmented_val.jsonl
```

### Step 6: If results are good, push model to HuggingFace

```bash
huggingface-cli login
# Upload merged model to alexroze/context-world-model-v1
```

## RunPod Setup (if using)

1. Go to runpod.io → deploy A100 80GB pod
2. Use template: `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`
3. Attach 50GB volume
4. Clone repo, install deps, run train.py
5. Download merged checkpoint when done

**Budget:** $100-150 CAD total. A100 costs ~$1.50/hr USD. Budget allows 15-25 training runs.

## The Thesis (Why This Matters)

Nobody has published the connection between structured context and world models:

1. **SimuRA** (CMU, 2025) — formally proves natural language is valid world model representation
2. **"From Word to World"** (2025) — 7B model achieves 99.87% as world model for structured domains
3. **CWM** (Meta FAIR, 2025) — execution tracing as world model for code
4. **Karpathy Wiki** (2026) — compilation architecture for knowledge
5. **This project** — postcode-addressed markdown as world model for agent reasoning

The gap: nobody connected these. We're first.

## Previous Training Attempt

Alex trained a 1.7B model previously (location: likely this Ubuntu PC or RunPod). That attempt didn't converge — the data format wasn't right. This pipeline fixes the data format with proper (state, action, result) trajectories instead of raw content.

**Check for previous artifacts:**

```bash
find ~ -name "*.safetensors" -o -name "*.gguf" -o -name "adapter_config.json" 2>/dev/null
find ~ -name "training_args.bin" -o -name "trainer_state.json" 2>/dev/null
```

## Key Architecture Insight (from Feb 19, 2026 session)

The postcode schema isn't just a data format — it's the skeleton of a latent space:

| Text Format               | Model Architecture                                               |
| ------------------------- | ---------------------------------------------------------------- |
| Postcode string           | 5-dimensional learned embedding (vector position)                |
| Fill state (filled/empty) | Activation level at coordinate                                   |
| Connection arrows         | Trained attention paths                                          |
| Axioms                    | Loss functions shaping weights                                   |
| Provenance chain          | Structural constraint — untraced output geometrically impossible |

The model doesn't generate-then-check. Validity is structural. An untraced output = a pixel outside the spatial grid in a CNN — the architecture prevents it.

**Training data path:** Big LLM produces coordinate maps → each successful compilation = training example → small model learns to produce maps natively → F(F) ~ F (compiler generates its own successor's training data).

## Hardware on This Machine

- Ubuntu PC, RTX 3060, 60GB RAM, RAID1 NVMe
- Ollama installed (for local inference testing post-training)
- Tailscale: 100.85.57.121

## Files to Read in Order

1. This file (HANDOFF.md)
2. README.md — project overview
3. data/format.md — training data specification
4. train/config.yaml — training hyperparameters
5. paper/THESIS.md — the publishable thesis
