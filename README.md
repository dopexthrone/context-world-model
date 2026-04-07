# Context World Model

**The first model trained to treat structured context as a world model.**

A fine-tuned 1.5B parameter language model that navigates, retrieves, ingests, and maintains a postcode-addressed knowledge base — predicting state transitions over structured context rather than pixels or tokens.

## The Thesis

Nobody has published the connection between three converging fields:

1. **World models** predict future states from current state + action (Ha & Schmidhuber 2018, LeCun JEPA 2022, Dreamer, CWM)
2. **Context engineering** treats structured files as the substrate agents operate on (Manus, Anthropic, Karpathy wiki)
3. **Semantic addressing** gives knowledge deterministic coordinates rather than embedding-based retrieval (postcodes, grid cells)

**A postcode-addressed wiki IS a world model.** It represents states (content at addresses), enables prediction (what's missing), supports planning (what to ingest next), and tracks transitions (operations log). SimuRA (CMU, 2025) formally proved natural language is a valid world model representation. "From Word to World" (2025) showed 7B models achieve 99.87% accuracy as world models for structured domains.

This project trains a small model to be the first purpose-built context world model.

## Architecture

```
Base model:  Qwen2.5-1.5B-Instruct (MIT license)
Method:      LoRA fine-tune (rank 64, alpha 128)
Data:        ~20K trajectories generated from 34 wiki articles + synthetic augmentation
Tasks:       NAVIGATE, RETRIEVE, INGEST, LINT, PREDICT
Eval:        Postcode accuracy, content faithfulness, format compliance
Training:    ~2 hours on A100 80GB (~$4 USD)
```

## The 5-Axis Postcode System

Every piece of knowledge has a deterministic address: `DOMAIN.TYPE.NN`

| Domain | Scope                            |
| ------ | -------------------------------- |
| RS     | Research Synthesis               |
| PF     | Personal Profile                 |
| ML     | Motherlabs                       |
| AI     | AI Research                      |
| PJ     | Projects                         |
| DEV    | Software Development (synthetic) |
| BIZ    | Business Operations (synthetic)  |
| MKT    | Marketing (synthetic)            |
| OPS    | Operations (synthetic)           |

## Five Task Types

| Task         | Input                  | Output                                   |
| ------------ | ---------------------- | ---------------------------------------- |
| **NAVIGATE** | Natural language query | Relevant postcodes + summaries           |
| **RETRIEVE** | Postcode address       | Full article content                     |
| **INGEST**   | Source description     | Postcode allocation + article draft      |
| **LINT**     | Current wiki state     | Structural issues (orphans, gaps, stale) |
| **PREDICT**  | Populated postcodes    | What knowledge is missing                |

## Quick Start

### 1. Generate training data

```bash
pip install pyyaml
python data/generate.py --wiki-path ~/Desktop/ALEX\ WIKI/wiki
```

### 2. Train (RunPod A100)

```bash
pip install -r train/requirements.txt
python train/train.py --config train/config.yaml
```

### 3. Train (local RTX 3060)

```bash
python train/train.py --config train/config.yaml --batch-size 1 --grad-accum 16
```

### 4. Evaluate

```bash
python eval/evaluate.py --model checkpoints/cwm-v1-merged --val data/generated/trajectories_val.jsonl
```

## Project Structure

```
context-world-model/
├── README.md                  this file
├── data/
│   ├── format.md              training data format specification
│   ├── generate.py            trajectory generator (wiki → JSONL)
│   └── generated/             output directory (gitignored)
├── train/
│   ├── config.yaml            training hyperparameters
│   ├── train.py               LoRA fine-tuning script
│   └── requirements.txt       Python dependencies
├── eval/
│   └── evaluate.py            evaluation on held-out data
├── model/
│   └── MODEL_CARD.md          model documentation (post-training)
└── paper/
    └── THESIS.md              the publishable thesis
```

## Cost

| Hardware                   | Time          | Cost     |
| -------------------------- | ------------- | -------- |
| RunPod A100 80GB           | ~2 hours      | ~$4 USD  |
| RunPod H100                | ~1 hour       | ~$4 USD  |
| Local RTX 3060 12GB        | ~8-12 hours   | Free     |
| Total with 3 training runs | ~6 hours A100 | ~$12 USD |

## Related Work

- [SimuRA](https://arxiv.org/abs/2507.23773) — natural language as discrete latent space for world models
- [From Word to World](https://arxiv.org/abs/2512.18832) — 7B model as 99.87% accurate world model
- [CWM](https://arxiv.org/abs/2510.02387) — Meta FAIR's code world model with execution tracing
- [Karpathy LLM Wiki](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f) — compilation architecture for knowledge
- [V-JEPA 2](https://arxiv.org/abs/2506.09985) — prediction in representation space, not pixel space

## License

MIT

## Author

Alex Roze — [alexrozex](https://github.com/alexrozex)
