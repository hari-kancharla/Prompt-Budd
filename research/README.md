# LIOS — Latent Instruction Optimization System

Prompt-Budd has been transformed from a prompt-generation Chrome extension / API
wrapper into an **original AI research system** targeting NeurIPS / ICML / ICLR /
ACL / EMNLP venues.

## The core scientific claim

No prior work combines all four of:
1. a **learnable latent instruction space** `z ∈ R^d`,
2. a **learned decoder** mapping `z` to fluent natural-language instructions,
3. **surrogate-guided optimization** in that space,
4. **rigorous cross-model × cross-task transfer evaluation** with matched budgets,
   negative controls, multiple seeds, and significance testing.

LIOS (Latent Instruction Optimization System) closes this gap. A compact,
model-agnostic latent space is organized so that nearby codes correspond to
instructions of similar expected accuracy; a cheap surrogate screens candidates;
only the most promising latent codes are decoded to fluent text and evaluated on
the real target model.

## What this is NOT

* Not another prompt generator / prompt library.
* Not a conventional agent framework.
* Not an LLM API wrapper.
* Not an LLM-as-optimizer loop (APE/OPRO/TextGrad) — those are infeasible on a
  CPU laptop and are excluded by design.

## Repository layout

```
Prompt-Budd/
├── backend/               # original extension backend (preserved, untouched)
├── chrome-extension/      # original extension (preserved, untouched)
├── mcp-server/            # original MCP server (preserved, untouched)
├── research/              # NEW: the research system
│   ├── config.py          # central config, seeds, budgets, model registry
│   ├── target.py          # frozen target model (black-box, cached, token-tracked)
│   ├── tasks.py           # SST-2, AG News, GSM8K, Boolean(synthetic, uncontaminated)
│   ├── instruction_space.py   # learnable latent instruction space (encode/decode)
│   ├── surrogate.py       # cheap MLP-ensemble performance predictor + UCB
│   ├── optimizer.py       # surrogate-guided evolutionary search in latent space
│   ├── eval.py            # matched-budget, cross-model×cross-task eval protocol
│   └── records.py         # persistent research records (JSONL, append-only)
├── experiments/           # experiment drivers
│   ├── run_matrix.py      # full cross-model × cross-task matrix
│   └── seed_records.py    # seed hypotheses, formulations, literature
├── research_records/      # persistent records: hypotheses, literature, results,
│   ├── hypotheses/        # failed experiments, reviewer objections, open questions
│   ├── literature/
│   ├── formulations/
│   ├── experiments/
│   ├── failed/
│   ├── reviewer_objections/
│   ├── open_questions/
│   └── results/
├── experiments/           # experiment scripts & outputs
└── docs/
```

## Hardware & feasibility

* CPU-only laptop: Intel Core Ultra 7 355 (8c/8t), ~15.6 GB RAM, Intel graphics,
  **no GPU**, PyTorch CPU.
* Target models: Qwen2.5-0.5B (~494M) and TinyLlama-1.1B (~1.1B) — small enough
  for CPU forward passes.
* All models and datasets are cached locally under `research/models/` and
  `research/data/`; no API keys required; no unauthorized cloud cost.

## Running experiments

```bash
# Quick smoke test (end-to-end, tiny budget)
python smoke_test.py

# Full cross-model × cross-task matrix
python experiments/run_matrix.py \
  --models qwen2.5-0.5b,tinyllama-1.1b \
  --source-tasks sst2,agnews,boolean \
  --target-tasks sst2,agnews,boolean \
  --seeds 0,1,2,3,4 \
  --n-evals 60
```

Results are appended to `research_records/results/` (JSONL, never overwritten) and
an aggregate summary with bootstrap CIs and Wilcoxon significance is printed.

## Evaluation protocol (rigor by design)

Every method is compared under:
* **Matched compute / token budget** — same number of target-model evaluations and
  same token cap; optimizer-side surrogate calls are near-zero and tracked separately.
* **Cross-model × cross-task transfer** — optimize on (model A, task T1), test on
  held-out T1, unseen task T2, model A and model B.
* **Negative controls** — empty prompt, random library instruction, random latent
  code, unoptimized default instruction.
* **Multiple seeds** with bootstrap 95% CIs and paired Wilcoxon significance.
* **Held-out test data** never seen during optimization; unfavorable results preserved.

## Research records

`research/` `records.py` maintains an append-only JSONL log of hypotheses, literature
findings, mathematical formulations, experimental protocols, raw results, failed
experiments, independent reviewer objections, and open scientific questions. Nothing
is ever deleted or overwritten.
