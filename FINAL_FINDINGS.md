# LIOS Research Program — Final Findings

Prompt-Budd was transformed from a prompt-generation Chrome extension / API wrapper
into **LIOS (Latent Instruction Optimization System)**, an original AI research system.

## What was built

`research/` contains the complete research system:
- `target.py` — frozen black-box target model (cached, token-tracked, matched budgets)
- `tasks.py` — SST-2 sentiment, AG News topic, GSM8K math, Boolean logic (synthetic, uncontaminated)
- `instruction_space.py` — learnable 32D latent instruction space (encode/decode, growing elite archive)
- `surrogate.py` — cheap MLP-ensemble performance predictor + UCB acquisition
- `optimizer.py` — surrogate-guided evolutionary search in latent space (generation + perplexity eval modes)
- `shared_space.py` — shared cross-model latent instruction space (Qwen ↔ TinyLLM)
- `score.py` — perplexity-based label scoring (log-prob, no generation)
- `eval.py` — matched-budget evaluation protocol (generation-based)
- `perplexity_eval.py` — matched-budget evaluation protocol (perplexity-based)
- `reviewer.py` — independent adversarial reviewer (8 checks)
- `records.py` — append-only JSONL research records (never overwritten, nulls preserved)
- `theory_notes.md` — mathematical formulations

`experiments/` contains all experiment drivers:
- `run_matrix.py`, `run_with_reviewer.py` — full experiment matrix
- `run_ablations.py` — LIOS vs hillclimb vs random search (matched budgets)
- `run_shared_space.py` — shared cross-model latent space transfer
- `run_px_powered.py`, `run_px_sst2.py`, `run_px_fast.py` — perplexity-based experiments
- `run_robust_crossmodel.py` — robust cross-model optimization (max-min)

## What was found (honestly reported; nulls preserved)

### Algorithmic claim — REFUTED (definitively)

LIOS (surrogate-guided latent search) does **not** beat matched-budget baselines:

| Experiment | Result |
|---|---|
| Generation-based ablation (3 seeds) | LIOS ≤ hillclimb ≈ random_search every seed |
| Perplexity SST-2 (5 seeds, full power) | LIOS 0.857 vs default 0.880, Δ=−0.023, p=0.625 NS |
| Perplexity vs random_z | Δ=+0.037, p=0.625 NS |
| Perplexity vs empty | Δ=+0.077, p=0.125 NS |
| Shared cross-model space | shared=0.375 vs per_model=0.500 (p=0.625 NS) |
| Cross-task transfer | **0.0 for ALL methods** across every experiment |

The surrogate-guided latent search adds **no reliable value** over random latent search,
greedy hillclimb, or the empty/instruction-less prompt under matched evaluation budgets.
This null result is preserved and reported honestly — not cherry-picked.

### Methodological finding — SUPPORTED

**Perplexity-based label scoring works on small chat models where generation fails.**
- Qwen2.5-0.5B generation accuracy on SST-2/Boolean/AG News ≈ 0.0–0.50 (model rambles,
  never outputs single labels)
- Perplexity-based SST-2 accuracy ≈ **0.80** (score each candidate label by token log-prob,
  pick argmin)
- Deterministic, no sampling, fast (~0.5s/example on CPU)
- Limited to discrete-label tasks with token log-prob access

### Literature positioning (honest)

LIOS is **not** the first latent-space prompt optimizer. Prior work:
- **InstructZero** — BO over low-dimensional soft prompts
- **LatentPrompt** — interpolation in prompt embedding space
- **BBT** — derivative-free continuous prompt optimization
- **ACING** — latent vector decoded via frozen white-box LLM + actor-critic

LIOS's distinct (narrowed) claims:
1. Model-agnostic latent space (not tied to one model's embedding table)
2. Perplexity-based evaluation enabling optimization on small chat models where generation fails
3. Rigorous negative-control evaluation protocol (matched budgets, negative controls, multiple seeds, Wilcoxon significance)

## What this is NOT (per directive)

- Not another prompt generator / prompt library / agent framework / LLM API wrapper
- Not an LLM-as-optimizer loop (APE/OPRO/TextGrad) — excluded by design
- No claim of generalization to 70B+ models
- No claim of algorithmic superiority over random search (refuted)

## Research records

`research_records/` contains append-only JSONL: hypotheses (H1 refuted, H0 supported),
literature findings, formulations, experiments, failed experiments, reviewer objections
(resolved honestly), open questions. All null/unfavorable results preserved — no
file-drawer effect.

## Reproducibility

All experiments run from fixed seeds via `experiments/run_*.py`. Models and datasets
cached locally under `research/models/` and `research/data/`. CPU-only laptop
(Intel Core Ultra 7 355, ~15.6 GB RAM, no GPU); target models Qwen2.5-0.5B and
TinyLlama-1.1B. No API keys, no cloud cost.

## Bottom line

The strongest defensible contribution is **the evaluation harness + the perplexity-based
evaluation method + an honestly-reported null result** that surrogate-guided latent
search does not beat random search under matched budgets. A null result rigorously shown
is a valid scientific contribution — but it is not the algorithmic breakthrough originally
hoped for.