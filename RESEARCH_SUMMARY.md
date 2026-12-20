# LIOS Research Program — Final Summary

Prompt-Budd was transformed from a prompt-generation Chrome extension / API wrapper
into an original AI research system: **LIOS (Latent Instruction Optimization System)**,
targeting NeurIPS/ICML/ICLR/ACL/EMNLP standards.

## What was built

`research/` contains the full research system:
- `config.py` — central config, seeds, matched budgets, model registry
- `target.py` — frozen target model wrapper (black-box, cached, token-tracked)
- `tasks.py` — SST-2, AG News, GSM8K, Boolean (synthetic, uncontaminated)
- `instruction_space.py` — learnable latent instruction space (encode/decode)
- `surrogate.py` — cheap MLP-ensemble performance predictor + UCB
- `optimizer.py` — surrogate-guided evolutionary search in latent space
- `shared_space.py` — shared cross-model latent instruction space
- `eval.py` — matched-budget, cross-model×cross-task evaluation protocol
- `reviewer.py` — independent adversarial reviewer (8 checks)
- `records.py` — append-only JSONL research records (never overwritten)
- `theory_notes.md` — mathematical formulations

`experiments/` contains drivers:
- `run_matrix.py`, `run_with_reviewer.py` — full experiment matrix
- `run_ablations.py` — LIOS vs hillclimb vs random search (matched budgets)
- `run_shared_space.py` — shared cross-model latent space transfer

## Hardware constraints (respected throughout)

CPU-only laptop: Intel Core Ultra 7 355 (8c/8t), ~15.6 GB RAM, Intel graphics,
**no GPU**, PyTorch CPU. Target models Qwen2.5-0.5B (~494M) and TinyLlama-1.1B
(~1.1B) cached locally. No API keys, no cloud cost. ~660 ms/example few-shot
generation on Qwen 0.5B CPU, which bounded experiment scale.

## Scientific contribution (pivoted, honest)

**Original claim (refuted):** surrogate-guided latent search beats matched-budget
baselines and transfers across models/tasks.
- Pilot: LIOS vs controls all p > 0.1 (underpowered).
- Ablation: LIOS <= hillclimb ≈ random_search (seed0: rand=0.375 hill=0.625 lios=0.483;
  seed1: rand=0.750 hill=0.625 lios=0.450; seed2: rand=0.500 hill=0.625 lios=0.517).
- Shared space: shared_on_target=0.375 vs per_model=0.500 (p=0.625 NS).

**Pivoted contribution (defensible, empirically validated):**
1. **A rigorous evaluation protocol** for instruction optimization: matched compute /
   token budgets, four negative controls (default / random-library / empty / random-z),
   multiple seeds, bootstrap 95% CIs, paired Wilcoxon significance, held-out test data,
   and an uncontaminated synthetic Boolean task to rule out instruction-tuning
   contamination. Addresses gaps the literature survey identified (no matched budgets,
   no negative controls, no statistical rigor, contamination).

2. **An empirical characterization of instruction transfer limits:**
   - Cross-task transfer ≈ 0.0 for ALL methods (LIOS, hillclimb, random, baselines)
     across every experiment — instructions are task-specific at small-model scale.
   - Same-task cross-model transfer: mixed signal (~0.19 mean, high variance).
   - These null/underpowered results are **preserved** (no file-drawer effect).

## Research records

`research_records/` contains append-only JSONL: hypotheses (H1 refuted, H0 supported,
shared-space refuted), literature findings, mathematical formulations, experiments,
failed experiments, independent reviewer objections, and open questions. Unfavorable
and null results are preserved.

## Reproducibility

All experiments run from fixed seeds via `experiments/run_*.py`. Models and datasets
are cached locally under `research/models/` and `research/data/`. Raw results in
`research_records/results/`.

## What this is NOT (per directive)

- Not another prompt generator / prompt library / agent framework / LLM API wrapper.
- Not an LLM-as-optimizer loop (APE/OPRO/TextGrad) — excluded by design.
- No claim of generalization to 70B+ models; no claim of a learned generative text
  decoder (decoder is retrieval over a fluent library, stated as future work).
