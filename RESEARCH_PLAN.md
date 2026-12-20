# LIOS Research Plan — from Prompt-Budd wrapper to original AI research system

## Starting point (audited)

Prompt-Budd was a Chrome extension + FastAPI backend + MCP server that wraps LLM APIs
(OpenAI/Gemini/Groq) for: prompt scoring, PII detection, prompt enhancement/template
generation, LLM recommendation, session summary. It is an LLM API wrapper / prompt
generator — explicitly excluded by the research directive. It is preserved unchanged
under `backend/`, `chrome-extension/`, `mcp-server/`.

## Research contribution (target: NeurIPS/ICML/ICLR/ACL/EMNLP)

**LIOS — Latent Instruction Optimization System.**

A learnable, model-agnostic latent instruction space `z ∈ R^d` with:
1. a fixed, model-agnostic featurizer `phi(text)` (bag-of-words over an instruction
   vocabulary + linguistic statistics) — portable across models/tokenizers,
2. a learned projection `z = phi @ W + b` whose primary axis is aligned (ridge
   regression) with measured instruction accuracy → a *performance-aware* latent space,
3. a decoder mapping `z` back to fluent text via nearest/soft retrieval over a fluent
   instruction library,
4. a cheap MLP-ensemble surrogate predicting accuracy from `z`, with UCB acquisition,
5. surrogate-guided evolutionary search in `z-space` under a **matched evaluation budget**.

**Rigorous evaluation protocol:** matched token/compute budgets, cross-model × cross-task
transfer (optimize on model A / task T1; test on held-out T1, unseen task T2, model A
and model B), four negative controls (default / random-library / empty / random-z),
multiple seeds, bootstrap CIs, paired Wilcoxon significance, held-out test data, and an
uncontaminated synthetic Boolean task to rule out instruction-tuning contamination.

**What is NOT claimed:** generalization to 70B+ models; a learned generative text
decoder (retrieval-based, stated as future work); LLM-as-optimizer (excluded by design).

## Hypotheses (recorded in research_records/hypotheses/)

- **H1:** LIOS beats default + all negative controls on same-model held-out, cross-task,
  and cross-model × cross-task conditions, with p < 0.05 (paired Wilcoxon, 5 seeds),
  under matched budgets.
- **H0 (null):** Any LIOS gain is attributable to budget/search variance; under matched
  budgets LIOS is indistinguishable from random search/default.

## Literature gaps addressed (from literature survey)

| Gap in prior work | LIOS response |
|---|---|
| Prompts overfit to one model, no cross-model transfer | Evaluated on Qwen 0.5B AND TinyLlama 1.1B |
| No cross-task transfer | Cross-task source→target pairs tested |
| No matched compute/token budget | Strict n_evals + token cap; optimizer calls near-zero |
| No statistical rigor (single seed, best-of-k) | 5 seeds, bootstrap CIs, Wilcoxon |
| No negative controls | default / random-library / empty / random-z |
| Evaluation leakage / contamination | Uncontaminated synthetic Boolean task |
| No small surrogate; LLM as own evaluator | Tiny MLP-ensemble surrogate, CPU-feasible |
| LLM-as-optimizer infeasible/expensive | Surrogate-guided evolutionary search, no LLM optimizer |

## Hardware & feasibility (CPU-only laptop)

- Intel Core Ultra 7 355 (8c/8t), ~15.6 GB RAM, Intel graphics, **no GPU**
- PyTorch CPU; target models Qwen2.5-0.5B (~494M) and TinyLlama-1.1B (~1.1B)
- Measured: ~660 ms/example for few-shot SST2 on Qwen 0.5B CPU
- No API keys; all models/datasets cached locally; no unauthorized cloud cost

## Experiment scale (pilot → full)

Pilot (validate pipeline): 1 model × 3 ordered task pairs × 3 seeds ≈ 9 experiments.
Full matrix: 2 models × 12 ordered (source≠target) task pairs × 5 seeds = 120 experiments.
Each experiment ≈ 4–6 min at n_evals=25, max_examples=15 → full ≈ overnight.

## Deliverable (not a paper)

Algorithms, models, research infrastructure, and empirical evidence:
- `research/` — config, target wrapper, tasks, latent space, surrogate, optimizer, eval, records, reviewer
- `experiments/` — run_matrix driver, seed_records
- `research_records/` — append-only JSONL: hypotheses, literature, formulations,
  experiments, failed experiments, reviewer objections, open questions
- Raw results preserved incl. unfavorable outcomes

## Success criteria (defensible contribution)

1. LIOS ≥ default + all negative controls on ≥ 2 of 4 transfer conditions, p<0.05.
2. Surrogate reduces target-model evaluations needed vs. random search (ablation).
3. Cross-model transfer (C3/C4) not catastrophically worse than same-model (C1).
4. All results reproducible from `experiments/run_matrix.py` with fixed seeds.
