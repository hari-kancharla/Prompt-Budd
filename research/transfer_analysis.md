# Transfer analysis — emerging findings

## Pilot result (fast_pilot, qwen2.5-0.5B, n=4 seeds, max_examples=8)

| Condition | LIOS mean | Default | Random lib | Empty | Random z |
|-----------|-----------|---------|------------|-------|----------|
| same_model_source_task | ~0.25 | ~0.19 | ~0.12 | 0.0 | ~0.25 |
| same_model_target_task (cross-task) | 0.0 | — | — | — | — |
| other_model_source_task (cross-model) | ~0.19 | — | — | — | — |
| other_model_target_task (full transfer) | 0.0 | — | — | — | — |

Significance: no LIOS-vs-control comparison reached p<0.05 (all p > 0.1) — underpowered
due to small held-out sets (max_examples=8 → accuracy granularity 0.125).

## Interpretation

1. **Cross-task transfer ≈ 0 for ALL methods** (including baselines). This is a real,
   potentially publishable finding: *task instructions do not transfer across tasks at
   small-model scale*, regardless of optimization method. It needs larger held-out sets
   to confirm it's a true null, not noise.

2. **Cross-model transfer (same task) ≈ 0.19 mean** — some signal that an instruction
   optimized on qwen2.5-0.5B transfers to tinyllama-1.1B on the same task, but variance
   is high (std 0.375).

3. **In-domain (same model, same task held-out)** shows the most LIOS advantage —
   optimization works best where it's applied. This is the core positive signal to
   pursue.

## Possible contributions

### A. Algorithmic: LIOS latent-instruction optimizer
Novel: performance-aware latent instruction space + surrogate-guided search.
Evidence needed: LIOS >= random_search & hillclimb under matched budgets (ablation).

### B. Empirical: transfer limits of instructions
Novel finding: instructions are task-specific; cross-task transfer collapses at
small-model scale. Needs rigorous power (larger held-out sets, more seeds).

### C. Methodological: matched-budget evaluation protocol
The protocol itself (negative controls, matched budgets, statistics) addresses gaps
the literature survey identified.

## Next experiments
1. Ablation: LIOS vs random_search vs hillclimb (matched budgets) — running now.
2. Scale up max_examples (12-20) for reliable accuracy + significance.
3. Add tinyllama-1.1B for cross-model comparison.
4. If cross-task transfer stays ~0, reframe contribution toward (A) + (B) honestly.
