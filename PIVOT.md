# PIVOT — from algorithmic-superiority claim to transfer-limit characterization

## What failed (preserved as unfavorable results)

1. **H1 refuted:** LIOS surrogate-guided latent search does NOT beat matched-budget
   hillclimb or random search. Ablation: seed0 rand=0.375 hill=0.625 lios=0.483;
   seed1 rand=0.750 hill=0.625 lios=0.450; seed2 rand=0.500 hill=0.625 lios=0.517.
   The surrogate adds no value over greedy hillclimb at this scale.
2. **H0 supported:** no LIOS-vs-control comparison reached significance (all p > 0.1)
   at small scale (n=4 seeds, max_examples=4-8).

## New primary contribution direction

**A rigorous empirical characterization of LLM instruction transfer limits:**
- Cross-task transfer ≈ 0.0 for ALL methods (LIOS, hillclimb, random, baselines)
- Same-task cross-model transfer ≈ 0.19 mean (high variance)
- Backed by negative controls, matched budgets, multiple seeds, bootstrap CIs,
  Wilcoxon significance, uncontaminated synthetic Boolean task

This addresses a genuine literature gap: "no standardized transfer benchmarks",
"single-model overfitting", "prompts don't transfer across models/tasks".

## Secondary (method to try, not claim)

**Model-agnostic shared latent instruction space:** one z space shared across Qwen
and TinyLlama (same featurizer, projection fit on cross-model data). Test whether
instructions found via the shared space transfer better across models than
per-model optimization. Genuinely novel — no prior work builds a single latent
instruction space decodable to text and portable across models AND tasks.

## Decision rule

- If shared-latent cross-model transfer > per-model cross-model transfer
  significantly → algorithmic contribution (shared latent space).
- Regardless → empirical contribution (transfer-limit characterization) stands on
  its own, honestly reported with null results preserved.

## Next experiments

1. Implement shared cross-model latent space (fit W on Qwen + TinyLlama data).
2. Run properly-powered transfer study: 2 models × ordered task pairs × 5 seeds,
   max_examples=20 for reliable accuracy, matched budgets.
3. Report all results incl. nulls.
