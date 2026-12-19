# Theoretical foundations — LIOS

## Problem statement

Given a frozen target language model M, a task T with training data D_train and a
held-out test set D_test, find an instruction text p that maximizes expected
accuracy:

    J(p) = E_{(x,y)~D_test} [ acc( M(p, fewshot, x), y ) ]

J is a black-box, non-differentiable, noisy function over the enormous discrete
text space. Querying M is expensive (CPU forward passes). We seek a sample-efficient
optimizer that (a) finds high-J instructions and (b) produces instructions that
transfer across held-out tasks and across model families.

## Latent instruction space

Let phi: text -> R^F be a fixed, model-agnostic featurizer (bag-of-words over an
instruction vocabulary plus six linguistic statistics). phi is identical regardless
of which target model is used, so the latent space is portable across models and
tokenizers.

Let W in R^{F x d}, b in R^d (d = LATENT_DIM, e.g. 32). The latent code of an
instruction p is:

    z(p) = phi(p) @ W + b   in R^d

Decode maps z back to fluent text by nearest / soft top-k retrieval over a library
L of fluent instructions, measured by cosine similarity in z-space:

    Decode(z) = argmax_{p in L} cosine(z, z(p))

The library L is a growing elite archive: seed instructions plus any evaluated
instruction judged worthy of retention.

## Performance-aware projection

From evaluated pairs {(p_i, a_i)} where a_i = J(p_i) measured on validation data,
fit ridge regression of accuracy on phi:

    w_acc = argmin_w sum_i (a_i - phi(p_i) @ w)^2 + lambda ||w||^2

Set the first latent axis along the normalized accuracy direction:

    W[:, 0] = w_acc / ||w_acc||

so that z[:, 0] tracks expected instruction quality. Remaining axes capture
orthogonal variation (random, then refined). The projection is re-fit as more
pairs accumulate, continuously reshaping the latent geometry to cluster
high-accuracy instructions.

This is the learnable component: W makes the latent space *performance-aware*,
giving the surrogate a smooth, low-dimensional space in which good instructions
cluster.

## Surrogate predictor

A cheap surrogate S: R^d -> [0,1] predicts expected accuracy from z. We use an
ensemble of N tiny MLPs trained by bootstrap on {(z_i, a_i)}:

    S_mean(z) = mean_m S_m(z)
    S_std(z)  = std_m  S_m(z)     (epistemic uncertainty via disagreement)

Acquisition (upper confidence bound):

    a(z) = S_mean(z) + explore * S_std(z)

The surrogate is near-zero cost on CPU, so it screens many candidate z's; only
the top-k by acquisition are decoded and evaluated on the real target M.

## Optimization loop

1. Seed: evaluate n_init random library instructions on M (real queries).
2. Learn: fit W (projection) and S (surrogate) on accumulated pairs.
3. Propose candidates: mutate elite z's (Gaussian perturbation, sigma) plus fresh
   random z's.
4. Score by acquisition a(z); dedupe; rank.
5. Decode top candidates to text, evaluate on M, add pairs to the dataset.
6. Repeat until the matched evaluation budget n_evals is exhausted.

All target-model queries are counted against n_evals and a token cap. Surrogate
calls are tracked separately (n_opt_model_calls) and are orders of magnitude
cheaper.

## Cross-model × cross-task transfer evaluation

Optimize on (model A, task T1). Report held-out accuracy of the best instruction
on four conditions:

  C1: model A, task T1 held-out        (in-domain generalization)
  C2: model A, task T2 unseen          (cross-task transfer)
  C3: model B, task T1 held-out        (cross-model transfer)
  C4: model B, task T2 unseen          (full cross-model x cross-task transfer)

A claim of transfer requires C2/C3/C4 to exceed matched-budget negative controls
with statistical significance.

## Baselines & negative controls

  * default      : task's human-written default instruction (no optimization)
  * random_library : uniformly random instruction from the seed library
  * empty        : no instruction (few-shot + query only)
  * random_z     : random latent code decoded to text

## Statistical analysis

Multiple seeds (e.g. 5). Bootstrap 95% confidence intervals on mean accuracy.
Paired Wilcoxon signed-rank (same seeds) for LIOS vs each baseline; p < 0.05
required to claim a win. All results, including LIOS < baseline, are preserved
in append-only JSONL research records (no file-drawer effect).

## What is NOT claimed

* No claim that results on 0.5B–1.1B models generalize to 70B+ models.
* No claim of a generative neural text decoder (decoder is retrieval over a
  fluent library; a learned decoder is a documented future direction).
* No LLM-as-optimizer; no gradient through the target model.

## Empirical findings (pilot, qwen2.5-0.5B; preserved regardless of sign)

| Condition | LIOS mean | Default | Random lib | Empty | Random z |
|-----------|-----------|---------|------------|-------|----------|
| same_model_source_task | ~0.25 | ~0.19 | ~0.12 | 0.0 | ~0.25 |
| same_model_target_task (cross-task) | 0.0 | — | — | — | — |
| other_model_source_task (cross-model) | ~0.19 | — | — | — | — |
| other_model_target_task (full transfer) | 0.0 | — | — | — | — |

No LIOS-vs-control comparison reached p<0.05 (all p > 0.1) — underpowered due to small
held-out sets. Cross-task transfer ≈ 0.0 for ALL methods (a real empirical finding,
not just LIOS).

## Ablation findings (qwen2.5-0.5B, n=3 seeds)

LIOS does NOT beat matched-budget hillclimb or random search reliably:
- seed0: rand=0.375 hill=0.625 lios=0.483
- seed1: rand=0.750 hill=0.625 lios=0.450
- seed2: rand=0.500 hill=0.625 lios=0.517

**Core algorithmic claim (surrogate improves search) is refuted.** The surrogate adds
no value over greedy hillclimb at this scale.

## Pivoted contribution

Drop the algorithmic-superiority claim. Primary contribution = rigorous empirical
characterization of instruction transfer limits + evaluation protocol. Secondary =
test whether a model-agnostic shared latent instruction space improves cross-model
transfer (shared_space.py). Honestly report nulls either way.
