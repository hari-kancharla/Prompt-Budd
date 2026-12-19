"""Seed the persistent research records with hypotheses, formulations,
and literature findings. Run once at the outset of the program."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))

from records import (record_hypothesis, record_formulation, record_literature,
                     record_open_question, record_reviewer_objection)

# ---------------------------------------------------------------------- #
# Core hypotheses
# ---------------------------------------------------------------------- #
record_hypothesis(
    title="H1: Latent-instruction surrogate optimization transfers across models & tasks",
    statement=("A learned, performance-aware latent instruction space (z in R^d) with a "
               "learned decoder to fluent text, optimized via a cheap surrogate under a "
               "matched evaluation budget, yields instructions that generalize better "
               "across held-out tasks and across model families than (a) unoptimized "
               "default prompts, (b) random-instruction / random-latent negative "
               "controls, and (c) discrete black-box prompt evolution without a latent "
               "space or surrogate."),
    rationale=("The literature shows discrete prompt optimization (APE/OPRO/evolutionary) "
               "is sample-inefficient, model-specific, and rarely evaluated with matched "
               "budgets or cross-model transfer. Soft prompts transfer poorly across "
               "models and are not text. A compact latent space organized by expected "
               "accuracy (via a learned projection) gives the surrogate a smooth, "
               "low-dimensional search space where good instructions cluster, improving "
               "sample efficiency and transfer."),
    prediction=("LIOS best-instruction accuracy exceeds default and all negative controls "
                "on (i) same-model held-out source task, (ii) same-model unseen target "
                "task (cross-task transfer), and (iii) other-model source and target "
                "tasks (cross-model transfer), with statistical significance (p<0.05, "
                "paired Wilcoxon across seeds), under matched token budgets."),
    test=("Run the cross-model x cross-task experiment matrix (experiments/run_matrix.py) "
          "with Qwen2.5-0.5B and TinyLlama-1.1B x {sst2, agnews, boolean, gsm8k}, 5 seeds, "
          "matched n_evals token budget; aggregate with bootstrap CIs and Wilcoxon."),
    status="open",
)

record_hypothesis(
    title="H0: No advantage over matched-budget negative controls",
    statement=("Any observed LIOS gain is attributable to spending more compute/tokens or "
               "to search variance, not to the latent space or surrogate; under strictly "
               "matched budgets LIOS is indistinguishable from random search / default."),
    rationale=("Null hypothesis required for defensibility; many prompt-optimization "
               "claims collapse under matched-budget, statistically-rigorous evaluation "
               "(e.g., 'Prompt Optimization Is a Coin Flip')."),
    prediction=("LIOS vs default/random-latent deltas are not statistically significant "
                "once budgets are matched."),
    test=("Same experiment matrix as H1; examine significance block of aggregate."),
    status="open",
)

# ---------------------------------------------------------------------- #
# Mathematical formulations
# ---------------------------------------------------------------------- #
record_formulation(
    name="Latent instruction encode/decode",
    formulation=("phi(text) = [bag-of-words over instruction vocab; 6 linguistic stats] "
                 "(model-agnostic, fixed).  z = Proj(phi) = phi @ W + b, z in R^d "
                 "(d = LATENT_DIM).  Decode(z) = nearest / soft top-k retrieval of "
                 "fluent library instruction by cosine similarity in z-space."),
    notes="Projection W trained by ridge regression of accuracy on phi so z's primary "
          "axis tracks expected instruction quality (performance-aware latent space).",
)

record_formulation(
    name="Surrogate predictor",
    formulation=("Ensemble of N tiny MLPs (in_dim=d, hidden SURROGATE_HIDDEN) trained by "
                 "bootstrap on (z, accuracy) pairs.  predict(z) = mean; uncertainty = "
                 "ensemble std; acquisition(z) = mean + explore * std (UCB)."),
    notes="Cheap CPU surrogate screens candidates so real target-model evaluations are "
          "spent only on the most promising latent codes.",
)

record_formulation(
    name="Matched budget constraint",
    formulation=("Every method is capped at the same number of target-model evaluations "
                 "(n_evals) and the same token budget; surrogate/optimizer-side calls are "
                 "near-zero cost and tracked separately (n_opt_model_calls)."),
    notes="Prevents methods from winning by out-spending on inference tokens.",
)

# ---------------------------------------------------------------------- #
# Literature findings (condensed from the two literature reports)
# ---------------------------------------------------------------------- #
lit = [
    ("Soft/prompt tuning", "Lester et al. EMNLP 2021; Li & Liang ACL 2021; Liu et al. EMNLP 2021",
     "Continuous input-embedded prompt vectors optimized by gradient descent, LM frozen.",
     "Not text; model-specific; no cross-model/task transfer; white-box only.",
     "Baseline to contrast; establishes that soft prompts are non-portable.",
     False),
    ("APE / OPRO / TextGrad", "Zhou et al. ICLR 2023; Yang et al. 2023; Yuksekgonul et al. 2024",
     "LLM proposes and scores prompts; the LLM is the optimizer in discrete text.",
     "LLM-as-optimizer loop — infeasible on a CPU laptop; spends more tokens optimizing than saved.",
     "Baseline we deliberately do NOT replicate; a method to beat under matched budgets.",
     True),
    ("Evolutionary / black-box prompt opt.", "BPO (ACL 2024); HbBoPs 2024; BOInG 2024",
     "Black-box fitness (validation accuracy) optimized by evolution/BO over prompts.",
     "Sample-inefficient; high variance; rarely matched-budget or cross-model evaluated.",
     "Closest discrete baseline; LIOS improves via latent space + surrogate.",
     True),
    ("Latent→text instruction decoding", "ACING (Kharrat et al. EMNLP 2025)",
     "Continuous latent vector decoded to a readable prompt via a frozen white-box LLM; actor-critic optimizes it.",
     "Fixed decoder (not learned); no cross-model/task transfer claim; RL sample-inefficient.",
     "Closest prior to our latent-space decoder; LIOS uses a learned surrogate + cheaper optimization.",
     False),
    ("Cross-model soft-prompt transfer", "SPoT (ACL 2022); Wu et al. ICLR 2024",
     "SPoT transfers soft prompts across tasks within one model; Wu et al. align across models via relative space + target search.",
     "No single latent instruction space decodable to text and portable across models+tasks.",
     "Motivates H1: a portable latent instruction space remains an open gap.",
     False),
    ("Prompt optimization rigor", "'Prompt Optimization Is a Coin Flip' (arXiv 2026); Schaeffer et al. NeurIPS 2023",
     "Prompt gains often not statistically significant; emergent-ability claims are metric artifacts.",
     "Field lacks matched budgets, negative controls, multiple seeds, significance testing.",
     "Directly shapes LIOS evaluation protocol.",
     False),
]
for topic, citation, idea, limitation, relevance, cpu_feasible in lit:
    record_literature(topic, citation, idea, limitation, relevance, cpu_feasible)

# ---------------------------------------------------------------------- #
# Reviewer objections (anticipated, to be resolved by experiment)
# ---------------------------------------------------------------------- #
record_reviewer_objection(
    "Is the latent space just a nearest-neighbor retrieval over a fixed library, with no "
    "true learned text decoder?",
    raised_by="independent_reviewer", severity="substantive",
    resolution="",
    resolved=False,
    response="The decode is nearest/soft retrieval over a fluent library governed by a "
             "learned projection; the novelty is the performance-aware latent geometry and "
             "surrogate-guided search, not a generative text decoder. We state this "
             "precisely and do not overclaim. A learned neural decoder is a future direction.",
)

record_reviewer_objection(
    "Can results on 0.5B-1.1B CPU models generalize to larger models?",
    raised_by="independent_reviewer", severity="moderate",
    resolution="", resolved=False,
    response="We make no large-model claim. The contribution is the algorithm and the "
             "rigorous protocol; small open models make it reproducible. Scaling to larger "
             "models is future work.",
)

record_reviewer_objection(
    "Does the surrogate actually reduce target-model evaluations, or is random search "
    "just as good under matched budgets?",
    raised_by="independent_reviewer", severity="substantive",
    resolution="", resolved=False,
    response="H1/H0 test this directly. The aggregate significance block and the "
             "random_z/random_library controls answer it. Unfavorable results are preserved.",
)

# ---------------------------------------------------------------------- #
# Open questions
# ---------------------------------------------------------------------- #
record_open_question(
    "Does a learned neural text decoder (z -> fluent tokens, teacher-forced) outperform "
    "the retrieval-based decoder, and does it transfer better?",
    context="Future direction after the retrieval baseline is validated.",
    importance="high",
)
record_open_question(
    "Can the latent instruction space be made truly model-agnostic (one z space shared "
    "across Qwen and TinyLlama without re-encoding)?",
    context="Cross-model transfer currently evaluates the same instruction text on each "
            "model; a shared latent space would be stronger.",
    importance="high",
)
record_open_question(
    "How sensitive is LIOS to the instruction library quality and size?",
    context="Ablation: library size/diversity vs. optimization performance.",
    importance="medium",
)

print("Research records seeded.")
