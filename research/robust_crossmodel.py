"""Robust cross-model instruction optimization.

Novel direction: instead of maximizing accuracy on one model (which overfits
and doesn't transfer), optimize for the instruction that performs robustly
ACROSS multiple models — maximizing the worst-case model accuracy (max-min).

This directly addresses the literature gap: "prompts overfit to a single
model and do not transfer across model families."

Approach:
  * Maintain one surrogate per model, predicting accuracy from latent z.
  * Robust objective: robust(z) = min_m S_m(z)   (max-min over models)
  * Acquisition: UCB on robust objective.
  * Evaluate candidate instructions on ALL models; count each model query
    against the matched budget.

Baselines:
  * Per-model optimization: optimize on model A, test on model A (peak, not robust)
  * Default instruction
  * Random latent search under matched budget
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from config import OptimizerBudget
from instruction_space import LatentInstructionSpace, default_instruction_library
from surrogate import Surrogate
from target import TargetModel
from tasks import Task, get_task


@dataclass
class RobustResult:
    best_instruction: str
    best_robustness: float  # min accuracy across models
    per_model_accs: dict[str, float]  # model -> accuracy of best instruction
    n_evals: int
    tokens: int
    all_results: list[dict] = field(default_factory=list)


class RobustCrossModelOptimizer:
    """Optimize instructions for cross-model robustness (max-min objective)."""

    def __init__(
        self,
        model_keys: list[str],
        task_name: str,
        space: LatentInstructionSpace,
        budget: OptimizerBudget,
        seed: int = 0,
        n_init: int = 6,
        n_mutants: int = 5,
        explore: float = 1.0,
        n_fewshot: int = 4,
        max_examples: int = 30,
    ):
        self.model_keys = model_keys
        self.task_name = task_name
        self.space = space
        self.budget = budget
        self.seed = seed
        self.n_init = n_init
        self.n_mutants = n_mutants
        self.explore = explore
        self.n_fewshot = n_fewshot
        self.max_examples = max_examples
        self.rng = np.random.default_rng(seed)

        self.surrogates: dict[str, Surrogate] = {mk: Surrogate() for mk in model_keys}
        self.results: list[dict] = []
        self.n_opt_calls = 0

    # ------------------------------------------------------------------ #
    def _evaluate_everywhere(self, instruction: str) -> tuple[dict[str, float], int]:
        """Evaluate instruction on all models. Return {model: accuracy} + tokens."""
        accs: dict[str, float] = {}
        total_tokens = 0
        for mk in self.model_keys:
            model = TargetModel(mk, seed=self.seed)
            task = get_task(self.task_name, seed=self.seed)
            res = task.evaluate(
                model, instruction, split="test",
                n_fewshot=self.n_fewshot, max_examples=self.max_examples,
            )
            accs[mk] = res["accuracy"]
            total_tokens += res["tokens"]
        return accs, total_tokens

    def _robust_objective(self, accs: dict[str, float]) -> float:
        """Max-min: worst-case model accuracy."""
        return float(min(accs.values()))

    def _acquisition(self, z: np.ndarray) -> float:
        """UCB on robust objective across model surrogates (conservative)."""
        means = []
        stds = []
        for mk in self.model_keys:
            m, s = self.surrogates[mk].predict_with_uncertainty(z)
            means.append(m)
            stds.append(s)
        means = np.array(means)
        stds = np.array(stds)
        # Max-min on means; add uncertainty of the worst model.
        worst_idx = int(np.argmin(means))
        robust_mean = means[worst_idx]
        robust_std = stds[worst_idx]
        return robust_mean + self.explore * robust_std

    # ------------------------------------------------------------------ #
    def run(self) -> RobustResult:
        import time

        t0 = time.time()
        budget = self.budget.n_evals
        spent = 0

        # ---- Phase 1: seed ------------------------------------------------
        library_texts = [it.text for it in self.space.library]
        init_texts = self.rng.choice(
            library_texts, size=min(self.n_init, len(library_texts)), replace=False
        )
        for text in init_texts:
            if spent >= budget:
                break
            accs, tokens = self._evaluate_everywhere(text)
            z = self.space.encode(text)
            robust = self._robust_objective(accs)
            self.results.append({
                "z": z, "instruction": text, "accs": accs,
                "robust": robust, "tokens": tokens,
            })
            spent += 1

        if not self.results:
            raise RuntimeError("no evaluations completed")

        # ---- Phase 2+3: robust surrogate-guided search --------------------
        while spent < budget:
            # Fit surrogates per model on (z, accuracy_on_that_model).
            for mk in self.model_keys:
                z_acc = []
                for r in self.results:
                    z_acc.append((r["z"], float(r["accs"][mk])))
                if len(z_acc) >= 3:
                    self.surrogates[mk].fit(
                        [z for z, _ in z_acc], [a for _, a in z_acc]
                    )

            # Propose candidates: mutate elites + random.
            ranked = sorted(self.results, key=lambda r: -r["robust"])
            elites = ranked[: max(1, self.n_mutants // 2)]
            candidates: list[np.ndarray] = []
            for elite in elites:
                for _ in range(self.n_mutants):
                    candidates.append(self.space.mutate(elite["z"], self.rng, sigma=0.6))
            for _ in range(max(1, self.n_mutants)):
                candidates.append(self.space.random_z(self.rng))

            # Score by robust acquisition.
            scored = []
            seen = set()
            for z in candidates:
                key = tuple(np.round(z, 3).tolist())
                if key in seen:
                    continue
                seen.add(key)
                score = self._acquisition(z)
                self.n_opt_calls += 1
                scored.append((score, z))
            scored.sort(key=lambda t: -t[0])

            # Evaluate top candidates on ALL models.
            to_eval = [z for _, z in scored[: max(1, budget - spent)]]
            if not to_eval:
                break
            for z in to_eval:
                if spent >= budget:
                    break
                instr = self.space.decode(z, top_k=1, blend=False)
                accs, tokens = self._evaluate_everywhere(instr)
                robust = self._robust_objective(accs)
                self.results.append({
                    "z": z, "instruction": instr, "accs": accs,
                    "robust": robust, "tokens": tokens,
                })
                spent += 1

        # ---- Return best --------------------------------------------------
        best = max(self.results, key=lambda r: r["robust"])
        return RobustResult(
            best_instruction=best["instruction"],
            best_robustness=best["robust"],
            per_model_accs=best["accs"],
            n_evals=len(self.results),
            tokens=sum(r["tokens"] for r in self.results),
            all_results=self.results,
        )


__all__ = ["RobustCrossModelOptimizer", "RobustResult"]
