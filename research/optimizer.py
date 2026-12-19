"""Surrogate-guided evolutionary optimizer over the latent instruction space.

Search loop (all target-model queries are counted against a matched budget):

  1. Seed: evaluate N random instructions from the library (real target calls).
  2. Learn: fit the latent-space projection on (phi, accuracy) and the
     surrogate on (z, accuracy).
  3. Iterate until the evaluation budget is exhausted:
     a. Propose candidate latent codes by mutating the best-known codes plus
        fresh random codes.
     b. Score candidates with the surrogate's upper-confidence-bound.
     c. Evaluate the top candidates on the real target model.
     d. Add results to the dataset; refit projection and surrogate.
  4. Return the best instruction found.

The surrogate is cheap (tiny MLP ensemble, CPU), so the number of target-model
forward passes -- not optimizer compute -- is the binding resource. This keeps
compute/token budgets easy to match across competing methods.

Two evaluation modes are supported:
  * run()        -- text generation (task.evaluate)
  * run_perplexity() -- perplexity-based classification (score.evaluate_perplexity)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from config import DEFAULT_SEED, OptimizerBudget
from instruction_space import LatentInstructionSpace
from surrogate import Surrogate
from target import TargetModel
from tasks import Task


@dataclass
class EvalResult:
    z: np.ndarray
    instruction: str
    accuracy: float
    tokens: int
    task: str
    model: str
    split: str


class LatentEvolutionaryOptimizer:
    def __init__(self, target: TargetModel, task: Task, space: LatentInstructionSpace,
                 surrogate: Surrogate, budget: OptimizerBudget | None = None,
                 seed: int = DEFAULT_SEED, n_init: int = 8,
                 n_top: int = 3, n_mutants: int = 6, explore: float = 1.0,
                 use_perplexity: bool = False):
        self.target = target
        self.task = task
        self.space = space
        self.surrogate = surrogate
        self.budget = budget or OptimizerBudget()
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.n_init = n_init
        self.n_top = n_top
        self.n_mutants = n_mutants
        self.explore = explore
        self.use_perplexity = use_perplexity

        self.results: list[EvalResult] = []
        self.n_opt_calls = 0  # surrogate/optimizer-side calls (cheap, tracked)
        self.start_time = time.time()

    # ---------------------------------------------------------------- #
    def _evaluate_instruction(self, instruction: str, split: str = "val",
                              n_fewshot: int = 4, max_examples: int = 60) -> EvalResult:
        z = self.space.encode(instruction)
        if self.use_perplexity:
            from score import evaluate_perplexity
            res = evaluate_perplexity(self.target, self.task, instruction,
                                      split=split, n_fewshot=n_fewshot,
                                      max_examples=max_examples)
        else:
            res = self.task.evaluate(
                self.target, instruction, split=split, n_fewshot=n_fewshot,
                max_examples=max_examples,
            )
        self.n_opt_calls += 1
        return EvalResult(
            z=z, instruction=instruction, accuracy=res["accuracy"],
            tokens=res["tokens"], task=self.task.name, model=self.target.model_key,
            split=split,
        )

    def _decode(self, z: np.ndarray) -> str:
        self.n_opt_calls += 1
        return self.space.decode(z, top_k=3, blend=True)

    # ---------------------------------------------------------------- #
    def run(self) -> EvalResult:
        """Run the optimization loop under the matched evaluation budget
        (text-generation mode)."""
        return self._run_loop()

    def run_perplexity(self) -> EvalResult:
        """Run the optimization loop using perplexity-based classification."""
        self.use_perplexity = True
        return self._run_loop()

    def _run_loop(self) -> EvalResult:
        budget = self.budget.n_evals
        spent = 0

        # ---- Phase 1: seed with random library instructions -------------
        if not self.space.library:
            raise ValueError("instruction space library is empty")
        library_texts = [it.text for it in self.space.library]
        init_texts = self.rng.choice(library_texts, size=min(self.n_init, len(library_texts)),
                                     replace=False)
        for text in init_texts:
            if spent >= budget:
                break
            r = self._evaluate_instruction(text)
            self.results.append(r)
            spent += 1

        if not self.results:
            raise RuntimeError("no evaluations completed")

        # ---- Phase 2+3: surrogate-guided evolutionary loop --------------
        while spent < budget:
            # Fit projection + surrogate on accumulated data.
            phi_acc = [(self.space.featurizer.transform(r.instruction), r.accuracy)
                       for r in self.results]
            self.space.train_projection(phi_acc)
            z_vals = [r.z for r in self.results]
            accs = [r.accuracy for r in self.results]
            self.surrogate.fit(z_vals, accs)

            # Propose candidates: mutate top results + random codes.
            ranked = sorted(self.results, key=lambda r: -r.accuracy)
            elites = ranked[:max(1, self.n_top)]
            candidates: list[np.ndarray] = []
            for elite in elites:
                for _ in range(self.n_mutants):
                    candidates.append(self.space.mutate(elite.z, self.rng, sigma=0.6))
            # fresh exploration
            for _ in range(max(1, self.n_mutants)):
                candidates.append(self.space.random_z(self.rng))

            # Score candidates with surrogate acquisition; dedupe.
            scored = []
            seen = set()
            for z in candidates:
                key = tuple(np.round(z, 3).tolist())
                if key in seen:
                    continue
                seen.add(key)
                score = self.surrogate.acquisition(z, explore=self.explore)
                self.n_opt_calls += 1
                scored.append((score, z))
            scored.sort(key=lambda t: -t[0])

            # Evaluate the top candidates on the real target until budget ends.
            to_eval = [z for _, z in scored[: max(1, budget - spent)]]
            if not to_eval:
                break
            for z in to_eval:
                if spent >= budget:
                    break
                instr = self._decode(z)
                r = self._evaluate_instruction(instr)
                self.results.append(r)
                spent += 1

                # ---- Elite archive growth: add strong new instructions -----
                if r.accuracy >= 0.0 and not _text_in_library(self.space, instr):
                    self.space.add(instr)
                    for variant in self.space.text_variants(instr, self.rng, n=3):
                        if not _text_in_library(self.space, variant):
                            self.space.add(variant)

        # ---- Return best -------------------------------------------------
        best = max(self.results, key=lambda r: r.accuracy)
        return best

    def summary(self) -> dict:
        if not self.results:
            return {}
        best = max(self.results, key=lambda r: r.accuracy)
        accs = [r.accuracy for r in self.results]
        return {
            "task": self.task.name,
            "model": self.target.model_key,
            "n_evals": len(self.results),
            "best_accuracy": best.accuracy,
            "best_instruction": best.instruction,
            "mean_accuracy": float(np.mean(accs)),
            "std_accuracy": float(np.std(accs)),
            "n_opt_calls": self.n_opt_calls,
            "target_budget": self.target.budget_summary(),
            "elapsed_s": time.time() - self.start_time,
        }


def _text_in_library(space: LatentInstructionSpace, text: str) -> bool:
    return any(it.text == text for it in space.library)


__all__ = ["LatentEvolutionaryOptimizer", "EvalResult"]
