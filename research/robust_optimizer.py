"""Robust cross-model instruction optimizer.

Novel algorithmic direction: instead of maximizing accuracy on one model/task
(which overfits and doesn't transfer), optimize for the instruction that performs
robustly ACROSS multiple models. Acquisition targets the WORST-case model (max-min)
or mean minus lambda*std, yielding instructions that transfer.

This directly addresses the literature gap: "no reliable cross-model transfer of
prompts" and "single-model overfitting."
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from config import OptimizerBudget
from instruction_space import LatentInstructionSpace
from surrogate import Surrogate
from target import TargetModel
from tasks import Task, get_task


@dataclass
class RobustResult:
    best_instruction: str
    best_robustness: float  # robust objective value
    per_model_accs: dict[str, float]  # model -> accuracy of best instruction
    all_results: list[dict] = field(default_factory=list)


class RobustCrossModelOptimizer:
    """Optimize instructions for cross-model robustness.

    Maintains one surrogate per model, predicting accuracy from z.
    The robust objective: robust(z) = min_m S_m(z)  (max-min)
    or robust(z) = mean_m S_m(z) - lambda * std_m S_m(z).

    Acquisition = UCB on the robust objective.
    """

    def __init__(self, model_keys: list[str], tasks: list[str],
                 space: LatentInstructionSpace, budget: OptimizerBudget,
                 seed: int = 0, lambda_var: float = 0.5,
                 n_init: int = 6, n_mutants: int = 5, explore: float = 1.0,
                 n_fewshot: int = 4, max_examples: int = 20):
        self.model_keys = model_keys
        self.tasks = tasks
        self.space = space
        self.budget = budget
        self.seed = seed
        self.lambda_var = lambda_var
        self.n_init = n_init
        self.n_mutants = n_mutants
        self.explore = explore
        self.n_fewshot = n_fewshot
        self.max_examples = max_examples
        self.rng = np.random.default_rng(seed)

        # One surrogate per model.
        self.surrogates: dict[str, Surrogate] = {
            mk: Surrogate() for mk in model_keys
        }

        # Data: (instruction, z, {model: accuracy}) per condition
        self.results: list[dict] = []
        self.n_opt_calls = 0
        self.start_time = None

    # ---------------------------------------------------------------- #
    def _evaluate_everywhere(self, instruction: str) -> dict[str, float]:
        """Evaluate instruction on all model x task conditions."""
        accs = {}
        tokens = 0
        for mk in self.model_keys:
            model = TargetModel(mk, seed=self.seed)
            for tn in self.tasks:
                task = get_task(tn, seed=self.seed)
                res = task.evaluate(model, instruction, split="test",
                                    n_fewshot=self.n_fewshot,
                                    max_examples=self.max_examples)
                key = f"{mk}__{tn}"
                accs[key] = res["accuracy"]
                tokens += res["tokens"]
        return accs, tokens

    def _robust_objective(self, accs: dict[str, float],
                          mode: str = "min") -> float:
        """Robustness score from per-condition accuracies."""
        vals = np.array(list(accs.values()), dtype=float)
        if mode == "min":
            return float(vals.min())
        elif mode == "mean_minus_std":
            return float(vals.mean() - self.lambda_var * vals.std())
        elif mode == "mean":
            return float(vals.mean())
        else:
            raise ValueError(mode)

    def _acquisition(self, z: np.ndarray) -> float:
        """UCB on robust objective across model surrogates."""
        means = []
        stds = []
        for mk in self.model_keys:
            m, s = self.surrogates[mk].predict_with_uncertainty(z)
            means.append(m)
            stds.append(s)
        means = np.array(means)
        stds = np.array(stds)
        # Robust: worst-case model (max-min) with uncertainty.
        robust_mean = means.min()  # max-min
        robust_std = stds.max()    # conservative uncertainty
        return robust_mean + self.explore * robust_std

    # ---------------------------------------------------------------- #
    def run(self) -> RobustResult:
        import time
        self.start_time = time.time()
        budget = self.budget.n_evals
        spent = 0

        # ---- Phase 1: seed ------------------------------------------------
        library_texts = [it.text for it in self.space.library]
        init_texts = self.rng.choice(library_texts, size=min(self.n_init, len(library_texts)),
                                     replace=False)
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

        # ---- Phase 2+3: robust surrogate-guided search --------------------
        while spent < budget:
            # Fit surrogates per model on (z, accuracy_per_model).
            for mk in self.model_keys:
                z_acc = []
                for r in self.results:
                    # find accuracy for this model (any task, average)
                    model_keys_for_m = [k for k in r["accs"] if k.startswith(mk + "__")]
                    if model_keys_for_m:
                        z_acc.append((r["z"], float(np.mean([r["accs"][k] for k in model_keys_for_m]))))
                if len(z_acc) >= 3:
                    self.surrogates[mk].fit([z for z, _ in z_acc],
                                            [a for _, a in z_acc])

            # Propose candidates: mutate elites + random.
            ranked = sorted(self.results, key=lambda r: -r["robust"])
            elites = ranked[:max(1, self.n_mutants // 2)]
            candidates = []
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

            # Evaluate top candidates everywhere.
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
        per_model_accs: dict[str, float] = {}
        for mk in self.model_keys:
            keys = [k for k in best["accs"] if k.startswith(mk + "__")]
            per_model_accs[mk] = float(np.mean([best["accs"][k] for k in keys])) if keys else 0.0

        return RobustResult(
            best_instruction=best["instruction"],
            best_robustness=best["robust"],
            per_model_accs=per_model_accs,
            all_results=self.results,
        )


__all__ = ["RobustCrossModelOptimizer", "RobustResult"]
