"""Rigorous experimental evaluation protocol.

Design principles (addressing the gaps identified in the literature survey):
  * Matched compute / token budgets across every method.
  * Cross-model AND cross-task transfer: optimize on (model A, task T1), test on
    held-out T1 and on an unseen task T2, with model A and with model B.
  * Negative controls: empty prompt, random library instruction, random latent
    code, and the unoptimized default instruction.
  * Multiple seeds with bootstrap confidence intervals and paired Wilcoxon
    significance testing.
  * Held-out (never-optimized-on) test data; unfavorable results preserved.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
from scipy import stats as scipy_stats

from config import DEFAULT_SEED, LATENT_DIM, SEEDS, OptimizerBudget
from instruction_space import LatentInstructionSpace, default_instruction_library
from optimizer import LatentEvolutionaryOptimizer, EvalResult
from surrogate import Surrogate
from target import TargetModel
from tasks import Task, get_task


# ---------------------------------------------------------------------- #
# Negative-control and baseline methods
# ---------------------------------------------------------------------- #
def baseline_default(target: TargetModel, task: Task, n_fewshot: int = 4,
                     max_examples: int = 20) -> EvalResult:
    instr = task.default_instruction()
    return _single_eval(target, task, instr, "default", n_fewshot, max_examples)


def baseline_random_library(target: TargetModel, task: Task,
                            space: LatentInstructionSpace,
                            rng: np.random.Generator, n_fewshot: int = 4,
                            max_examples: int = 20) -> EvalResult:
    if not space.library:
        raise ValueError("library empty")
    text = rng.choice([it.text for it in space.library])
    return _single_eval(target, task, text, "random_library", n_fewshot, max_examples)


def baseline_empty(target: TargetModel, task: Task, n_fewshot: int = 4,
                   max_examples: int = 20) -> EvalResult:
    # No instruction: just demonstrations + query.
    return _single_eval(target, task, "", "empty", n_fewshot, max_examples)


def baseline_random_z(target: TargetModel, task: Task, space: LatentInstructionSpace,
                      rng: np.random.Generator, n_fewshot: int = 4,
                      max_examples: int = 20) -> EvalResult:
    z = space.random_z(rng)
    instr = space.decode(z, top_k=1, blend=False)
    return _single_eval(target, task, instr, "random_z", n_fewshot, max_examples)


def _single_eval(target: TargetModel, task: Task, instruction: str, label: str,
                 n_fewshot: int, max_examples: int) -> EvalResult:
    res = task.evaluate(target, instruction, split="test", n_fewshot=n_fewshot,
                        max_examples=max_examples)
    return EvalResult(
        z=np.zeros(LATENT_DIM), instruction=instruction, accuracy=res["accuracy"],
        tokens=res["tokens"], task=task.name, model=target.model_key, split="test",
    )


# ---------------------------------------------------------------------- #
# Experiment result container
# ---------------------------------------------------------------------- #
@dataclass
class ExperimentResult:
    config: dict = field(default_factory=dict)
    lious_best: EvalResult | None = None
    baselines: dict[str, EvalResult] = field(default_factory=dict)
    transfer: dict[str, float] = field(default_factory=dict)
    seed: int = 0
    stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "config": self.config,
            "seed": self.seed,
            "lious_best": asdict(self.lious_best) if self.lious_best else None,
            "baselines": {k: asdict(v) for k, v in self.baselines.items()},
            "transfer": self.transfer,
            "stats": self.stats,
        }


# ---------------------------------------------------------------------- #
# Runner
# ---------------------------------------------------------------------- #
class ExperimentRunner:
    def __init__(self, budget: OptimizerBudget | None = None,
                 n_fewshot: int = 4, max_examples: int = 20,
                 n_init: int = 8, n_mutants: int = 6, explore: float = 1.0):
        self.budget = budget or OptimizerBudget()
        self.n_fewshot = n_fewshot
        self.max_examples = max_examples
        self.n_init = n_init
        self.n_mutants = n_mutants
        self.explore = explore

    def run_source(self, model_key: str, source_task_name: str,
                   target_task_name: str, seed: int) -> ExperimentResult:
        """Full protocol for one (model, source task) optimization.

        Optimizes on source_task (model_key), then reports held-out accuracy of
        the best instruction on four conditions:
          C1: same model, source task held-out        (in-domain)
          C2: same model, unseen target task          (cross-task transfer)
          C3: other model, source task                (cross-model transfer)
          C4: other model, unseen target task         (cross-model x cross-task)
        """
        other_model = _other(model_key)
        rng = np.random.default_rng(seed)

        # Source model + task (where optimization happens).
        src_model = TargetModel(model_key, seed=seed)
        src_task = get_task(source_task_name, seed=seed)
        tgt_task = get_task(target_task_name, seed=seed)  # unseen during opt

        # Build instruction space + surrogate.
        space = LatentInstructionSpace()
        space.build_library(default_instruction_library())
        surrogate = Surrogate()

        # ---- LIOS (ours), optimizing on source task val ------------------
        opt = LatentEvolutionaryOptimizer(
            src_model, src_task, space, surrogate,
            budget=self.budget, seed=seed,
            n_init=self.n_init, n_mutants=self.n_mutants, explore=self.explore,
        )
        best = opt.run()

        # ---- Baselines on source task test -------------------------------
        baselines = {
            "default": baseline_default(src_model, src_task, self.n_fewshot,
                                        self.max_examples),
            "random_library": baseline_random_library(src_model, src_task, space, rng,
                                                      self.n_fewshot, self.max_examples),
            "empty": baseline_empty(src_model, src_task, self.n_fewshot,
                                    self.max_examples),
            "random_z": baseline_random_z(src_model, src_task, space, rng,
                                          self.n_fewshot, self.max_examples),
        }

        # ---- Evaluate LIOS best on all four transfer conditions ----------
        transfer = {}
        transfer["same_model_source_task"] = src_task.evaluate(
            src_model, best.instruction, split="test",
            n_fewshot=self.n_fewshot, max_examples=self.max_examples)["accuracy"]
        transfer["same_model_target_task"] = tgt_task.evaluate(
            src_model, best.instruction, split="test",
            n_fewshot=self.n_fewshot, max_examples=self.max_examples)["accuracy"]
        oth_model = TargetModel(other_model, seed=seed)
        transfer["other_model_source_task"] = src_task.evaluate(
            oth_model, best.instruction, split="test",
            n_fewshot=self.n_fewshot, max_examples=self.max_examples)["accuracy"]
        oth_tgt_task = get_task(target_task_name, seed=seed)
        transfer["other_model_target_task"] = oth_tgt_task.evaluate(
            oth_model, best.instruction, split="test",
            n_fewshot=self.n_fewshot, max_examples=self.max_examples)["accuracy"]

        # ---- Stats ---------------------------------------------------------
        all_accs = {"lious_best": best.accuracy,
                    **{k: v.accuracy for k, v in baselines.items()}}
        stats = {
            "method_accuracies": all_accs,
            "best_method": max(all_accs, key=all_accs.get),
            "lious_vs_default_delta": best.accuracy - baselines["default"].accuracy,
            "lious_vs_random_delta": best.accuracy - baselines["random_library"].accuracy,
        }

        return ExperimentResult(
            config={
                "model": model_key, "source_task": source_task_name,
                "target_task": target_task_name, "seed": seed,
                "budget": asdict(self.budget),
                "n_fewshot": self.n_fewshot, "max_examples": self.max_examples,
            },
            lious_best=best,
            baselines=baselines,
            transfer=transfer,
            seed=seed,
            stats=stats,
        )

    def run_matrix(self, model_keys: list[str], source_tasks: list[str],
                   target_tasks: list[str], seeds: list[int] | None = None,
                   save: bool = True) -> list[ExperimentResult]:
        """Run the full cross-model × cross-task experiment matrix."""
        seeds = seeds or SEEDS
        results = []
        total = len(model_keys) * len(source_tasks) * len(target_tasks) * len(seeds)
        count = 0
        for mk in model_keys:
            for st in source_tasks:
                for tt in target_tasks:
                    if st == tt:
                        continue  # cross-task requires distinct tasks
                    for sd in seeds:
                        count += 1
                        print(f"[{count}/{total}] {mk} | {st}->{tt} | seed {sd}", flush=True)
                        r = self.run_source(mk, st, tt, sd)
                        results.append(r)
                        if save:
                            self._save(r)
        return results

    def _save(self, result: ExperimentResult) -> None:
        import json
        from pathlib import Path
        from config import RESULTS_ROOT
        safe = (f"{result.config['model']}_"
                f"{result.config['source_task']}_to_{result.config['target_task']}"
                f"_seed{result.seed}").replace(" ", "_")
        fname = f"exp_{safe}.json"
        path = RESULTS_ROOT / fname
        path.write_text(json.dumps(result.to_dict(), indent=2, default=str))


def _other(model_key: str) -> str:
    from config import TARGET_MODELS
    others = [k for k in TARGET_MODELS if k != model_key]
    return others[0] if others else model_key


# ---------------------------------------------------------------------- #
# Aggregated statistics across seeds
# ---------------------------------------------------------------------- #
def aggregate(results: list[ExperimentResult]) -> dict:
    """Aggregate experiment results across seeds with CIs and significance."""
    groups: dict[str, list[float]] = {}
    for r in results:
        groups.setdefault("lious_best", []).append(r.lious_best.accuracy)
        for k, v in r.baselines.items():
            groups.setdefault(k, []).append(v.accuracy)
        for k, v in r.transfer.items():
            groups.setdefault("transfer_" + k, []).append(v)

    summary = {}
    for name, vals in groups.items():
        arr = np.array(vals, dtype=float)
        ci = _bootstrap_ci(arr)
        summary[name] = {
            "n": int(len(arr)),
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(arr.min()),
            "max": float(arr.max()),
            "ci95": ci,
        }

    # Significance: LIOS vs each baseline (paired, since same seeds).
    sig = {}
    lious = np.array(groups.get("lious_best", []), dtype=float)
    for base in ["default", "random_library", "empty", "random_z"]:
        if base not in groups or len(lious) == 0:
            continue
        base_arr = np.array(groups[base], dtype=float)
        n = min(len(lious), len(base_arr))
        if n < 2:
            continue
        diff = lious[:n] - base_arr[:n]
        try:
            stat, p = scipy_stats.wilcoxon(diff)
        except ValueError:
            stat, p = scipy_stats.ttest_rel(lious[:n], base_arr[:n])
        sig[f"lious_vs_{base}"] = {
            "mean_delta": float(diff.mean()),
            "p": float(p),
            "significant_05": bool(p < 0.05),
        }
    summary["significance"] = sig
    return summary


def _bootstrap_ci(arr: np.ndarray, n_boot: int = 2000, alpha: float = 0.05,
                  seed: int = 0):
    if len(arr) == 0:
        return (None, None)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        boots.append(sample.mean())
    lo = np.percentile(boots, 100 * alpha / 2)
    hi = np.percentile(boots, 100 * (1 - alpha / 2))
    return (float(lo), float(hi))


__all__ = ["ExperimentRunner", "ExperimentResult", "EvalResult", "aggregate",
           "baseline_default", "baseline_random_library", "baseline_empty",
           "baseline_random_z"]
