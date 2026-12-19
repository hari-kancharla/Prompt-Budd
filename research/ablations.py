"""Ablation studies for LIOS.

Critical reviewer question: does the surrogate-guided search actually add value
over matched-budget random search, or is any gain just search variance / budget?

Ablations:
  A1. Random search: sample n_evals random z's, decode, evaluate; pick best.
      Same budget as LIOS, no surrogate/projection.
  A2. Hill-climb in latent space: start from best seed, greedy mutate, accept
      improvements only (no surrogate).
  A3. Full LIOS (surrogate-guided) - the main method.
Each ablation runs under the same n_evals and token budget for a fair comparison.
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
class AblationResult:
    name: str
    best_accuracy: float
    best_instruction: str
    n_evals: int
    tokens: int
    all_accuracies: list[float] = field(default_factory=list)


def _evaluate(space: LatentInstructionSpace, target: TargetModel, task: Task,
              instruction: str, n_fewshot: int = 4, max_examples: int = 15):
    res = task.evaluate(target, instruction, split="test",
                        n_fewshot=n_fewshot, max_examples=max_examples)
    z = space.encode(instruction)
    return z, instruction, res["accuracy"], res["tokens"]


def ablation_random_search(space: LatentInstructionSpace, target: TargetModel,
                           task: Task, budget: OptimizerBudget, seed: int,
                           n_fewshot: int = 4, max_examples: int = 15) -> AblationResult:
    rng = np.random.default_rng(seed)
    best_acc = -1.0
    best_instr = ""
    best_tokens = 0
    accs = []
    spent = 0
    while spent < budget.n_evals:
        z = space.random_z(rng)
        instr = space.decode(z, top_k=1, blend=False)
        _, instr, acc, toks = _evaluate(space, target, task, instr, n_fewshot, max_examples)
        accs.append(acc)
        spent += 1
        if acc > best_acc:
            best_acc, best_instr, best_tokens = acc, instr, toks
    return AblationResult("random_search", best_acc, best_instr, spent, best_tokens, accs)


def ablation_hillclimb(space: LatentInstructionSpace, target: TargetModel,
                       task: Task, budget: OptimizerBudget, seed: int,
                       n_fewshot: int = 4, max_examples: int = 15,
                       sigma: float = 0.6) -> AblationResult:
    rng = np.random.default_rng(seed)
    # Seed from library.
    lib_texts = [it.text for it in space.library]
    start = rng.choice(lib_texts)
    z, instr, acc, toks = _evaluate(space, target, task, start, n_fewshot, max_examples)
    best_acc, best_instr, best_z, best_tokens = acc, instr, z.copy(), toks
    accs = [acc]
    spent = 1
    while spent < budget.n_evals:
        cand_z = space.mutate(best_z, rng, sigma=sigma)
        cand_instr = space.decode(cand_z, top_k=1, blend=False)
        _, cand_instr, cand_acc, cand_toks = _evaluate(
            space, target, task, cand_instr, n_fewshot, max_examples)
        accs.append(cand_acc)
        spent += 1
        if cand_acc > best_acc:
            best_acc, best_instr, best_z, best_tokens = cand_acc, cand_instr, cand_z.copy(), cand_toks
    return AblationResult("hillclimb", best_acc, best_instr, spent, best_tokens, accs)


def ablation_lios(space: LatentInstructionSpace, target: TargetModel,
                  task: Task, budget: OptimizerBudget, seed: int,
                  n_fewshot: int = 4, max_examples: int = 15,
                  n_init: int = 6, n_mutants: int = 4, explore: float = 1.0) -> AblationResult:
    from optimizer import LatentEvolutionaryOptimizer
    surrogate = Surrogate()
    opt = LatentEvolutionaryOptimizer(
        target, task, space, surrogate, budget=budget, seed=seed,
        n_init=n_init, n_mutants=n_mutants, explore=explore,
    )
    best = opt.run()
    return AblationResult(
        "lios", best.accuracy, best.instruction, len(opt.results), best.tokens,
        [r.accuracy for r in opt.results],
    )


def run_ablations(model_key: str, task_name: str, seed: int,
                  budget: OptimizerBudget | None = None,
                  n_fewshot: int = 4, max_examples: int = 15) -> dict[str, AblationResult]:
    """Run all ablations on the same (model, task, seed) for a controlled comparison."""
    budget = budget or OptimizerBudget()
    target = TargetModel(model_key, seed=seed)
    task = __import__("tasks", fromlist=["get_task"]).get_task(task_name, seed=seed)

    results: dict[str, AblationResult] = {}
    # Use a fresh space per ablation so comparisons are controlled (same library).
    def fresh_space():
        s = LatentInstructionSpace()
        s.build_library(default_instruction_library())
        return s

    results["random_search"] = ablation_random_search(fresh_space(), target, task,
                                                      budget, seed, n_fewshot, max_examples)
    results["hillclimb"] = ablation_hillclimb(fresh_space(), target, task,
                                              budget, seed, n_fewshot, max_examples)
    results["lios"] = ablation_lios(fresh_space(), target, task, budget, seed,
                                    n_fewshot, max_examples)
    return results


__all__ = ["run_ablations", "AblationResult",
           "ablation_random_search", "ablation_hillclimb", "ablation_lios"]
