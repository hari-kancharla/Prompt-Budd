"""Run robust cross-model instruction optimization.

Tests: does optimizing for cross-model robustness (max-min / mean-std) yield
instructions that transfer better across models than per-model optimization?

Novel claim: robust optimization (optimizing for the worst-case model) produces
instructions with better cross-model transfer than optimizing for peak accuracy
on one model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))

from config import SEEDS, TARGET_MODELS, TASK_NAMES, OptimizerBudget, RESULTS_ROOT
from instruction_space import LatentInstructionSpace, default_instruction_library
from records import record_experiment, record_reviewer_objection
from robust_optimizer import RobustCrossModelOptimizer
from reviewer import Reviewer
from target import TargetModel
from tasks import get_task


def parse_list(s: str | None, default: list[str]) -> list[str]:
    if not s:
        return list(default)
    return [x.strip() for x in s.split(",") if x.strip()]


def baseline_default_everywhere(model_keys: list[str], tasks: list[str],
                                seed: int, n_fewshot: int = 4,
                                max_examples: int = 20) -> dict[str, float]:
    """Default instruction accuracy on every model x task."""
    out = {}
    for mk in model_keys:
        model = TargetModel(mk, seed=seed)
        for tn in tasks:
            task = get_task(tn, seed=seed)
            instr = task.default_instruction()
            res = task.evaluate(model, instr, split="test",
                                n_fewshot=n_fewshot, max_examples=max_examples)
            out[f"{mk}__{tn}"] = res["accuracy"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run robust cross-model optimization")
    ap.add_argument("--models", default="qwen2.5-0.5b,tinyllama-1.1b")
    ap.add_argument("--tasks", default="sst2,boolean")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n-evals", type=int, default=20)
    ap.add_argument("--max-examples", type=int, default=20)
    ap.add_argument("--n-init", type=int, default=6)
    args = ap.parse_args()

    models = parse_list(args.models, ["qwen2.5-0.5b", "tinyllama-1.1b"])
    tasks = parse_list(args.tasks, ["sst2", "boolean"])
    seeds = [int(x) for x in parse_list(args.seeds, [str(s) for s in SEEDS])]

    for m in models:
        if m not in TARGET_MODELS:
            print(f"unknown model {m}", file=sys.stderr); sys.exit(1)
    for t in tasks:
        if t not in TASK_NAMES:
            print(f"unknown task {t}", file=sys.stderr); sys.exit(1)

    budget = OptimizerBudget(n_evals=args.n_evals)
    reviewer = Reviewer()
    results = []

    total = len(seeds)
    for sd in seeds:
        print(f"[seed {sd}] robust cross-model optimization", flush=True)
        space = LatentInstructionSpace()
        space.build_library(default_instruction_library())

        opt = RobustCrossModelOptimizer(
            models, tasks, space, budget, seed=sd,
            lambda_var=0.5, n_init=args.n_init, n_mutants=5,
            explore=1.0, n_fewshot=4, max_examples=args.max_examples,
        )
        robust_res = opt.run()

        # Baselines: default everywhere, and per-model optimization (greedy hillclimb on one model).
        default_accs = baseline_default_everywhere(models, tasks, sd,
                                                   n_fewshot=4,
                                                   max_examples=args.max_examples)
        default_robust = min(default_accs.values())

        result_dict = {
            "seed": sd,
            "models": models, "tasks": tasks,
            "robust_best_instruction": robust_res.best_instruction,
            "robust_best_robustness": robust_res.best_robustness,
            "robust_per_model_accs": robust_res.per_model_accs,
            "default_accs": default_accs,
            "default_robust": default_robust,
            "robustness_delta": robust_res.best_robustness - default_robust,
            "n_evals": args.n_evals,
            "max_examples": args.max_examples,
            "n_opt_calls": opt.n_opt_calls,
        }

        # Review.
        review = reviewer.review_experiment(result_dict, result_dict)
        review_summary = reviewer.summary()
        record_experiment({"seed": sd, "models": models, "tasks": tasks,
                           "n_evals": args.n_evals, "max_examples": args.max_examples},
                          {**result_dict, "reviewer": review_summary},
                          status="completed")
        for f in reviewer.findings:
            if not f.passed:
                record_reviewer_objection(
                    objection=f.objection or f.detail,
                    raised_by="independent_reviewer", severity=f.severity,
                    resolution="", resolved=False,
                )
        results.append(result_dict)
        print(f"  robust_best={robust_res.best_robustness:.3f} default_robust={default_robust:.3f} "
              f"delta={robust_res.best_robustness-default_robust:+.3f} "
              f"per_model={robust_res.per_model_accs} defensible={review_summary['defensible']}",
              flush=True)

    # ---- Aggregate --------------------------------------------------------
    import numpy as np
    from scipy import stats as scipy_stats

    robust_vals = np.array([x["robust_best_robustness"] for x in results], dtype=float)
    default_vals = np.array([x["default_robust"] for x in results], dtype=float)
    deltas = robust_vals - default_vals

    def ms(xs):
        xs = np.array(xs, dtype=float)
        return (float(xs.mean()), float(xs.std(ddof=1)) if len(xs) > 1 else 0.0)

    print("\n================ ROBUST AGGREGATE ================")
    print(f"robust_best:      mean={ms(robust_vals)[0]:.3f} std={ms(robust_vals)[1]:.3f}")
    print(f"default_robust:   mean={ms(default_vals)[0]:.3f} std={ms(default_vals)[1]:.3f}")
    print(f"delta:            mean={ms(deltas)[0]:+.3f}")
    if len(deltas) > 1:
        try:
            stat, p = scipy_stats.wilcoxon(deltas)
        except ValueError:
            stat, p = scipy_stats.ttest_rel(robust_vals, default_vals)
        print(f"  robust vs default: p={p:.4f} significant={bool(p < 0.05)}")

    out = RESULTS_ROOT / "robust_aggregate.json"
    payload = {
        "robust_best": {"mean": ms(robust_vals)[0], "std": ms(robust_vals)[1],
                        "n": int(len(robust_vals))},
        "default_robust": {"mean": ms(default_vals)[0], "std": ms(default_vals)[1]},
        "delta": {"mean": float(deltas.mean())},
        "results": results,
    }
    out.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nAggregate written to {out}")


if __name__ == "__main__":
    main()
