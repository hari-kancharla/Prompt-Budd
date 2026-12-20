"""Robust cross-model instruction optimization (max-min objective).

Hypothesis: instructions optimized for worst-case accuracy across models
transfer better across models than instructions optimized for peak accuracy
on a single model.

Addressing literature gap: "prompts overfit to a single model and do not
transfer across model families."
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
from reviewer import Reviewer
from robust_crossmodel import RobustCrossModelOptimizer
from score import evaluate_perplexity
from target import TargetModel
from tasks import get_task

import numpy as np


def parse_list(s: str | None, default: list[str]) -> list[str]:
    if not s:
        return list(default)
    return [x.strip() for x in s.split(",") if x.strip()]


def baseline_default_everywhere(model_keys: list[str], task_name: str,
                                seed: int, n_fewshot: int = 4,
                                max_examples: int = 30) -> dict[str, float]:
    """Default instruction accuracy on every model."""
    out = {}
    task = get_task(task_name, seed=seed)
    default_instr = task.default_instruction()
    for mk in model_keys:
        model = TargetModel(mk, seed=seed)
        res = evaluate_perplexity(model, task, default_instr, split="test",
                                  n_fewshot=n_fewshot, max_examples=max_examples)
        out[mk] = res["accuracy"]
    return out


def baseline_random_latent_everywhere(model_keys: list[str], task_name: str,
                                      seed: int, n_evals: int = 10,
                                      max_examples: int = 30) -> dict[str, float]:
    """Random latent search: sample n_evals random z's on each model, return
    min accuracy across models (same robust metric)."""
    space = LatentInstructionSpace()
    space.build_library(default_instruction_library())
    rng = np.random.default_rng(seed)

    best_robust = -1.0
    best_instr = ""
    for _ in range(n_evals):
        z = space.random_z(rng)
        instr = space.decode(z, top_k=1, blend=False)
        accs = {}
        for mk in model_keys:
            model = TargetModel(mk, seed=seed)
            task = get_task(task_name, seed=seed)
            res = evaluate_perplexity(model, task, instr, split="test",
                                      n_fewshot=4, max_examples=max_examples)
            accs[mk] = res["accuracy"]
        robust = min(accs.values())
        if robust > best_robust:
            best_robust = robust
            best_instr = instr
    return {"best_robust": best_robust, "best_instruction": best_instr}


def main() -> None:
    ap = argparse.ArgumentParser(description="Robust cross-model instruction optimization")
    ap.add_argument("--models", default="qwen2.5-0.5b,tinyllama-1.1b")
    ap.add_argument("--tasks", default="sst2")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n-evals", type=int, default=10)
    ap.add_argument("--max-examples", type=int, default=20)
    ap.add_argument("--n-init", type=int, default=4)
    args = ap.parse_args()

    models = parse_list(args.models, ["qwen2.5-0.5b", "tinyllama-1.1b"])
    tasks = parse_list(args.tasks, ["sst2"])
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

    total = len(tasks) * len(seeds)
    count = 0

    for tn in tasks:
        for sd in seeds:
            count += 1
            model_str = "+".join(models)
            print("[{}/{}] {} | {} | seed {}".format(count, total, model_str, tn, sd), flush=True)
            try:
                space = LatentInstructionSpace()
                space.build_library(default_instruction_library())

                opt = RobustCrossModelOptimizer(
                    models, tn, space, budget, seed=sd,
                    n_init=args.n_init, n_mutants=5,
                    explore=1.0, n_fewshot=4, max_examples=args.max_examples,
                )
                robust_res = opt.run()

                # Baselines
                default_accs = baseline_default_everywhere(models, tn, sd,
                                                           n_fewshot=4,
                                                           max_examples=args.max_examples)
                default_robust = min(default_accs.values())

                random_res = baseline_random_latent_everywhere(
                    models, tn, sd, n_evals=args.n_evals,
                    max_examples=args.max_examples,
                )

                result_dict = {
                    "seed": sd,
                    "models": models, "task": tn,
                    "robust_best_instruction": robust_res.best_instruction,
                    "robust_best_robustness": robust_res.best_robustness,
                    "robust_per_model_accs": robust_res.per_model_accs,
                    "default_accs": default_accs,
                    "default_robust": default_robust,
                    "random_latent_robust": random_res["best_robust"],
                    "random_latent_instruction": random_res["best_instruction"],
                    "robustness_delta_vs_default": robust_res.best_robustness - default_robust,
                    "robustness_delta_vs_random": robust_res.best_robustness - random_res["best_robust"],
                    "n_evals": args.n_evals,
                    "max_examples": args.max_examples,
                }

                config = {"seed": sd, "models": models, "task": tn,
                          "n_evals": args.n_evals, "max_examples": args.max_examples,
                          "method": "robust_crossmodel_perplexity"}
                review = reviewer.review_experiment(result_dict, config)
                review_summary = reviewer.summary()
                record_experiment(config, {**result_dict, "reviewer": review_summary},
                                  status="completed")
                for f in reviewer.findings:
                    if not f.passed:
                        record_reviewer_objection(
                            objection=f.objection or f.detail,
                            raised_by="independent_reviewer", severity=f.severity,
                            resolution="", resolved=False,
                        )
                results.append(result_dict)
                print(f"  robust={robust_res.best_robustness:.3f} "
                      f"default_robust={default_robust:.3f} "
                      f"random_robust={random_res['best_robust']:.3f} "
                      f"delta_vs_default={robust_res.best_robustness-default_robust:+.3f} "
                      f"delta_vs_random={robust_res.best_robustness-random_res['best_robust']:+.3f}",
                      flush=True)

            except Exception as e:  # noqa: BLE001
                from records import record_failed_experiment
                record_failed_experiment(
                    config={"models": models, "task": tn, "seed": sd,
                            "type": "robust_crossmodel"},
                    error=str(e),
                    lesson="Robust cross-model experiment crashed.",
                )
                print(f"  FAILED: {e}", flush=True)

    # ---- Aggregate --------------------------------------------------------
    import numpy as np
    from scipy import stats as scipy_stats

    robust_vals = np.array([x["robust_best_robustness"] for x in results], dtype=float)
    default_vals = np.array([x["default_robust"] for x in results], dtype=float)
    random_vals = np.array([x["random_latent_robust"] for x in results], dtype=float)
    delta_default = robust_vals - default_vals
    delta_random = robust_vals - random_vals

    def ms(xs):
        xs = np.array(xs, dtype=float)
        return (float(xs.mean()), float(xs.std(ddof=1)) if len(xs) > 1 else 0.0)

    print("\n================ ROBUST CROSS-MODEL AGGREGATE ================")
    print(f"robust_best:      mean={ms(robust_vals)[0]:.3f} std={ms(robust_vals)[1]:.3f} n={len(robust_vals)}")
    print(f"default_robust:   mean={ms(default_vals)[0]:.3f} std={ms(default_vals)[1]:.3f}")
    print(f"random_latent:    mean={ms(random_vals)[0]:.3f} std={ms(random_vals)[1]:.3f}")
    print(f"delta vs default: mean={ms(delta_default)[0]:+.3f}")
    print(f"delta vs random:  mean={ms(delta_random)[0]:+.3f}")
    if len(delta_default) > 1:
        try:
            stat, p = scipy_stats.wilcoxon(delta_default)
        except ValueError:
            stat, p = scipy_stats.ttest_rel(robust_vals, default_vals)
        print(f"  robust vs default: p={p:.4f} significant={bool(p < 0.05)}")
    if len(delta_random) > 1:
        try:
            stat, p = scipy_stats.wilcoxon(delta_random)
        except ValueError:
            stat, p = scipy_stats.ttest_rel(robust_vals, random_vals)
        print(f"  robust vs random: p={p:.4f} significant={bool(p < 0.05)}")

    out = RESULTS_ROOT / "robust_crossmodel_aggregate.json"
    payload = {
        "robust_best": {"mean": ms(robust_vals)[0], "std": ms(robust_vals)[1], "n": int(len(robust_vals))},
        "default_robust": {"mean": ms(default_vals)[0], "std": ms(default_vals)[1]},
        "random_latent_robust": {"mean": ms(random_vals)[0], "std": ms(random_vals)[1]},
        "delta_vs_default": {"mean": float(delta_default.mean())},
        "delta_vs_random": {"mean": float(delta_random.mean())},
        "results": results,
    }
    out.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nAggregate written to {out}")


if __name__ == "__main__":
    main()
