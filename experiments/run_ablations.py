"""Run ablation studies: LIOS vs. matched-budget random search vs. hill-climb.

Each ablation runs under the identical n_evals / token budget on the same
(model, task, seed), answering: does the surrogate-guided latent search add
value over random search alone?
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))

from config import SEEDS, TARGET_MODELS, TASK_NAMES, OptimizerBudget, RESULTS_ROOT
from ablations import run_ablations
from records import record_experiment, record_reviewer_objection
from reviewer import Reviewer


def parse_list(s: str | None, default: list[str]) -> list[str]:
    if not s:
        return list(default)
    return [x.strip() for x in s.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run LIOS ablation studies")
    ap.add_argument("--models", default="qwen2.5-0.5b,tinyllama-1.1b")
    ap.add_argument("--tasks", default="sst2,agnews,boolean")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n-evals", type=int, default=10)
    ap.add_argument("--max-examples", type=int, default=8)
    args = ap.parse_args()

    models = parse_list(args.models, ["qwen2.5-0.5b", "tinyllama-1.1b"])
    tasks = parse_list(args.tasks, ["sst2", "agnews", "boolean"])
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
    total = len(models) * len(tasks) * len(seeds)
    count = 0

    for mk in models:
        for tn in tasks:
            for sd in seeds:
                count += 1
                print(f"[{count}/{total}] {mk} | {tn} | seed {sd}", flush=True)
                try:
                    abl = run_ablations(mk, tn, sd, budget=budget,
                                        n_fewshot=4, max_examples=args.max_examples)
                except Exception as e:  # noqa: BLE001
                    from records import record_failed_experiment
                    record_failed_experiment(
                        config={"model": mk, "task": tn, "seed": sd,
                                "type": "ablation"},
                        error=str(e),
                        lesson="Ablation crashed; inspect and fix before scaling.",
                    )
                    print(f"  FAILED: {e}", flush=True)
                    continue

                # Review each ablation result.
                for name, r in abl.items():
                    result_dict = {
                        "name": r.name, "best_accuracy": r.best_accuracy,
                        "best_instruction": r.best_instruction,
                        "n_evals": r.n_evals, "tokens": r.tokens,
                        "all_accuracies": r.all_accuracies,
                    }
                    config = {"model": mk, "task": tn, "seed": sd,
                              "ablation": name, "budget": asdict_budget(budget)}
                    review = reviewer.review_experiment(result_dict, config)
                    review_summary = reviewer.summary()
                    record_experiment(config, {
                        "ablation": result_dict, "reviewer": review_summary,
                    }, status="completed")
                    for f in reviewer.findings:
                        if not f.passed:
                            record_reviewer_objection(
                                objection=f.objection or f.detail,
                                raised_by="independent_reviewer", severity=f.severity,
                                resolution="", resolved=False,
                            )
                    results.append({
                        "config": config, "result": result_dict,
                        "reviewer": review_summary,
                    })
                    print(f"  {name}: acc={r.best_accuracy:.3f} "
                          f"(defensible={review_summary['defensible']})", flush=True)

    # ---- Aggregate: does LIOS beat matched random search? ----------------
    lios = [x["result"]["best_accuracy"] for x in results
            if x["result"]["name"] == "lios"]
    rand = [x["result"]["best_accuracy"] for x in results
            if x["result"]["name"] == "random_search"]
    hill = [x["result"]["best_accuracy"] for x in results
            if x["result"]["name"] == "hillclimb"]

    import numpy as np
    from scipy import stats as scipy_stats
    def mean_std(xs):
        xs = np.array(xs, dtype=float)
        return (float(xs.mean()), float(xs.std(ddof=1)) if len(xs) > 1 else 0.0)

    print("\n================ ABLATION AGGREGATE ================")
    print(f"LIOS:        mean={mean_std(lios)[0]:.3f} std={mean_std(lios)[1]:.3f} n={len(lios)}")
    print(f"random_search: mean={mean_std(rand)[0]:.3f} std={mean_std(rand)[1]:.3f} n={len(rand)}")
    print(f"hillclimb:   mean={mean_std(hill)[0]:.3f} std={mean_std(hill)[1]:.3f} n={len(hill)}")
    if len(lios) == len(rand) and len(lios) > 1:
        diff = np.array(lios) - np.array(rand)
        try:
            stat, p = scipy_stats.wilcoxon(diff)
        except ValueError:
            stat, p = scipy_stats.ttest_rel(lios, rand)
        print(f"LIOS vs random_search: mean_delta={float(diff.mean()):.3f} p={p:.4f} "
              f"significant={bool(p < 0.05)}")
    if len(lios) == len(hill) and len(lios) > 1:
        diff = np.array(lios) - np.array(hill)
        try:
            stat, p = scipy_stats.wilcoxon(diff)
        except ValueError:
            stat, p = scipy_stats.ttest_rel(lios, hill)
        print(f"LIOS vs hillclimb: mean_delta={float(diff.mean()):.3f} p={p:.4f} "
              f"significant={bool(p < 0.05)}")

    out = RESULTS_ROOT / "ablations_aggregate.json"
    payload = {
        "lios": {"mean": mean_std(lios)[0], "std": mean_std(lios)[1], "n": len(lios)},
        "random_search": {"mean": mean_std(rand)[0], "std": mean_std(rand)[1], "n": len(rand)},
        "hillclimb": {"mean": mean_std(hill)[0], "std": mean_std(hill)[1], "n": len(hill)},
        "results": results,
    }
    out.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nAblation aggregate written to {out}")


def asdict_budget(b: OptimizerBudget) -> dict:
    return {"n_evals": b.n_evals, "n_opt_model_calls": b.n_opt_model_calls,
            "token_budget": b.token_budget}


if __name__ == "__main__":
    main()
