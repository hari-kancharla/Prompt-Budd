"""Power diagnostic: does instruction optimization beat default at all on the
uncontaminated Boolean task, with adequate statistical power?

If optimization can't beat default on a clean synthetic task, nothing downstream
(transfer, shared space) is meaningful. This is the foundation experiment.

Config (powered):
  n_evals=25          # real optimization budget
  max_examples=30     # reliable accuracy (~0.03 granularity)
  seeds=5
  models: qwen2.5-0.5b, tinyllama-1.1b
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))

from config import OptimizerBudget
from eval import ExperimentRunner, aggregate
from records import record_experiment
from reviewer import Reviewer


def main() -> None:
    runner = ExperimentRunner(
        budget=OptimizerBudget(n_evals=25),
        n_fewshot=4, max_examples=30, n_init=6, n_mutants=5, explore=1.0,
    )
    reviewer = Reviewer()
    results = []

    model_keys = ["qwen2.5-0.5b", "tinyllama-1.1b"]
    task_name = "boolean"
    seeds = [0, 1, 2, 3, 4]

    for mk in model_keys:
        for sd in seeds:
            print(f"[{mk}] boolean | seed {sd}", flush=True)
            r = runner.run_source(mk, task_name, task_name, sd)  # source==target ok here
            result_dict = r.to_dict()
            config = r.config

            review = reviewer.review_experiment(result_dict, config)
            review_summary = reviewer.summary()
            result_dict["reviewer"] = review_summary

            record_experiment(config, result_dict, status="completed")
            results.append(result_dict)

            lious = r.lious_best.accuracy
            default = r.baselines["default"].accuracy
            print(f"  LIOS={lious:.3f} default={default:.3f} delta={lious-default:+.3f} "
                  f"defensible={review_summary['defensible']}", flush=True)

    agg = aggregate(results)
    print("\n================ POWER DIAGNOSTIC ================")
    print(json.dumps(agg, indent=2, default=str))

    out = Path("research_records/results/power_diagnostic_boolean.json")
    out.write_text(json.dumps(agg, indent=2, default=str))
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
