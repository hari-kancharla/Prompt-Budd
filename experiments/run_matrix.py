"""Driver for the full cross-model x cross-task experiment matrix.

Run:
    python experiments/run_matrix.py [--models qwen2.5-0.5b,tinyllama-1.1b]
                                     [--source-tasks sst2,agnews,boolean,gsm8k]
                                     [--target-tasks sst2,agnews,boolean,gsm8k]
                                     [--seeds 0,1,2,3,4]
                                     [--n-evals 60]

Results are appended to research_records/results/ as JSONL (one line per
experiment) and an aggregate summary is printed at the end.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))

from config import SEEDS, TARGET_MODELS, TASK_NAMES, OptimizerBudget
from eval import ExperimentRunner, aggregate
from records import record_experiment, record_failed_experiment


def parse_list(s: str | None, default: list[str]) -> list[str]:
    if not s:
        return list(default)
    return [x.strip() for x in s.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run LIOS experiment matrix")
    ap.add_argument("--models", default="qwen2.5-0.5b,tinyllama-1.1b")
    ap.add_argument("--source-tasks", default="sst2,agnews,boolean")
    ap.add_argument("--target-tasks", default="sst2,agnews,boolean")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n-evals", type=int, default=10)
    ap.add_argument("--max-examples", type=int, default=8)
    ap.add_argument("--n-init", type=int, default=4)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    models = parse_list(args.models, ["qwen2.5-0.5b", "tinyllama-1.1b"])
    source_tasks = parse_list(args.source_tasks, ["sst2", "agnews", "boolean"])
    target_tasks = parse_list(args.target_tasks, ["sst2", "agnews", "boolean"])
    seeds = [int(x) for x in parse_list(args.seeds, [str(s) for s in SEEDS])]

    # Validate models exist locally.
    for m in models:
        if m not in TARGET_MODELS:
            print(f"unknown model {m}; choices: {list(TARGET_MODELS)}", file=sys.stderr)
            sys.exit(1)
    for t in source_tasks + target_tasks:
        if t not in TASK_NAMES:
            print(f"unknown task {t}; choices: {TASK_NAMES}", file=sys.stderr)
            sys.exit(1)

    budget = OptimizerBudget(n_evals=args.n_evals)
    runner = ExperimentRunner(
        budget=budget, n_fewshot=4, max_examples=args.max_examples,
        n_init=args.n_init, n_mutants=6, explore=1.0,
    )

    results = runner.run_matrix(models, source_tasks, target_tasks, seeds,
                                save=not args.no_save)

    agg = aggregate(results)
    print("\n================ AGGREGATE ================")
    print(json.dumps(agg, indent=2, default=str))

    # Persist aggregate.
    from config import RESULTS_ROOT
    out = RESULTS_ROOT / "aggregate.json"
    out.write_text(json.dumps(agg, indent=2, default=str))
    print(f"\nAggregate written to {out}")

    # Record aggregate as a research experiment record.
    record_experiment(
        config={"matrix": {"models": models, "source_tasks": source_tasks,
                           "target_tasks": target_tasks, "seeds": seeds,
                           "n_evals": args.n_evals}},
        result=agg,
        status="completed",
    )


if __name__ == "__main__":
    main()
