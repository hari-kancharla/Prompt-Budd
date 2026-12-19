"""Run the experiment matrix with independent adversarial review.

For each experiment:
  1. Run the full LIOS + baseline + transfer protocol.
  2. Run the independent adversarial reviewer (8 checks).
  3. Persist the result + reviewer findings to research_records/ (JSONL).
  4. Fail-fast on critical reviewer failures (logged, not silently ignored).

At the end, aggregate across seeds and print a defensibility report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))

from config import SEEDS, TARGET_MODELS, TASK_NAMES, OptimizerBudget, RESULTS_ROOT
from eval import ExperimentRunner, aggregate
from records import (record_experiment, record_reviewer_objection,
                     record_open_question)
from reviewer import Reviewer


def parse_list(s: str | None, default: list[str]) -> list[str]:
    if not s:
        return list(default)
    return [x.strip() for x in s.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run LIOS matrix with reviewer")
    ap.add_argument("--models", default="qwen2.5-0.5b,tinyllama-1.1b")
    ap.add_argument("--source-tasks", default="sst2,agnews,boolean")
    ap.add_argument("--target-tasks", default="sst2,agnews,boolean")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n-evals", type=int, default=10)
    ap.add_argument("--max-examples", type=int, default=8)
    ap.add_argument("--n-init", type=int, default=4)
    ap.add_argument("--fail-on-critical", action="store_true",
                    help="raise if any experiment has a critical reviewer failure")
    args = ap.parse_args()

    models = parse_list(args.models, ["qwen2.5-0.5b", "tinyllama-1.1b"])
    source_tasks = parse_list(args.source_tasks, ["sst2", "agnews", "boolean"])
    target_tasks = parse_list(args.target_tasks, ["sst2", "agnews", "boolean"])
    seeds = [int(x) for x in parse_list(args.seeds, [str(s) for s in SEEDS])]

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
    reviewer = Reviewer()

    results = []
    total = len(models) * len(source_tasks) * len(target_tasks) * len(seeds)
    count = 0
    critical_failures = 0

    for mk in models:
        for st in source_tasks:
            for tt in target_tasks:
                if st == tt:
                    continue
                for sd in seeds:
                    count += 1
                    print(f"[{count}/{total}] {mk} | {st}->{tt} | seed {sd}",
                          flush=True)
                    try:
                        r = runner.run_source(mk, st, tt, sd)
                    except Exception as e:  # noqa: BLE001
                        # Record as a failed experiment; never swallow silently.
                        from records import record_failed_experiment
                        record_failed_experiment(
                            config={"model": mk, "source_task": st,
                                    "target_task": tt, "seed": sd},
                            error=str(e),
                            lesson="Experiment crashed; inspect and fix before scaling.",
                        )
                        print(f"  FAILED: {e}", flush=True)
                        continue

                    # Independent adversarial review.
                    review_findings = reviewer.review_experiment(r.to_dict(), r.config)
                    review_summary = reviewer.summary()
                    r.stats["reviewer"] = review_summary

                    # Persist result + reviewer findings.
                    record_experiment(r.config, r.to_dict(), status="completed")
                    for f in review_findings:
                        if not f.passed:
                            record_reviewer_objection(
                                objection=f.objection or f.detail,
                                raised_by="independent_reviewer",
                                severity=f.severity,
                                resolution="",
                                resolved=False,
                            )

                    if not review_summary["defensible"]:
                        critical_failures += 1
                        print(f"  REVIEWER: NOT DEFENSIBLE "
                              f"({review_summary['failed']}/{review_summary['checks']} checks failed)",
                              flush=True)
                    else:
                        print(f"  REVIEWER: defensible "
                              f"({review_summary['passed']}/{review_summary['checks']} passed)",
                              flush=True)

                    results.append(r)

    # ---- Aggregate + defensibility report --------------------------------
    agg = aggregate(results)
    print("\n================ DEFENSIBILITY REPORT ================")
    print(json.dumps(agg, indent=2, default=str))

    out = RESULTS_ROOT / "aggregate_with_review.json"
    out.write_text(json.dumps(agg, indent=2, default=str))
    print(f"\nAggregate + reviewer report written to {out}")

    record_experiment(
        config={"matrix": {"models": models, "source_tasks": source_tasks,
                           "target_tasks": target_tasks, "seeds": seeds,
                           "n_evals": args.n_evals,
                           "max_examples": args.max_examples}},
        result={"aggregate": agg, "n_experiments": len(results),
                "critical_reviewer_failures": critical_failures},
        status="completed",
    )

    if args.fail_on_critical and critical_failures > 0:
        print(f"\nABORT: {critical_failures} experiment(s) had critical reviewer failures.",
              file=sys.stderr)
        sys.exit(1)

    print(f"\nCompleted {len(results)}/{total} experiments.")


if __name__ == "__main__":
    main()
