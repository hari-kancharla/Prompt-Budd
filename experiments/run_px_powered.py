"""Powered perplexity-based experiment: does LIOS beat defaults on SST-2?

Perplexity-based classification works on small models where generation fails.
Run properly-powered: multiple seeds, held-out test, negative controls,
bootstrap CIs, Wilcoxon significance.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))

from config import SEEDS, TARGET_MODELS, TASK_NAMES, OptimizerBudget, RESULTS_ROOT
from perplexity_eval import ExperimentRunner, aggregate
from records import (record_experiment, record_failed_experiment,
                     record_reviewer_objection)
from reviewer import Reviewer


def parse_list(s: str | None, default: list[str]) -> list[str]:
    if not s:
        return list(default)
    return [x.strip() for x in s.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Powered perplexity experiment")
    ap.add_argument("--models", default="qwen2.5-0.5b")
    ap.add_argument("--source-tasks", default="sst2")
    ap.add_argument("--target-tasks", default="agnews")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n-evals", type=int, default=15)
    ap.add_argument("--max-examples", type=int, default=30)
    ap.add_argument("--n-init", type=int, default=5)
    args = ap.parse_args()

    models = parse_list(args.models, ["qwen2.5-0.5b"])
    source_tasks = parse_list(args.source_tasks, ["sst2"])
    target_tasks = parse_list(args.target_tasks, ["agnews"])
    seeds = [int(x) for x in parse_list(args.seeds, [str(s) for s in SEEDS])]

    for m in models:
        if m not in TARGET_MODELS:
            print(f"unknown model {m}", file=sys.stderr); sys.exit(1)
    for t in source_tasks + target_tasks:
        if t not in TASK_NAMES:
            print(f"unknown task {t}", file=sys.stderr); sys.exit(1)

    budget = OptimizerBudget(n_evals=args.n_evals)
    runner = ExperimentRunner(
        budget=budget, n_fewshot=4, max_examples=args.max_examples,
        n_init=args.n_init, n_mutants=5, explore=1.0,
    )
    reviewer = Reviewer()
    results = []

    total = len(models) * len(source_tasks) * len(target_tasks) * len(seeds)
    count = 0

    for mk in models:
        for st in source_tasks:
            for tt in target_tasks:
                if st == tt:
                    continue
                for sd in seeds:
                    count += 1
                    print(f"[{count}/{total}] {mk} | {st}->{tt} | seed {sd}", flush=True)
                    try:
                        r = runner.run_source(mk, st, tt, sd)
                    except Exception as e:  # noqa: BLE001
                        from records import record_failed_experiment
                        record_failed_experiment(
                            config={"model": mk, "source_task": st,
                                    "target_task": tt, "seed": sd,
                                    "method": "perplexity"},
                            error=str(e),
                            lesson="Powered perplexity experiment crashed.",
                        )
                        print(f"  FAILED: {e}", flush=True)
                        continue

                    review = reviewer.review_experiment(r.to_dict(), r.config)
                    review_summary = reviewer.summary()
                    r.stats["reviewer"] = review_summary
                    record_experiment(r.config, r.to_dict(), status="completed")
                    for f in reviewer.findings:
                        if not f.passed:
                            record_reviewer_objection(
                                objection=f.objection or f.detail,
                                raised_by="independent_reviewer",
                                severity=f.severity, resolution="", resolved=False,
                            )
                    results.append(r)
                    lious = r.lious_best.accuracy
                    default = r.baselines["default"].accuracy
                    print(f"  LIOS={lious:.3f} default={default:.3f} "
                          f"delta={lious-default:+.3f} "
                          f"defensible={review_summary['defensible']}", flush=True)

    agg = aggregate(results)
    print("\n================ POWERED PLEXITY AGGREGATE ================")
    print(json.dumps(agg, indent=2, default=str))

    out = RESULTS_ROOT / "px_powered_aggregate.json"
    out.write_text(json.dumps(agg, indent=2, default=str))
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
