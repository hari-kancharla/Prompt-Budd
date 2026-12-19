"""Run shared cross-model latent instruction space transfer experiments.

Tests whether a single latent instruction space (shared across Qwen2.5-0.5B and
TinyLlama-1.1B) yields better cross-model instruction transfer than per-model
optimization.

Primary question: does shared-space optimization on model A transfer better to
model B (same task) than optimizing directly on model B?
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))

from config import SEEDS, TARGET_MODELS, TASK_NAMES, RESULTS_ROOT
from records import record_experiment, record_reviewer_objection
from reviewer import Reviewer
from shared_space import run_shared_space_transfer


def parse_list(s: str | None, default: list[str]) -> list[str]:
    if not s:
        return list(default)
    return [x.strip() for x in s.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run shared-space transfer experiments")
    ap.add_argument("--models", default="qwen2.5-0.5b,tinyllama-1.1b")
    ap.add_argument("--tasks", default="sst2,agnews,boolean")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n-examples", type=int, default=12)
    ap.add_argument("--n-evals", type=int, default=12)
    ap.add_argument("--n-init", type=int, default=6)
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

    reviewer = Reviewer()
    results = []
    total = len(models) * (len(models) - 1) * len(tasks) * len(seeds)
    count = 0

    for src in models:
        for tgt in models:
            if src == tgt:
                continue
            for tn in tasks:
                for sd in seeds:
                    count += 1
                    print(f"[{count}/{total}] {src}->{tgt} | {tn} | seed {sd}",
                          flush=True)
                    try:
                        r = run_shared_space_transfer(src, tgt, tn, sd,
                                                      n_examples=args.n_examples,
                                                      n_evals=args.n_evals,
                                                      n_init=args.n_init)
                    except Exception as e:  # noqa: BLE001
                        from records import record_failed_experiment
                        record_failed_experiment(
                            config={"source_model": src, "target_model": tgt,
                                    "task": tn, "seed": sd, "type": "shared_space"},
                            error=str(e),
                            lesson="Shared-space experiment crashed.",
                        )
                        print(f"  FAILED: {e}", flush=True)
                        continue

                    result_dict = {
                        "source_model": r.source_model, "target_model": r.target_model,
                        "task": r.task, "seed": sd,
                        "shared_best_acc_on_source": r.shared_best_acc_on_source,
                        "shared_best_acc_on_target": r.shared_best_acc_on_target,
                        "per_model_best_acc_on_target": r.per_model_best_acc_on_target,
                        "default_acc_on_target": r.default_acc_on_target,
                        "transfer_delta_shared_vs_per_model": (
                            r.shared_best_acc_on_target - r.per_model_best_acc_on_target),
                        "transfer_delta_shared_vs_default": (
                            r.shared_best_acc_on_target - r.default_acc_on_target),
                    }
                    config = {"source_model": src, "target_model": tgt,
                              "task": tn, "seed": sd,
                              "n_examples": args.n_examples, "n_evals": args.n_evals}
                    review = reviewer.review_experiment(result_dict, config)
                    review_summary = reviewer.summary()
                    record_experiment(config, {"result": result_dict,
                                               "reviewer": review_summary},
                                      status="completed")
                    for f in reviewer.findings:
                        if not f.passed:
                            record_reviewer_objection(
                                objection=f.objection or f.detail,
                                raised_by="independent_reviewer", severity=f.severity,
                                resolution="", resolved=False,
                            )
                    results.append(result_dict)
                    print(f"  shared_on_target={r.shared_best_acc_on_target:.3f} "
                          f"per_model_on_target={r.per_model_best_acc_on_target:.3f} "
                          f"default={r.default_acc_on_target:.3f} "
                          f"delta_shared_vs_per_model={result_dict['transfer_delta_shared_vs_per_model']:+.3f}",
                          flush=True)

    # ---- Aggregate ---------------------------------------------------------
    import numpy as np
    from scipy import stats as scipy_stats

    shared_on_tgt = np.array([x["shared_best_acc_on_target"] for x in results],
                             dtype=float)
    per_model_on_tgt = np.array([x["per_model_best_acc_on_target"] for x in results],
                                dtype=float)
    default_on_tgt = np.array([x["default_acc_on_target"] for x in results],
                              dtype=float)
    delta_shared_per_model = shared_on_tgt - per_model_on_tgt
    delta_shared_default = shared_on_tgt - default_on_tgt

    def ms(xs):
        return (float(xs.mean()), float(xs.std(ddof=1)) if len(xs) > 1 else 0.0)

    print("\n================ SHARED-SPACE AGGREGATE ================")
    print(f"shared_on_target:       mean={ms(shared_on_tgt)[0]:.3f} std={ms(shared_on_tgt)[1]:.3f} n={len(shared_on_tgt)}")
    print(f"per_model_on_target:    mean={ms(per_model_on_tgt)[0]:.3f} std={ms(per_model_on_tgt)[1]:.3f}")
    print(f"default_on_target:      mean={ms(default_on_tgt)[0]:.3f} std={ms(default_on_tgt)[1]:.3f}")
    print(f"delta shared-vs-per-model: mean={ms(delta_shared_per_model)[0]:+.3f}")
    if len(delta_shared_per_model) > 1:
        try:
            stat, p = scipy_stats.wilcoxon(delta_shared_per_model)
        except ValueError:
            stat, p = scipy_stats.ttest_rel(shared_on_tgt, per_model_on_tgt)
        print(f"  shared vs per-model: p={p:.4f} significant={bool(p < 0.05)}")
    print(f"delta shared-vs-default: mean={ms(delta_shared_default)[0]:+.3f}")
    if len(delta_shared_default) > 1:
        try:
            stat, p = scipy_stats.wilcoxon(delta_shared_default)
        except ValueError:
            stat, p = scipy_stats.ttest_rel(shared_on_tgt, default_on_tgt)
        print(f"  shared vs default: p={p:.4f} significant={bool(p < 0.05)}")

    out = RESULTS_ROOT / "shared_space_aggregate.json"
    payload = {
        "shared_on_target": {"mean": ms(shared_on_tgt)[0], "std": ms(shared_on_tgt)[1],
                             "n": int(len(shared_on_tgt))},
        "per_model_on_target": {"mean": ms(per_model_on_tgt)[0], "std": ms(per_model_on_tgt)[1]},
        "default_on_target": {"mean": ms(default_on_tgt)[0], "std": ms(default_on_tgt)[1]},
        "delta_shared_vs_per_model": {"mean": float(delta_shared_per_model.mean())},
        "delta_shared_vs_default": {"mean": float(delta_shared_default.mean())},
        "results": results,
    }
    out.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nAggregate written to {out}")


if __name__ == "__main__":
    main()
