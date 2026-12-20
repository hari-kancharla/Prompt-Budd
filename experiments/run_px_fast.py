"""Fast powered perplexity experiment: LIOS on SST-2.

max_examples=10, n_evals=8, 5 seeds — fast enough to complete.
Tests whether perplexity-based LIOS beats default and random latent search.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))

from config import SEEDS, TARGET_MODELS, OptimizerBudget
from instruction_space import LatentInstructionSpace, default_instruction_library
from optimizer import LatentEvolutionaryOptimizer
from perplexity_eval import (
    baseline_default, baseline_random_library, baseline_empty, baseline_random_z,
)
from score import evaluate_perplexity
from surrogate import Surrogate
from target import TargetModel
from tasks import get_task

import numpy as np
from scipy import stats as scipy_stats


def run_one_seed(seed: int, n_evals: int = 8, max_examples: int = 10,
                 n_init: int = 4, n_mutants: int = 4):
    model = TargetModel("qwen2.5-0.5b", seed=seed)
    task = get_task("sst2", seed=seed)
    space = LatentInstructionSpace()
    space.build_library(default_instruction_library())
    surrogate = Surrogate()
    rng = np.random.default_rng(seed)

    opt = LatentEvolutionaryOptimizer(
        model, task, space, surrogate,
        budget=OptimizerBudget(n_evals=n_evals), seed=seed,
        n_init=n_init, n_mutants=n_mutants, explore=1.0, use_perplexity=True,
    )
    best = opt.run_perplexity()

    baselines = {
        "default": baseline_default(model, task, max_examples=max_examples),
        "random_library": baseline_random_library(model, task, space, rng,
                                                  max_examples=max_examples),
        "empty": baseline_empty(model, task, max_examples=max_examples),
        "random_z": baseline_random_z(model, task, space, rng,
                                      max_examples=max_examples),
    }

    return {
        "seed": seed,
        "lious": best.accuracy,
        "lious_instruction": best.instruction,
        "default": baselines["default"].accuracy,
        "random_library": baselines["random_library"].accuracy,
        "empty": baselines["empty"].accuracy,
        "random_z": baselines["random_z"].accuracy,
    }


def main():
    results = []
    for sd in SEEDS[:5]:
        print("[seed {}] sst2 perplexity LIOS".format(sd), flush=True)
        r = run_one_seed(sd)
        results.append(r)
        print("  LIOS={:.3f} default={:.3f} rand_lib={:.3f} empty={:.3f} rand_z={:.3f} delta_vs_default={:+.3f}".format(
            r['lious'], r['default'], r['random_library'], r['empty'], r['random_z'],
            r['lious'] - r['default']), flush=True)

    # Aggregate
    lious = np.array([r["lious"] for r in results])
    default = np.array([r["default"] for r in results])
    rand_lib = np.array([r["random_library"] for r in results])
    empty = np.array([r["empty"] for r in results])
    rand_z = np.array([r["random_z"] for r in results])

    def ms(xs):
        return (float(xs.mean()), float(xs.std(ddof=1)) if len(xs) > 1 else 0.0)

    print("\n================ SST-2 PERPLEXITY AGGREGATE (FAST) ================")
    print("lious:        mean={:.3f} std={:.3f}".format(ms(lious)[0], ms(lious)[1]))
    print("default:      mean={:.3f} std={:.3f}".format(ms(default)[0], ms(default)[1]))
    print("random_lib:   mean={:.3f} std={:.3f}".format(ms(rand_lib)[0], ms(rand_lib)[1]))
    print("empty:        mean={:.3f} std={:.3f}".format(ms(empty)[0], ms(empty)[1]))
    print("random_z:     mean={:.3f} std={:.3f}".format(ms(rand_z)[0], ms(rand_z)[1]))

    for name, arr in [("default", default), ("random_library", rand_lib),
                      ("empty", empty), ("random_z", rand_z)]:
        diff = lious - arr
        try:
            stat, p = scipy_stats.wilcoxon(diff)
        except ValueError:
            stat, p = scipy_stats.ttest_rel(lious, arr)
        print("lious vs {}: mean_delta={:+.3f} p={:.4f} significant_05={}".format(
            name, float(diff.mean()), float(p), bool(p < 0.05)))

    out = Path("research_records/results/px_sst2_fast_aggregate.json")
    payload = {
        "lious": {"mean": ms(lious)[0], "std": ms(lious)[1], "n": int(len(lious))},
        "default": {"mean": ms(default)[0], "std": ms(default)[1]},
        "random_library": {"mean": ms(rand_lib)[0], "std": ms(rand_lib)[1]},
        "empty": {"mean": ms(empty)[0], "std": ms(empty)[1]},
        "random_z": {"mean": ms(rand_z)[0], "std": ms(rand_z)[1]},
        "results": results,
        "significance": {
            "lious_vs_{}".format(name): {
                "mean_delta": float((lious - arr).mean()),
                "p": float(
                    scipy_stats.wilcoxon(lious - arr)[0]
                    if len(set(lious - arr)) > 1
                    else scipy_stats.ttest_rel(lious, arr)[1]
                ),
            }
            for name, arr in [("default", default), ("random_library", rand_lib),
                              ("empty", empty), ("random_z", rand_z)]
        },
    }
    out.write_text(json.dumps(payload, indent=2, default=str))
    print("\nWritten to {}".format(out))


if __name__ == "__main__":
    main()
