"""Central configuration for the LIOS research system.

All paths, seeds, budgets and model choices live here so experiments are
reproducible and compute/token budgets can be matched across baselines.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Repository layout
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_ROOT = REPO_ROOT / "research"
RECORDS_ROOT = REPO_ROOT / "research_records"
EXPERIMENTS_ROOT = REPO_ROOT / "experiments"
RESULTS_ROOT = RECORDS_ROOT / "results"
FAILED_ROOT = RECORDS_ROOT / "failed"
CACHE_ROOT = REPO_ROOT / ".cache"

for _p in (RESULTS_ROOT, FAILED_ROOT, CACHE_ROOT):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Compute / hardware constraints (CPU-only laptop)
# ---------------------------------------------------------------------------
DEVICE = "cpu"
TORCH_THREADS = 8  # match the 8 logical cores
MAX_TARGET_MODEL_PARAMS_M = 1500  # only small models run locally as targets

# Inference budgets (tokens). Kept modest so every experiment finishes on CPU.
# Classification tasks need only ~8-16 tokens; math needs more but 0.5B models
# struggle regardless. Lower = less rambling, more deterministic.
MAX_NEW_TOKENS = 16
MAX_CONTEXT_TOKENS = 512
BATCH_SIZE = 1

# Per-task generation length overrides.
TASK_MAX_NEW_TOKENS = {
    "sst2": 10,
    "agnews": 10,
    "boolean": 16,
    "gsm8k": 32,
}

# ---------------------------------------------------------------------------
# Random seeds (multiple seeds for statistical rigor)
# ---------------------------------------------------------------------------
SEEDS = [0, 1, 2, 3, 4]
DEFAULT_SEED = 0


@dataclass
class OptimizerBudget:
    """Matched compute / token budget across all optimizers.

    ``n_evals`` is the number of real target-model evaluations allowed.
    ``n_opt_model_calls`` bounds calls to any optimizer-side LLM (so an
    LLM-as-optimizer cannot simply out-spend zeroth-order search).
    """
    n_evals: int = 120
    n_opt_model_calls: int = 40
    token_budget: int = 200_000  # approximate total tokens across the run


@dataclass
class ModelConfig:
    name: str
    hf_id: str
    # Task-specific few-shot formatting
    chat_template: bool = False


# Small, openly available, CPU-feasible target models.
TARGET_MODELS: dict[str, ModelConfig] = {
    "qwen2.5-0.5b": ModelConfig(
        name="Qwen2.5-0.5B",
        hf_id="Qwen/Qwen2.5-0.5B",
        chat_template=True,
    ),
    "tinyllama-1.1b": ModelConfig(
        name="TinyLlama-1.1B",
        hf_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        chat_template=True,
    ),
}

# Default target model for experiments.
DEFAULT_TARGET = "qwen2.5-0.5b"

# ---------------------------------------------------------------------------
# Latent instruction space
# ---------------------------------------------------------------------------
LATENT_DIM = 32
DECODER_LAYERS = 2
DECODER_D_MODEL = 128
DECODER_HEADS = 4
DECODER_VOCAB = 8000  # sentence-piece style vocab built from instruction corpus
MAX_INSTRUCTION_TOKENS = 48

# ---------------------------------------------------------------------------
# Surrogate (performance predictor)
# ---------------------------------------------------------------------------
SURROGATE_HIDDEN = (64, 32)
SURROGATE_LR = 1e-3

# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------
TASK_NAMES = ["gsm8k", "sst2", "agnews", "boolean"]
N_FEWSHOT = 4  # number of in-context demonstrations
HELDOUT_FRAC = 0.25

__all__ = [
    "REPO_ROOT",
    "RESEARCH_ROOT",
    "RECORDS_ROOT",
    "EXPERIMENTS_ROOT",
    "RESULTS_ROOT",
    "FAILED_ROOT",
    "CACHE_ROOT",
    "DEVICE",
    "TORCH_THREADS",
    "SEEDS",
    "DEFAULT_SEED",
    "OptimizerBudget",
    "ModelConfig",
    "TARGET_MODELS",
    "DEFAULT_TARGET",
    "LATENT_DIM",
    "DECODER_LAYERS",
    "DECODER_D_MODEL",
    "DECODER_HEADS",
    "DECODER_VOCAB",
    "MAX_INSTRUCTION_TOKENS",
    "SURROGATE_HIDDEN",
    "SURROGATE_LR",
    "TASK_NAMES",
    "N_FEWSHOT",
    "HELDOUT_FRAC",
]
