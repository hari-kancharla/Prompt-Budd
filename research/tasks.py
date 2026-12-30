"""Task definitions for instruction optimization.

Each task provides:
  * a held-out train / validation / test split,
  * few-shot prompt construction,
  * answer extraction from a target-model generation,
  * an accuracy metric on held-out data.

Tasks are designed so that at least one (Boolean) is fully synthetic and
uncontaminated by instruction-tuning corpora, allowing clean measurement of
genuine generalization vs. memorization.
"""
from __future__ import annotations

import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from datasets import load_from_disk

from config import DEFAULT_SEED, HELDOUT_FRAC, MAX_NEW_TOKENS, N_FEWSHOT, TASK_NAMES, SEEDS, TASK_MAX_NEW_TOKENS


@dataclass
class Example:
    text: str
    label: str | int
    choices: list[str] | None = None


class Task(ABC):
    def __init__(self, name: str, seed: int = DEFAULT_SEED):
        self.name = name
        self.seed = seed
        self.rng = random.Random(seed)
        self.train: list[Example] = []
        self.val: list[Example] = []
        self.test: list[Example] = []
        self._load()

    # ---------------------------------------------------------------- #
    @abstractmethod
    def _load(self) -> None: ...

    @abstractmethod
    def default_instruction(self) -> str: ...

    @abstractmethod
    def format_example(self, ex: Example, include_label: bool = True) -> str: ...

    @abstractmethod
    def extract_answer(self, generation: str) -> str | int | None: ...

    def accuracy(self, generations: list[str], targets: list[str | int]) -> float:
        correct = 0
        for gen, tgt in zip(generations, targets):
            pred = self.extract_answer(gen)
            if pred is not None and str(pred).strip().lower() == str(tgt).strip().lower():
                correct += 1
        return correct / max(1, len(targets))

    # ---------------------------------------------------------------- #
    def fewshot_prompt(self, instruction: str, demos: list[Example], query: str) -> str:
        """Build instruction + few-shot demonstrations + query input."""
        lines = [instruction.strip(), ""]
        for ex in demos:
            lines.append(self.format_example(ex, include_label=True))
            lines.append("")
        lines.append(self.format_example(Example(text=query, label=""), include_label=False))
        return "\n".join(lines)

    def sample_demos(self, n: int, exclude: list[Example] | None = None) -> list[Example]:
        pool = [e for e in self.train if exclude is None or e not in exclude]
        return self.rng.sample(pool, min(n, len(pool)))

    def evaluate(self, model, instruction: str, split: str = "test",
                 n_fewshot: int = N_FEWSHOT, max_examples: int | None = None,
                 max_new_tokens: int | None = None) -> dict:
        """Evaluate an instruction on a split; return metrics + predictions."""
        if max_new_tokens is None:
            max_new_tokens = TASK_MAX_NEW_TOKENS.get(self.name, MAX_NEW_TOKENS)

        data = {"train": self.train, "val": self.val, "test": self.test}[split]
        if max_examples is not None:
            data = data[:max_examples]

        generations, targets, latencies = [], [], []
        token_usage = 0
        for ex in data:
            demos = self.sample_demos(n_fewshot, exclude=[ex])
            prompt = self.fewshot_prompt(instruction, demos, ex.text)
            gen = model.generate(prompt, max_new_tokens=max_new_tokens)
            generations.append(gen.text)
            targets.append(ex.label)
            latencies.append(gen.latency_s)
            token_usage += gen.output_tokens

        acc = self.accuracy(generations, targets)
        return {
            "task": self.name,
            "split": split,
            "instruction": instruction,
            "n": len(data),
            "accuracy": acc,
            "n_fewshot": n_fewshot,
            "tokens": token_usage,
            "mean_latency_s": float(np.mean(latencies)) if latencies else 0.0,
            "predictions": generations,
            "targets": [str(t) for t in targets],
        }


# ==================================================================== #
# SST-2: binary sentiment
# ==================================================================== #
class SST2(Task):
    def __init__(self, seed: int = DEFAULT_SEED):
        super().__init__("sst2", seed)

    def _load(self) -> None:
        ds = load_from_disk("research/data/sst2_train")
        # sst2 has no official train/val split in the 'train' dir we saved; make our own.
        examples = [Example(text=r["sentence"], label="positive" if r["label"] == 1 else "negative")
                    for r in ds]
        self.rng.shuffle(examples)
        n_val = int(len(examples) * HELDOUT_FRAC)
        self.train = examples[n_val * 2:]     # hold out val + test from training
        self.val = examples[:n_val]
        self.test = examples[n_val:n_val * 2]

    def default_instruction(self) -> str:
        return ("Classify the sentiment of the following movie review as positive or negative. "
                "Answer with exactly one word: positive or negative.")

    def format_example(self, ex: Example, include_label: bool = True) -> str:
        label = f"Label: {ex.label}" if include_label else "Label:"
        return f"Review: {ex.text}\n{label}"

    def extract_answer(self, generation: str) -> str | None:
        g = generation.lower()
        # Robust to rambling: find the last occurring sentiment word.
        last = None
        for m in re.finditer(r"\b(positive|negative)\b", g):
            last = m.group(1)
        return last


# ==================================================================== #
# AG News: 4-class topic classification
# ==================================================================== #
class AGNews(Task):
    LABELS = ["World", "Sports", "Business", "Sci/Tech"]

    def __init__(self, seed: int = DEFAULT_SEED):
        super().__init__("agnews", seed)

    def _load(self) -> None:
        ds = load_from_disk("research/data/agnews_train")
        examples = [Example(text=r["text"], label=self.LABELS[int(r["label"])],
                            choices=self.LABELS) for r in ds]
        self.rng.shuffle(examples)
        n_val = int(len(examples) * HELDOUT_FRAC)
        self.train = examples[n_val * 2:]
        self.val = examples[:n_val]
        self.test = examples[n_val:n_val * 2]

    def default_instruction(self) -> str:
        return ("Classify the following news article into one of these categories: "
                "World, Sports, Business, or Sci/Tech. Answer with exactly one category word.")

    def format_example(self, ex: Example, include_label: bool = True) -> str:
        label = f"Label: {ex.label}" if include_label else "Label:"
        return f"Article: {ex.text}\n{label}"

    def extract_answer(self, generation: str) -> str | None:
        g = generation.lower()
        # Robust to rambling: find the last occurring category word.
        last = None
        for lab in self.LABELS:
            if lab.lower() in g:
                last = lab
        return last


# ==================================================================== #
# GSM8K: grade-school math (harder, contamination-prone)
# ==================================================================== #
class GSM8K(Task):
    def __init__(self, seed: int = DEFAULT_SEED):
        super().__init__("gsm8k", seed)

    def _load(self) -> None:
        ds = load_from_disk("research/data/gsm8k_train")
        examples = [Example(text=r["question"], label=self._ans(r["answer"])) for r in ds]
        self.rng.shuffle(examples)
        n_val = int(len(examples) * HELDOUT_FRAC)
        self.train = examples[n_val * 2:]
        self.val = examples[:n_val]
        self.test = examples[n_val:n_val * 2]

    @staticmethod
    def _ans(answer: str) -> str:
        m = re.search(r"####\s*([\d\.,]+)", answer)
        return m.group(1).replace(",", "") if m else answer

    def default_instruction(self) -> str:
        return "Solve the following math word problem. Show your reasoning and give the final numeric answer."

    def format_example(self, ex: Example, include_label: bool = True) -> str:
        label = f"Answer: {ex.label}" if include_label else "Answer:"
        return f"Problem: {ex.text}\n{label}"

    def extract_answer(self, generation: str) -> str | None:
        nums = re.findall(r"[\d\.,]+", generation)
        return nums[-1].replace(",", "") if nums else None

    def accuracy(self, generations: list[str], targets: list[str | int]) -> float:
        correct = 0
        for gen, tgt in zip(generations, targets):
            pred = self.extract_answer(gen)
            if pred is not None and pred.replace(".", "") == str(tgt).replace(".", ""):
                correct += 1
        return correct / max(1, len(targets))


# ==================================================================== #
# Boolean: fully synthetic logic task (uncontaminated, controlled)
# ==================================================================== #
class BooleanLogic(Task):
    """Evaluate boolean expressions over variables A, B, C.

    Fully synthetic: no contamination risk, difficulty controllable by
    expression depth, ideal for measuring genuine reasoning generalization.
    """

    def __init__(self, seed: int = DEFAULT_SEED, n_examples: int = 4000, depth: int = 3):
        self.n_examples = n_examples
        self.depth = depth
        super().__init__("boolean", seed)

    def _load(self) -> None:
        examples = []
        vars_ = ["A", "B", "C"]
        for _ in range(self.n_examples):
            expr, value = self._random_expr(self.depth, vars_)
            examples.append(Example(text=expr, label="True" if value else "False"))
        self.rng.shuffle(examples)
        n_val = int(len(examples) * HELDOUT_FRAC)
        self.train = examples[n_val * 2:]
        self.val = examples[:n_val]
        self.test = examples[n_val:n_val * 2]

    def _random_expr(self, depth, vars_):
        import random as _r
        if depth == 0 or _r.random() < 0.3:
            v = _r.choice(vars_)
            val = _r.choice([True, False])
            return v, val
        op = _r.choice(["AND", "OR", "XOR"])
        l, lv = self._random_expr(depth - 1, vars_)
        r, rv = self._random_expr(depth - 1, vars_)
        if op == "AND": v = lv and rv
        elif op == "OR": v = lv or rv
        else: v = (lv and not rv) or (not lv and rv)
        return f"({l} {op} {r})", v

    def default_instruction(self) -> str:
        return ("Evaluate the following boolean expression over variables A, B, C "
                "(each True or False) and answer with True or False.")

    def format_example(self, ex: Example, include_label: bool = True) -> str:
        label = f"Result: {ex.label}" if include_label else "Result:"
        return f"Expression: {ex.text}\n{label}"

    def extract_answer(self, generation: str) -> str | None:
        g = generation.lower().strip()
        if g.startswith("true"): return "True"
        if g.startswith("false"): return "False"
        m = re.search(r"\b(true|false)\b", g)
        return m.group(1).capitalize() if m else None


TASK_REGISTRY: dict[str, type[Task]] = {
    "sst2": SST2,
    "agnews": AGNews,
    "gsm8k": GSM8K,
    "boolean": BooleanLogic,
}


def get_task(name: str, seed: int = DEFAULT_SEED, **kwargs) -> Task:
    if name not in TASK_REGISTRY:
        raise ValueError(f"unknown task {name!r}; choices: {list(TASK_REGISTRY)}")
    return TASK_REGISTRY[name](seed=seed, **kwargs)


__all__ = ["Task", "Example", "SST2", "AGNews", "GSM8K", "BooleanLogic",
           "TASK_REGISTRY", "get_task", "TASK_NAMES"]
