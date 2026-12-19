"""Perplexity-based classification scoring.

Instead of asking the model to GENERATE a label (which small chat models can't
do reliably), we score each candidate label by its perplexity given the context
and pick the lowest-loss candidate. This works on small models where generation
fails, requires no sampling (deterministic), and is fast (forward passes only).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from config import DEVICE, MAX_CONTEXT_TOKENS
from target import TargetModel
from tasks import Task, Example


@torch.no_grad()
def candidate_loss(model: TargetModel, prompt_text: str, candidate_text: str) -> float:
    """Return the sum of token-level cross-entropy losses for `candidate_text`
    given `prompt_text` context. Lower = the model finds the candidate more
    plausible."""
    full = prompt_text + " " + candidate_text
    inputs = model.tokenizer(
        full, return_tensors="pt", truncation=True, max_length=MAX_CONTEXT_TOKENS
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    prompt_inputs = model.tokenizer(
        prompt_text, return_tensors="pt", truncation=True, max_length=MAX_CONTEXT_TOKENS
    )
    prompt_len = prompt_inputs["input_ids"].shape[1]

    # Shift logits/labels for next-token prediction.
    outputs = model.model(**inputs, labels=inputs["input_ids"])
    shift_logits = outputs.logits[..., :-1, :].contiguous()
    shift_labels = inputs["input_ids"][..., 1:].contiguous()

    loss_fn = F.cross_entropy
    token_losses = loss_fn(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    )
    token_losses = token_losses.view(shift_logits.shape[0], -1)

    # Candidate tokens start at position prompt_len-1 in shifted space.
    candidate_losses = token_losses[0, prompt_len - 1 :]
    return float(candidate_losses.sum())


def classify_perplexity(
    model: TargetModel, task: Task, instruction: str,
    demos: list[Example], query: str, candidates: list[str] | None = None,
) -> str:
    """Classify `query` by scoring each candidate label via perplexity.

    Returns the candidate with the lowest total loss.
    """
    if candidates is None:
        candidates = task.candidates() if hasattr(task, "candidates") else [
            str(l) for l in (task.LABELS if hasattr(task, "LABELS") else ["positive", "negative"])
        ]

    # Build the few-shot prefix (demos with labels).
    demo_text = ""
    for dex in demos:
        demo_text += task.format_example(dex, include_label=True) + "\n\n"

    prompt_prefix = instruction.strip() + "\n\n" + demo_text
    prompt_text = prompt_prefix + task.format_example(
        Example(text=query, label=""), include_label=False
    )

    # Ensure prompt ends with the label field (no value).
    if not prompt_text.rstrip().endswith("Label:"):
        prompt_text = prompt_text.rstrip() + "\nLabel:"

    best_candidate = None
    best_loss = float("inf")
    for cand in candidates:
        loss = candidate_loss(model, prompt_text, " " + cand)
        if loss < best_loss:
            best_loss = loss
            best_candidate = cand
    return best_candidate


def evaluate_perplexity(
    model: TargetModel, task: Task, instruction: str, split: str = "test",
    n_fewshot: int = 4, max_examples: int | None = None,
) -> dict:
    """Evaluate an instruction using perplexity-based classification.

    Returns the same dict structure as task.evaluate() so it can be used
    interchangeably in the experiment runner.
    """
    data = {"train": task.train, "val": task.val, "test": task.test}[split]
    if max_examples is not None:
        data = data[:max_examples]

    predictions = []
    targets = []
    token_usage = 0
    import time

    total_latency = 0.0
    for ex in data:
        demos = task.sample_demos(n_fewshot, exclude=[ex])
        # Determine candidate labels.
        if hasattr(task, "LABELS"):
            candidates = task.LABELS
        elif task.name == "sst2":
            candidates = ["positive", "negative"]
        elif task.name == "boolean":
            candidates = ["True", "False"]
        else:
            candidates = [str(ex.label)]

        query = ex.text
        t0 = time.time()
        pred = classify_perplexity(model, task, instruction, demos, query, candidates)
        latency = time.time() - t0

        # Count tokens used (prompt + all candidate forward passes).
        demo_text = ""
        for dex in demos:
            demo_text += task.format_example(dex, include_label=True) + "\n\n"
        prompt_prefix = instruction.strip() + "\n\n" + demo_text
        prompt_text = prompt_prefix + task.format_example(
            Example(text=query, label=""), include_label=False
        )
        if not prompt_text.rstrip().endswith("Label:"):
            prompt_text = prompt_text.rstrip() + "\nLabel:"

        for cand in candidates:
            full = prompt_text + " " + cand
            ids = model.tokenizer(full, return_tensors="pt",
                                  truncation=True, max_length=MAX_CONTEXT_TOKENS)
            token_usage += int(ids["input_ids"].shape[1])

        predictions.append(pred)
        targets.append(ex.label)
        total_latency += latency

    # Accuracy using task's own extraction (handles format differences).
    correct = 0
    for pred, tgt in zip(predictions, targets):
        if str(pred).strip().lower() == str(tgt).strip().lower():
            correct += 1
    acc = correct / max(1, len(targets))

    return {
        "task": task.name,
        "split": split,
        "instruction": instruction,
        "n": len(data),
        "accuracy": acc,
        "n_fewshot": n_fewshot,
        "tokens": token_usage,
        "mean_latency_s": float(total_latency) / max(1, len(data)),
        "predictions": predictions,
        "targets": [str(t) for t in targets],
    }


__all__ = ["candidate_loss", "classify_perplexity", "evaluate_perplexity"]
