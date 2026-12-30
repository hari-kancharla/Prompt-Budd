"""Target language model wrapper.

Provides a deterministic, CPU-feasible interface to a frozen causal language
model used as the *target* of prompt optimization. All generations are cached
and token usage is tracked so that matched compute / token budgets can be
enforced across competing optimizers.

The model is treated as a black-box function:
    (prompt, input) -> generated text
No gradients flow through the target; optimizers may only query it.
"""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import DEFAULT_TARGET, DEVICE, MAX_CONTEXT_TOKENS, MAX_NEW_TOKENS, TARGET_MODELS


@dataclass
class Generation:
    text: str
    input_tokens: int
    output_tokens: int
    prompt: str
    latency_s: float


class TargetModel:
    """Frozen causal LM queried only via forward passes (black-box fitness)."""

    # Class-level cache so repeated instantiations for the same model_key do not
    # reload the ~1GB weights from disk each time (major speedup on the matrix).
    _MODEL_CACHE: dict[str, tuple] = {}

    def __init__(self, model_key: str = DEFAULT_TARGET, seed: int = 0):
        if model_key not in TARGET_MODELS:
            raise ValueError(f"unknown target model {model_key!r}; choices: {list(TARGET_MODELS)}")
        self.model_key = model_key
        self.cfg = TARGET_MODELS[model_key]
        self.seed = seed
        self._lock = threading.Lock()

        tok_path = Path("research/models") / model_key
        if tok_path.exists():
            load_from = str(tok_path)
        else:
            load_from = self.cfg.hf_id

        cached = TargetModel._MODEL_CACHE.get(model_key)
        if cached is None:
            tokenizer = AutoTokenizer.from_pretrained(
                load_from, trust_remote_code=self.cfg.chat_template
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                load_from,
                trust_remote_code=self.cfg.chat_template,
                torch_dtype="auto",
            )
            model.to(DEVICE)
            model.eval()
            cached = (tokenizer, model)
            TargetModel._MODEL_CACHE[model_key] = cached
        self.tokenizer, self.model = cached

        torch.manual_seed(seed)

        # Budget bookkeeping (matched across optimizers).
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.n_calls = 0
        self.cache: dict[str, Generation] = {}

    # ------------------------------------------------------------------ #
    def _cache_key(self, prompt: str, max_new_tokens: int) -> str:
        h = hashlib.sha256()
        h.update(self.model_key.encode())
        h.update(prompt.encode("utf-8"))
        h.update(str(max_new_tokens).encode())
        return h.hexdigest()

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int | None = None) -> Generation:
        """Generate text for a single prompt. Results are cached."""
        if max_new_tokens is None:
            max_new_tokens = MAX_NEW_TOKENS
        key = self._cache_key(prompt, max_new_tokens)
        with self._lock:
            if key in self.cache:
                return self.cache[key]

        # Build input; optionally apply the model's chat template.
        if self.cfg.chat_template and hasattr(self.tokenizer, "apply_chat_template"):
            messages = [{"role": "user", "content": prompt}]
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            text = prompt

        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=MAX_CONTEXT_TOKENS
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        input_tokens = int(inputs["input_ids"].shape[1])

        import time

        t0 = time.time()
        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,          # greedy: deterministic, lower variance
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        latency = time.time() - t0

        # Slice off the input echo to get only newly generated tokens.
        gen_ids = out[0][input_tokens:]
        output_tokens = int(gen_ids.shape[0])
        gen_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        gen = Generation(
            text=gen_text.strip(),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            prompt=prompt,
            latency_s=latency,
        )
        with self._lock:
            self.cache[key] = gen
            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            self.n_calls += 1
        return gen

    def batch_generate(self, prompts: list[str], max_new_tokens: int | None = None) -> list[Generation]:
        return [self.generate(p, max_new_tokens) for p in prompts]

    def reset_budget(self) -> None:
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.n_calls = 0
        self.cache.clear()

    def budget_summary(self) -> dict:
        return {
            "model": self.model_key,
            "n_calls": self.n_calls,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
        }

    def encode(self, text: str) -> torch.Tensor:
        ids = self.tokenizer(text, return_tensors="pt", truncation=True,
                             max_length=MAX_CONTEXT_TOKENS)["input_ids"].to(DEVICE)
        return ids

    @torch.no_grad()
    def embed_text(self, text: str) -> torch.Tensor:
        """Mean-pooled embedding of text via the target model's input embeddings."""
        ids = self.encode(text)
        emb = self.model.get_input_embeddings()(ids)
        return emb.mean(dim=1).squeeze(0)


__all__ = ["TargetModel", "Generation"]
