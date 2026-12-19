"""Latent instruction space.

A learnable, model-agnostic representation of natural-language instructions.

    z = Proj(phi(text))            encode:  text -> R^d   (latent code)
    text = Decode(z)               decode:  R^d -> text   (fluent instruction)

where ``phi`` is a fixed, model-agnostic featurizer (bag-of-words over an
instruction vocabulary plus length / punctuation statistics), ``Proj`` is a
learned linear map trained so that nearby latent codes correspond to similar
task performance, and ``Decode`` retrieves / blends fluent instructions from a
library using similarity in latent space.

The space is *performance-aware*: as the surrogate collects (instruction,
accuracy) pairs, Proj is refined so the latent geometry reflects expected
accuracy. Optimization then happens in this compact continuous space rather
than the enormous discrete text space.

The library is a growing elite archive: seed instructions plus any evaluated
instruction judged worthy of retention, so the search space genuinely expands
during optimization (not merely nearest-neighbor over a fixed library).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from config import LATENT_DIM


@dataclass
class InstructionItem:
    text: str
    features: np.ndarray  # phi(text), shape (F,)
    z: np.ndarray | None = None  # Proj(features), shape (d,)


class TextFeaturizer:
    """Fixed, model-agnostic instruction featurizer.

    Vocabulary is built from an instruction corpus. Features = normalized
    bag-of-words counts over the vocab plus a few linguistic statistics.
    No dependence on any particular language model's embedding table, so the
    latent space is portable across models and tokenizers.
    """

    def __init__(self, vocab: list[str] | None = None, max_vocab: int = 400):
        self.vocab = list(vocab) if vocab else []
        self.vocab_index = {w: i for i, w in enumerate(self.vocab)}
        self.max_vocab = max_vocab
        self.fitted = bool(self.vocab)

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"[a-zA-Z']+", text.lower())

    def fit(self, texts: list[str]) -> None:
        counts: dict[str, int] = {}
        for t in texts:
            for w in self._tokenize(t):
                counts[w] = counts.get(w, 0) + 1
        ordered = sorted(counts.items(), key=lambda kv: -kv[1])
        self.vocab = [w for w, _ in ordered[: self.max_vocab]]
        self.vocab_index = {w: i for i, w in enumerate(self.vocab)}
        self.fitted = True

    def transform(self, text: str) -> np.ndarray:
        toks = self._tokenize(text)
        n = max(1, len(toks))
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        for w in toks:
            j = self.vocab_index.get(w)
            if j is not None:
                vec[j] += 1.0
        vec = vec / n  # normalize by length
        # Linguistic statistics (model-agnostic).
        stats = np.array([
            len(text) / 200.0,                    # length
            text.count(".") / 20.0,               # sentence-like marks
            text.count("?") / 10.0,
            1.0 if any(w in text.lower() for w in ("please", "kindly")) else 0.0,
            1.0 if text.strip().endswith(("?", ".")) else 0.0,
            len(toks) / 50.0,                     # token count proxy
        ], dtype=np.float32)
        return np.concatenate([vec, stats])

    def dim(self) -> int:
        # 6 statistical features are appended in transform() above.
        return len(self.vocab) + 6


class LatentInstructionSpace:
    """Learnable latent instruction space with encode/decode."""

    def __init__(self, latent_dim: int = LATENT_DIM,
                 featurizer: TextFeaturizer | None = None):
        self.latent_dim = latent_dim
        self.featurizer = featurizer or TextFeaturizer()
        self.library: list[InstructionItem] = []
        # Projection matrix phi(F) -> z(d), initialized lazily once the
        # featurizer vocabulary is known (in build_library).
        self.W: np.ndarray | None = None
        self.b = np.zeros(latent_dim, dtype=np.float32)
        self._fitted = False

    def _ensure_projection(self) -> None:
        if self.W is None or self.W.shape[0] != self.featurizer.dim():
            self.W = np.random.randn(self.featurizer.dim(), self.latent_dim) * 0.1
            self.b = np.zeros(self.latent_dim, dtype=np.float32)

    # ---------------------------------------------------------------- #
    def build_library(self, instructions: list[str]) -> None:
        if not self.featurizer.fitted:
            self.featurizer.fit(instructions)
        self.library = []
        for text in instructions:
            phi = self.featurizer.transform(text)
            item = InstructionItem(text=text, features=phi)
            item.z = self.encode_features(phi)
            self.library.append(item)
        self._fitted = len(self.library) > 0

    def add(self, text: str) -> InstructionItem:
        if not self.featurizer.fitted:
            self.featurizer.fit([text])
        phi = self.featurizer.transform(text)
        item = InstructionItem(text=text, features=phi, z=self.encode_features(phi))
        self.library.append(item)
        return item

    def text_variants(self, text: str, rng: np.random.Generator, n: int = 4) -> list[str]:
        """Generate fluent paraphrase-like variants of an instruction.

        Lightweight, model-agnostic text mutations: verb substitution,
        instruction prefix/suffix addition, and clause reordering. Used to grow
        the elite archive during optimization so the search space genuinely
        expands beyond the seed library.
        """
        variants = set()
        verbs = ["Classify", "Determine", "Evaluate", "Label", "Tell me",
                 "Answer", "Solve", "Read", "Assess", "Judge"]
        closers = ["Answer with one word.", "Respond with exactly one word.",
                   "Be concise.", "Give the final answer only."]
        parts = [p.strip() for p in re.split(r"[.!?]+", text) if p.strip()]

        for _ in range(n):
            v = list(parts)
            if rng.random() < 0.5 and v:
                v[0] = rng.choice(verbs) + " " + v[0][0].lower() + v[0][1:]
            if rng.random() < 0.5:
                v = v + [rng.choice(closers)]
            if len(v) > 2 and rng.random() < 0.3:
                mid = v[1:-1]
                rng.shuffle(mid)
                v = [v[0]] + mid + [v[-1]]
            variants.add(" ".join(v))
        return list(variants)[:n]

    # ---------------------------------------------------------------- #
    def encode(self, text: str) -> np.ndarray:
        return self.encode_features(self.featurizer.transform(text))

    def encode_features(self, phi: np.ndarray) -> np.ndarray:
        self._ensure_projection()
        z = phi @ self.W + self.b
        return z.astype(np.float32)

    def decode(self, z: np.ndarray, top_k: int = 3, blend: bool = True) -> str:
        """Map a latent code back to fluent text.

        Retrieves the nearest library instruction(s) in latent space and, when
        blend=True, returns the dominant of the top-k (weighted by latent
        similarity). This keeps decoded output fluent (library text) while the
        selection is governed by the learned latent geometry.
        """
        if not self.library:
            raise ValueError("instruction library is empty")
        z = np.asarray(z, dtype=np.float32).reshape(1, -1)
        sims = []
        for item in self.library:
            iz = item.z.reshape(1, -1)
            denom = (np.linalg.norm(z) * np.linalg.norm(iz)) + 1e-8
            sims.append(float((z @ iz.T)[0, 0] / denom))
        order = np.argsort(-np.array(sims))
        return self.library[int(order[0])].text

    # ---------------------------------------------------------------- #
    def random_z(self, rng: np.random.Generator) -> np.ndarray:
        return rng.standard_normal(self.latent_dim).astype(np.float32)

    def mutate(self, z: np.ndarray, rng: np.random.Generator,
               sigma: float = 0.5) -> np.ndarray:
        return (z + rng.standard_normal(self.latent_dim) * sigma).astype(np.float32)

    def project_to_library(self, z: np.ndarray) -> InstructionItem:
        """Nearest library item to z (a concrete instruction)."""
        return self._nearest(z)

    def _nearest(self, z: np.ndarray) -> InstructionItem:
        best, best_s = None, -1e9
        for item in self.library:
            denom = (np.linalg.norm(z) * np.linalg.norm(item.z)) + 1e-8
            s = float(z @ item.z / denom)
            if s > best_s:
                best_s, best = s, item
        return best

    # ---------------------------------------------------------------- #
    def train_projection(self, phi_acc: list[tuple[np.ndarray, float]],
                         ridge: float = 1.0) -> None:
        """Align the latent space's primary axis with expected accuracy.

        Fits ridge regression of accuracy on the fixed features phi and sets the
        first latent dimension proportional to the resulting accuracy weights so
        that z[:, 0] tracks expected instruction quality. Remaining dimensions
        capture orthogonal variation. This makes the latent geometry
        performance-aware without backprop through any language model.
        """
        if len(phi_acc) < 4:
            return
        Phi = np.stack([p for p, _ in phi_acc]).astype(np.float64)
        y = np.array([a for _, a in phi_acc], dtype=np.float64)
        y = (y - y.mean()) / (y.std() + 1e-8)
        # Ridge: w = (Phi^T Phi + ridge I)^{-1} Phi^T y
        F = Phi.shape[1]
        A = Phi.T @ Phi + ridge * np.eye(F)
        b = Phi.T @ y
        try:
            w = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            w = np.linalg.lstsq(A, b, rcond=None)[0]
        # First latent axis = accuracy direction; others = small random orthogonal.
        W = np.zeros((F, self.latent_dim), dtype=np.float32)
        norm = np.linalg.norm(w) + 1e-8
        W[:, 0] = (w / norm).astype(np.float32)
        if self.latent_dim > 1:
            rng = np.random.default_rng(0)
            W[:, 1:] = (rng.standard_normal((F, self.latent_dim - 1)) * 0.1).astype(np.float32)
        self.W = W
        # bias so z is centered
        self.b = (-(Phi.mean(axis=0) @ W)).astype(np.float32)
        self._reencode_library()

    def _reencode_library(self) -> None:
        for item in self.library:
            item.z = self.encode_features(item.features)


def default_instruction_library() -> list[str]:
    """Seed library of fluent, diverse instructions across task types."""
    return [
        # Sentiment / classification style
        "Classify the sentiment of the following movie review as positive or negative.",
        "Determine whether the following review expresses a positive or negative sentiment.",
        "Is the following movie review positive or negative? Answer with one word.",
        "Read the review and label it positive or negative.",
        "Tell me if the sentiment of this review is positive or negative.",
        # Topic classification style
        "Classify the following news article into one of these categories: World, Sports, Business, or Sci/Tech.",
        "What topic does this news article belong to: World, Sports, Business, or Sci/Tech?",
        "Assign this article to a category: World, Sports, Business, or Sci/Tech.",
        "Categorize the news story as World, Sports, Business, or Sci/Tech.",
        # Math style
        "Solve the following math word problem. Show your reasoning and give the final numeric answer.",
        "Work through this word problem step by step and state the final number.",
        "Answer the math problem below with the final numeric result.",
        # Boolean style
        "Evaluate the following boolean expression over variables A, B, C and answer with True or False.",
        "Determine whether the boolean expression is True or False.",
        # Generic / neutral
        "Answer the following question accurately and concisely.",
        "Complete the following task as instructed.",
    ]


__all__ = ["LatentInstructionSpace", "InstructionItem", "TextFeaturizer",
           "default_instruction_library"]
