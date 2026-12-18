"""Surrogate performance predictor for instruction quality.

Predicts expected task accuracy from a latent instruction code ``z``. Because
target-model evaluations are expensive (CPU forward passes), a cheap surrogate
lets us screen many candidate instructions before spending the real evaluation
budget.

Design choices for CPU feasibility and small data:
  * An ensemble of tiny MLPs trained by bootstrap on (z, accuracy) pairs.
  * Ensemble disagreement provides an uncertainty estimate for acquisition
    (upper-confidence-bound), balancing exploitation vs. exploration.
  * All models are small enough to train in milliseconds on CPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from config import DEVICE, LATENT_DIM, SURROGATE_HIDDEN, SURROGATE_LR


class _SurrogateMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, ...] = SURROGATE_HIDDEN):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.1)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):  # x: (B, in_dim)
        return self.net(x).squeeze(-1)


@dataclass
class Surrogate:
    """Bootstrap ensemble of tiny MLPs predicting accuracy from z."""

    in_dim: int = LATENT_DIM
    n_members: int = 5
    hidden: tuple[int, ...] = SURROGATE_HIDDEN
    lr: float = SURROGATE_LR
    epochs: int = 200
    batch: int = 16

    members: list[_SurrogateMLP] = field(default_factory=list)
    optimizers: list[torch.optim.Optimizer] = field(default_factory=list)
    z_mean: np.ndarray | None = None
    z_std: np.ndarray | None = None
    fitted: bool = False

    # ---------------------------------------------------------------- #
    def _normalize(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float32)
        if self.z_mean is None:
            return z
        return (z - self.z_mean) / (self.z_std + 1e-8)

    def fit(self, z_vals: list[np.ndarray], accs: list[float]) -> None:
        if len(z_vals) < 3:
            self.fitted = True
            return
        Z = np.stack(z_vals).astype(np.float32)
        y = np.array(accs, dtype=np.float32)
        self.z_mean = Z.mean(axis=0)
        self.z_std = Z.std(axis=0) + 1e-8
        Zn = self._normalize(Z)
        yt = torch.tensor(y, device=DEVICE)

        self.members = []
        self.optimizers = []
        n = len(Zn)
        for m in range(self.n_members):
            model = _SurrogateMLP(self.in_dim, self.hidden).to(DEVICE)
            opt = torch.optim.Adam(model.parameters(), lr=self.lr)
            # Bootstrap resample for uncertainty.
            idx = np.random.default_rng(m).choice(n, size=n, replace=True)
            Zb = torch.tensor(Zn[idx], device=DEVICE)
            yb = yt[idx]
            for _ in range(self.epochs):
                opt.zero_grad()
                pred = model(Zb)
                loss = nn.functional.mse_loss(pred, yb)
                loss.backward()
                opt.step()
            model.eval()
            self.members.append(model)
            self.optimizers.append(opt)
        self.fitted = True

    def predict(self, z: np.ndarray) -> float:
        """Mean predicted accuracy for a latent code."""
        if not self.fitted:
            return 0.5
        zn = self._normalize(z)
        with torch.no_grad():
            x = torch.tensor(zn, device=DEVICE).unsqueeze(0)
            preds = [float(m(x)[0]) for m in self.members]
        return float(np.mean(preds))

    def predict_with_uncertainty(self, z: np.ndarray) -> tuple[float, float]:
        """Return (mean, std) predicted accuracy and ensemble disagreement."""
        if not self.fitted or len(self.members) == 0:
            return 0.5, 0.0
        zn = self._normalize(z)
        with torch.no_grad():
            x = torch.tensor(zn, device=DEVICE).unsqueeze(0)
            preds = np.array([float(m(x)[0]) for m in self.members])
        return float(preds.mean()), float(preds.std())

    def acquisition(self, z: np.ndarray, explore: float = 1.0) -> float:
        """Upper-confidence-bound acquisition score."""
        mean, std = self.predict_with_uncertainty(z)
        return mean + explore * std


__all__ = ["Surrogate"]
