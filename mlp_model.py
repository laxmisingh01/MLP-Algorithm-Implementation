"""Stage 3 constrained MLP for normalized EG parameter estimation.

The network emits latent logits for (w, q=w*lambda, alpha). Lambda and beta
are derived so every returned prediction satisfies the unit-mean constraint.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class MLPConfig:
    input_dim: int = 100
    hidden_dims: tuple[int, int, int] = (128, 64, 32)
    probability_epsilon: float = 1e-4
    alpha_min: float = 1e-3
    alpha_max: float = 100.0
    latent_logit_limit: float = 15.0
    output_order: tuple[str, str, str, str] = ("w", "lambda", "alpha", "beta")

    def validate(self) -> None:
        if self.input_dim not in (100, 105):
            raise ValueError("input_dim must be 100 (histogram) or 105 (histogram + statistics)")
        if len(self.hidden_dims) != 3 or any(d <= 0 for d in self.hidden_dims):
            raise ValueError("hidden_dims must contain three positive widths")
        if not (0 < self.probability_epsilon < 0.5):
            raise ValueError("probability_epsilon must be between 0 and 0.5")
        if not (0 < self.alpha_min < self.alpha_max):
            raise ValueError("Require 0 < alpha_min < alpha_max")
        if self.latent_logit_limit <= 0:
            raise ValueError("latent_logit_limit must be positive")


class EGParameterMLP(nn.Module):
    """Feedforward MLP returning parameters in [w, lambda, alpha, beta] order."""

    def __init__(self, config: MLPConfig | None = None):
        super().__init__()
        self.config = config or MLPConfig()
        self.config.validate()
        h1, h2, h3 = self.config.hidden_dims
        self.network = nn.Sequential(
            nn.Linear(self.config.input_dim, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, h3), nn.ReLU(),
            nn.Linear(h3, 3),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.config.input_dim:
            raise ValueError(f"Expected input shape (batch, {self.config.input_dim}); got {tuple(features.shape)}")
        logits = self.network(features).clamp(-self.config.latent_logit_limit,
                                              self.config.latent_logit_limit)
        raw_w, raw_q, raw_alpha = logits.unbind(dim=-1)
        eps = self.config.probability_epsilon
        w = eps + (1.0 - 2.0 * eps) * torch.sigmoid(raw_w)
        q = eps + (1.0 - 2.0 * eps) * torch.sigmoid(raw_q)
        alpha = self.config.alpha_min + (self.config.alpha_max - self.config.alpha_min) * torch.sigmoid(raw_alpha)
        lam = q / w
        beta = (1.0 - q) / ((1.0 - w) * alpha)
        return torch.stack((w, lam, alpha, beta), dim=-1)


def normalized_parameter_mse(prediction: torch.Tensor, target: torch.Tensor,
                             scales: torch.Tensor) -> torch.Tensor:
    """Stage 4 initial loss: MSE normalized by training-only parameter scales."""
    if prediction.shape != target.shape or prediction.shape[-1] != 4:
        raise ValueError("prediction and target must have matching (..., 4) shapes")
    if scales.shape not in (torch.Size([4]), torch.Size([1, 4])):
        raise ValueError("scales must have shape (4,) or (1, 4)")
    if torch.any(scales <= 0):
        raise ValueError("all normalization scales must be positive")
    return torch.mean(((prediction - target) / scales) ** 2)


def model_configuration(config: MLPConfig | None = None) -> dict:
    """JSON-serializable model configuration for experiment artifacts."""
    cfg = config or MLPConfig()
    cfg.validate()
    return {key: list(value) if isinstance(value, tuple) else value for key, value in asdict(cfg).items()}
