"""Numerically stable utilities for the normalized Exponential-Gamma mixture."""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln


def validate_parameters(w: float, lam: float, alpha: float, beta: float, *, normalized: bool = False, atol: float = 1e-8) -> None:
    values = np.asarray([w, lam, alpha, beta], dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("Parameters must be finite.")
    if not (0.0 < w < 1.0 and lam > 0.0 and alpha > 0.0 and beta > 0.0):
        raise ValueError("Require 0 < w < 1, lambda > 0, alpha > 0, beta > 0.")
    if normalized and not np.isclose(w * lam + (1.0 - w) * alpha * beta, 1.0, atol=atol, rtol=atol):
        raise ValueError("Parameters do not satisfy unit-mean normalization.")


def eg_pdf(intensity: np.ndarray | float, w: float, lam: float, alpha: float, beta: float) -> np.ndarray:
    """Evaluate the EG density; values outside I >= 0 have density zero."""
    validate_parameters(w, lam, alpha, beta)
    x = np.asarray(intensity, dtype=float)
    out = np.zeros_like(x)
    valid = np.isfinite(x) & (x >= 0)
    xv = x[valid]
    exp_pdf = np.exp(-xv / lam) / lam
    if alpha == 1.0:
        gamma_pdf = np.exp(-xv / beta) / beta
    else:
        # Handle I=0 according to the gamma shape limit.
        with np.errstate(divide="ignore", invalid="ignore"):
            gamma_pdf = np.exp((alpha - 1.0) * np.log(xv) - xv / beta - gammaln(alpha) - alpha * np.log(beta))
        if alpha < 1.0:
            gamma_pdf = np.where(xv == 0, np.inf, gamma_pdf)
        else:
            gamma_pdf = np.where(xv == 0, 0.0, gamma_pdf)
    out[valid] = w * exp_pdf + (1.0 - w) * gamma_pdf
    return out


def eg_cdf(intensity: np.ndarray | float, w: float, lam: float, alpha: float, beta: float) -> np.ndarray:
    from scipy.special import gammainc
    validate_parameters(w, lam, alpha, beta)
    x = np.asarray(intensity, dtype=float)
    y = w * (-np.expm1(-np.maximum(x, 0) / lam)) + (1.0 - w) * gammainc(alpha, np.maximum(x, 0) / beta)
    return np.where(x < 0, 0.0, y)


def theoretical_mean(w: float, lam: float, alpha: float, beta: float) -> float:
    validate_parameters(w, lam, alpha, beta)
    return float(w * lam + (1.0 - w) * alpha * beta)


def sample_eg(rng: np.random.Generator, n: int, w: float, lam: float, alpha: float, beta: float) -> np.ndarray:
    """Draw n independent observations by component selection and sampling."""
    validate_parameters(w, lam, alpha, beta)
    if n <= 0:
        raise ValueError("n must be positive")
    exponential = rng.random(n) < w
    x = np.empty(n, dtype=float)
    ne = int(exponential.sum())
    x[exponential] = rng.exponential(scale=lam, size=ne)
    x[~exponential] = rng.gamma(shape=alpha, scale=beta, size=n - ne)
    return x
