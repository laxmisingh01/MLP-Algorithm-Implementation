"""Generate reproducible synthetic EG datasets and first-stage validation artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

from eg_model import eg_pdf, sample_eg, theoretical_mean, validate_parameters

SAMPLE_SIZES = (100, 500, 1_000, 5_000, 10_000)


def parameter_grid() -> list[tuple[float, float, float, float]]:
    """A small, reproducible normalized grid spanning mixture and shape regimes.

    q=w*lambda is selected directly; beta is derived from the unit-mean constraint.
    This is an initial study range, not a claim of universal channel coverage.
    """
    combos = []
    for w, q, alpha in [(0.2, 0.3, 0.7), (0.2, 0.6, 2.0), (0.5, 0.4, 1.0),
                        (0.5, 0.7, 3.0), (0.8, 0.3, 1.5), (0.8, 0.6, 4.0)]:
        lam = q / w
        beta = (1.0 - q) / ((1.0 - w) * alpha)
        validate_parameters(w, lam, alpha, beta, normalized=True)
        combos.append((w, lam, alpha, beta))
    return combos


def generate(output_dir: Path, realizations: int = 5, seed: int = 20261206) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    chunks: list[np.ndarray] = []
    rows: list[dict] = []
    offsets = [0]
    for combo_id, params in enumerate(parameter_grid()):
        w, lam, alpha, beta = params
        for n in SAMPLE_SIZES:
            for realization in range(realizations):
                x = sample_eg(rng, n, *params)
                chunks.append(x)
                offsets.append(offsets[-1] + n)
                rows.append({"dataset_id": f"eg_c{combo_id:02d}_n{n}_r{realization:02d}",
                             "parameter_combo_id": f"eg_c{combo_id:02d}", "sample_size": n,
                             "realization": realization, "w": w, "lambda": lam,
                             "alpha": alpha, "beta": beta, "theoretical_mean": theoretical_mean(*params)})
    all_samples = np.concatenate(chunks)
    np.savez_compressed(output_dir / "eg_dataset.npz", samples=all_samples,
                        offsets=np.asarray(offsets, dtype=np.int64))
    metadata = {"schema_version": 1, "seed": seed, "realizations_per_combo_and_size": realizations,
                "sample_sizes": list(SAMPLE_SIZES), "parameter_combinations": len(parameter_grid()),
                "parameters_normalized_to_unit_mean": True,
                "sampling": "component Bernoulli(w), exponential(scale=lambda) or gamma(shape=alpha, scale=beta)",
                "records": rows}
    (output_dir / "eg_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    validate_and_plot(output_dir, rows, chunks)
    return metadata


def validate_and_plot(output_dir: Path, rows: list[dict], chunks: list[np.ndarray]) -> dict:
    pdf_integrals = []
    for p in parameter_grid():
        # Adaptive quadrature handles the integrable I**(alpha-1) singularity
        # at zero when alpha < 1, which a trapezoid grid would misrepresent.
        pdf_integrals.append(float(quad(lambda z: float(eg_pdf(z, *p)), 0.0, np.inf)[0]))
    empirical = np.asarray([float(np.mean(x)) for x in chunks])
    expected = np.asarray([r["theoretical_mean"] for r in rows])
    relative_mean_error = np.abs(empirical - expected) / expected
    report = {"pdf_integration_range": [0.0, "infinity"], "pdf_integrals": pdf_integrals,
              "max_absolute_pdf_integral_error": float(np.max(np.abs(np.asarray(pdf_integrals) - 1.0))),
              "mean_empirical_mean": float(empirical.mean()), "mean_theoretical_mean": float(expected.mean()),
              "median_relative_empirical_mean_error": float(np.median(relative_mean_error)),
              "max_relative_empirical_mean_error": float(np.max(relative_mean_error)),
              "all_parameters_valid_and_normalized": True}
    (output_dir / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Show one representative generated dataset against the exact density.
    x = chunks[0]
    p = tuple(rows[0][k] for k in ("w", "lambda", "alpha", "beta"))
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.hist(x, bins=40, density=True, alpha=0.55, color="#4776a8", label="Empirical histogram")
    xx = np.linspace(0, max(8, float(np.quantile(x, .995))), 1000)
    ax.plot(xx, eg_pdf(xx, *p), color="#bd4b36", lw=2, label="True EG PDF")
    ax.set(xlabel="Normalized intensity I", ylabel="Density", title="EG sample and generating density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "eg_sample_validation.png", dpi=180)
    plt.close(fig)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--realizations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    if args.realizations < 1:
        parser.error("--realizations must be at least 1")
    metadata = generate(args.output_dir, args.realizations, args.seed)
    report = json.loads((args.output_dir / "validation.json").read_text(encoding="utf-8"))
    print(f"Generated {len(metadata['records'])} datasets across {metadata['parameter_combinations']} parameter combinations.")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
