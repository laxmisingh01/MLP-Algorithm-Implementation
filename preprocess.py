"""Stage 2: leakage-safe features and parameter-combination grouped splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis, skew

HISTOGRAM_FEATURES = 100
HISTOGRAM_MAX = 20.0
PARAMETER_COLUMNS = ("w", "lambda", "alpha", "beta")


def normalized_histogram(samples: np.ndarray, bins: int = HISTOGRAM_FEATURES,
                         upper: float = HISTOGRAM_MAX) -> np.ndarray:
    """Return fixed-bin sample frequencies; the final bin collects x >= upper.

    The first bins-1 bins partition [0, upper); the last bin is an overflow bin.
    This preserves total probability mass without choosing edges from held-out data.
    """
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)) or np.any(x < 0):
        raise ValueError("samples must be a nonempty, finite, nonnegative 1-D array")
    if bins < 2 or upper <= 0:
        raise ValueError("bins must be >= 2 and upper must be positive")
    regular_edges = np.linspace(0.0, upper, bins)
    regular_counts, _ = np.histogram(x[x < upper], bins=regular_edges)
    counts = np.concatenate((regular_counts, [np.count_nonzero(x >= upper)])).astype(np.float64)
    return counts / x.size


def extract_features(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return histogram-only and histogram-plus-statistics feature vectors."""
    x = np.asarray(samples, dtype=np.float64)
    hist = normalized_histogram(x)
    stats = np.asarray([np.mean(x), np.var(x), np.std(x), skew(x, bias=False),
                        kurtosis(x, fisher=True, bias=False)], dtype=np.float64)
    # A constant sample has undefined standardized moments; encode those as zero.
    stats[~np.isfinite(stats)] = 0.0
    return hist.astype(np.float32), np.concatenate((hist, stats)).astype(np.float32)


def grouped_split(combo_ids: list[str], seed: int = 20261206) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Assign whole parameter groups to 70/15/15 splits, approximately.

    With six groups the closest nonempty allocation is 4/1/1 (66.7/16.7/16.7).
    """
    unique = sorted(set(combo_ids))
    if len(unique) < 3:
        raise ValueError("At least three parameter combinations are required for grouped splits")
    shuffled = np.random.default_rng(seed).permutation(unique).tolist()
    n_train = max(1, int(round(0.70 * len(unique))))
    n_val = max(1, int(round(0.15 * len(unique))))
    if n_train + n_val >= len(unique):
        n_train = len(unique) - 2
        n_val = 1
    groups = {"train": shuffled[:n_train], "validation": shuffled[n_train:n_train + n_val],
              "test": shuffled[n_train + n_val:]}
    mapping = {group: split for split, assigned in groups.items() for group in assigned}
    return mapping, groups


def preprocess(dataset_dir: Path, output_dir: Path, seed: int = 20261206) -> dict:
    with np.load(dataset_dir / "eg_dataset.npz") as data:
        samples = data["samples"]
        offsets = data["offsets"]
    metadata = json.loads((dataset_dir / "eg_metadata.json").read_text(encoding="utf-8"))
    rows = metadata["records"]
    if len(offsets) != len(rows) + 1 or offsets[0] != 0 or offsets[-1] != len(samples):
        raise ValueError("Dataset offsets do not match metadata records")

    group_to_split, groups = grouped_split([r["parameter_combo_id"] for r in rows], seed)
    hist_features, augmented_features = [], []
    split_names, combo_ids = [], []
    for i, row in enumerate(rows):
        x = samples[offsets[i]:offsets[i + 1]]
        if len(x) != row["sample_size"]:
            raise ValueError(f"Sample count mismatch for {row['dataset_id']}")
        hist, augmented = extract_features(x)
        hist_features.append(hist)
        augmented_features.append(augmented)
        combo_ids.append(row["parameter_combo_id"])
        split_names.append(group_to_split[row["parameter_combo_id"]])

    output_dir.mkdir(parents=True, exist_ok=True)
    feature_path = output_dir / "eg_features.npz"
    np.savez_compressed(feature_path,
                        histogram=np.stack(hist_features),
                        histogram_plus_statistics=np.stack(augmented_features),
                        targets=np.asarray([[r[k] for k in PARAMETER_COLUMNS] for r in rows], dtype=np.float64),
                        dataset_ids=np.asarray([r["dataset_id"] for r in rows]),
                        parameter_combo_ids=np.asarray(combo_ids),
                        splits=np.asarray(split_names),
                        sample_sizes=np.asarray([r["sample_size"] for r in rows], dtype=np.int64))
    counts = {split: int(split_names.count(split)) for split in ("train", "validation", "test")}
    manifest = {"schema_version": 1, "seed": seed,
                "source_dataset": str(dataset_dir / "eg_dataset.npz"),
                "histogram_features": HISTOGRAM_FEATURES,
                "histogram_representation": {"type": "relative frequencies", "regular_bins": HISTOGRAM_FEATURES - 1,
                    "regular_range": [0.0, HISTOGRAM_MAX], "last_bin": f"intensity >= {HISTOGRAM_MAX}",
                    "sum_per_record": "1.0"},
                "augmented_features": ["mean", "variance", "standard_deviation", "skewness", "excess_kurtosis"],
                "split_method": "group by parameter_combo_id before model fitting; deterministic seeded shuffle",
                "split_group_ids": groups, "split_record_counts": counts,
                "split_group_counts": {k: len(v) for k, v in groups.items()},
                "realized_split_proportions": {k: counts[k] / len(rows) for k in counts},
                "records": [{"dataset_id": r["dataset_id"], "parameter_combo_id": r["parameter_combo_id"],
                             "split": group_to_split[r["parameter_combo_id"]]} for r in rows]}
    (output_dir / "preprocessing_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    result = preprocess(args.dataset_dir, args.output_dir, args.seed)
    print(json.dumps({k: result[k] for k in ("split_group_ids", "split_record_counts", "realized_split_proportions",
                                             "histogram_representation", "augmented_features")}, indent=2))


if __name__ == "__main__":
    main()
