"""Reproducible classification comparison; run directly or from the notebook."""

from __future__ import annotations

import hashlib
import json
import platform
from itertools import combinations
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from feature_selection import MRMR, RFECV, L1LogisticSelector, LassoSelector
from feature_selection.models import LogisticRegression
from feature_selection.utils import (
    accuracy_score,
    discretize,
    f1_score,
    mutual_information,
    train_test_split,
)

HERE = Path(__file__).resolve().parent


def generate_synthetic(
    n_samples: int = 600, random_state: int = 42
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate three causal signals, two correlated proxies and noise.

    Parameters
    ----------
    n_samples : int, default=600
        Number of observations.
    random_state : int, default=42
        Local generator seed.

    Returns
    -------
    tuple
        Feature DataFrame and binary target. Only x0, x1, x2 enter the
        generating equation; proxy0 and proxy1 are noisy copies.
    """
    rng = np.random.default_rng(random_state)
    X = pd.DataFrame(
        rng.normal(size=(n_samples, 20)), columns=[f"x{i}" for i in range(20)]
    )
    X["proxy0"] = X.x0 + 0.1 * rng.normal(size=n_samples)
    X["proxy1"] = X.x1 + 0.1 * rng.normal(size=n_samples)
    X["constant"] = 1.0
    logits = 4 * X.x0 - 3 * X.x1 + 2 * X.x2 + 0.65 * rng.normal(size=n_samples)
    return X, (logits.to_numpy() > 0).astype(int)


def load_wdbc(path: Path | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Read original UCI WDBC bytes without importing any ML package.

    Parameters
    ----------
    path : pathlib.Path, optional
        Cached wdbc.data, default examples/data/wdbc.data.

    Returns
    -------
    tuple
        Thirty features and labels (malignant=1, benign=0); ID is excluded.

    Raises
    ------
    FileNotFoundError
        If the documented public dataset has not been downloaded.
    ValueError
        If row count, feature count or diagnoses are unexpected.
    """
    path = HERE / "data" / "wdbc.data" if path is None else path
    raw = pd.read_csv(path, header=None)
    if raw.shape != (569, 32) or not set(raw.iloc[:, 1]) <= {"B", "M"}:
        raise ValueError("Unexpected WDBC schema.")
    measurements = [
        "radius",
        "texture",
        "perimeter",
        "area",
        "smoothness",
        "compactness",
        "concavity",
        "concave_points",
        "symmetry",
        "fractal_dimension",
    ]
    X = raw.iloc[:, 2:].copy()
    X.columns = [
        f"{name}_{group}" for group in ("mean", "se", "worst") for name in measurements
    ]
    return X, (raw.iloc[:, 1].to_numpy() == "M").astype(int)


def _selectors(n_features: int) -> dict:
    return {
        "Baseline": lambda: None,
        "mRMR": lambda: MRMR(min(8, n_features), n_bins=5),
        "RFECV": lambda: RFECV(
            LogisticRegression(),
            cv=3,
            scoring="accuracy",
            step=3,
            min_features_to_select=2,
            random_state=42,
        ),
        "LASSO regression": lambda: LassoSelector(alpha=0.03),
        "L1 logistic": lambda: L1LogisticSelector(alpha=0.025),
    }


def _redundancy(X: pd.DataFrame) -> tuple[float, float]:
    if X.shape[1] < 2:
        return 0.0, 0.0
    correlation = X.corr().abs().fillna(0).to_numpy()
    upper = np.triu_indices(X.shape[1], 1)
    codes = [discretize(X.iloc[:, i].to_numpy(), 5) for i in range(X.shape[1])]
    information = [mutual_information(codes[i], codes[j]) for i, j in zip(*upper)]
    return float(correlation[upper].mean()), float(np.mean(information))


def run_benchmark(output_dir: Path | None = None) -> pd.DataFrame:
    """Run fixed, untuned configurations on one untouched test split per dataset.

    Parameters
    ----------
    output_dir : pathlib.Path, optional
        Destination for CSV, selections, metadata and figures.

    Returns
    -------
    pandas.DataFrame
        Actual measured count, accuracy, F1, selection time, training-only
        redundancy, and mean pairwise Jaccard stability across three 80%
        training subsamples. Empty supports use a majority-class baseline.
    """
    destination = HERE / "results" if output_dir is None else output_dir
    destination.mkdir(parents=True, exist_ok=True)
    datasets = {"Synthetic": generate_synthetic()}
    source = HERE / "data" / "wdbc.data"
    if source.exists():
        datasets["WDBC"] = load_wdbc()
    rows, selections, split_indices = [], {}, {}
    for dataset, (X, y) in datasets.items():
        train, test, y_train, y_test = train_test_split(
            X, y, random_state=42, stratify=True
        )
        split_indices[dataset] = {
            "train": train.index.tolist(),
            "test": test.index.tolist(),
        }
        selections[dataset] = {}
        for name, factory in _selectors(X.shape[1]).items():
            start = perf_counter()
            selector = factory()
            if selector is None:
                selected_train, selected_test = train, test
            else:
                selected_train = selector.fit_transform(train, y_train)
                selected_test = selector.transform(test)
            seconds = perf_counter() - start
            if selected_train.shape[1]:
                evaluation = LogisticRegression().fit(selected_train, y_train)
                predictions = evaluation.predict(selected_test)
            else:
                predictions = np.full(len(test), int(np.mean(y_train) >= 0.5))
            resampled_support = []
            for seed in (11, 22, 33):
                sub, _, sub_y, _ = train_test_split(
                    train, y_train, test_size=0.2, random_state=seed, stratify=True
                )
                resampled = factory()
                support = (
                    set(sub.columns)
                    if resampled is None
                    else set(resampled.fit(sub, sub_y).get_feature_names_out())
                )
                resampled_support.append(support)
            stability = np.mean(
                [
                    len(a & b) / len(a | b) if a | b else 1.0
                    for a, b in combinations(resampled_support, 2)
                ]
            )
            correlation, information = _redundancy(selected_train)
            chosen = selected_train.columns.tolist()
            selections[dataset][name] = chosen
            rows.append(
                {
                    "dataset": dataset,
                    "method": name,
                    "n_features": len(chosen),
                    "accuracy": accuracy_score(y_test, predictions),
                    "f1": f1_score(y_test, predictions),
                    "selection_seconds": seconds,
                    "mean_abs_correlation": correlation,
                    "mean_mutual_information": information,
                    "stability_jaccard": float(stability),
                    "direct_signals_selected": len(set(chosen) & {"x0", "x1", "x2"})
                    if dataset == "Synthetic"
                    else None,
                    "selector_converged": bool(getattr(selector, "converged_", True)),
                }
            )
    results = pd.DataFrame(rows)
    results.to_csv(destination / "comparison.csv", index=False)
    (destination / "selected_features.json").write_text(
        json.dumps(selections, indent=2), encoding="utf-8"
    )
    metadata = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "seed": 42,
        "test_fraction": 0.25,
        "stability_seeds": [11, 22, 33],
        "stability_train_fraction": 0.8,
        "split_indices": split_indices,
        "uci_url": "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
        "wdbc_sha256": hashlib.sha256(source.read_bytes()).hexdigest()
        if source.exists()
        else None,
        "protocol": "Untuned preset parameters; one test split per dataset; evaluation LogisticRegression(l2=0.01).",
    }
    (destination / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return results


def plot_benchmark(results: pd.DataFrame, output_dir: Path | None = None) -> plt.Figure:
    """Plot the measured tradeoffs for every dataset.

    Parameters
    ----------
    results : pandas.DataFrame
        Output of run_benchmark.
    output_dir : pathlib.Path, optional
        Destination for comparison.png; default examples/results.

    Returns
    -------
    matplotlib.figure.Figure
        Six-panel comparison, also saved as a PNG.
    """
    destination = HERE / "results" if output_dir is None else output_dir
    destination.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("accuracy", "Test accuracy"),
        ("n_features", "Selected features"),
        ("selection_seconds", "Selection time (s)"),
        ("mean_mutual_information", "Training redundancy (nats)"),
        ("stability_jaccard", "Stability (Jaccard)"),
        ("f1", "Test F1"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    for axis, (metric, title) in zip(axes.flat, metrics):
        results.pivot(index="method", columns="dataset", values=metric).plot.bar(
            ax=axis, rot=30
        )
        axis.set_title(title)
        axis.set_xlabel("")
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Feature selection from scratch: fixed split, common evaluation model",
        fontsize=16,
    )
    fig.savefig(destination / "comparison.png", dpi=150)
    return fig


if __name__ == "__main__":
    result = run_benchmark()
    print(result.to_string(index=False))
    plot_benchmark(result)
