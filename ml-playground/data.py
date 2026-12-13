"""Datasets for the showcase.

All datasets are built into scikit-learn, so nothing is downloaded.
"""
from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, make_blobs, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42


def classification_data(test_size: float = 0.25):
    """Breast cancer: predict benign (1) vs malignant (0) from 30 features."""
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    names = list(data.feature_names)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    return {
        "X_train": scaler.transform(X_train),
        "X_test": scaler.transform(X_test),
        "y_train": y_train.to_numpy(),
        "y_test": y_test.to_numpy(),
        "X_all": scaler.transform(X),
        "y_all": y.to_numpy(),
        "feature_names": names,
        "target_names": ["malignant", "benign"],
        "frame": X,
        "target": y,
    }


def clustering_data(name: str = "iris"):
    """Iris (known species) or synthetic blobs (unknown groups)."""
    if name == "iris":
        X, y = load_iris(return_X_y=True)
        target_names = ["setosa", "versicolor", "virginica"]
    else:
        X, y = make_blobs(n_samples=300, centers=4, cluster_std=1.15, random_state=SEED)
        target_names = [f"group {i}" for i in range(4)]
    X_scaled = StandardScaler().fit_transform(X)
    return X_scaled, y, target_names


def regression_data(test_size: float = 0.25):
    """Diabetes: predict disease progression one year ahead."""
    data = load_diabetes(as_frame=True)
    X, y = data.data, data.target
    names = list(data.feature_names)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEED
    )
    scaler = StandardScaler().fit(X_train)
    return {
        "X_train": scaler.transform(X_train),
        "X_test": scaler.transform(X_test),
        "y_train": y_train.to_numpy(),
        "y_test": y_test.to_numpy(),
        "feature_names": names,
        "frame": X,
        "target": y,
    }


def moons_data(noise: float = 0.25, n_samples: int = 400):
    """Two interleaving half circles: the classic kernel demo."""
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=SEED)
    return X, y
