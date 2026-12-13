"""Reusable matplotlib figures. Every function returns a Figure."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

PALETTE = ["#4C6FFF", "#FF6B6B", "#FFB84C", "#2EC4B6", "#9B5DE5", "#F15BB5", "#00BBF9"]
INK = "#1f2933"
MUTED = "#6b7280"


def _style():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#d1d5db",
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 13,
            "axes.titleweight": "semibold",
            "axes.labelsize": 11,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": "#eef0f3",
            "font.size": 10,
            "legend.frameon": False,
        }
    )


def _colors(labels):
    labels = np.asarray(labels)
    return [PALETTE[int(v) % len(PALETTE)] for v in labels]


def pca_2d(X):
    return PCA(n_components=2, random_state=42).fit_transform(X)


def align_labels(y_true, labels):
    """Rename clusters so their colours match the true classes (best match)."""
    from scipy.optimize import linear_sum_assignment

    labels = np.asarray(labels)
    mask = labels != -1
    true_vals = np.unique(y_true)
    pred_vals = np.unique(labels[mask])
    score = np.zeros((len(pred_vals), len(true_vals)), dtype=int)
    for i, p in enumerate(pred_vals):
        for j, t in enumerate(true_vals):
            score[i, j] = int(np.sum((labels == p) & (y_true == t)))
    rows, cols = linear_sum_assignment(-score)
    mapping = {pred_vals[r]: true_vals[c] for r, c in zip(rows, cols)}
    return np.array([mapping.get(v, -1) for v in labels])


def scatter_clusters(X2, labels, title, centroids=None, xlabel="PC 1", ylabel="PC 2"):
    _style()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.scatter(X2[:, 0], X2[:, 1], c=_colors(labels), s=28, alpha=0.85, edgecolor="white", linewidth=0.4)
    if centroids is not None and len(centroids):
        ax.scatter(
            centroids[:, 0], centroids[:, 1], marker="X", s=180, c=INK,
            edgecolor="white", linewidth=1.5, label="cluster centre", zorder=5,
        )
        ax.legend(loc="best")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True)
    fig.tight_layout()
    return fig


def elbow_and_silhouette(ks, inertias, silhouettes):
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax1.plot(ks, inertias, "-o", color=PALETTE[0], linewidth=2)
    ax1.set_title("Elbow: within-cluster distance")
    ax1.set_xlabel("number of clusters (k)")
    ax1.set_ylabel("inertia")
    ax1.grid(True)
    ax2.plot(ks, silhouettes, "-o", color=PALETTE[3], linewidth=2)
    ax2.set_title("Silhouette score: higher is better")
    ax2.set_xlabel("number of clusters (k)")
    ax2.set_ylabel("silhouette")
    ax2.grid(True)
    fig.tight_layout()
    return fig


def confusion_matrix_plot(cm, classes, title="Confusion matrix"):
    _style()
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]), ha="center", va="center", fontsize=13,
                color="white" if cm[i, j] > cm.max() / 2 else INK,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def roc_plot(curves, title="ROC curves"):
    """curves: dict name -> (fpr, tpr, auc)."""
    _style()
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for i, (name, (fpr, tpr, auc)) in enumerate(curves.items()):
        ax.plot(fpr, tpr, color=PALETTE[i % len(PALETTE)], linewidth=2, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color=MUTED, linewidth=1, label="coin flip")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True)
    fig.tight_layout()
    return fig


def decision_boundary(model, X, y, title, resolution=250):
    _style()
    x_min, x_max = X[:, 0].min() - 0.4, X[:, 0].max() + 0.4
    y_min, y_max = X[:, 1].min() - 0.4, X[:, 1].max() + 0.4
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution), np.linspace(y_min, y_max, resolution))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.contourf(xx, yy, Z, alpha=0.22, levels=[-0.5, 0.5, 1.5], colors=[PALETTE[1], PALETTE[0]])
    ax.scatter(X[y == 0, 0], X[y == 0, 1], c=PALETTE[1], s=22, edgecolor="white", linewidth=0.3, label="class 0")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], c=PALETTE[0], s=22, edgecolor="white", linewidth=0.3, label="class 1")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig


def pred_vs_actual(y_true, y_pred, title="Predicted vs actual"):
    _style()
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.scatter(y_true, y_pred, s=26, alpha=0.8, color=PALETTE[0], edgecolor="white", linewidth=0.3)
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "--", color=MUTED, linewidth=1.5, label="perfect prediction")
    ax.set_xlabel("actual")
    ax.set_ylabel("predicted")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True)
    fig.tight_layout()
    return fig


def residual_plot(y_true, y_pred, title="Residuals"):
    _style()
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.scatter(np.asarray(y_pred), residuals, s=26, alpha=0.8, color=PALETTE[3], edgecolor="white", linewidth=0.3)
    ax.axhline(0, color=MUTED, linestyle="--", linewidth=1.4)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual - predicted")
    ax.set_title(title)
    ax.grid(True)
    fig.tight_layout()
    return fig


def bar_metric(names, values, label, title, higher_is_better=True):
    _style()
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    order = np.argsort(values)
    if not higher_is_better:
        order = order[::-1]
    names = np.asarray(names)[order]
    values = np.asarray(values)[order]
    bars = ax.barh(names, values, color=[PALETTE[i % len(PALETTE)] for i in range(len(values))], height=0.6)
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9, color=INK)
    ax.set_xlim(0, max(values) * 1.18 if higher_is_better else min(values) * 1.18)
    ax.set_title(title)
    ax.set_xlabel(label)
    ax.grid(True, axis="x")
    fig.tight_layout()
    return fig
