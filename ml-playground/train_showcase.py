"""Train every model on every dataset, save metrics and figures.

Run:  python train_showcase.py
Output: results/metrics.json, results/figures/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler

import data
import models
import plots

FIG = Path("results/figures")
FIG.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")


def run_clustering():
    X, y_true, target_names = data.clustering_data("iris")
    pca = PCA(n_components=2, random_state=42).fit(X)
    X2 = pca.transform(X)

    km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
    labels = km.labels_
    centers_2d = pca.transform(km.cluster_centers_)
    shown = plots.align_labels(y_true, labels)

    ks = list(range(2, 9))
    inertias, sils = [], []
    for k in ks:
        m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        inertias.append(float(m.inertia_))
        sils.append(float(silhouette_score(X, m.labels_)))
    best_k = ks[int(np.argmax(sils))]

    save(plots.scatter_clusters(X2, y_true, "Ground truth: the 3 iris species"), "clusters_true.png")
    save(
        plots.scatter_clusters(
            X2, shown, "K-Means found the groups without labels", centroids=centers_2d
        ),
        "clusters_kmeans.png",
    )
    save(plots.elbow_and_silhouette(ks, inertias, sils), "clustering_choice.png")

    algos = []
    for name, model in [
        ("K-Means", KMeans(n_clusters=3, n_init=10, random_state=42)),
        ("Agglomerative", AgglomerativeClustering(n_clusters=3)),
        ("DBSCAN", DBSCAN(eps=0.9, min_samples=5)),
    ]:
        lab = model.fit_predict(X)
        n_found = len(set(lab) - {-1})
        sil = float(silhouette_score(X, lab)) if 1 < n_found < len(X) - 1 else float("nan")
        algos.append(
            {
                "name": name,
                "clusters": n_found,
                "noise": int((lab == -1).sum()),
                "silhouette": sil,
                "ari": float(adjusted_rand_score(y_true, lab)),
            }
        )

    return {
        "ari": float(adjusted_rand_score(y_true, labels)),
        "silhouette": float(silhouette_score(X, labels)),
        "best_k": best_k,
        "algorithms": algos,
        "n_samples": int(len(X)),
    }


def run_classification():
    d = data.classification_data()
    X_train, X_test = d["X_train"], d["X_test"]
    y_train, y_test = d["y_train"], d["y_test"]

    configs = [
        ("Gaussian Naive Bayes", {}),
        ("Decision Tree", {"max_depth": 4}),
        ("Logistic Regression", {"C": 1.0}),
        ("SVM (linear)", {"C": 1.0}),
        ("Kernel SVM (RBF)", {"C": 1.0, "gamma": "scale"}),
    ]
    rows, curves = [], {}
    fitted = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, params in configs:
        clf = models.classifier(name, **params)
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)
        proba = clf.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        curves[name] = (fpr.tolist(), tpr.tolist(), float(auc))
        cv_acc = float(cross_val_score(models.classifier(name, **params), X_train, y_train, cv=cv).mean())
        rows.append(
            {
                "name": name,
                "accuracy": float(accuracy_score(y_test, pred)),
                "precision": float(precision_score(y_test, pred, zero_division=0)),
                "recall": float(recall_score(y_test, pred)),
                "f1": float(f1_score(y_test, pred)),
                "roc_auc": float(auc),
                "cv_accuracy": cv_acc,
            }
        )
        fitted[name] = (clf, pred)

    save(plots.roc_plot(curves), "classification_roc.png")
    best = max(rows, key=lambda r: r["f1"])
    cm = confusion_matrix(y_test, fitted[best["name"]][1])
    save(
        plots.confusion_matrix_plot(cm, d["target_names"], f"Confusion matrix: {best['name']}"),
        "classification_confusion.png",
    )
    save(
        plots.bar_metric([r["name"] for r in rows], [r["f1"] for r in rows], "F1 score", "Test F1 by model"),
        "classification_f1.png",
    )

    # Decision boundary in 2D (PCA) for a visual slide.
    pca = PCA(n_components=2, random_state=42).fit(X_train)
    X2_train = pca.transform(X_train)
    svm2d = models.classifier("Kernel SVM (RBF)", C=3.0).fit(X2_train, y_train)
    save(
        plots.decision_boundary(svm2d, X2_train, y_train, "RBF kernel SVM: decision boundary (PCA view)"),
        "classification_boundary.png",
    )

    return {
        "models": rows,
        "best": best,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_features": len(d["feature_names"]),
    }


def run_kernels():
    X, y = data.moons_data(noise=0.25)
    X_scaled = StandardScaler().fit_transform(X)
    out = []
    for name, params in [
        ("Linear", {"kernel": "linear", "C": 1.0}),
        ("Polynomial (degree 3)", {"kernel": "poly", "degree": 3, "C": 1.0}),
        ("RBF (gamma=1)", {"kernel": "rbf", "gamma": 1.0, "C": 1.0}),
    ]:
        from sklearn.svm import SVC

        clf = SVC(probability=True, random_state=42, **params).fit(X_scaled, y)
        acc = float(accuracy_score(y, clf.predict(X_scaled)))
        out.append({"name": name, **params, "accuracy": acc})
        slug = name.split(" ")[0].lower()
        save(plots.decision_boundary(clf, X_scaled, y, f"{name} kernel: {acc:.1%} accuracy"), f"kernels_{slug}.png")
    return out


def run_regression():
    d = data.regression_data()
    X_train, X_test = d["X_train"], d["X_test"]
    y_train, y_test = d["y_train"], d["y_test"]

    configs = [
        ("Linear Regression", {}),
        ("Ridge", {"alpha": 1.0}),
        ("Decision Tree (regression)", {"max_depth": 3}),
        ("Kernel SVR (RBF)", {"C": 10.0, "epsilon": 0.5, "gamma": "scale"}),
    ]
    rows, fitted = [], {}
    for name, params in configs:
        reg = models.regressor(name, **params).fit(X_train, y_train)
        pred = reg.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        mae = float(mean_absolute_error(y_test, pred))
        r2 = float(r2_score(y_test, pred))
        cv_r2 = float(cross_val_score(models.regressor(name, **params), X_train, y_train, cv=5, scoring="r2").mean())
        rows.append({"name": name, "rmse": rmse, "mae": mae, "r2": r2, "cv_r2": cv_r2})
        fitted[name] = pred

    best = max(rows, key=lambda r: r["r2"])
    save(plots.pred_vs_actual(y_test, fitted[best["name"]], f"Predicted vs actual: {best['name']}"), "regression_pred.png")
    save(plots.residual_plot(y_test, fitted[best["name"]]), "regression_residuals.png")
    save(
        plots.bar_metric([r["name"] for r in rows], [r["r2"] for r in rows], "R² (higher is better)", "Test R² by model"),
        "regression_r2.png",
    )
    return {"models": rows, "best": best, "n_train": int(len(y_train)), "n_test": int(len(y_test))}


def main():
    results = {
        "clustering": run_clustering(),
        "classification": run_classification(),
        "kernels": run_kernels(),
        "regression": run_regression(),
    }
    Path("results/metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
