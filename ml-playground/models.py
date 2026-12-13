"""Model zoo used by both the app and the training script."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def classifier(name: str, **params):
    if name == "Gaussian Naive Bayes":
        return GaussianNB(**params)
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=42, **params)
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, **params)
    if name == "Kernel SVM (RBF)":
        return SVC(kernel="rbf", probability=True, random_state=42, **params)
    if name == "SVM (linear)":
        return SVC(kernel="linear", probability=True, random_state=42, **params)
    if name == "K-Nearest Neighbours":
        return KNeighborsClassifier(**params)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=200, random_state=42, **params)
    raise ValueError(f"Unknown classifier: {name}")


def regressor(name: str, **params):
    if name == "Linear Regression":
        return LinearRegression(**params)
    if name == "Ridge":
        return Ridge(**params)
    if name == "Decision Tree (regression)":
        return DecisionTreeRegressor(random_state=42, **params)
    if name == "Kernel SVR (RBF)":
        return SVR(kernel="rbf", **params)
    raise ValueError(f"Unknown regressor: {name}")


def clustering(name: str, n_clusters: int, **params):
    from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans

    if name == "K-Means":
        return KMeans(n_clusters=n_clusters, n_init=10, random_state=42, **params)
    if name == "Agglomerative":
        return AgglomerativeClustering(n_clusters=n_clusters, **params)
    if name == "DBSCAN":
        return DBSCAN(**params)
    raise ValueError(f"Unknown clusterer: {name}")
