"""Interactive Machine Learning Playground.

Run:  streamlit run app.py --server.port 3001 --server.address 0.0.0.0
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from sklearn.cluster import DBSCAN, KMeans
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

st.set_page_config(page_title="Machine Learning Playground", page_icon="🤖", layout="wide")

st.title("Machine Learning Playground")
st.caption("Clustering · Classification · Regression · Decision Trees · Kernels · SVM · Gaussian Naive Bayes")

PILLARS = {
    "clustering": "No labels. Find natural groups.",
    "classification": "Labels. Predict a class.",
    "kernels": "Trick: map data to higher dimensions so a straight line works.",
    "regression": "Labels. Predict a number.",
}
with st.sidebar:
    st.header("How to use this")
    st.write("Each tab is one idea. Change the controls and watch the results change.")
    st.divider()
    for k, v in PILLARS.items():
        st.markdown(f"**{k.title()}**  \n{v}")
    st.divider()
    st.link_button("Open the slide deck", "app/static/deck.html", use_container_width=True)

tab1, tab2, tab3, tab4 = st.tabs(["1 · Clustering", "2 · Classification", "3 · Kernels", "4 · Regression"])


# --------------------------------------------------------------------------- #
# 1. Clustering
# --------------------------------------------------------------------------- #
with tab1:
    st.subheader("Clustering: find groups without labels")
    st.write(
        "K-Means chooses k random centres, assigns every point to the nearest centre, "
        "moves each centre to the mean of its points, and repeats until nothing moves."
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        dataset_name = st.selectbox("Dataset", ["Iris flowers", "Synthetic blobs"])
    with c2:
        algo_name = st.selectbox("Algorithm", ["K-Means", "DBSCAN"])
    with c3:
        k = st.slider("Clusters (k)", 2, 8, 3, help="Only used by K-Means")

    X, y_true, target_names = data.clustering_data("iris" if dataset_name == "Iris flowers" else "blobs")
    pca = PCA(n_components=2, random_state=42)
    X2 = pca.fit_transform(X)

    if algo_name == "K-Means":
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        labels = model.labels_
        centers_2d = pca.transform(model.cluster_centers_)
    else:
        eps = st.slider("eps (neighbour radius)", 0.3, 2.0, 0.9, 0.05)
        labels = DBSCAN(eps=eps, min_samples=5).fit_predict(X)
        centers_2d = None

    n_found = len(set(labels) - {-1})
    sil = silhouette_score(X, labels) if 1 < n_found < len(X) - 1 else float("nan")
    ari = adjusted_rand_score(y_true, labels)

    m1, m2, m3 = st.columns(3)
    m1.metric("Silhouette score", f"{sil:.3f}", help="How compact and separated the clusters are. -1 to 1.")
    m2.metric("Adjusted Rand index", f"{ari:.3f}", help="Agreement with the true species labels. 1 is perfect.")
    m3.metric("Groups found", n_found)

    c1, c2 = st.columns(2)
    with c1:
        fig = plots.scatter_clusters(X2, y_true, "True labels (we pretend we do not know them)")
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        fig = plots.scatter_clusters(X2, plots.align_labels(y_true, labels), f"{algo_name} result", centroids=centers_2d)
        st.pyplot(fig)
        plt.close(fig)

    st.info(
        f"K-Means finds the 3 iris species with Adjusted Rand index **{ari:.2f}** "
        "even though it never saw a label. It misses *virginica* partly because the "
        "species are not separated in these 4 measurements."
        if dataset_name == "Iris flowers"
        else "Change k and watch the silhouette. The best k is the one that makes compact, separated groups."
    )

    with st.expander("How to choose k"):
        ks = list(range(2, 9))
        inertias, sils = [], []
        for kk in ks:
            m = KMeans(n_clusters=kk, n_init=10, random_state=42).fit(X)
            inertias.append(m.inertia_)
            sils.append(silhouette_score(X, m.labels_))
        fig = plots.elbow_and_silhouette(ks, inertias, sils)
        st.pyplot(fig)
        plt.close(fig)
        st.write("The elbow is where extra clusters buy little. The silhouette peak is the data's own vote.")


# --------------------------------------------------------------------------- #
# 2. Classification
# --------------------------------------------------------------------------- #
@st.cache_data
def classification_bundle():
    return data.classification_data()


with tab2:
    st.subheader("Classification: predict a class from 30 measurements")
    d = classification_bundle()
    st.write(
        "Data: 569 breast tumour samples, 30 features (radius, texture, smoothness...), "
        "binary target: **benign** or **malignant**. 75% train, 25% test."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        model_name = st.selectbox(
            "Model",
            [
                "Gaussian Naive Bayes",
                "Decision Tree",
                "Logistic Regression",
                "SVM (linear)",
                "Kernel SVM (RBF)",
            ],
        )
    params = {}
    with c2:
        if model_name == "Decision Tree":
            params["max_depth"] = st.slider("Max tree depth", 1, 12, 4)
        elif model_name in ("SVM (linear)", "Kernel SVM (RBF)"):
            params["C"] = st.slider("C (regularisation)", 0.01, 20.0, 1.0, 0.01)
    with c3:
        if model_name == "Kernel SVM (RBF)":
            params["gamma"] = st.select_slider("gamma", ["scale", 0.005, 0.01, 0.02, 0.05, 0.1], value="scale")

    clf = models.classifier(model_name, **params).fit(d["X_train"], d["y_train"])
    pred = clf.predict(d["X_test"])
    proba = clf.predict_proba(d["X_test"])[:, 1]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{accuracy_score(d['y_test'], pred):.3f}")
    m2.metric("Precision", f"{precision_score(d['y_test'], pred):.3f}")
    m3.metric("Recall", f"{recall_score(d['y_test'], pred):.3f}")
    m4.metric("F1", f"{f1_score(d['y_test'], pred):.3f}")
    m5.metric("ROC AUC", f"{roc_auc_score(d['y_test'], proba):.3f}")

    c1, c2 = st.columns(2)
    with c1:
        cm = confusion_matrix(d["y_test"], pred)
        fig = plots.confusion_matrix_plot(cm, d["target_names"], f"{model_name}: confusion matrix")
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        fpr, tpr, _ = roc_curve(d["y_test"], proba)
        fig = plots.roc_plot({model_name: (fpr, tpr, roc_auc_score(d["y_test"], proba))})
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Compare all 5 models (test set) and the PCA decision boundary"):
        rows = []
        for name, prm in [
            ("Gaussian Naive Bayes", {}),
            ("Decision Tree", {"max_depth": 4}),
            ("Logistic Regression", {}),
            ("SVM (linear)", {}),
            ("Kernel SVM (RBF)", {}),
        ]:
            m = models.classifier(name, **prm).fit(d["X_train"], d["y_train"])
            p = m.predict(d["X_test"])
            rows.append(
                {
                    "model": name,
                    "accuracy": accuracy_score(d["y_test"], p),
                    "F1": f1_score(d["y_test"], p),
                    "ROC AUC": roc_auc_score(d["y_test"], m.predict_proba(d["X_test"])[:, 1]),
                }
            )
        st.dataframe(rows, hide_index=True, use_container_width=True)

        pca = PCA(n_components=2, random_state=42).fit(d["X_train"])
        X2 = pca.transform(d["X_train"])
        svm2d = models.classifier("Kernel SVM (RBF)", C=3.0).fit(X2, d["y_train"])
        fig = plots.decision_boundary(svm2d, X2, d["y_train"], "RBF SVM boundary on the 2 main PCA directions")
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("What is Gaussian Naive Bayes?"):
        st.write(
            "It assumes every feature is a bell curve per class, and that the features "
            "are independent. It learns one mean and one spread per feature per class. "
            "Training is almost instant, and it still reaches about 94% accuracy here. "
            "The independence assumption is false, but the ranking of classes often stays right."
        )


# --------------------------------------------------------------------------- #
# 3. Kernels
# --------------------------------------------------------------------------- #
with tab3:
    st.subheader("Kernels: make a curved boundary with a straight-line model")
    st.write(
        "Two interleaving half circles. A straight line cannot separate them. "
        "The kernel trick compares points in a richer space, without ever going there."
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kernel = st.selectbox("Kernel", ["rbf", "linear", "poly"])
    with c2:
        C = st.slider("C", 0.1, 30.0, 1.0, 0.1)
    with c3:
        gamma = st.slider("gamma (RBF only)", 0.05, 5.0, 1.0, 0.05)
    with c4:
        noise = st.slider("Data noise", 0.05, 0.45, 0.25, 0.01)

    X, y = data.moons_data(noise=noise)
    X_scaled = StandardScaler().fit_transform(X)
    params = {"kernel": kernel, "C": C}
    if kernel == "rbf":
        params["gamma"] = gamma
    if kernel == "poly":
        params["degree"] = 3

    from sklearn.svm import SVC

    clf = SVC(probability=True, random_state=42, **params).fit(X_scaled, y)
    acc = accuracy_score(y, clf.predict(X_scaled))
    st.metric("Training accuracy", f"{acc:.3f}")

    fig = plots.decision_boundary(clf, X_scaled, y, f"SVM with {kernel} kernel (C={C:g})")
    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "Small gamma: the boundary is almost straight and underfits. "
        "Large gamma: the boundary bends around single points and overfits. "
        "C controls how much a mistake is punished."
    )


# --------------------------------------------------------------------------- #
# 4. Regression
# --------------------------------------------------------------------------- #
@st.cache_data
def regression_bundle():
    return data.regression_data()


with tab4:
    st.subheader("Regression: predict a number")
    st.write(
        "Data: 442 diabetes patients, 10 baseline features, target = disease progression "
        "one year later (a continuous score)."
    )
    d = regression_bundle()

    c1, c2, c3 = st.columns(3)
    with c1:
        reg_name = st.selectbox(
            "Model", ["Linear Regression", "Ridge", "Decision Tree (regression)", "Kernel SVR (RBF)"]
        )
    params = {}
    with c2:
        if reg_name == "Ridge":
            params["alpha"] = st.slider("alpha (regularisation)", 0.01, 100.0, 1.0, 0.01)
        elif reg_name == "Decision Tree (regression)":
            params["max_depth"] = st.slider("Max tree depth", 1, 10, 3)
        elif reg_name == "Kernel SVR (RBF)":
            params["C"] = st.slider("C", 0.1, 100.0, 10.0, 0.1)
    with c3:
        if reg_name == "Kernel SVR (RBF)":
            params["epsilon"] = st.slider("epsilon (tolerance tube)", 0.0, 5.0, 0.5, 0.1)

    reg = models.regressor(reg_name, **params).fit(d["X_train"], d["y_train"])
    pred = reg.predict(d["X_test"])
    rmse = float(np.sqrt(mean_squared_error(d["y_test"], pred)))

    m1, m2, m3 = st.columns(3)
    m1.metric("R²", f"{r2_score(d['y_test'], pred):.3f}", help="Share of the target's variance the model explains.")
    m2.metric("RMSE", f"{rmse:.1f}", help="Root mean squared error, same units as the target.")
    m3.metric("MAE", f"{mean_absolute_error(d['y_test'], pred):.1f}")

    c1, c2 = st.columns(2)
    with c1:
        fig = plots.pred_vs_actual(d["y_test"], pred, f"{reg_name}: predicted vs actual")
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        fig = plots.residual_plot(d["y_test"], pred, f"{reg_name}: residuals")
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Compare all 4 models (5-fold CV R²)"):
        rows = []
        for name in ["Linear Regression", "Ridge", "Decision Tree (regression)", "Kernel SVR (RBF)"]:
            scores = cross_val_score(models.regressor(name), d["X_train"], d["y_train"], cv=5, scoring="r2")
            rows.append({"model": name, "CV R² mean": scores.mean(), "CV R² std": scores.std()})
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.write(
            "R² around 0.5 is normal for this dataset. Disease progression depends on "
            "factors that the 10 baseline numbers do not capture."
        )
