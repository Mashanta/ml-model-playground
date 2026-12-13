# Machine Learning Playground

One classic-ML project that shows 7 techniques on real data, with an interactive
demo and a ready-to-present slide deck.

| Idea | Technique | Dataset |
| --- | --- | --- |
| Find groups without labels | K-Means, DBSCAN | Iris flowers (built in) |
| Predict a class | Gaussian Naive Bayes, Decision Tree, Logistic Regression, SVM, Kernel SVM | Breast cancer (built in) |
| Break straight lines | Linear / Polynomial / RBF kernel | Two moons (synthetic) |
| Predict a number | Linear, Ridge, Decision Tree, Kernel SVR | Diabetes (built in) |

No downloads: every dataset ships with scikit-learn.

## Run

```bash
pip install -r requirements.txt

python train_showcase.py    # train all models, write results/metrics.json + figures
python build_slides.py      # rebuild slides/index.html from those results
python build_deck.py        # rebuild slides/showcase.pptx (editable PowerPoint)
streamlit run app.py        # interactive demo at http://localhost:8501
```

## Files

- `app.py` — Streamlit playground: sliders for `k`, `C`, `gamma`, tree depth, `alpha`.
- `train_showcase.py` — trains every model, saves metrics and figures.
- `build_slides.py` — builds a self-contained HTML deck (`slides/index.html`) with the real numbers.
- `build_deck.py` — builds an editable PowerPoint (`slides/showcase.pptx`).
- `slides/` — the presentation. Open `index.html` in a browser, or `showcase.pptx` in PowerPoint.
- `data.py` — dataset loaders and the train/test split.
- `models.py` — the model zoo.
- `plots.py` — reusable matplotlib figures.

## Talk track (about 10 minutes)

1. **Hook** — show 3 types of question: groups, classes, numbers.
2. **Clustering** — run K-Means on iris with no labels. Point at the silhouette score.
3. **Classification** — compare 5 models. Show why Gaussian NB is fast but weaker.
4. **Kernels** — flip linear to RBF on the moons and watch the boundary bend.
5. **Regression** — show the R² table and the residual plot.
6. **Close** — simple models first, scale features, always test on unseen data.
