"""Build an editable PowerPoint deck from the trained results.

Run:  python build_deck.py
Output: slides/showcase.pptx
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).parent
FIG = ROOT / "results" / "figures"
OUT = ROOT / "slides"
OUT.mkdir(exist_ok=True)

M = json.loads((ROOT / "results" / "metrics.json").read_text())
CL, C, K, R = M["clustering"], M["classification"], M["kernels"], M["regression"]

BG = RGBColor(0x0B, 0x12, 0x20)
CARD = RGBColor(0x11, 0x1C, 0x31)
TXT = RGBColor(0xE8, 0xEE, 0xFC)
MUT = RGBColor(0x9D, 0xB0, 0xD0)
BLUE = RGBColor(0x5B, 0x8C, 0xFF)
TEAL = RGBColor(0x2E, 0xC4, 0xB6)
AMBER = RGBColor(0xFF, 0xBE, 0x55)
RED = RGBColor(0xFF, 0x7B, 0x72)

W, H = Inches(13.333), Inches(7.5)
prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]


def slide(title=None, kicker=None):
    s = prs.slides.add_slide(BLANK)
    bg = s.shapes.add_shape(1, 0, 0, W, H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = BG
    bg.line.fill.background()
    if kicker:
        box = s.shapes.add_textbox(Inches(0.8), Inches(0.45), Inches(11), Inches(0.35))
        p = box.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = kicker.upper()
        r.font.size = Pt(11)
        r.font.bold = True
        r.font.color.rgb = BLUE
        r.font.name = "Arial"
    if title:
        box = s.shapes.add_textbox(Inches(0.8), Inches(0.8), Inches(11.7), Inches(0.9))
        p = box.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = title
        r.font.size = Pt(30)
        r.font.bold = True
        r.font.color.rgb = TXT
        r.font.name = "Arial"
    return s


def text(s, lines, left, top, width, height, size=14, color=MUT, spacing=8, bold_first=False):
    box = s.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(spacing)
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size)
        r.font.color.rgb = color
        r.font.name = "Arial"
        r.font.bold = bold_first and i == 0
    return box


def picture(s, name, left, top, max_w, max_h):
    path = FIG / name
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w, h = int(iw * scale), int(ih * scale)
    x = left + (max_w - w) // 2
    y = top + (max_h - h) // 2
    card = s.shapes.add_shape(1, x - Inches(0.08), y - Inches(0.08), w + Inches(0.16), h + Inches(0.16))
    card.fill.solid()
    card.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    card.line.fill.background()
    s.shapes.add_picture(str(path), x, y, w, h)


def stat(s, value, label, left, top, width, color=TEAL):
    box = s.shapes.add_textbox(left, top, width, Inches(0.6))
    p = box.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = value
    r.font.size = Pt(30)
    r.font.bold = True
    r.font.color.rgb = color
    r.font.name = "Arial"
    box2 = s.shapes.add_textbox(left, top + Inches(0.55), width, Inches(0.35))
    p2 = box2.text_frame.paragraphs[0]
    r2 = p2.add_run()
    r2.text = label
    r2.font.size = Pt(11)
    r2.font.color.rgb = MUT
    r2.font.name = "Arial"


def table(s, headers, rows, left, top, width, height, size=12):
    shape = s.shapes.add_table(len(rows) + 1, len(headers), left, top, width, height)
    tbl = shape.table
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = CARD
        for p in cell.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(size - 1)
                r.font.bold = True
                r.font.color.rgb = MUT
                r.font.name = "Arial"
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = str(val)
            cell.fill.solid()
            cell.fill.fore_color.rgb = BG
            for p in cell.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(size)
                    r.font.color.rgb = TXT
                    r.font.name = "Arial"
    return tbl


# 1. Title
s = slide()
text(s, ["A CLASS PRESENTATION · SCIKIT-LEARN"], Inches(0.9), Inches(1.7), Inches(11), Inches(0.4), 12, BLUE)
text(s, ["Machine Learning Playground"], Inches(0.9), Inches(2.1), Inches(11.5), Inches(1.6), 54, TXT, bold_first=True)
text(s, ["Seven classic techniques, three real datasets, one live demo."], Inches(0.9), Inches(3.6), Inches(10), Inches(0.6), 20, TXT)
text(
    s,
    ["Clustering · Classification · Regression · Decision Trees · Kernels · SVM · Gaussian Naive Bayes"],
    Inches(0.9), Inches(4.5), Inches(11.5), Inches(0.6), 14, MUT,
)
text(s, ["All numbers in this deck come from the code in this folder."], Inches(0.9), Inches(6.4), Inches(11), Inches(0.4), 12, MUT)

# 2. Three questions
s = slide("Three questions, three families of models", "The big picture")
cards = [
    ("1 · Are there groups?", "Clustering — no labels. The model looks for structure alone.", BLUE),
    ("2 · Which class is it?", "Classification — labels. The model predicts a category.", TEAL),
    ("3 · How much?", "Regression — labels. The model predicts a number.", AMBER),
]
for i, (head, body, color) in enumerate(cards):
    x = Inches(0.8 + i * 4.0)
    card = s.shapes.add_shape(1, x, Inches(2.2), Inches(3.7), Inches(2.4))
    card.fill.solid()
    card.fill.fore_color.rgb = CARD
    card.line.color.rgb = RGBColor(0x22, 0x31, 0x4D)
    text(s, [head], x + Inches(0.3), Inches(2.45), Inches(3.1), Inches(0.5), 18, color, bold_first=True)
    text(s, [body], x + Inches(0.3), Inches(3.0), Inches(3.1), Inches(1.3), 13, MUT)
text(
    s,
    ["Same loop every time: fit parameters on training data, then measure on unseen test data."],
    Inches(0.8), Inches(5.3), Inches(11.7), Inches(0.6), 14, MUT,
)

# 3. Clustering
s = slide("Clustering · K-Means on iris flowers", "Unsupervised")
picture(s, "clusters_true.png", Inches(0.7), Inches(1.9), Inches(5.9), Inches(3.9))
picture(s, "clusters_kmeans.png", Inches(6.8), Inches(1.9), Inches(5.9), Inches(3.9))
stat(s, f"{CL['ari']:.2f}", "Adjusted Rand index", Inches(0.8), Inches(6.0), Inches(2.6))
stat(s, f"{CL['silhouette']:.3f}", "Silhouette score", Inches(3.4), Inches(6.0), Inches(2.6))
stat(s, f"{CL['n_samples']}", "Samples, no labels", Inches(6.0), Inches(6.0), Inches(2.6))
text(
    s,
    ["K-Means recovers most of the species structure from geometry alone. It confuses two species that overlap in these measurements."],
    Inches(8.4), Inches(6.0), Inches(4.3), Inches(1.0), 11, MUT,
)

# 4. Choosing k
s = slide("Clustering · Choosing k, and comparing algorithms", "Unsupervised")
picture(s, "clustering_choice.png", Inches(0.7), Inches(1.8), Inches(11.9), Inches(3.4))
table(
    s,
    ["Algorithm", "Clusters", "Noise", "Silhouette", "ARI vs truth"],
    [(a["name"], a["clusters"], a["noise"], f"{a['silhouette']:.3f}", f"{a['ari']:.3f}") for a in CL["algorithms"]],
    Inches(0.8), Inches(5.4), Inches(11.7), Inches(1.4),
)
text(s, ["K-Means needs k. DBSCAN finds k itself and marks outliers as noise."], Inches(0.8), Inches(6.9), Inches(11), Inches(0.4), 11, MUT)

# 5. Classification setup
s = slide("Classification · Breast cancer, 30 features", "Supervised")
text(
    s,
    [
        f"569 tumour samples · {C['n_features']} features · target: benign or malignant",
        f"75% train ({C['n_train']}) · 25% test ({C['n_test']}) · features standardised",
        "",
        "Gaussian Naive Bayes — one bell curve per feature per class",
        "Decision Tree — a chain of yes/no questions",
        "Logistic Regression — a weighted sum through a sigmoid",
        "SVM — the widest street between the classes",
        "Kernel SVM (RBF) — the same street in a curved space",
    ],
    Inches(0.8), Inches(2.0), Inches(6.2), Inches(4.5), 14, MUT,
)
picture(s, "classification_f1.png", Inches(7.2), Inches(2.0), Inches(5.4), Inches(4.4))

# 6. Classification results
s = slide("Classification · Results on the held-out 25%", "Supervised")
table(
    s,
    ["Model", "Accuracy", "F1", "ROC AUC", "5-fold CV"],
    [
        (m["name"], f"{m['accuracy']*100:.1f}%", f"{m['f1']:.3f}", f"{m['roc_auc']:.3f}", f"{m['cv_accuracy']*100:.1f}%")
        for m in C["models"]
    ],
    Inches(0.8), Inches(1.9), Inches(11.7), Inches(2.4),
)
picture(s, "classification_roc.png", Inches(0.7), Inches(4.4), Inches(5.6), Inches(2.9))
picture(s, "classification_boundary.png", Inches(6.9), Inches(4.4), Inches(5.7), Inches(2.9))
text(
    s,
    [f"Best: {C['best']['name']} — F1 {C['best']['f1']:.3f}, AUC {C['best']['roc_auc']:.3f}."],
    Inches(0.8), Inches(7.0), Inches(11), Inches(0.4), 11, MUT,
)

# 7. Kernels
s = slide("Kernels · The trick that breaks straight lines", "SVM")
for i, name in enumerate(["kernels_linear.png", "kernels_polynomial.png", "kernels_rbf.png"]):
    picture(s, name, Inches(0.6 + i * 4.1), Inches(1.8), Inches(3.9), Inches(3.4))
table(
    s,
    ["Kernel", "Training accuracy"],
    [(k["name"], f"{k['accuracy']*100:.1f}%") for k in K],
    Inches(0.8), Inches(5.4), Inches(6.0), Inches(1.4),
)
text(
    s,
    ["Two interleaved half circles. The RBF kernel separates them without new features: it compares points as if they lived in a higher dimension."],
    Inches(7.2), Inches(5.5), Inches(5.4), Inches(1.2), 12, MUT,
)

# 8. Regression
s = slide("Regression · Diabetes progression", "Supervised")
text(s, ["442 patients · 10 baseline features · target: a continuous progression score."], Inches(0.8), Inches(1.9), Inches(6.0), Inches(0.6), 14, MUT)
table(
    s,
    ["Model", "R²", "RMSE", "MAE", "CV R²"],
    [(m["name"], f"{m['r2']:.3f}", f"{m['rmse']:.1f}", f"{m['mae']:.1f}", f"{m['cv_r2']:.3f}") for m in R["models"]],
    Inches(0.8), Inches(2.6), Inches(6.0), Inches(2.6), 11,
)
picture(s, "regression_pred.png", Inches(7.1), Inches(1.8), Inches(5.5), Inches(4.9))
text(
    s,
    [f"Best: {R['best']['name']} with R² {R['best']['r2']:.3f}. A tree predicts a step function, so it needs depth to fit a smooth number."],
    Inches(0.8), Inches(5.6), Inches(6.0), Inches(1.2), 12, MUT,
)

# 9. Regression residuals
s = slide("Regression · How wrong are we?", "Supervised")
picture(s, "regression_r2.png", Inches(0.7), Inches(1.9), Inches(5.8), Inches(4.2))
picture(s, "regression_residuals.png", Inches(6.9), Inches(1.9), Inches(5.8), Inches(4.2))
text(
    s,
    ["R² near 0.5 means half the variance is explained. Residuals spread wider at high predicted values — the model is less sure at the sick end."],
    Inches(0.8), Inches(6.4), Inches(11.7), Inches(0.7), 12, MUT,
)

# 10. Takeaways
s = slide("What we take away", "Summary")
takeaways = [
    ("Start simple", "Naive Bayes and a shallow tree are strong baselines. Fancy models must earn their cost.", BLUE),
    ("Scale first", "SVM and K-Means measure distance. Unscaled features let the biggest number dominate.", TEAL),
    ("Measure on unseen data", "Accuracy on the training set is a memory test. Use a test split and cross-validation.", AMBER),
]
for i, (head, body, color) in enumerate(takeaways):
    x = Inches(0.8 + i * 4.0)
    card = s.shapes.add_shape(1, x, Inches(2.2), Inches(3.7), Inches(2.4))
    card.fill.solid()
    card.fill.fore_color.rgb = CARD
    card.line.color.rgb = RGBColor(0x22, 0x31, 0x4D)
    text(s, [head], x + Inches(0.3), Inches(2.45), Inches(3.1), Inches(0.5), 18, color, bold_first=True)
    text(s, [body], x + Inches(0.3), Inches(3.0), Inches(3.1), Inches(1.3), 13, MUT)
text(
    s,
    ["The code that made these slides is the app you can click: change C, gamma, k or tree depth and watch the boundary move."],
    Inches(0.8), Inches(5.3), Inches(11.7), Inches(0.6), 14, MUT,
)

# 11. Run it
s = slide("Run it", "Hands on")
text(
    s,
    [
        "pip install -r requirements.txt",
        "python train_showcase.py      # retrain, refresh results + figures",
        "streamlit run app.py          # live demo in the browser",
    ],
    Inches(0.9), Inches(2.2), Inches(11.5), Inches(1.6), 16, RGBColor(0x8F, 0xD6, 0xFF),
)
text(
    s,
    [
        "app.py — interactive playground with sliders",
        "train_showcase.py — trains all models, writes metrics and figures",
        "data.py / models.py / plots.py — data, model zoo, charts",
        "slides/ — this deck and the HTML version",
    ],
    Inches(0.9), Inches(4.2), Inches(11.5), Inches(2.0), 14, MUT,
)
text(s, ["Questions?"], Inches(0.9), Inches(6.4), Inches(6), Inches(0.5), 20, TXT, bold_first=True)

prs.save(OUT / "showcase.pptx")
print(f"Wrote slides/showcase.pptx ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")
