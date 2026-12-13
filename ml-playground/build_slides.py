"""Build a self-contained HTML slide deck from results/metrics.json + figures.

Run:  python build_slides.py
Output: slides/index.html
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

ROOT = Path(__file__).parent
FIG = ROOT / "results" / "figures"
OUT = ROOT / "slides"
OUT.mkdir(exist_ok=True)

M = json.loads((ROOT / "results" / "metrics.json").read_text())
CL, C, K, R = M["clustering"], M["classification"], M["kernels"], M["regression"]


def img(name: str) -> str:
    data = base64.b64encode((FIG / name).read_bytes()).decode()
    return f"data:image/png;base64,{data}"


def fig(name: str, caption: str = "") -> str:
    cap = f"<p class='cap'>{caption}</p>" if caption else ""
    return f"<figure><img src='{img(name)}' alt='{html.escape(caption)}'/>{cap}</figure>"


def table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


best_c = C["best"]
best_r = R["best"]

cls_rows = [
    (
        m["name"],
        f"{m['accuracy']*100:.1f}%",
        f"{m['f1']:.3f}",
        f"{m['roc_auc']:.3f}",
        f"{m['cv_accuracy']*100:.1f}%",
    )
    for m in C["models"]
]
reg_rows = [
    (m["name"], f"{m['r2']:.3f}", f"{m['rmse']:.1f}", f"{m['mae']:.1f}", f"{m['cv_r2']:.3f}")
    for m in R["models"]
]
clu_rows = [
    (a["name"], a["clusters"], a["noise"], f"{a['silhouette']:.3f}", f"{a['ari']:.3f}")
    for a in CL["algorithms"]
]
ker_rows = [(k["name"], f"{k['accuracy']*100:.1f}%") for k in K]

SLIDES = [
    f"""
    <section class="title">
      <p class="kicker">A class presentation · scikit-learn</p>
      <h1>Machine Learning Playground</h1>
      <p class="lead">Seven classic techniques, three real datasets, one live demo.</p>
      <div class="chips">
        <span>Clustering</span><span>Classification</span><span>Regression</span>
        <span>Decision Trees</span><span>Kernels</span><span>SVM</span><span>Gaussian Naive Bayes</span>
      </div>
      <p class="hint">Use → to move. Everything on these slides was produced by the code in this folder.</p>
    </section>
    """,
    f"""
    <section>
      <h2>Three questions, three families of models</h2>
      <div class="cards">
        <div class="card"><h3>1 · Are there groups?</h3><p><b>Clustering</b> — no labels. The model looks for structure alone.</p></div>
        <div class="card"><h3>2 · Which class is it?</h3><p><b>Classification</b> — labels. The model predicts a category.</p></div>
        <div class="card"><h3>3 · How much?</h3><p><b>Regression</b> — labels. The model predicts a number.</p></div>
      </div>
      <p class="note">Under the hood, the same loop every time: fit parameters on training data, then measure on unseen test data.</p>
    </section>
    """,
    f"""
    <section>
      <h2>Clustering · K-Means on iris flowers</h2>
      <div class="split">
        {fig('clusters_true.png', 'Ground truth: 3 species, 150 flowers, 4 measurements each')}
        {fig('clusters_kmeans.png', "K-Means result. It never saw a species label.")}
      </div>
      <div class="stats">
        <div><span class="big">{CL['ari']:.2f}</span><span>Adjusted Rand index</span></div>
        <div><span class="big">{CL['silhouette']:.3f}</span><span>Silhouette score</span></div>
        <div><span class="big">{CL['n_samples']}</span><span>Samples, no labels</span></div>
      </div>
      <p class="note">K-Means recovers most of the species structure from geometry alone. It confuses two species that overlap in these measurements — a data limit, not only a model limit.</p>
    </section>
    """,
    f"""
    <section>
      <h2>Clustering · Choosing k, and comparing algorithms</h2>
      {fig('clustering_choice.png', 'Left: the elbow. Right: the silhouette, the data vote.')}
      {table(['Algorithm', 'Clusters', 'Noise', 'Silhouette', 'ARI vs truth'], clu_rows)}
      <p class="note">K-Means is fast and needs k. DBSCAN finds k itself and marks outliers as noise. Hierarchical clustering builds a tree of merges.</p>
    </section>
    """,
    f"""
    <section>
      <h2>Classification · Breast cancer, 30 features</h2>
      <div class="split">
        <div>
          <p>569 tumour samples. Target: <b>benign</b> or <b>malignant</b>.</p>
          <p class="note">75% train ({C['n_train']}) · 25% test ({C['n_test']}) · {C['n_features']} features · features standardised</p>
          <ul>
            <li><b>Gaussian Naive Bayes</b> — one bell curve per feature per class</li>
            <li><b>Decision Tree</b> — a chain of yes/no questions</li>
            <li><b>Logistic Regression</b> — a weighted sum pushed through a sigmoid</li>
            <li><b>SVM</b> — the widest street between the classes</li>
            <li><b>Kernel SVM (RBF)</b> — the same street in a curved space</li>
          </ul>
        </div>
        {fig('classification_f1.png', 'Test F1: balanced view of precision and recall')}
      </div>
    </section>
    """,
    f"""
    <section>
      <h2>Classification · Results on the held-out 25%</h2>
      {table(['Model', 'Accuracy', 'F1', 'ROC AUC', '5-fold CV acc'], cls_rows)}
      <div class="split">
        {fig('classification_roc.png', 'ROC: closer to the top-left corner is better')}
        {fig('classification_boundary.png', 'RBF SVM drawn on the 2 main PCA directions')}
      </div>
      <p class="note">Every model clears 93%. The best is <b>{best_c['name']}</b> with F1 {best_c['f1']:.3f} and AUC {best_c['roc_auc']:.3f} — one mistake in {C['n_test']} test samples.</p>
    </section>
    """,
    f"""
    <section>
      <h2>Kernels · The trick that breaks straight lines</h2>
      <div class="split three">
        {fig('kernels_linear.png', 'Linear kernel')}
        {fig('kernels_polynomial.png', 'Polynomial kernel, degree 3')}
        {fig('kernels_rbf.png', 'RBF kernel, gamma = 1')}
      </div>
      {table(['Kernel', 'Training accuracy'], ker_rows)}
      <p class="note">The data is two interleaved half circles. The RBF kernel separates them without any new features, because the kernel computes a similarity as if the data lived in a higher dimension.</p>
    </section>
    """,
    f"""
    <section>
      <h2>Regression · Diabetes progression</h2>
      <div class="split">
        <div>
          <p>442 patients, 10 baseline features. Target: a continuous disease-progression score.</p>
          {table(['Model', 'R²', 'RMSE', 'MAE', 'CV R²'], reg_rows)}
        </div>
        {fig('regression_pred.png', f"Best model: {best_r['name']}")}
      </div>
      <p class="note">A tree predicts a step function, so it needs depth to fit a smooth number. Linear models stay stable. SVR wins here with R² {best_r['r2']:.3f}.</p>
    </section>
    """,
    f"""
    <section>
      <h2>Regression · How wrong are we?</h2>
      <div class="split">
        {fig('regression_r2.png', 'Test R² by model: higher is better')}
        {fig('regression_residuals.png', 'Residuals: random scatter is good, a pattern is a missed structure')}
      </div>
      <p class="note">R² near 0.5 means half the variance is explained. The residuals spread wider at high predicted values — the model is less sure at the sick end.</p>
    </section>
    """,
    """
    <section>
      <h2>What we take away</h2>
      <div class="cards">
        <div class="card"><h3>Start simple</h3><p>Naive Bayes and a shallow tree are strong baselines. Fancy models must earn their cost.</p></div>
        <div class="card"><h3>Scale first</h3><p>SVM and K-Means measure distance. Unscaled features let the biggest number dominate.</p></div>
        <div class="card"><h3>Measure on unseen data</h3><p>Accuracy on the training set is a memory test. Use a test split and cross-validation.</p></div>
      </div>
      <p class="note">The same code that made these slides is the app you can click: change C, gamma, k or tree depth and watch the boundary move.</p>
    </section>
    """,
    """
    <section>
      <h2>Run it</h2>
      <pre><code>pip install -r requirements.txt
python train_showcase.py        # retrain, refresh results + figures
streamlit run app.py            # live demo in the browser</code></pre>
      <ul>
        <li><b>app.py</b> — interactive playground with sliders</li>
        <li><b>train_showcase.py</b> — trains all models, writes metrics and figures</li>
        <li><b>data.py / models.py / plots.py</b> — data, model zoo, charts</li>
        <li><b>slides/</b> — this deck, built from the real results</li>
      </ul>
      <p class="hint">Questions?</p>
    </section>
    """,
]

CSS = """
:root { --ink:#0b1220; --card:#111c31; --line:#22314d; --txt:#e8eefc; --mut:#9db0d0;
  --blue:#5b8cff; --red:#ff7b72; --amber:#ffbe55; --teal:#2ec4b6; --violet:#b48cff; }
* { box-sizing:border-box; }
html,body { margin:0; height:100%; background:var(--ink); color:var(--txt);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,system-ui,sans-serif; }
.deck { height:100vh; display:flex; flex-direction:column; }
.bar { height:4px; background:var(--line); position:fixed; top:0; left:0; right:0; z-index:5; }
.bar > i { display:block; height:100%; background:linear-gradient(90deg,var(--blue),var(--teal)); transition:width .3s; }
.stage { flex:1; display:flex; align-items:center; justify-content:center; padding:36px 56px; }
section { width:min(1180px,100%); max-height:100%; overflow:auto; animation:in .35s ease; }
@keyframes in { from{opacity:0; transform:translateY(10px);} to{opacity:1;} }
h1 { font-size:clamp(40px,6vw,76px); line-height:1.02; margin:0 0 18px; letter-spacing:-2px; }
h2 { font-size:clamp(26px,3.2vw,40px); margin:0 0 22px; letter-spacing:-1px; }
h3 { font-size:17px; margin:0 0 8px; color:var(--txt); }
p { color:var(--mut); line-height:1.55; font-size:15px; margin:0 0 10px; }
.lead { font-size:clamp(18px,2vw,24px); color:var(--txt); max-width:760px; }
.kicker { text-transform:uppercase; letter-spacing:3px; font-size:12px; color:var(--blue); font-weight:700; }
.hint { color:#71839f; font-size:13px; margin-top:28px; }
.title { display:flex; flex-direction:column; justify-content:center; min-height:70vh; }
.chips { display:flex; flex-wrap:wrap; gap:8px; margin:26px 0 0; }
.chips span { border:1px solid var(--line); background:var(--card); color:var(--mut);
  padding:7px 13px; border-radius:999px; font-size:12px; }
.cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:16px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:16px; padding:22px; }
.card p { font-size:14px; margin:0; }
.split { display:grid; grid-template-columns:1fr 1fr; gap:22px; align-items:center; }
.split.three { grid-template-columns:repeat(3,1fr); }
figure { margin:0; background:#fff; border-radius:12px; padding:10px; }
figure img { width:100%; max-height:42vh; object-fit:contain; display:block; border-radius:6px; }
.cap { color:#5c6b82 !important; font-size:11px; text-align:center; margin:8px 0 0 !important; }
table { width:100%; border-collapse:collapse; font-size:13px; margin:8px 0 16px; }
th { text-align:left; color:var(--mut); font-weight:600; font-size:11px; text-transform:uppercase;
  letter-spacing:1px; border-bottom:1px solid var(--line); padding:8px 10px; }
td { padding:8px 10px; border-bottom:1px solid #16223a; color:var(--txt); }
tr:last-child td { border-bottom:none; }
tbody tr:hover { background:#0f1a2d; }
.stats { display:flex; gap:40px; margin:18px 0 4px; flex-wrap:wrap; }
.stats div { display:flex; flex-direction:column; }
.big { font-size:34px; font-weight:700; color:var(--teal); letter-spacing:-1px; }
.stats span:last-child { font-size:12px; color:var(--mut); }
.note { font-size:13px; color:var(--mut); border-left:2px solid var(--blue); padding-left:14px; margin-top:6px; }
ul { color:var(--mut); font-size:15px; line-height:1.7; padding-left:18px; }
b { color:var(--txt); }
pre { background:#0a1222; border:1px solid var(--line); border-radius:12px; padding:18px; overflow:auto; }
code { color:#8fd6ff; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:13px; }
nav { position:fixed; bottom:20px; right:26px; display:flex; gap:8px; align-items:center; z-index:6; }
nav button { background:var(--card); color:var(--txt); border:1px solid var(--line); width:36px; height:36px;
  border-radius:10px; cursor:pointer; font-size:15px; }
nav button:hover { border-color:var(--blue); }
#count { color:var(--mut); font-size:12px; margin-right:4px; font-variant-numeric:tabular-nums; }
@media (max-width:820px) {
  .stage { padding:24px 18px; }
  .split, .split.three { grid-template-columns:1fr; }
}
"""

JS = """
const slides = [...document.querySelectorAll('section')];
let i = 0;
function show(n) {
  i = Math.max(0, Math.min(slides.length - 1, n));
  slides.forEach((s, k) => s.style.display = k === i ? '' : 'none');
  document.getElementById('count').textContent = (i + 1) + ' / ' + slides.length;
  document.querySelector('.bar > i').style.width = ((i + 1) / slides.length * 100) + '%';
  location.hash = 's' + (i + 1);
  window.scrollTo(0, 0);
}
function start() {
  const h = parseInt((location.hash || '').replace('#s', ''), 10);
  show(Number.isFinite(h) && h > 0 ? h - 1 : 0);
}
addEventListener('keydown', e => {
  if (['ArrowRight','PageDown',' '].includes(e.key)) { e.preventDefault(); show(i + 1); }
  if (['ArrowLeft','PageUp'].includes(e.key)) { e.preventDefault(); show(i - 1); }
  if (e.key === 'Home') show(0);
  if (e.key === 'End') show(slides.length - 1);
});
"""

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Machine Learning Playground</title>
<style>{CSS}</style>
</head>
<body>
<div class="deck">
  <div class="bar"><i></i></div>
  <div class="stage">{''.join(SLIDES)}</div>
  <nav>
    <span id="count"></span>
    <button onclick="show(i-1)" aria-label="Previous slide">←</button>
    <button onclick="show(i+1)" aria-label="Next slide">→</button>
  </nav>
</div>
<script>{JS}
start();
</script>
</body>
</html>
"""

(OUT / "index.html").write_text(HTML)

# Streamlit serves ./static at /app/static/, so the deck is one click away in the app.
STATIC = ROOT / "static"
STATIC.mkdir(exist_ok=True)
(STATIC / "deck.html").write_text(HTML)
print(f"Wrote slides/index.html and static/deck.html ({len(SLIDES)} slides, {len(HTML)//1024} KB)")
