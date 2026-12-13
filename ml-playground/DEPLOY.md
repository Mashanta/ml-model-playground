# Host the Machine Learning Playground

The app is a Python Streamlit app. Static hosts cannot run it. Use a Python host.

## Option A — Streamlit Community Cloud (free, recommended)

1. Put this folder in a GitHub repository.
   ```bash
   git remote add origin https://github.com/<you>/ml-playground.git
   git push -u origin main
   ```
2. Open <https://share.streamlit.io> and sign in with GitHub.
3. Click **New app**.
4. Choose the repository, branch `main`, and main file `app.py`.
5. Click **Deploy**.

Streamlit installs `requirements.txt` by itself. The app is then at
`https://<your-app>.streamlit.app`. The slide deck is at
`https://<your-app>.streamlit.app/app/static/deck.html`.

## Option B — Hugging Face Spaces (free)

1. Create a Space with SDK **Streamlit**.
2. Upload every file in this folder (not `.venv`).
3. The Space builds and runs `app.py` automatically.

## Option C — Render

1. Create a **Web Service** from the repository.
2. Build command: `pip install -r requirements.txt`
3. Start command:
   ```bash
   streamlit run app.py --server.port $PORT --server.address 0.0.0.0
   ```

## The slide deck alone

`slides/index.html` is one self-contained file. You can host it on any static
host: GitHub Pages, Netlify, Cloudflare Pages, or the Sites panel in Freebuff.

## Notes

- No API keys or secrets are needed.
- All datasets ship with scikit-learn, so the app needs no downloads.
- `results/` holds the trained metrics and figures. Commit it so the deck
  builds without retraining.
