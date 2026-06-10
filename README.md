# Cosmetics Review Analysis

A Streamlit web app that analyzes cosmetics product reviews. It predicts the
**sentiment** of a review (Positive / Negative) and shows which **theme/topic**
the review belongs to, using models trained on the Sephora reviews dataset.

**Live app:** _add your Streamlit Cloud URL here after deploying_

## What it does

- **Single review** — paste one review and get its predicted sentiment, its
  dominant LDA topic (with keywords), and (for comparison) its K-Means cluster.
- **Upload CSV** — upload a CSV with a `review_text` column and get sentiment for
  every row, a Positive vs Negative bar chart, and a **"Sentiment by topic"**
  table showing which themes are most complained about.

## Models (all loaded from the `.pkl` files in this repo)

| Artifact | What it is |
|---|---|
| `model.pkl` + `vectorizer.pkl` | LogisticRegression + TF-IDF — sentiment (1 = Positive, 0 = Negative) |
| `lda_model.pkl` + `count_vectorizer.pkl` | LDA (6 topics) — what a review is about |
| `kmeans_model.pkl` + `cluster_vectorizer.pkl` | K-Means (6 clusters) — comparison method |

The training notebooks (`2nd_training_demo.ipynb`, `4th_training_kmeans.ipynb`)
are included for reference. The raw dataset (`reviews_0-250.csv`) is **not**
committed because of its size; the app does not need it.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (public).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **New app**, select this repo, branch `main`, and set the main file to
   `app.py`.
4. Click **Deploy**. You will get a public URL like
   `https://<name>.streamlit.app`.

`requirements.txt` pins the exact library versions used to train the models, so
the deployed app loads the saved `.pkl` files without version-mismatch errors.
