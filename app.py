"""Cosmetics review analysis demo (Streamlit).

This app combines three trained artifacts fitted on the same Sephora
cosmetics review dataset:

1. SENTIMENT  - LogisticRegression + TfidfVectorizer (Positive / Negative).
2. TOPIC      - LatentDirichletAllocation (6 topics) + CountVectorizer.
                The primary "what is this review about" method.
3. CLUSTERING - KMeans (6 clusters) + TfidfVectorizer.
                A secondary, comparison method.

All UI text, code and comments are in English (graded assignment).
"""

import numpy as np
import pandas as pd
import streamlit as st
import joblib

# Map the sentiment model's binary output to human-readable labels.
SENTIMENT_LABELS = {1: "Positive", 0: "Negative"}

# How many keywords to show in each topic / cluster label.
TOP_KEYWORDS = 8


# --- Artifact loading ------------------------------------------------------
@st.cache_resource
def load_artifacts():
    """Load all six trained artifacts once and keep them cached.

    Returns a dictionary of the loaded objects. Raising here is fine: the
    caller catches the exception and shows a friendly error message.
    """
    return {
        "model": joblib.load("model.pkl"),
        "vectorizer": joblib.load("vectorizer.pkl"),
        "lda_model": joblib.load("lda_model.pkl"),
        "count_vectorizer": joblib.load("count_vectorizer.pkl"),
        "kmeans_model": joblib.load("kmeans_model.pkl"),
        "cluster_vectorizer": joblib.load("cluster_vectorizer.pkl"),
    }


@st.cache_resource
def build_labels():
    """Build a readable label for every LDA topic and K-Means cluster.

    A label looks like: "Topic 2: lips, balm, mask, ...".
    Returns (topic_labels, cluster_labels) as dictionaries keyed by index.
    """
    art = load_artifacts()

    # LDA topic labels from the count vectorizer's vocabulary.
    lda = art["lda_model"]
    cv_features = art["count_vectorizer"].get_feature_names_out()
    topic_labels = {}
    for t in range(lda.n_components):
        top = cv_features[lda.components_[t].argsort()[::-1][:TOP_KEYWORDS]]
        topic_labels[t] = f"Topic {t}: " + ", ".join(top)

    # K-Means cluster labels from the cluster vectorizer's vocabulary.
    km = art["kmeans_model"]
    km_terms = art["cluster_vectorizer"].get_feature_names_out()
    cluster_labels = {}
    for c in range(km.n_clusters):
        top = km_terms[km.cluster_centers_[c].argsort()[::-1][:TOP_KEYWORDS]]
        cluster_labels[c] = f"Cluster {c}: " + ", ".join(top)

    return topic_labels, cluster_labels


# --- Prediction helpers ----------------------------------------------------
def predict_sentiment(texts):
    """Return a list of 'Positive'/'Negative' labels for the given texts."""
    art = load_artifacts()
    preds = art["model"].predict(art["vectorizer"].transform(texts))
    return [SENTIMENT_LABELS.get(int(p), str(p)) for p in preds]


def predict_topics(texts):
    """Return the dominant LDA topic index for each text."""
    art = load_artifacts()
    doc_topics = art["lda_model"].transform(
        art["count_vectorizer"].transform(texts)
    )
    return doc_topics.argmax(axis=1).tolist()


def predict_clusters(texts):
    """Return the assigned K-Means cluster index for each text."""
    art = load_artifacts()
    return art["kmeans_model"].predict(
        art["cluster_vectorizer"].transform(texts)
    ).tolist()


def sentiment_by_group(work_df, group_col, label_map, group_name):
    """Build a 'sentiment by topic/cluster' summary table.

    One row per group: keywords | number of reviews | % negative,
    sorted by % negative descending (most-complained-about on top).
    """
    grouped = work_df.groupby(group_col)
    rows = []
    for key, sub in grouped:
        n = len(sub)
        n_neg = int((sub["predicted_sentiment"] == "Negative").sum())
        pct_neg = round(100.0 * n_neg / n, 1) if n else 0.0
        rows.append(
            {
                group_name: label_map.get(int(key), str(key)),
                "number of reviews": n,
                "% negative": pct_neg,
            }
        )
    summary = pd.DataFrame(rows).sort_values(
        "% negative", ascending=False
    ).reset_index(drop=True)
    return summary


# --- Page setup ------------------------------------------------------------
st.set_page_config(page_title="Cosmetics Review Analysis", page_icon="💄")

st.title("💄 Cosmetics Review Analysis Demo")
st.caption(
    "This app predicts the **sentiment** of cosmetics reviews (Positive or "
    "Negative) and shows which **theme/topic** each review belongs to, using "
    "models trained on Sephora cosmetics reviews. Topics come from an LDA "
    "model; K-Means clustering is shown as a secondary comparison."
)

# Load artifacts up front so any loading error is reported clearly.
try:
    load_artifacts()
    TOPIC_LABELS, CLUSTER_LABELS = build_labels()
except Exception as exc:  # noqa: BLE001 - never crash, show a clear message
    st.error(
        "Could not load the trained model files. Make sure model.pkl, "
        "vectorizer.pkl, lda_model.pkl, count_vectorizer.pkl, "
        "kmeans_model.pkl and cluster_vectorizer.pkl are present.\n\n"
        f"Details: {exc}"
    )
    st.stop()

# Show the interpretable topic and cluster labels so the numbers mean something.
with st.expander("ℹ️ Topic & cluster legend (what the themes mean)"):
    st.markdown("**LDA topics** (primary themes):")
    for t in sorted(TOPIC_LABELS):
        st.write(TOPIC_LABELS[t])
    st.markdown("**K-Means clusters** (secondary comparison):")
    for c in sorted(CLUSTER_LABELS):
        st.write(CLUSTER_LABELS[c])

tab_single, tab_csv = st.tabs(["Single review", "Upload CSV"])

# --- Tab 1: Single review --------------------------------------------------
with tab_single:
    st.subheader("Analyze a single review")
    review_text = st.text_area(
        "Review text",
        height=150,
        placeholder="e.g. This foundation blends beautifully and lasts all day!",
    )

    if st.button("Analyze review", type="primary"):
        if not review_text.strip():
            st.warning("Please enter some review text before analyzing.")
        else:
            try:
                sentiment = predict_sentiment([review_text])[0]
                topic = predict_topics([review_text])[0]
                cluster = predict_clusters([review_text])[0]

                # Sentiment, clearly styled.
                if sentiment == "Positive":
                    st.success("Predicted sentiment: **Positive** 😊")
                else:
                    st.error("Predicted sentiment: **Negative** 😞")

                # Dominant LDA topic (primary theme).
                st.markdown("**Dominant theme (LDA topic):**")
                st.info(TOPIC_LABELS.get(topic, f"Topic {topic}"))

                # K-Means cluster (secondary comparison) in an expander.
                with st.expander("Compare: K-Means cluster"):
                    st.write(CLUSTER_LABELS.get(cluster, f"Cluster {cluster}"))
            except Exception as exc:  # noqa: BLE001
                st.error(f"Something went wrong during analysis: {exc}")

# --- Tab 2: Upload CSV -----------------------------------------------------
with tab_csv:
    st.subheader("Analyze a CSV of reviews")
    st.write(
        "Upload a CSV file that contains a **`review_text`** column. The app "
        "predicts sentiment, LDA topic and K-Means cluster for every row."
    )

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        # Read the CSV safely.
        try:
            df = pd.read_csv(uploaded_file)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read the CSV file: {exc}")
            st.stop()

        if "review_text" not in df.columns:
            st.error(
                "The uploaded CSV must contain a column named 'review_text'. "
                f"Columns found: {', '.join(map(str, df.columns)) or '(none)'}"
            )
            st.stop()

        # Keep only rows with non-empty review text.
        df["review_text"] = df["review_text"].astype(str)
        valid_mask = df["review_text"].str.strip() != ""
        empty_count = int((~valid_mask).sum())
        work_df = df[valid_mask].copy().reset_index(drop=True)

        if empty_count > 0:
            st.warning(f"Skipped {empty_count} empty/blank row(s) in 'review_text'.")

        if work_df.empty:
            st.warning("No non-empty reviews left to analyze. Nothing to do.")
            st.stop()

        # Run all three predictions for every row.
        try:
            texts = work_df["review_text"].tolist()
            work_df["predicted_sentiment"] = predict_sentiment(texts)
            topic_idx = predict_topics(texts)
            cluster_idx = predict_clusters(texts)
            work_df["topic"] = topic_idx
            work_df["cluster"] = cluster_idx
            work_df["topic_label"] = [
                TOPIC_LABELS.get(int(t), f"Topic {t}") for t in topic_idx
            ]
        except Exception as exc:  # noqa: BLE001
            st.error(f"Something went wrong during prediction: {exc}")
            st.stop()

        st.success(f"Analyzed {len(work_df)} review(s).")

        # Bar chart of Positive vs Negative counts.
        counts = (
            work_df["predicted_sentiment"]
            .value_counts()
            .reindex(["Positive", "Negative"], fill_value=0)
        )
        st.subheader("Sentiment distribution")
        st.bar_chart(counts)

        # Overall baseline negative rate for comparison.
        overall_neg = 100.0 * (work_df["predicted_sentiment"] == "Negative").mean()
        st.caption(f"Overall baseline negative rate: **{overall_neg:.1f}%**")

        # KEY INSIGHT: sentiment by LDA topic, most-complained-about on top.
        st.subheader("Sentiment by topic (most-complained-about themes on top)")
        topic_summary = sentiment_by_group(
            work_df, "topic", TOPIC_LABELS, "topic keywords"
        )
        st.dataframe(topic_summary, use_container_width=True)

        # Same analysis for K-Means clusters (secondary comparison).
        with st.expander("Compare: Sentiment by cluster (K-Means)"):
            cluster_summary = sentiment_by_group(
                work_df, "cluster", CLUSTER_LABELS, "cluster keywords"
            )
            st.dataframe(cluster_summary, use_container_width=True)

        # Table of the first 50 rows with predictions.
        st.subheader("Predictions (first 50 rows)")
        st.dataframe(
            work_df[["review_text", "predicted_sentiment", "topic_label"]].head(50),
            use_container_width=True,
        )
