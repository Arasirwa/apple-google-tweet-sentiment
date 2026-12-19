"""
Apple & Google Tweet Sentiment Dashboard
========================================

Streamlit app that runs the two fine-tuned DistilBERT models from
`notebooks/02_distilbert_training.ipynb`:

* Binary model (Negative vs Positive): the "alerting" model, tuned for high
  recall on negative tweets so complaints are not missed.
* Multiclass model (Negative / Neutral / Positive): gives the overall
  sentiment mix per brand.

Run it with:
    streamlit run sentiment_app.py

Models are loaded from `saved_models/` if present, otherwise downloaded from the
Hugging Face Hub (localhost2002/apple-google-tweet-sentiment-binary / -multiclass).
Set BINARY_MODEL / MULTICLASS_MODEL to override either location.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Where to load the models from: the BINARY_MODEL / MULTICLASS_MODEL environment variables if set,
# otherwise the local saved_models/ folder if it exists, otherwise the published models on the
# Hugging Face Hub (so the app also works on a fresh clone or a hosting service).
def _model_source(env_var, local_dir, hub_repo):
    if os.getenv(env_var):
        return os.getenv(env_var)
    return local_dir if Path(local_dir).exists() else hub_repo

BINARY_MODEL = _model_source("BINARY_MODEL", "saved_models/binary_distilbert",
                             "localhost2002/apple-google-tweet-sentiment-binary")
MULTICLASS_MODEL = _model_source("MULTICLASS_MODEL", "saved_models/multiclass_distilbert",
                                 "localhost2002/apple-google-tweet-sentiment-multiclass")
MAX_LEN = 128      # same max token length used during training
BATCH_SIZE = 16

# Label ids match the encodings used in training
MULTICLASS_LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}

# Product categories from the original dataset, mapped to a parent brand
APPLE_PRODUCTS = ["iPad", "Apple", "iPad or iPhone App", "iPhone", "Other Apple product or service"]
GOOGLE_PRODUCTS = ["Google", "Other Google product or service", "Android", "Android App"]

# Optional experiment tracking: set WANDB_LOGGING=1 to send run summaries to Weights & Biases
USE_WANDB = os.getenv("WANDB_LOGGING", "0") == "1"

SAMPLE_CSV = Path(__file__).parent / "data" / "sample" / "sample_tweets.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading DistilBERT models...")
def load_model(source: str):
    """Load a fine-tuned tokenizer and model once and keep them cached across reruns."""
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source)
    model.float().to(DEVICE)   # weights are stored in float16; run in float32
    model.eval()
    return tokenizer, model


def predict_proba(texts, tokenizer, model, batch_size=BATCH_SIZE):
    """Return an (n_texts, n_classes) array of softmax probabilities."""
    all_probs = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        enc = tokenizer(batch, truncation=True, padding=True,
                        max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            logits = model(**enc).logits
        all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.vstack(all_probs)


def to_parent_brand(brand, text):
    """Map a product label to Apple/Google. If no label is given, fall back to
    keyword matching on the text (the same rule used to fill missing brands in the notebook)."""
    if brand in APPLE_PRODUCTS:
        return "Apple"
    if brand in GOOGLE_PRODUCTS:
        return "Google"
    t = str(text).lower()
    if any(w in t for w in ["apple", "ipad", "iphone"]):
        return "Apple"
    if any(w in t for w in ["google", "android"]):
        return "Google"
    return "Other"


def run_models(df, threshold):
    """Add binary and multiclass predictions to the dataframe.

    A tweet is labelled Negative when P(negative) >= threshold (tuned on the validation set
    during training, adjustable in the sidebar)."""
    texts = df["text"].astype(str).tolist()

    bin_probs = predict_proba(texts, *load_model(BINARY_MODEL))
    df["negative_prob"] = bin_probs[:, 0]
    df["binary_sentiment"] = np.where(df["negative_prob"] >= threshold, "Negative", "Positive")

    multi_probs = predict_proba(texts, *load_model(MULTICLASS_MODEL))
    df["multi_sentiment"] = pd.Series(multi_probs.argmax(axis=1), index=df.index).map(MULTICLASS_LABELS)
    return df


def log_to_wandb(df, trend_df):
    """Log one summary per upload (not one entry per tweet) to Weights & Biases."""
    import wandb  # imported lazily so wandb is only needed when logging is on

    run = wandb.init(project="sentiment_analysis_distilbert", job_type="inference",
                     config={"max_len": MAX_LEN, "batch_size": BATCH_SIZE})
    run.log({
        "n_tweets": len(df),
        "negative_rate": (df["binary_sentiment"] == "Negative").mean(),
        "multiclass_trends": wandb.Table(dataframe=trend_df.reset_index()),
    })
    run.finish()


# ---------------------------------------------------------------------------
# Page layout
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Tweet Sentiment Monitor", page_icon="📊", layout="wide")
st.title("📊 Apple & Google Tweet Sentiment Monitor")
st.caption("Fine-tuned DistilBERT models flag negative tweets and summarise sentiment by brand.")

try:
    _, binary_model = load_model(BINARY_MODEL)
    load_model(MULTICLASS_MODEL)
except OSError:
    st.error(
        f"Could not load the models from `{BINARY_MODEL}` and `{MULTICLASS_MODEL}`.\n\n"
        "Train them with `notebooks/02_distilbert_training.ipynb` and unzip the results into "
        "the project root (see the README, 'Getting the models')."
    )
    st.stop()

# Default alert threshold = the one tuned on the validation set during training
tuned_threshold = float(getattr(binary_model.config, "negative_threshold", 0.5))

# Sidebar controls
st.sidebar.header("Settings")
alert_threshold = st.sidebar.slider("Alert threshold (negative probability)", 0.05, 0.95,
                                    round(tuned_threshold, 2), 0.01,
                                    help=f"Default {tuned_threshold:.2f} was tuned on validation data "
                                         "to favour recall (F2 score).")
selected_brand = st.sidebar.selectbox("Brand", ["All", "Apple", "Google"])

tab_single, tab_batch = st.tabs(["✍️ Single tweet", "📁 Batch (CSV upload)"])

# --- Single tweet: quick demo ---------------------------------------------
with tab_single:
    text = st.text_area("Type or paste a tweet",
                        "The new iPad update keeps crashing, so frustrating #sxsw")
    if st.button("Analyse", type="primary") and text.strip():
        result = run_models(pd.DataFrame({"text": [text]}), alert_threshold).iloc[0]
        col1, col2 = st.columns(2)
        col1.metric("Binary model", result["binary_sentiment"],
                    f"{result['negative_prob']:.0%} negative", delta_color="off")
        col2.metric("Multiclass model", result["multi_sentiment"])
        if result["binary_sentiment"] == "Negative":
            st.warning("🚨 This tweet would be flagged as a negative alert.")

# --- Batch mode: upload a CSV of tweets ------------------------------------
with tab_batch:
    st.markdown("Upload a CSV with a **`text`** column (an optional **`brand`** column is used for "
                "filtering), or try the built-in sample tweets.")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    use_sample = SAMPLE_CSV.exists() and st.toggle("Use sample tweets", value=uploaded_file is None)
    source = uploaded_file if uploaded_file is not None else (SAMPLE_CSV if use_sample else None)

    if source is not None:
        df = pd.read_csv(source)
        if "text" not in df.columns:
            st.error("The uploaded file needs a `text` column.")
            st.stop()

        df = df.dropna(subset=["text"]).copy()
        if "brand" not in df.columns:
            df["brand"] = None
        df["parent_brand"] = [to_parent_brand(b, t) for b, t in zip(df["brand"], df["text"])]
        if selected_brand != "All":
            df = df[df["parent_brand"] == selected_brand]

        if df.empty:
            st.info("No tweets left after filtering.")
            st.stop()

        with st.spinner(f"Scoring {len(df)} tweets..."):
            df = run_models(df, alert_threshold)

        # Headline numbers
        alerts = df[df["binary_sentiment"] == "Negative"].sort_values("negative_prob", ascending=False)
        c1, c2, c3 = st.columns(3)
        c1.metric("Tweets analysed", len(df))
        c2.metric("Negative alerts", len(alerts))
        c3.metric("Alert rate", f"{len(alerts) / len(df):.0%}")

        # Multiclass trends per brand
        st.subheader("Sentiment mix by brand (multiclass model)")
        trend_df = (df.groupby(["parent_brand", "multi_sentiment"]).size()
                      .unstack(fill_value=0)
                      .reindex(columns=list(MULTICLASS_LABELS.values()), fill_value=0))
        st.bar_chart(trend_df)

        # Negative alert table from the binary model
        st.subheader(f"🚨 Negative alerts (probability ≥ {alert_threshold:.2f})")
        st.dataframe(
            alerts[["parent_brand", "brand", "text", "negative_prob"]]
            .style.format({"negative_prob": "{:.2f}"})
            .background_gradient(subset=["negative_prob"], cmap="Reds", vmin=0.0, vmax=1.0),
            width="stretch",
        )

        with st.expander("All predictions"):
            st.dataframe(df, width="stretch")
        st.download_button("Download predictions as CSV", df.to_csv(index=False),
                           "predictions.csv", "text/csv")

        if USE_WANDB:
            log_to_wandb(df, trend_df)
