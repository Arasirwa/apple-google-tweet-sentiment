# Apple & Google Tweet Sentiment Analysis

**An NLP pipeline that flags negative tweets about Apple and Google products, from classical ML baselines to a fine-tuned DistilBERT model served in a Streamlit dashboard.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DistilBERT-ee4c2c)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-f7931e)
![Streamlit](https://img.shields.io/badge/Streamlit-app-ff4b4b)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

> Capstone project from my data science bootcamp (NLP phase), reworked and extended as a portfolio piece.

**🤗 Models on the Hugging Face Hub:** [binary](https://huggingface.co/localhost2002/apple-google-tweet-sentiment-binary) · [multiclass](https://huggingface.co/localhost2002/apple-google-tweet-sentiment-multiclass)

> **Note:** A live demo of the Streamlit dashboard on Streamlit Community Cloud is coming soon. Until then, you can run it locally with `streamlit run sentiment_app.py`.

---

## Business Problem

Third-party tech distributors depend on how Apple and Google products are perceived, but rarely have tools to monitor customer sentiment automatically. This project classifies tweets as **Positive, Negative or Neutral**, and puts the emphasis on **catching negative tweets**, because a missed complaint is a missed early warning about a product issue.

**Main metric:** recall on the Negative class (supported by macro F1, since the classes are heavily imbalanced).

## Data

- **Source:** [Brands and Product Emotions](https://data.world/crowdflower/brands-and-product-emotions) (CrowdFlower, via data.world)
- **Size:** 9,093 human-labelled tweets, mostly from **SXSW 2011**
- **After cleaning:** 8,311 Apple/Google tweets: **4,786 Neutral, 2,957 Positive, 568 Negative** (only ~7% negative)
- About 64% of tweets had no brand label, so the brand was inferred from keywords in the text (`iphone`, `ipad`, `android`, ...).

<p align="center">
  <img src="images/sentiment_distribution.png" width="49%" alt="Sentiment distribution">
  <img src="images/wordcloud.png" width="49%" alt="Word cloud">
</p>

## Approach

1. **Cleaning & EDA**: deduplication, brand inference, label simplification, n-gram and word-frequency analysis
2. **Text preprocessing**: lowercasing, contraction expansion, removing mentions/hashtags/punctuation, stopword removal, lemmatization
3. **Classical ML (binary: Negative vs Positive)**: [`01_eda_and_classical_ml.ipynb`](notebooks/01_eda_and_classical_ml.ipynb)
   - Features: **TF-IDF**, **Bag-of-Words**, averaged **GloVe** embeddings + hand-crafted features
   - Models: **Logistic Regression**, **Random Forest**, **XGBoost**
   - Imbalance handling: class weights, **SMOTE**; tuning with `RandomizedSearchCV`
   - Every learned step (vectorizer, scaler, SMOTE) lives inside an `imblearn` **Pipeline**, so cross-validation is leak-free
4. **Deep learning**: fine-tuned **DistilBERT**, binary and 3-class: [`02_distilbert_training.ipynb`](notebooks/02_distilbert_training.ipynb) (Colab GPU)
   - test and validation sets split off **first**; synonym-replacement **augmentation** of negative tweets on the training set only (`nlpaug`)
   - **focal loss** with class weights, best epoch chosen on validation
   - **decision threshold tuned on validation** (F2 score, weighting recall twice as much as precision)
5. **Deployment**: **Streamlit** dashboard with negative alerts and sentiment-by-brand charts

## Results

All binary models are evaluated on **the same held-out test set: 705 tweets, 114 of them negative**.

| Model | Negative recall | Negative precision | Macro F1 | Accuracy |
|---|---|---|---|---|
| **DistilBERT, tuned threshold (0.24)** | **0.82** | **0.55** | **0.79** | 0.86 |
| DistilBERT, default threshold (0.50) | 0.64 | 0.68 | 0.80 | 0.89 |
| Logistic Regression + BoW + class weights *(best classical)* | 0.67 | 0.53 | 0.75 | 0.85 |
| XGBoost + GloVe *(tuned)* | 0.57 | 0.43 | 0.69 | 0.81 |
| Random Forest + GloVe + SMOTE *(tuned)* | 0.54 | 0.43 | 0.68 | 0.81 |

**What this means in practice:** out of 114 negative tweets, the deployed DistilBERT model catches **94**, versus **76** for the best classical model, with slightly *better* precision (0.55 vs 0.53). DistilBERT's ROC-AUC for the negative class is **0.91**.

<p align="center">
  <img src="images/binary_confusion_matrix.png" width="40%" alt="Binary DistilBERT confusion matrix">
  <img src="images/binary_threshold_tuning.png" width="52%" alt="Threshold tuning on the validation set">
</p>

**Threshold tuning matters as much as the model.** At the default 0.5 threshold, DistilBERT catches only 64% of negatives. Lowering the threshold to the validation-tuned 0.24 raises that to 82%, at the cost of more false alarms. Since a missed complaint costs more than an extra alert, that's the right trade-off here. The app exposes the threshold as a slider.

<details>
<summary><b>Multiclass model (Negative / Neutral / Positive)</b></summary>

| Accuracy | Macro F1 | Negative recall | Neutral recall | Positive recall |
|---|---|---|---|---|
| 0.68 | 0.63 | 0.56 | 0.69 | 0.68 |

<img src="images/multiclass_confusion_matrix.png" width="45%" alt="Multiclass DistilBERT confusion matrix">

Neutral and Positive are often confused: 255 neutral tweets are predicted Positive and 170 positive tweets Neutral. This reflects how ambiguous many of the labels are. The multiclass model is useful for **overall sentiment trends per brand**, but the binary model should be used for **alerts**.
</details>

<p align="center">
  <img src="images/classical_ml_comparison.png" width="70%" alt="Classical model comparison">
</p>

### Honest re-evaluation

The first version of this project reported **0.87** negative recall for DistilBERT. That number was inflated: negative tweets were augmented *before* the train/test split, so near-copies of training tweets ended up in the test set. That makes the old figure untrustworthy. After rebuilding the pipeline without leakage, and retraining with a validation set, the measured figure at the default threshold is **0.64**. Threshold tuning brings it up to **0.82**, now measured on a clean test set that the classical models share.

## Streamlit App

`sentiment_app.py` loads both fine-tuned models and provides:

- **Single tweet**: type a tweet, get binary and multiclass predictions
- **Batch mode**: upload a CSV with a `text` column (optional `brand`), or use the built-in sample tweets
- **Negative alert table**, with the alert threshold defaulting to the tuned value (0.24) and adjustable in the sidebar
- **Sentiment-by-brand chart**, brand filter, CSV export of predictions
- Optional Weights & Biases logging (`WANDB_LOGGING=1`)

## Project Structure

```
├── data/
│   ├── raw/                          # original CrowdFlower dataset
│   ├── processed/                    # cleaned dataset (output of notebook 01)
│   └── sample/                       # small CSV for trying the app
├── notebooks/
│   ├── 01_eda_and_classical_ml.ipynb # cleaning, EDA, preprocessing, classical models
│   └── 02_distilbert_training.ipynb  # leak-free DistilBERT training (Colab GPU)
├── results/                          # metrics from both notebooks (CSV / JSON)
├── images/                           # EDA and evaluation figures
├── deploy/                           # script to publish the models to the Hugging Face Hub
├── sentiment_app.py                  # Streamlit dashboard
├── requirements.txt                  # app dependencies
└── requirements-notebook.txt         # extra dependencies for the notebooks
```

## How to Run

```bash
git clone https://github.com/Arasirwa/apple-google-tweet-sentiment.git
cd apple-google-tweet-sentiment
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

**Notebook 01: EDA & classical ML** (runs locally in ~2 minutes; downloads GloVe, ~820 MB, on first run)

```bash
pip install -r requirements-notebook.txt               # macOS: also `brew install libomp` for XGBoost
jupyter notebook notebooks/01_eda_and_classical_ml.ipynb
```

**Notebook 02: DistilBERT.** Open it in Google Colab, select a **T4 GPU** runtime and *Run all*. Upload `data/processed/clean_apple_google_tweets.csv` when prompted. Training both models takes ~15 minutes. Unzip the downloaded `distilbert_results.zip` into the project root. The models go to `saved_models/` (not stored in Git, ~130 MB each); the metrics from my run are already in `results/`. You only need this to retrain: the trained models are [published on the Hugging Face Hub](https://huggingface.co/localhost2002/apple-google-tweet-sentiment-binary).

**Launch the app**

```bash
pip install -r requirements.txt
streamlit run sentiment_app.py
```

The app uses `saved_models/` if it exists, and otherwise downloads the trained models from the Hugging Face Hub on first launch (~270 MB). So a fresh clone works without training anything.

## Limitations & Lessons Learned

- **Split before you augment.** The first version augmented negatives before splitting, which leaked near-duplicates into the test set. The reported 0.87 recall couldn't be trusted; the leak-free retrain measures 0.64 at the default threshold (see above).
- **Keep every learned step inside cross-validation.** Fitting vectorizers on all the data and running SMOTE before the hyperparameter search inflated CV scores (0.95 CV vs 0.73 test). With `imblearn` Pipelines, CV (≈0.71) now matches the test set.
- **Watch for duplicates.** A few tweets appear twice in the raw data, labelled for two different products. They must be de-duplicated before splitting, or the same tweet can land in both training and test.
- **Tune the decision threshold.** The default 0.5 cut-off left 36% of complaints undetected. Choosing the threshold on validation data was the single biggest gain in negative recall.
- **Report the right metrics.** On imbalanced data, accuracy and the default binary F1 reflect the majority class. Per-class recall and macro F1 tell the real story.
- **Small, dated, event-specific data.** Only 568 negative tweets, mostly about SXSW 2011, so performance on modern tweets and products will be lower.
- **Neutral vs Positive is ambiguous** in the labels, which caps multiclass performance.

## Tech Stack

Python · pandas · NLTK · scikit-learn · imbalanced-learn · XGBoost · GloVe · PyTorch · Hugging Face Transformers & Hub · nlpaug · Streamlit · Matplotlib / Seaborn

## About

This repository is my rework of a bootcamp capstone I first built with a project team. For this version I rebuilt the modelling pipeline without data leakage, retrained DistilBERT with threshold tuning, re-evaluated every model on a common test set and rewrote the Streamlit app.

**Author:** [@Arasirwa](https://github.com/Arasirwa)

## License

Code released under the [MIT License](LICENSE). The tweet dataset belongs to CrowdFlower/data.world and is subject to its own terms.
