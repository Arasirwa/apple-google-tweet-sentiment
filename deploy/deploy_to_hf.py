"""
Publish the fine-tuned models and the Streamlit app to Hugging Face.

Creates (or updates):
  * <user>/apple-google-tweet-sentiment-binary      model repo
  * <user>/apple-google-tweet-sentiment-multiclass  model repo
  * optionally (--space) <user>/tweet-sentiment-monitor, a Docker Space running sentiment_app.py.
    Docker Spaces need a Hugging Face PRO account; the free alternative used for the live demo is
    Streamlit Community Cloud, which runs sentiment_app.py from GitHub and loads the models from the Hub.

Prerequisites:
  1. `pip install huggingface_hub` and log in once with `hf auth login` (a token with write access).
  2. The trained models in saved_models/ and the training metrics in results/distilbert_metrics.json
     (both produced by notebooks/02_distilbert_training.ipynb).

Usage (from the project root):
    python deploy/deploy_to_hf.py --username <your-hf-username> [--space]
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
GITHUB_URL = "https://github.com/Arasirwa/apple-google-tweet-sentiment"


def model_card(task, metrics, repo_id):
    """Short model card (README.md) for a model repo."""
    if task == "binary":
        m = metrics["binary"]["tuned"]
        thr = metrics["binary"]["threshold"]
        labels = "`Negative` (0), `Positive` (1)"
        extra = (f"\nThe recommended decision rule is **Negative if P(Negative) ≥ {thr:.2f}**. The threshold was "
                 "tuned on a validation set to maximise F2, and is stored in `config.json` as `negative_threshold`.\n")
        title = "Binary (Negative vs Positive)"
    else:
        m = metrics["multiclass"]["metrics"]
        labels = "`Negative` (0), `Neutral` (1), `Positive` (2)"
        extra = ""
        title = "Multiclass (Negative / Neutral / Positive)"

    return f"""---
language: en
license: mit
library_name: transformers
pipeline_tag: text-classification
base_model: distilbert-base-uncased
tags: [sentiment-analysis, twitter, distilbert]
---

# Apple & Google tweet sentiment: {title}

`distilbert-base-uncased` fine-tuned on ~8k human-labelled tweets about Apple and Google products
(CrowdFlower *Brands and Product Emotions* dataset, mostly SXSW 2011).

**Labels:** {labels}
{extra}
## Test-set results

| Accuracy | Negative recall | Negative precision | Macro F1 |
|---|---|---|---|
| {m['accuracy']:.3f} | {m['negative_recall']:.3f} | {m['negative_precision']:.3f} | {m['macro_f1']:.3f} |

Training used a leak-free split (test and validation sets held out before augmenting negative tweets
in the training set only), focal loss with class weights and validation-based epoch selection.

## Usage

```python
from transformers import pipeline
clf = pipeline("text-classification", model="{repo_id}")
clf("The new iPad update keeps crashing")
```

## Limitations

The data is small (≈570 negative tweets), dated (2011) and event-specific, so performance on modern
tweets, products and slang will be lower. See the [project repository]({GITHUB_URL}) for the full analysis.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--username", required=True, help="Hugging Face username (or organisation)")
    parser.add_argument("--space", action="store_true", help="also deploy the app as a Docker Space (needs PRO)")
    parser.add_argument("--space-name", default="tweet-sentiment-monitor")
    args = parser.parse_args()

    api = HfApi()
    print("Logged in as:", api.whoami()["name"])
    metrics = json.loads((ROOT / "results" / "distilbert_metrics.json").read_text())

    model_repos = {}
    for task in ["binary", "multiclass"]:
        repo_id = f"{args.username}/apple-google-tweet-sentiment-{task}"
        local_dir = ROOT / "saved_models" / f"{task}_distilbert"
        api.create_repo(repo_id, repo_type="model", exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / "model"
            shutil.copytree(local_dir, staged)
            (staged / "README.md").write_text(model_card(task, metrics, repo_id))
            api.upload_folder(repo_id=repo_id, folder_path=staged, commit_message=f"Upload {task} model")
        model_repos[task] = repo_id
        print(f"Model uploaded: https://huggingface.co/{repo_id}")

    if not args.space:
        return

    space_id = f"{args.username}/{args.space_name}"
    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp)
        shutil.copy(ROOT / "deploy" / "hf_space" / "Dockerfile", staged / "Dockerfile")
        shutil.copy(ROOT / "deploy" / "hf_space" / "README.md", staged / "README.md")
        shutil.copy(ROOT / "sentiment_app.py", staged / "sentiment_app.py")
        shutil.copy(ROOT / "requirements.txt", staged / "requirements.txt")
        (staged / "data" / "sample").mkdir(parents=True)
        shutil.copy(ROOT / "data" / "sample" / "sample_tweets.csv", staged / "data" / "sample" / "sample_tweets.csv")
        api.upload_folder(repo_id=space_id, repo_type="space", folder_path=staged, commit_message="Deploy app")

    # Tell the app where to find the models
    api.add_space_variable(space_id, "BINARY_MODEL", model_repos["binary"])
    api.add_space_variable(space_id, "MULTICLASS_MODEL", model_repos["multiclass"])
    print(f"Space deployed: https://huggingface.co/spaces/{space_id} (first build takes a few minutes)")


if __name__ == "__main__":
    main()
