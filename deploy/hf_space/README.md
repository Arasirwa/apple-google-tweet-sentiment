---
title: Tweet Sentiment Monitor
emoji: 📊
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: DistilBERT alerts for negative Apple & Google tweets
---

# Apple & Google Tweet Sentiment Monitor

Streamlit app that runs two fine-tuned DistilBERT models:

- **Binary** (Negative vs Positive): flags negative tweets, with a decision threshold tuned for recall
- **Multiclass** (Negative / Neutral / Positive): sentiment mix per brand

Try a single tweet, or switch to batch mode and use the built-in sample tweets.

Source code and full analysis: https://github.com/Arasirwa/apple-google-tweet-sentiment
