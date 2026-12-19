# Docker image for the Hugging Face Space that hosts the Streamlit app.
# The models are downloaded from the Hugging Face Hub at start-up (see BINARY_MODEL / MULTICLASS_MODEL).
FROM python:3.11-slim

# Hugging Face Spaces run containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image small
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user sentiment_app.py .
COPY --chown=user data/sample/sample_tweets.csv data/sample/sample_tweets.csv

EXPOSE 7860
CMD ["streamlit", "run", "sentiment_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
