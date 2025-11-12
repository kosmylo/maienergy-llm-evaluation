FROM python:3.11-slim

# Basic system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first for caching
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Pre-download small NLTK packs (for topic coherence metric)
RUN python - <<'PY'
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')
PY

# Copy the whole project
COPY . /app

# Default working directory
WORKDIR /app

CMD ["bash"]