FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FASTEMBED_CACHE_PATH=/models \
    DOCUMIND_DATA_DIR=/data

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[api,ui]"

# Bake the ONNX embedding + reranker models into the image so containers start offline.
RUN python -c "from fastembed import TextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
from documind.config import Settings; s = Settings(); \
TextEmbedding(s.embedding_model); TextCrossEncoder(s.reranker_model)"

COPY app ./app
COPY examples ./examples

RUN useradd --create-home --uid 1000 documind \
    && mkdir -p /data && chown -R documind /data /models
USER documind

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "documind.api:app", "--host", "0.0.0.0", "--port", "8000"]
