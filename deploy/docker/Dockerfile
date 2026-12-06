# Serving image for the llmft OpenAI-compatible server.
#   CPU (default):  docker build -f deploy/docker/Dockerfile -t llmft-serve .
#   CUDA 12.4:      docker build -f deploy/docker/Dockerfile --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124 -t llmft-serve:cuda .
FROM python:3.12-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/.hf-cache

WORKDIR /app
RUN pip install --index-url "${TORCH_INDEX}" torch
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[serve,qlora]"

RUN useradd --create-home --uid 1000 llmft && mkdir -p /models /config && chown -R llmft /models
USER llmft

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD python -c "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health').status != 200)"

ENTRYPOINT ["llmft", "serve"]
CMD ["--config", "/config/serve.yaml"]
