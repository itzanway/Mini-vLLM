# mini-vLLM API server.
#
#   CPU (default):  docker build -t mini-vllm .
#   NVIDIA GPU:     docker build -t mini-vllm \
#                     --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 .
#                   (run with --gpus all; PyTorch wheels bundle the CUDA runtime)
FROM python:3.12-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/hf_cache

WORKDIR /app
RUN pip install torch --index-url ${TORCH_INDEX_URL}

COPY pyproject.toml README.md ./
COPY mini_vllm ./mini_vllm
RUN pip install .

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=120s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

ENTRYPOINT ["mini-vllm", "serve"]
CMD ["gpt2"]
