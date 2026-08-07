FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<3" && \
    python -m pip install --no-cache-dir .

COPY configs ./configs
COPY app ./app
COPY docs ./docs

RUN useradd --create-home --uid 10001 echostream && \
    mkdir -p data/raw data/processed data/manifests artifacts && \
    chown -R echostream:echostream /workspace
USER echostream

EXPOSE 8501
VOLUME ["/workspace/data", "/workspace/artifacts"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=2).read()"
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
