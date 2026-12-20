FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 HF_HOME=/data/huggingface BERNIX_DATA_DIR=/data/bernix
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cpu
COPY bernix bernix
COPY fixtures fixtures
COPY third_party third_party
COPY LICENSE .
RUN useradd --uid 10001 --create-home bernix && mkdir -p /data && chown bernix:bernix /data
USER bernix
CMD ["sh", "-c", "exec uvicorn bernix.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --no-access-log"]
