# syntax=docker/dockerfile:1
# Image d'ENTRAÎNEMENT / ORCHESTRATION : dvc repro, flows Prefect, webhook CT.
#   docker build -f docker/train.Dockerfile -t ecotri-train .
#   docker run --rm -v "$PWD:/workspace" --env-file .env ecotri-train dvc repro
# GPU : --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124 puis `docker run --gpus all ...`
FROM python:3.11-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 YOLO_CONFIG_DIR=/tmp/ultralytics
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
RUN pip install torch torchvision --index-url ${TORCH_INDEX}
COPY requirements.txt ./
COPY backend/requirements.txt backend/requirements-dev.txt ./backend/
RUN pip install -r requirements.txt
# Le code est monté en volume (/workspace) : l'image fige l'environnement, pas le code ni les données.
RUN git config --global --add safe.directory /workspace
CMD ["dvc", "repro"]
