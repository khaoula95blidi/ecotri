# syntax=docker/dockerfile:1
# Contexte de build = racine du repo (voir docker-compose.yml) pour partager src/
# ---------- Stage 1 : builder (compile les dépendances dans un venv) ----------
FROM python:3.11-slim AS builder
ARG ENABLE_GRADCAM=true
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY backend/requirements.txt backend/requirements-gradcam.txt /tmp/
RUN pip install -r /tmp/requirements.txt
# Torch CPU-only (~200 Mo au lieu de ~2 Go avec CUDA), uniquement pour Grad-CAM
RUN if [ "$ENABLE_GRADCAM" = "true" ]; then \
      pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
      pip install -r /tmp/requirements-gradcam.txt ; \
    fi

# ---------- Stage 2 : runtime minimal ----------
FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/opt/venv/bin:$PATH" \
    ECOTRI_MODEL_DIR=/app/models ECOTRI_MODEL_CACHE_DIR=/app/.model_cache \
    ECOTRI_PREDICTION_LOG=/app/logs/predictions.jsonl MLFLOW_DISABLE_AGENT_HINT=1
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/logs /app/.model_cache /app/models && chown -R appuser /app
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY src/ ./src/
COPY backend/__init__.py ./backend/__init__.py
COPY backend/app/ ./backend/app/
COPY params.yaml ./
# les poids ne sont JAMAIS dans l'image : volume models/ (dev, `dvc pull`) ou téléchargés depuis le
# MLflow Model Registry au démarrage (staging/prod, ECOTRI_MODEL_SOURCE=mlflow)
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
