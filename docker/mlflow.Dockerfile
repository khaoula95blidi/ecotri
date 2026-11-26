# syntax=docker/dockerfile:1
# Serveur MLflow auto-hébergé : métadonnées dans PostgreSQL, artefacts dans MinIO (S3),
# servis par proxy (--serve-artifacts) : les clients n'ont besoin d'aucun identifiant S3.
FROM python:3.11-slim
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 MLFLOW_DISABLE_AGENT_HINT=1
RUN pip install "mlflow>=3.0" psycopg2-binary boto3
EXPOSE 5000
CMD ["sh", "-c", "mlflow server --host 0.0.0.0 --port 5000 --workers 2 \
  --backend-store-uri ${MLFLOW_BACKEND_STORE_URI} \
  --artifacts-destination ${MLFLOW_ARTIFACTS_DESTINATION} --serve-artifacts \
  --allowed-hosts ${MLFLOW_ALLOWED_HOSTS:-*}"]
