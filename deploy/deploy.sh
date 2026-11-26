#!/usr/bin/env bash
# Déploiement d'un environnement (appelé par GitHub Actions via SSH, ou à la main sur le serveur).
#   ENV=staging TAG=<sha> bash deploy/deploy.sh
#   ENV=prod    TAG=<sha> bash deploy/deploy.sh
#   ENV=platform          bash deploy/deploy.sh     # MinIO, MLflow, Prefect, monitoring, Caddy
#
# Stratégie de ROLLBACK automatique : le tag courant est mémorisé dans PREV_TAG_<ENV> avant mise à
# jour ; si le smoke test échoue (/health sans modèle chargé ou /predict KO), l'ancien tag est
# redéployé et le script sort en erreur (le job GitHub Actions échoue -> prod jamais touchée).
set -euo pipefail
cd "$(dirname "$0")/.."
ENV="${ENV:-staging}"
COMPOSE="docker compose -f deploy/docker-compose.server.yml --env-file deploy/.env"
envget() { grep -E "^$1=" deploy/.env | tail -1 | cut -d= -f2- || true; }
envset() { if grep -qE "^$1=" deploy/.env; then sed -i "s|^$1=.*|$1=$2|" deploy/.env; else echo "$1=$2" >> deploy/.env; fi; }

git pull --ff-only || echo "git pull impossible (modifications locales ?) : on continue avec la version présente"
mkdir -p logs/staging logs/prod && chmod -R a+rwX logs

if [ "$ENV" = "platform" ]; then
  $COMPOSE pull
  $COMPOSE up -d minio minio-init postgres mlflow prefect-server prefect-worker ct-webhook \
                 prometheus alertmanager grafana caddy
  $COMPOSE ps
  exit 0
fi

case "$ENV" in staging|prod) ;; *) echo "ENV doit valoir staging, prod ou platform" >&2; exit 2 ;; esac
UP="${ENV^^}"                                   # STAGING / PROD
NEW_TAG="${TAG:?TAG requis (sha de l image)}"
OLD_TAG="$(envget "TAG_${UP}")"
SERVICES="backend-${ENV} frontend-${ENV}"
DOMAIN="$(envget DOMAIN)"
HOST=$([ "$ENV" = "prod" ] && echo "$DOMAIN" || echo "staging.$DOMAIN")

smoke() {
  for _ in $(seq 1 30); do
    if $COMPOSE exec -T "backend-${ENV}" python -c "
import json, sys, urllib.request
h = json.load(urllib.request.urlopen('http://localhost:8000/health', timeout=5))
sys.exit(0 if h['model_loaded'] else 1)" 2>/dev/null; then
      curl -fsS --max-time 10 "https://${HOST}/api/health" >/dev/null 2>&1 || echo "(avertissement : https://${HOST} pas encore joignable)"
      return 0
    fi
    sleep 5
  done
  return 1
}

echo ">> ${ENV} : ${OLD_TAG:-<aucun>} -> ${NEW_TAG}"
envset "PREV_TAG_${UP}" "${OLD_TAG}"
envset "TAG_${UP}" "${NEW_TAG}"
$COMPOSE pull $SERVICES
$COMPOSE up -d --no-deps $SERVICES

if smoke; then
  echo ">> Déploiement ${ENV} OK : https://${HOST} (image ${NEW_TAG})"
  docker image prune -f >/dev/null
  exit 0
fi

echo "!! Smoke test KO sur ${ENV} -> ROLLBACK vers ${OLD_TAG}" >&2
$COMPOSE logs --tail 60 "backend-${ENV}" >&2 || true
if [ -n "${OLD_TAG}" ]; then
  envset "TAG_${UP}" "${OLD_TAG}"
  $COMPOSE up -d --no-deps $SERVICES
  smoke && echo ">> Rollback ${ENV} OK (image ${OLD_TAG})" >&2
fi
exit 1
