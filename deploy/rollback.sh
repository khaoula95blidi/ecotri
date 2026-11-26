#!/usr/bin/env bash
# Rollback manuel, sur le serveur.
#   ENV=prod bash deploy/rollback.sh app                 # revient à l'image précédente (PREV_TAG_PROD)
#   ENV=prod bash deploy/rollback.sh model classifier    # alias "production" -> version précédente du registre
#   ENV=prod bash deploy/rollback.sh model detector
# Le rollback de modèle ne redéploie rien : l'alias MLflow change puis l'API recharge son modèle.
set -euo pipefail
cd "$(dirname "$0")/.."
ENV="${ENV:-prod}"
KIND="${1:?usage: rollback.sh app|model [classifier|detector]}"
COMPOSE="docker compose -f deploy/docker-compose.server.yml --env-file deploy/.env"
envget() { grep -E "^$1=" deploy/.env | tail -1 | cut -d= -f2- || true; }

if [ "$KIND" = "app" ]; then
  UP="${ENV^^}"
  PREV="$(envget "PREV_TAG_${UP}")"
  [ -n "$PREV" ] || { echo "Aucun tag précédent pour ${ENV}" >&2; exit 1; }
  TAG="$PREV" ENV="$ENV" bash deploy/deploy.sh
  exit $?
fi

MODEL="${2:-classifier}"
ALIAS=$([ "$ENV" = "prod" ] && echo production || echo staging)
$COMPOSE exec -T prefect-worker python -m src.models.registry rollback --model "$MODEL" --alias "$ALIAS"
TOKEN="$(envget ADMIN_TOKEN)"
$COMPOSE exec -T "backend-${ENV}" python -c "
import urllib.request
req = urllib.request.Request('http://localhost:8000/admin/reload', method='POST', headers={'X-Admin-Token': '${TOKEN}'})
print(urllib.request.urlopen(req, timeout=120).read().decode())"
echo ">> Rollback du modèle ${MODEL} (${ENV}) terminé"
