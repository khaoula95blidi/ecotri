#!/usr/bin/env bash
# Déploiement / mise à jour sur la VM (appelé par GitHub Actions via SSH, ou à la main).
#   TAG=<sha> bash deploy/deploy.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

git pull --ff-only
dvc pull models/model_int8.onnx models/model.onnx models/best.pt   # poids versionnés (DVC)
COMPOSE="docker compose -f deploy/docker-compose.prod.yml --env-file deploy/.env"
[ -n "${TAG:-}" ] && sed -i "s/^TAG=.*/TAG=${TAG}/" deploy/.env
$COMPOSE pull
$COMPOSE up -d --remove-orphans
docker image prune -f >/dev/null

# Vérification post-déploiement (smoke test)
DOMAIN=$(grep '^DOMAIN=' deploy/.env | cut -d= -f2 | cut -d' ' -f1)
for i in $(seq 1 30); do
  if curl -fsS "https://${DOMAIN}/api/health" | grep -q '"model_loaded":true'; then
    echo "Déploiement OK : https://${DOMAIN}"; exit 0
  fi
  sleep 5
done
echo "ÉCHEC : /api/health ne répond pas" >&2
$COMPOSE ps; $COMPOSE logs --tail 50 backend >&2
exit 1
