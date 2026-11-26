#!/usr/bin/env bash
# Préparation d'un serveur Ubuntu 22.04/24.04 (VM Azure for Students, GCP, OVH... ou PC local) — UNE fois.
#   curl -fsSL https://raw.githubusercontent.com/<user>/ecotri/main/deploy/setup_vm.sh | bash -s -- <user>/ecotri
set -euo pipefail
REPO="${1:?usage: setup_vm.sh <github-user>/ecotri}"

# 1) Docker Engine + plugin compose
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
fi
sudo apt-get update -y && sudo apt-get install -y git curl

# 2) Code (fichiers de configuration, monitoring, et code monté dans le worker Prefect)
[ -d ~/ecotri ] || git clone "https://github.com/${REPO}.git" ~/ecotri
cd ~/ecotri
[ -f deploy/.env ] || cp deploy/.env.example deploy/.env
mkdir -p logs/staging logs/prod

cat <<MSG

Serveur prêt. Étapes restantes (une seule fois) :
  1. nano ~/ecotri/deploy/.env        # DOMAIN, REGISTRY, secrets, BASIC_AUTH_HASH
  2. echo <PAT read:packages> | docker login ghcr.io -u <github-user> --password-stdin   # si images privées
  3. Ouvrir les ports 80 et 443 (pare-feu / NSG du fournisseur cloud)
  4. Se déconnecter / reconnecter (groupe docker), puis :
       ENV=platform bash deploy/deploy.sh              # MinIO, MLflow, Prefect, monitoring, Caddy
       ENV=staging TAG=latest bash deploy/deploy.sh
       ENV=prod    TAG=latest bash deploy/deploy.sh
  5. Pousser les données vers MinIO depuis votre poste (voir docs/DEPLOYMENT.md §4).
MSG
