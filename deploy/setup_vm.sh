#!/usr/bin/env bash
# Préparation d'une VM Ubuntu 22.04/24.04 (Azure for Students, GCP, OVH...) — à lancer UNE fois.
#   curl -fsSL https://raw.githubusercontent.com/<user>/ecotri/main/deploy/setup_vm.sh | bash -s -- <user>/ecotri
set -euo pipefail
REPO="${1:?usage: setup_vm.sh <github-user>/ecotri}"

# 1) Docker Engine + plugin compose
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
fi

# 2) DVC (récupération des poids depuis le remote DagsHub)
sudo apt-get update -y && sudo apt-get install -y python3-pip git
pip3 install --user --break-system-packages "dvc>=3.50" || pip3 install --user "dvc>=3.50"
grep -q '.local/bin' ~/.bashrc || echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc

# 3) Code
[ -d ~/ecotri ] || git clone "https://github.com/${REPO}.git" ~/ecotri
cd ~/ecotri
[ -f deploy/.env ] || cp deploy/.env.example deploy/.env

cat <<MSG

VM prête. Étapes restantes (une seule fois) :
  1. nano ~/ecotri/deploy/.env                       # DOMAIN, REGISTRY, GRAFANA_PASSWORD
  2. cd ~/ecotri && dvc remote modify origin --local auth basic \\
       && dvc remote modify origin --local user <dagshub-user> \\
       && dvc remote modify origin --local password <dagshub-token>
  3. echo <PAT_read:packages> | docker login ghcr.io -u <github-user> --password-stdin   # si images privées
  4. Ouvrir les ports 80 et 443 dans le pare-feu / NSG du fournisseur cloud
  5. Se déconnecter / reconnecter (groupe docker), puis : bash deploy/deploy.sh
MSG
