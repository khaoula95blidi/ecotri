#!/usr/bin/env bash
# Télécharge les deux jeux de données puis les versionne avec DVC (à faire UNE fois, par une personne).
#   Prérequis : pip install kaggle  +  ~/.kaggle/kaggle.json (Kaggle > Settings > API > Create New Token)
#   bash scripts/download_data.sh && dvc push
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw /tmp/ecotri-dl

# 1) Classification : Garbage Classification (12 classes, ~15 500 images)
if [ ! -d data/raw/garbage_classification ]; then
  kaggle datasets download -d mostafaabla/garbage-classification -p /tmp/ecotri-dl
  unzip -q /tmp/ecotri-dl/garbage-classification.zip -d /tmp/ecotri-dl/gc
  src=$(dirname "$(find /tmp/ecotri-dl/gc -type d -name battery | head -1)")
  mv "$src" data/raw/garbage_classification
fi

# 2) Détection : TACO (Trash Annotations in Context, annotations COCO + ~1 500 photos)
if [ ! -d data/raw/taco ]; then
  kaggle datasets download -d kneroma/tacotrashdataset -p /tmp/ecotri-dl
  unzip -q /tmp/ecotri-dl/tacotrashdataset.zip -d /tmp/ecotri-dl/taco
  src=$(dirname "$(find /tmp/ecotri-dl/taco -name annotations.json | head -1)")
  mv "$src" data/raw/taco
fi

dvc add data/raw/garbage_classification data/raw/taco
git add data/raw/garbage_classification.dvc data/raw/taco.dvc data/raw/.gitignore
echo "OK. Étapes suivantes : git commit -m 'data: datasets v1' && dvc push"
