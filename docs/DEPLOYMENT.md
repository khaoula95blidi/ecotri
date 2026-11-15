# Déploiement cloud réel

Architecture de production sur une seule VM Linux. Seul **Caddy** est exposé à Internet (ports 80 et 443), avec un certificat HTTPS Let's Encrypt obtenu automatiquement. Le reste tourne sur le réseau Docker interne :

```
Internet ──HTTPS──> Caddy ─┬─ /          -> frontend (Nginx) ─ /api/* -> backend (FastAPI + ONNX Runtime)
                           └─ /grafana/* -> grafana  <- prometheus (scrape backend:8000/metrics toutes les 5 s)
```

## 1. Créer la VM (une seule personne de l'équipe, environ 15 min)

| Option | Coût | Remarque |
|---|---|---|
| **Azure for Students** (recommandé) | 100 $ de crédit, sans carte bancaire | VM **B2s** (2 vCPU, 4 Go), Ubuntu 24.04 |
| Google Cloud | Crédit d'essai de 300 $ | e2-medium |
| Oracle Cloud Free Tier | Gratuit (ARM Ampere) | Ajouter `platforms: linux/amd64,linux/arm64` au build |

- Ouvrir les ports **22, 80 et 443** dans le groupe de sécurité réseau (NSG).
- Pour le nom de domaine sans achat, utiliser `IP-AVEC-TIRETS.sslip.io` (par exemple `20-61-12-34.sslip.io`) ou un sous-domaine gratuit DuckDNS.
- Le HTTPS est **obligatoire** : sans lui, le navigateur bloque la webcam.

## 2. Préparer la VM

```bash
ssh azureuser@<IP>
curl -fsSL https://raw.githubusercontent.com/<org>/ecotri/main/deploy/setup_vm.sh | bash -s -- <org>/ecotri
nano ~/ecotri/deploy/.env            # DOMAIN, REGISTRY=ghcr.io/<org>, GRAFANA_PASSWORD
cd ~/ecotri && dvc remote modify origin --local auth basic \
  && dvc remote modify origin --local user <dagshub-user> && dvc remote modify origin --local password <token>
# Si les images GHCR sont privées (sinon : rendre les packages publics sur GitHub) :
echo <PAT read:packages> | docker login ghcr.io -u <github-user> --password-stdin
exit   # se reconnecter pour appliquer le groupe docker
```

## 3. Configurer GitHub (Settings du dépôt)

| Type | Nom | Valeur |
|---|---|---|
| Secret | `VM_HOST` | IP publique de la VM |
| Secret | `VM_USER` | `azureuser` |
| Secret | `VM_SSH_KEY` | Clé privée SSH (générer une paire dédiée, mettre la publique dans `~/.ssh/authorized_keys` sur la VM) |
| Variable | `DOMAIN` | `20-61-12-34.sslip.io` |
| Environment | `production` | Optionnel : approbation manuelle avant déploiement |

## 4. Déployer

```bash
git tag v1.0.0 && git push origin v1.0.0
```

Ou manuellement depuis l'onglet **Actions**, workflow « CD - Build, push & deploy », bouton *Run workflow*.

Le pipeline `deploy.yml` enchaîne quatre étapes :
1. Il exécute les tests (réutilise `ci-tests.yml`).
2. Il construit les images backend et frontend et les pousse sur `ghcr.io/<org>/ecotri-*:<sha>` et `:latest`.
3. Il se connecte en SSH à la VM et lance `deploy/deploy.sh`, qui fait `git pull`, `dvc pull` des poids, puis `docker compose pull && up -d`.
4. Il lance un smoke test public sur `https://<DOMAIN>/api/health`, qui doit répondre `model_loaded: true`.

**Rollback :** relancer `TAG=<ancien-sha> bash ~/ecotri/deploy/deploy.sh` sur la VM.

## 5. Vérifier

| URL | Attendu |
|---|---|
| `https://<DOMAIN>` | Application, cadenas HTTPS, webcam autorisée |
| `https://<DOMAIN>/api/health` | `{"status":"ok","model_loaded":true,...}` |
| `https://<DOMAIN>/grafana/` | Dashboard « EcoTri — Monitoring » (lecture anonyme, admin pour éditer) |

Prometheus n'est **pas** exposé publiquement. Pour la soutenance, utiliser un tunnel SSH :
`ssh -L 9090:localhost:9090 azureuser@<IP>`, puis ouvrir http://localhost:9090. Pour que ce tunnel fonctionne, ajouter `ports: ["127.0.0.1:9090:9090"]` au service prometheus dans `deploy/docker-compose.prod.yml`.

## Coût et arrêt

Une VM B2s coûte environ 30 $/mois, ce qui tient dans le crédit étudiant. Arrêtez (« Deallocate ») la VM en dehors des démos pour économiser le crédit. Les volumes et le disque sont conservés.
