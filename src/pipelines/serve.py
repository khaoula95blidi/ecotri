"""Enregistre et sert les déploiements Prefect planifiés (process long, service `prefect-worker`).

Déploiements créés (visibles dans l'UI Prefect, http://localhost:4200) :
    continuous-training/daily-new-data  tous les jours à 02:00 — ingestion de data/incoming,
                                        réentraînement seulement si de nouvelles images sont acceptées
    ingestion/manual                    sans planification — ingestion + versioning DVC seuls
    drift-monitoring/hourly             toutes les heures — dérive en ligne + Evidently, CT si dérive
    continuous-training/weekly          dimanche 03:00 — réentraînement planifié
    continuous-training/ct-on-demand    sans planification — déclenché par le webhook Alertmanager,
                                        le flow de monitoring, GitHub Actions (ct.yml) ou l'UI
    training/manual                     sans planification — `dvc repro` + gate + promotion
"""

from __future__ import annotations

from prefect import serve

from src.pipelines.flows import continuous_training_flow, ingestion_flow, monitoring_flow, status_flow, training_flow


def main() -> None:
    serve(
        continuous_training_flow.to_deployment(
            name="daily-new-data", cron="0 2 * * *", parameters={"reason": "new-data"}, tags=["ct", "data"]
        ),
        ingestion_flow.to_deployment(name="manual", tags=["data"]),
        monitoring_flow.to_deployment(name="hourly", interval=3600, tags=["monitoring"]),
        continuous_training_flow.to_deployment(
            name="weekly", cron="0 3 * * 0", parameters={"reason": "schedule"}, tags=["ct"]
        ),
        continuous_training_flow.to_deployment(name="ct-on-demand", parameters={"reason": "manual"}, tags=["ct"]),
        training_flow.to_deployment(name="manual", tags=["training"]),
        status_flow.to_deployment(name="status", tags=["registry"]),
    )


if __name__ == "__main__":
    main()
