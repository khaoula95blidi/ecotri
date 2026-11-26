"""Entraînement + tracking MLflow.

Usage :
    python -m src.models.train                                   # modèle de params.yaml
    python -m src.models.train --model mobilenetv3_large_100 --loss ce --no-mix --run-name baseline
    dvc exp run -S train.model=mobilenetv3_large_100             # même chose via DVC

Variables d'environnement :
    MLFLOW_TRACKING_URI  (défaut : sqlite:///mlflow.db ; serveur MLflow auto-hébergé : http://localhost:5000)
"""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torchvision.transforms import v2

from src.data.dataset import build_dataloaders
from src.models.architecture import build_model, count_params, set_backbone_trainable
from src.models.losses import build_criterion, compute_class_weights
from src.utils.common import MODELS_DIR, REPORTS_DIR, ROOT, load_params, save_json, seed_everything


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=str(ROOT / "params.yaml"))
    ap.add_argument("--model")
    ap.add_argument("--loss", choices=["ce", "weighted_ce", "focal"])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--no-mix", action="store_true", help="désactive MixUp/CutMix")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--max-batches", type=int, default=0, help="debug : limite les batches/époque")
    ap.add_argument("--run-name")
    ap.add_argument("--out-dir", help="dossier de sortie (benchmark : models/benchmark/<arch>)")
    ap.add_argument("--tag", action="append", default=[], help="tag MLflow cle=valeur (répétable)")
    return ap.parse_args()


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device, max_batches=0):
    model.eval()
    losses, preds, targets = [], [], []
    for i, (x, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x)
        losses.append(criterion(logits.float(), y).item())
        preds.append(logits.argmax(1).cpu().numpy())
        targets.append(y.cpu().numpy())
    preds, targets = np.concatenate(preds), np.concatenate(targets)
    return {
        "loss": float(np.mean(losses)),
        "accuracy": float(accuracy_score(targets, preds)),
        "f1_macro": float(f1_score(targets, preds, average="macro")),
    }


def main() -> None:
    args = parse_args()
    params = load_params(args.params)
    dp, tp, mp = params["data"], params["train"], params["mlflow"]
    # surcharges CLI
    tp["model"] = args.model or tp["model"]
    tp["loss"] = args.loss or tp["loss"]
    tp["epochs"] = args.epochs or tp["epochs"]
    tp["batch_size"] = args.batch_size or tp["batch_size"]
    tp["lr"] = args.lr or tp["lr"]
    if args.no_mix:
        tp["mixup_cutmix"] = False
    if args.no_pretrained:
        tp["pretrained"] = False

    seed_everything(tp["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processed = ROOT / dp["processed_dir"]
    loaders, classes = build_dataloaders(processed, dp["img_size"], tp["batch_size"], tp["num_workers"])
    n_cls = len(classes)

    counts = Counter(pd.read_csv(processed / "train.csv")["target"])
    class_weights = compute_class_weights([counts[i] for i in range(n_cls)]).to(device)
    criterion = build_criterion(
        tp["loss"],
        class_weights if tp["use_class_weights"] else None,
        tp["focal_gamma"],
        tp["label_smoothing"],
    ).to(device)

    model = build_model(tp["model"], n_cls, pretrained=tp["pretrained"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tp["lr"], weight_decay=tp["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tp["epochs"])
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    mixer = v2.RandomChoice([v2.MixUp(num_classes=n_cls), v2.CutMix(num_classes=n_cls)])

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment(mp["experiment"])
    run_name = args.run_name or f"{tp['model']}-{tp['loss']}"

    out_dir = ROOT / args.out_dir if args.out_dir else MODELS_DIR
    rep_dir = out_dir if args.out_dir else REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    best_f1, best_epoch, bad_epochs, history = -1.0, -1, 0, []

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({f"data.{k}": v for k, v in dp.items()})
        mlflow.log_params({f"train.{k}": v for k, v in tp.items()})
        mlflow.log_params({"n_classes": n_cls, "n_params": count_params(model), "device": device.type})
        mlflow.set_tags({"stage": "training", "architecture": tp["model"],
                         **dict(t.split("=", 1) for t in args.tag if "=" in t)})
        mlflow.log_artifact(str(processed / "stats.json"), "data")

        for epoch in range(tp["epochs"]):
            set_backbone_trainable(model, epoch >= tp["freeze_epochs"])
            model.train()
            t0, run_loss, n = time.time(), 0.0, 0
            for i, (x, y) in enumerate(loaders["train"]):
                if args.max_batches and i >= args.max_batches:
                    break
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                if tp["mixup_cutmix"] and np.random.rand() < tp["mix_prob"]:
                    x, y = mixer(x, y)  # y devient soft (B, n_cls)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    logits = model(x)
                loss = criterion(logits.float(), y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                run_loss += loss.item() * x.size(0)
                n += x.size(0)
            scheduler.step()

            val = evaluate_loader(model, loaders["val"], criterion, device, args.max_batches)
            row = {
                "train_loss": run_loss / max(n, 1),
                "val_loss": val["loss"],
                "val_accuracy": val["accuracy"],
                "val_f1_macro": val["f1_macro"],
                "lr": scheduler.get_last_lr()[0],
                "epoch_time_s": time.time() - t0,
            }
            history.append({"epoch": epoch, **row})
            mlflow.log_metrics(row, step=epoch)
            print(
                f"[{epoch + 1:02d}/{tp['epochs']}] train_loss={row['train_loss']:.4f} "
                f"val_loss={val['loss']:.4f} val_acc={val['accuracy']:.4f} val_f1={val['f1_macro']:.4f}"
            )

            if val["f1_macro"] > best_f1:
                best_f1, best_epoch, bad_epochs = val["f1_macro"], epoch, 0
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "model_name": tp["model"],
                        "classes": classes,
                        "img_size": dp["img_size"],
                        "val_f1_macro": best_f1,
                        "epoch": epoch,
                        "mlflow_run_id": run.info.run_id,
                    },
                    out_dir / "best.pt",
                )
            else:
                bad_epochs += 1
                if bad_epochs >= tp["patience"]:
                    print(f"Early stopping (meilleure époque : {best_epoch + 1})")
                    break

        mlflow.log_metrics({"best_val_f1_macro": best_f1, "best_epoch": best_epoch})
        pd.DataFrame(history).to_csv(rep_dir / "train_history.csv", index=False)
        save_json(
            {"best_val_f1_macro": best_f1, "best_epoch": best_epoch, "mlflow_run_id": run.info.run_id},
            rep_dir / "train_metrics.json",
        )
        mlflow.log_artifact(str(rep_dir / "train_history.csv"))
        mlflow.log_artifact(str(out_dir / "best.pt"), "checkpoint")
        print(f"Run MLflow : {run.info.run_id} | best val F1 = {best_f1:.4f}")


if __name__ == "__main__":
    main()
