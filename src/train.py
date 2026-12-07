"""Two-stage transfer-learning training.

Stage 1: backbone frozen, only the new head learns (fast, stable).
Stage 2: whole network fine-tuned with a lower learning rate.
The best epoch (validation macro-F1) is saved, then confidence calibration and
out-of-distribution thresholds are fitted on the validation set and stored in
the same checkpoint.

    python src/train.py                       # settings from config.py
    python src/train.py --model mobilenet_v3_large --epochs-finetune 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.model import (PlantNet, collect_outputs, fit_ood_stats, fit_temperature,  # noqa: E402
                       load_checkpoint, save_checkpoint)
from src.preprocess import LeafDataset, make_loaders  # noqa: E402
from src.utils import get_device, parse_class_name, set_seed, DiseaseDatabase  # noqa: E402


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None, max_batches=None):
    training = optimizer is not None
    model.train(training)
    total_loss, preds, targets = 0.0, [], []
    use_amp = device.type == "cuda"
    for b, (x, y) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_loss += loss.item() * len(y)
        preds += logits.argmax(1).tolist()
        targets += y.tolist()
    n = max(len(targets), 1)
    acc = sum(p == t for p, t in zip(preds, targets)) / n
    f1 = f1_score(targets, preds, average="macro", zero_division=0) if targets else 0.0
    return total_loss / n, acc, f1


def plot_history(hist: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric in zip(axes, ["loss", "acc", "f1"]):
        ax.plot(hist["epoch"], hist[f"train_{metric}"], label="train")
        ax.plot(hist["epoch"], hist[f"val_{metric}"], label="validation")
        ax.set_title({"loss": "Loss", "acc": "Accuracy", "f1": "Macro F1"}[metric])
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.MODEL_NAME)
    ap.add_argument("--epochs-head", type=int, default=config.EPOCHS_HEAD)
    ap.add_argument("--epochs-finetune", type=int, default=config.EPOCHS_FINETUNE)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    ap.add_argument("--no-pretrained", action="store_true", help="random init (testing only)")
    ap.add_argument("--max-batches", type=int, default=None, help="limit batches per epoch (smoke test)")
    args = ap.parse_args()

    set_seed()
    device = get_device()
    print(f"Device: {device}")

    class_names = json.loads((config.SPLITS_DIR / "classes.json").read_text())
    num_classes = len(class_names)
    labels = [parse_class_name(c) for c in class_names]
    print(f"{num_classes} classes across {len({l.plant for l in labels})} plants (detected from dataset)")
    missing = DiseaseDatabase().coverage(labels)
    if missing:
        print(f"Note: no disease-info entry yet for {missing}")

    train_loader, val_loader, _ = make_loaders(batch_size=args.batch_size, num_workers=args.workers)

    model = PlantNet(args.model, num_classes, pretrained=not args.no_pretrained).to(device)

    class_weights = None
    if config.BALANCE_STRATEGY == "class_weights":
        counts = Counter(train_loader.dataset.df["label_idx"])
        w = torch.tensor([len(train_loader.dataset) / (num_classes * counts.get(i, 1)) for i in range(num_classes)])
        class_weights = w.float().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=config.LABEL_SMOOTHING)
    eval_criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    history, best_f1, patience, epoch = [], -1.0, 0, 0

    stages = [("head", args.epochs_head, config.LR_HEAD, True),
              ("finetune", args.epochs_finetune, config.LR_FINETUNE, False)]
    for stage, n_epochs, lr, frozen in stages:
        if n_epochs <= 0:
            continue
        model.freeze_backbone(frozen)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=config.WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
        patience = 0
        print(f"\n=== Stage: {stage} ({'backbone frozen' if frozen else 'all layers'}) lr={lr} ===")
        for _ in range(n_epochs):
            epoch += 1
            t0 = time.time()
            tr = run_epoch(model, train_loader, device, criterion, optimizer, scaler, args.max_batches)
            va = run_epoch(model, val_loader, device, eval_criterion, max_batches=args.max_batches)
            scheduler.step()
            history.append({"epoch": epoch, "stage": stage,
                            "train_loss": tr[0], "train_acc": tr[1], "train_f1": tr[2],
                            "val_loss": va[0], "val_acc": va[1], "val_f1": va[2]})
            flag = ""
            if va[2] > best_f1:
                best_f1, patience, flag = va[2], 0, "  <- best, saved"
                save_checkpoint(model, class_names, config.CHECKPOINT_PATH, best_epoch=epoch, val_f1=va[2], val_acc=va[1])
            else:
                patience += 1
            print(f"epoch {epoch:02d} | train loss {tr[0]:.4f} acc {tr[1]:.4f} | "
                  f"val loss {va[0]:.4f} acc {va[1]:.4f} f1 {va[2]:.4f} | {time.time()-t0:.0f}s{flag}")
            if stage == "finetune" and patience >= config.EARLY_STOPPING_PATIENCE:
                print("Early stopping: validation F1 stopped improving")
                break

    hist = pd.DataFrame(history)
    hist.to_csv(config.REPORTS_DIR / "training_history.csv", index=False)
    plot_history(hist, config.REPORTS_DIR / "training_curves.png")

    # ---------------- calibration + OOD statistics on the best model
    print("\nFitting confidence calibration and unknown-image thresholds...")
    model, ckpt = load_checkpoint(config.CHECKPOINT_PATH, device)
    val_logits, val_feats, val_y = collect_outputs(model, val_loader, device, args.max_batches)
    temperature = fit_temperature(val_logits, val_y)
    train_eval = DataLoader(LeafDataset(config.SPLITS_DIR / "train.csv", train=False),
                            batch_size=args.batch_size, num_workers=args.workers)
    tr_logits, tr_feats, tr_y = collect_outputs(model, train_eval, device, args.max_batches)
    ood = fit_ood_stats(tr_feats, tr_y, val_logits, val_feats, num_classes, temperature)
    ckpt.pop("state_dict")
    save_checkpoint(model, class_names, config.CHECKPOINT_PATH,
                    **{k: v for k, v in ckpt.items() if k not in ("model_name", "class_names", "image_size")},
                    temperature=temperature, **ood)
    print(f"temperature={temperature:.3f}  feature_threshold={ood['feature_threshold']:.4f}  "
          f"energy_threshold={ood['energy_threshold']:.3f}")
    print(f"Best validation macro-F1: {best_f1:.4f}. Model saved to {config.CHECKPOINT_PATH}")
    print("Next: python src/evaluate.py")


if __name__ == "__main__":
    main()
