"""Evaluate the trained model on the held-out test split (images never seen in training).

    python src/evaluate.py
    python src/evaluate.py --ood-dir path/to/non_plant_images   # also test unknown-image rejection

Writes to reports/: metrics.json, evaluation_report.md, classification_report.csv,
per_plant_accuracy.csv, confusion_matrix.png/.csv, ood_results.json (if --ood-dir).
Every number comes from running the model; nothing is hard-coded.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             precision_recall_fscore_support, roc_auc_score)
from torch.utils.data import DataLoader, Dataset  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.model import collect_outputs, energy_score, feature_distance, load_checkpoint  # noqa: E402
from src.preprocess import LeafDataset, build_transforms  # noqa: E402
from src.utils import get_device, parse_class_name, save_json  # noqa: E402


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


def plot_confusion(cm: np.ndarray, names: list[str], path: Path):
    norm = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    n = len(names)
    size = max(8, n * 0.38)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(n), names, rotation=90, fontsize=8)
    ax.set_yticks(range(n), names, fontsize=8)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Confusion matrix (row-normalised, test set)")
    if n <= 40:
        for i in range(n):
            for j in range(n):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                            color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


class FolderDataset(Dataset):
    def __init__(self, folder: Path):
        self.paths = [p for p in sorted(folder.rglob("*")) if p.suffix.lower() in config.IMAGE_EXTENSIONS]
        self.tf = build_transforms(train=False)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            return self.tf(img.convert("RGB")), -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=config.CHECKPOINT_PATH)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--ood-dir", type=Path, help="folder of images that are NOT supported leaves")
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    args = ap.parse_args()

    device = get_device()
    model, ckpt = load_checkpoint(args.checkpoint, device)
    names = ckpt["class_names"]
    labels = [parse_class_name(c) for c in names]
    short = [f"{l.plant}: {l.disease}" for l in labels]
    T = ckpt.get("temperature", 1.0)

    ds = LeafDataset(config.SPLITS_DIR / f"{args.split}.csv", train=False)
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers)
    print(f"Evaluating on {len(ds):,} {args.split} images ({len(names)} classes) on {device}...")
    logits, feats, y = collect_outputs(model, loader, device)
    y = y.numpy()
    raw_probs = torch.softmax(logits, 1).numpy()
    probs = torch.softmax(logits / T, 1).numpy()
    pred = probs.argmax(1)
    conf = probs.max(1)

    out = config.REPORTS_DIR
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- overall
    p_mac, r_mac, f_mac, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
    top3 = float(np.mean([t in np.argsort(-p)[:3] for t, p in zip(y, probs)]))
    plant_of = np.array([l.plant for l in labels])
    healthy_of = np.array([l.is_healthy for l in labels])

    # selective prediction: what the app actually shows as a confident answer
    accepted = conf >= config.CONFIDENCE_THRESHOLD
    if "class_means" in ckpt:
        dist = feature_distance(feats, ckpt["class_means"]).numpy()
        energy = energy_score(logits, T).numpy()
        accepted &= (dist <= ckpt["feature_threshold"]) & (energy <= ckpt["energy_threshold"])

    metrics = {
        "split": args.split,
        "num_images": int(len(y)),
        "num_classes": len(names),
        "num_plants": len(set(plant_of)),
        "accuracy": float(accuracy_score(y, pred)),
        "top3_accuracy": top3,
        "macro_precision": float(p_mac), "macro_recall": float(r_mac), "macro_f1": float(f_mac),
        "weighted_precision": float(p_w), "weighted_recall": float(r_w), "weighted_f1": float(f_w),
        "plant_identification_accuracy": float(np.mean(plant_of[pred] == plant_of[y])),
        "healthy_vs_diseased_accuracy": float(np.mean(healthy_of[pred] == healthy_of[y])),
        "ece_before_calibration": expected_calibration_error(raw_probs, y),
        "ece_after_calibration": expected_calibration_error(probs, y),
        "temperature": float(T),
        "confidence_threshold": config.CONFIDENCE_THRESHOLD,
        "coverage_confident": float(accepted.mean()),
        "accuracy_on_confident": float(np.mean(pred[accepted] == y[accepted])) if accepted.any() else None,
    }

    # ---------------- per class / per plant
    report = classification_report(y, pred, labels=range(len(names)), target_names=short,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(out / "classification_report.csv")
    report_txt = classification_report(y, pred, labels=range(len(names)), target_names=short, digits=4, zero_division=0)
    (out / "classification_report.txt").write_text(report_txt)

    rows = []
    for plant in sorted(set(plant_of)):
        m = plant_of[y] == plant
        rows.append({"plant": plant, "test_images": int(m.sum()),
                     "classes": int((plant_of == plant).sum()),
                     "disease_accuracy": float(np.mean(pred[m] == y[m])),
                     "plant_id_accuracy": float(np.mean(plant_of[pred[m]] == plant))})
    per_plant = pd.DataFrame(rows)
    per_plant.to_csv(out / "per_plant_accuracy.csv", index=False)

    cm = confusion_matrix(y, pred, labels=range(len(names)))
    pd.DataFrame(cm, index=short, columns=short).to_csv(out / "confusion_matrix.csv")
    plot_confusion(cm, short, out / "confusion_matrix.png")

    # most frequent confusions
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = sorted(((off[i, j], short[i], short[j]) for i, j in zip(*np.nonzero(off))), reverse=True)[:10]
    metrics["top_confusions"] = [{"true": t, "predicted": p, "count": int(c)} for c, t, p in pairs]

    # ---------------- unknown-image detection
    if args.ood_dir and "class_means" in ckpt:
        ood_ds = FolderDataset(args.ood_dir)
        ood_logits, ood_feats, _ = collect_outputs(model, DataLoader(ood_ds, batch_size=args.batch_size), device)
        o_dist = feature_distance(ood_feats, ckpt["class_means"]).numpy()
        o_energy = energy_score(ood_logits, T).numpy()
        o_conf = torch.softmax(ood_logits / T, 1).max(1).values.numpy()
        rejected_unknown = (o_dist > ckpt["feature_threshold"]) | (o_energy > ckpt["energy_threshold"])
        rejected_any = rejected_unknown | (o_conf < config.CONFIDENCE_THRESHOLD)
        y_ood = np.r_[np.zeros(len(dist)), np.ones(len(o_dist))]
        ood = {
            "ood_images": len(ood_ds),
            "flagged_as_unknown": float(rejected_unknown.mean()),
            "not_given_confident_answer": float(rejected_any.mean()),
            "auroc_feature_distance": float(roc_auc_score(y_ood, np.r_[dist, o_dist])),
            "auroc_energy": float(roc_auc_score(y_ood, np.r_[energy, o_energy])),
            "auroc_max_softmax": float(roc_auc_score(y_ood, -np.r_[conf, o_conf])),
        }
        metrics["ood"] = ood
        save_json(ood, out / "ood_results.json")

    save_json(metrics, out / "metrics.json")

    # ---------------- markdown summary
    pct = lambda v: f"{v*100:.2f}%"  # noqa: E731
    md = [f"# Evaluation report ({args.split} split)", "",
          f"Model: `{ckpt['model_name']}`, {len(names)} classes, {metrics['num_plants']} plants, "
          f"{len(y):,} unseen images.", "",
          "| Metric | Value |", "|---|---|"]
    for k in ["accuracy", "top3_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
              "plant_identification_accuracy", "healthy_vs_diseased_accuracy", "coverage_confident",
              "accuracy_on_confident"]:
        if metrics[k] is not None:
            md.append(f"| {k.replace('_', ' ').capitalize()} | {pct(metrics[k])} |")
    md += [f"| ECE before / after calibration | {metrics['ece_before_calibration']:.4f} / "
           f"{metrics['ece_after_calibration']:.4f} |", "",
           "## Accuracy per plant", "", "| Plant | Test images | Classes | Disease accuracy | Plant ID accuracy |",
           "|---|---|---|---|---|"]
    md += [f"| {r.plant} | {r.test_images} | {r.classes} | {pct(r.disease_accuracy)} | {pct(r.plant_id_accuracy)} |"
           for r in per_plant.itertuples()]
    md += ["", "## Most frequent confusions", "", "| True | Predicted | Count |", "|---|---|---|"]
    md += [f"| {c['true']} | {c['predicted']} | {c['count']} |" for c in metrics["top_confusions"]] or ["| none | | |"]
    if "ood" in metrics:
        o = metrics["ood"]
        md += ["", "## Unknown-image detection", "",
               f"- {o['ood_images']} non-leaf images tested",
               f"- Flagged as unknown: {pct(o['flagged_as_unknown'])}",
               f"- Not given a confident answer (unknown or low confidence): {pct(o['not_given_confident_answer'])}",
               f"- AUROC: feature distance {o['auroc_feature_distance']:.3f}, energy {o['auroc_energy']:.3f}, "
               f"max-softmax {o['auroc_max_softmax']:.3f}"]
    md += ["", "Figures: `confusion_matrix.png`, `training_curves.png`. Full per-class table: `classification_report.txt`."]
    (out / "evaluation_report.md").write_text("\n".join(md))

    print("\n" + report_txt)
    print(per_plant.to_string(index=False))
    print(f"\nAccuracy {pct(metrics['accuracy'])} | macro-F1 {pct(metrics['macro_f1'])} | "
          f"confident coverage {pct(metrics['coverage_confident'])}")
    print(f"Reports written to {out}/")


if __name__ == "__main__":
    main()
