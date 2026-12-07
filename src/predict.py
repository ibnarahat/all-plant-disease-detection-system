"""Prediction pipeline: quality check -> classify -> confidence + unknown-image check
-> disease information -> Grad-CAM.

    python src/predict.py path/to/leaf.jpg
    python src/predict.py leaf.jpg --save-cam reports/cam.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.gradcam import GradCAM, render_heatmaps  # noqa: E402
from src.model import energy_score, feature_distance, load_checkpoint  # noqa: E402
from src.preprocess import build_transforms  # noqa: E402
from src.i18n import fmt_pct, localize_digits, t  # noqa: E402
from src.utils import DiseaseDatabase, get_device, parse_class_name  # noqa: E402


def check_quality(img: Image.Image, lang: str = "en") -> str | None:
    """Return a problem description (in `lang`), or None if the photo is usable."""
    if min(img.size) < config.MIN_IMAGE_SIDE:
        return localize_digits(t("q_small", lang, w=img.size[0], h=img.size[1]), lang)
    gray = np.asarray(img.convert("L"))
    scale = 512 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale)
    brightness = gray.mean()
    if brightness < 25:
        return t("q_dark", lang)
    if brightness > 235:
        return t("q_bright", lang)
    if cv2.Laplacian(gray, cv2.CV_64F).var() < config.BLUR_THRESHOLD:
        return t("q_blurry", lang)
    return None


class Predictor:
    def __init__(self, checkpoint: Path | None = None, device: torch.device | None = None,
                 lang: str | None = None):
        self.lang = lang or config.LANGUAGE
        checkpoint = Path(checkpoint or config.CHECKPOINT_PATH)
        if not Path(checkpoint).exists():
            raise FileNotFoundError(t("no_model_file", self.lang, path=checkpoint))
        self.device = device or get_device()
        self.model, ckpt = load_checkpoint(checkpoint, self.device)
        self.class_names = ckpt["class_names"]
        self.labels = [parse_class_name(c) for c in self.class_names]
        self.temperature = ckpt.get("temperature", 1.0)
        self.class_means = ckpt.get("class_means")
        self.feature_threshold = ckpt.get("feature_threshold")
        self.energy_threshold = ckpt.get("energy_threshold")
        self.tf = build_transforms(train=False)
        size = ckpt.get("image_size", config.IMAGE_SIZE)
        self.crop = transforms.Compose([transforms.Resize(int(size * 1.14)), transforms.CenterCrop(size)])
        self.db = DiseaseDatabase()
        self.cam = GradCAM(self.model, self.model.gradcam_layer)

    @property
    def plants(self) -> list[str]:
        return sorted({self.db.plant_name(l.plant, self.lang) for l in self.labels})

    def predict(self, image: Image.Image | str | Path, with_cam: bool = True) -> dict:
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = ImageOps.exif_transpose(image).convert("RGB")

        lang = self.lang
        problem = check_quality(image, lang)
        if problem:
            return {"status": "bad_quality", "message": f"{problem} {t('msg_uncertain', lang)}"}

        x = self.tf(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits, feats = self.model(x, return_features=True)
        logits = logits.float().cpu()
        feats = torch.nn.functional.normalize(feats.float(), dim=1).cpu()
        probs = torch.softmax(logits / self.temperature, dim=1)[0]

        # ---- unknown / out-of-distribution check
        diag = {}
        is_unknown = False
        if self.class_means is not None:
            dist = float(feature_distance(feats, self.class_means)[0])
            energy = float(energy_score(logits, self.temperature)[0])
            diag = {"feature_distance": round(dist, 4), "feature_threshold": round(self.feature_threshold, 4),
                    "energy": round(energy, 3), "energy_threshold": round(self.energy_threshold, 3)}
            is_unknown = dist > self.feature_threshold or energy > self.energy_threshold

        top = torch.topk(probs, k=min(config.TOP_K, len(probs)))
        top_k = [{"plant": self.db.plant_name(self.labels[i].plant, lang),
                  "condition": self.db.condition_name(self.labels[i], lang), "confidence": float(p)}
                 for p, i in zip(top.values.tolist(), top.indices.tolist())]

        if is_unknown:
            return {"status": "unknown", "message": t("msg_unknown", lang), "top_k": top_k, "diagnostics": diag}

        idx = int(top.indices[0])
        label = self.labels[idx]
        confidence = float(top.values[0])
        plant_conf = float(sum(p for p, l in zip(probs.tolist(), self.labels) if l.plant == label.plant))

        info = self.db.lookup(label, lang)
        confident = confidence >= config.CONFIDENCE_THRESHOLD
        result = {
            "status": "ok" if confident else "uncertain",
            "message": None if confident else t("msg_uncertain", lang),
            "plant": info["plant"],
            "condition": info["disease"],
            "plant_en": label.plant,
            "condition_en": "Healthy" if label.is_healthy else label.disease,
            "is_healthy": label.is_healthy,
            "health": t("healthy" if label.is_healthy else "diseased", lang),
            "confidence": confidence,
            "confidence_text": fmt_pct(confidence, lang),
            "plant_confidence": plant_conf,
            "top_k": top_k,
            "info": info,
            "diagnostics": diag,
            "disclaimer": t("disclaimer", lang),
            "lang": lang,
        }
        if with_cam:
            cam = self.cam(x, idx)
            result["gradcam"] = render_heatmaps(self.crop(image), cam)
        return result


def format_result(r: dict) -> str:
    if r["status"] in ("bad_quality", "unknown"):
        return r["message"]
    lang = r.get("lang", "en")
    lines = []
    if r["status"] == "uncertain":
        lines += [r["message"], "", t("cli_likely", lang)]
    lines += [f"{t('cli_plant', lang)}: {r['plant']}", f"{t('cli_condition', lang)}: {r['condition']}",
              f"{t('cli_status', lang)}: {r['health']}",
              f"{t('cli_confidence', lang)}: {r['confidence_text']}"]
    if r["status"] == "ok":
        for key in ("symptoms", "causes", "treatment", "prevention"):
            lines += ["", f"{t('cli_' + key, lang)}:", r["info"][key]]
    lines += ["", f"{t('cli_note', lang)}: {r['disclaimer']}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--checkpoint", type=Path, default=config.CHECKPOINT_PATH)
    ap.add_argument("--save-cam", type=Path, help="save original | heatmap | overlay strip")
    ap.add_argument("--lang", choices=["bn", "en"], default=config.LANGUAGE, help="bn = Bangla, en = English")
    args = ap.parse_args()

    predictor = Predictor(args.checkpoint, lang=args.lang)
    r = predictor.predict(args.image, with_cam=bool(args.save_cam))
    print(format_result(r))
    if args.save_cam and "gradcam" in r:
        args.save_cam.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.hstack(r["gradcam"])).save(args.save_cam)
        print(f"{t('cam_saved', args.lang)} {args.save_cam}")


if __name__ == "__main__":
    main()
