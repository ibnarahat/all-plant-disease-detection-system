"""Automated tests. Run with:  pytest -q
The end-to-end test builds a tiny synthetic dataset in a temp folder, so it
checks the code paths, not model quality (that is what evaluate.py is for)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.utils import DiseaseDatabase, parse_class_name  # noqa: E402

PLANTVILLAGE = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy", "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy", "Potato___Early_blight",
    "Potato___Late_blight", "Potato___healthy", "Raspberry___healthy", "Soybean___healthy",
    "Squash___Powdery_mildew", "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy",
]


def test_parse_class_name():
    l = parse_class_name("Corn_(maize)___Common_rust_")
    assert (l.plant, l.disease, l.is_healthy) == ("Corn", "Common rust", False)
    assert parse_class_name("Tomato___healthy").is_healthy
    assert parse_class_name("Rice/Brown_spot").plant == "Rice"


def test_database_covers_all_plantvillage_classes():
    db = DiseaseDatabase()
    assert db.coverage([parse_class_name(c) for c in PLANTVILLAGE]) == []
    info = db.lookup(parse_class_name("Potato___Late_blight"))
    assert all(info[k] for k in ("symptoms", "causes", "treatment", "prevention"))


def test_bangla_database_and_interface():
    from src.i18n import STRINGS, fmt_pct
    db = DiseaseDatabase()
    labels = [parse_class_name(c) for c in PLANTVILLAGE]
    assert db.coverage(labels, lang="bn") == []
    info = db.lookup(parse_class_name("Potato___Late_blight"), lang="bn")
    assert info["plant"] == "আলু" and "নাবি ধসা" in info["disease"]
    assert all(db.plant_name(l.plant, "bn") != l.plant for l in labels), "plant without Bangla name"
    healthy = db.lookup(parse_class_name("Tomato___healthy"), lang="bn")
    assert healthy["disease"] == "সুস্থ" and "টমেটো" in healthy["symptoms"]
    assert set(STRINGS["bn"]) == set(STRINGS["en"])
    assert fmt_pct(0.964, "bn") == "৯৬.৪%"


def test_database_json_is_valid():
    data = json.loads(config.DISEASE_INFO_PATH.read_text(encoding="utf-8"))
    for e in data["diseases"]:
        for k in ("plant", "disease", "symptoms", "causes", "treatment", "prevention"):
            assert e.get(k), f"{e.get('plant')} {e.get('disease')} missing {k}"
            if k != "plant":
                assert e["bn"].get(k), f"{e['plant']} {e['disease']} missing Bangla {k}"


def test_quality_check():
    from src.predict import check_quality
    rng = np.random.default_rng(0)
    sharp = Image.fromarray(rng.integers(0, 255, (300, 300, 3), dtype=np.uint8))
    assert check_quality(sharp) is None
    assert "dark" in check_quality(Image.new("RGB", (300, 300), (3, 3, 3)))
    assert "blurry" in check_quality(sharp.filter(ImageFilter.GaussianBlur(12)))
    assert "small" in check_quality(sharp.resize((32, 32)))


def _make_dataset(root: Path):
    rng = np.random.default_rng(0)
    colours = {"Tomato___Late_blight": (60, 120, 40), "Tomato___healthy": (40, 160, 50),
               "Potato___Early_blight": (120, 110, 40)}
    for name, rgb in colours.items():
        d = root / name
        d.mkdir(parents=True)
        for i in range(24):
            arr = np.clip(np.array(rgb) + rng.normal(0, 40, (128, 128, 3)), 0, 255).astype(np.uint8)
            img = Image.fromarray(arr)
            img.save(d / f"{i}.jpg")
            if i == 0:  # a mirrored copy must land in the same split as its original
                img.transpose(Image.FLIP_LEFT_RIGHT).save(d / f"{i}_flip.jpg")


@pytest.mark.slow
def test_end_to_end(tmp_path, monkeypatch):
    from src import evaluate, preprocess, train
    from src.predict import Predictor

    raw, splits, models, reports = (tmp_path / n for n in ("raw", "splits", "models", "reports"))
    _make_dataset(raw)
    monkeypatch.setattr(config, "SPLITS_DIR", splits)
    monkeypatch.setattr(config, "MODELS_DIR", models)
    monkeypatch.setattr(config, "REPORTS_DIR", reports)
    monkeypatch.setattr(config, "CHECKPOINT_PATH", models / "best_model.pt")
    monkeypatch.setattr(config, "IMAGE_SIZE", 96)

    preprocess.build_splits(raw, splits, workers=1)
    for f in ("train.csv", "val.csv", "test.csv", "classes.json"):
        assert (splits / f).exists()

    monkeypatch.setattr(sys, "argv", ["train", "--model", "mobilenet_v3_small", "--no-pretrained",
                                      "--epochs-head", "1", "--epochs-finetune", "1",
                                      "--batch-size", "8", "--workers", "0"])
    train.main()
    assert (models / "best_model.pt").exists()

    monkeypatch.setattr(sys, "argv", ["evaluate", "--workers", "0", "--batch-size", "8"])
    evaluate.main()
    metrics = json.loads((reports / "metrics.json").read_text())
    assert metrics["num_classes"] == 3 and 0 <= metrics["accuracy"] <= 1

    for lang in ("bn", "en"):
        predictor = Predictor(models / "best_model.pt", lang=lang)
        r = predictor.predict(next((raw / "Tomato___healthy").glob("*.jpg")))
        assert r["status"] in {"ok", "uncertain", "unknown"}
    if r["status"] != "unknown":
        assert Predictor(models / "best_model.pt", lang="bn").predict(
            next((raw / "Tomato___healthy").glob("*.jpg")))["plant"] == "টমেটো"
    if "gradcam" in r:
        assert all(a.shape[2] == 3 for a in r["gradcam"])
