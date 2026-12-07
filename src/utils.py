"""Shared helpers: device selection, seeding, class-name parsing, disease database."""
from __future__ import annotations

import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402


# ---------------------------------------------------------------- runtime
def get_device() -> torch.device:
    """GPU (CUDA or Apple MPS) when available, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- class names
def normalize_key(text: str) -> str:
    """'Corn_(maize)' -> 'cornmaize'. Used for tolerant database lookups."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def prettify(text: str) -> str:
    text = text.replace("_", " ").replace(",", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text[:1].upper() + text[1:] if text else text


@dataclass(frozen=True)
class ClassLabel:
    raw: str        # folder name, e.g. "Tomato___Late_blight"
    plant: str      # "Tomato"
    disease: str    # "Late blight"

    @property
    def is_healthy(self) -> bool:
        return normalize_key(self.disease) == "healthy"


def parse_class_name(raw: str) -> ClassLabel:
    """Split a folder name into plant and disease.

    Supports 'Plant___Disease' (PlantVillage) and 'Plant/Disease' style names.
    A folder with no separator is treated as plant='Unknown'.
    """
    if config.CLASS_SEPARATOR in raw:
        plant, disease = raw.split(config.CLASS_SEPARATOR, 1)
    elif "/" in raw:
        plant, disease = raw.split("/", 1)
    else:
        plant, disease = "Unknown", raw
    plant_clean = prettify(re.sub(r"\(.*?\)", "", plant)) or prettify(plant)
    return ClassLabel(raw=raw, plant=plant_clean, disease=prettify(disease))


# ---------------------------------------------------------------- disease database
class DiseaseDatabase:
    """Loads data/disease_information.json. Kept separate from the model so new
    diseases can be documented without retraining. Supports English ("en") and
    Bangla ("bn"); missing Bangla text falls back to English."""

    FIELDS = ("symptoms", "causes", "treatment", "prevention")

    def __init__(self, path: Path | None = None):
        with open(path or config.DISEASE_INFO_PATH, encoding="utf-8") as f:
            data = json.load(f)
        self.plant_aliases = {
            normalize_key(alias): canonical
            for canonical, aliases in data.get("plant_aliases", {}).items()
            for alias in aliases + [canonical]
        }
        self.plant_names_bn = {normalize_key(k): v for k, v in data.get("plant_names_bn", {}).items()}
        self.templates = {"en": data["healthy_template"], "bn": data.get("healthy_template_bn", data["healthy_template"])}
        self.index: dict[str, dict] = {}
        for entry in data["diseases"]:
            plant = self._canonical_plant(entry["plant"])
            for name in [entry["disease"], *entry.get("aliases", [])]:
                self.index[f"{plant}|{normalize_key(name)}"] = entry

    def _canonical_plant(self, plant: str) -> str:
        key = normalize_key(plant)
        return normalize_key(self.plant_aliases.get(key, plant))

    def plant_name(self, plant: str, lang: str = "en") -> str:
        """Display name of a plant, e.g. 'Potato' -> 'আলু' in Bangla."""
        if lang == "bn":
            return self.plant_names_bn.get(self._canonical_plant(plant), plant)
        return plant

    def _find(self, label: ClassLabel) -> dict | None:
        plant = self._canonical_plant(label.plant)
        for candidate in (label.disease, label.raw.split(config.CLASS_SEPARATOR)[-1]):
            entry = self.index.get(f"{plant}|{normalize_key(candidate)}")
            if entry:
                return entry
        return None

    def condition_name(self, label: ClassLabel, lang: str = "en") -> str:
        from src.i18n import t
        if label.is_healthy:
            return t("healthy", lang)
        entry = self._find(label)
        if entry and lang == "bn" and "bn" in entry:
            return entry["bn"]["disease"]
        return entry["disease"] if entry else label.disease

    def lookup(self, label: ClassLabel, lang: str = "en") -> dict:
        from src.i18n import t
        plant = self.plant_name(label.plant, lang)
        result = {"plant": plant, "disease": self.condition_name(label, lang), "found": True}
        if label.is_healthy:
            template = self.templates.get(lang, self.templates["en"])
            return {**result, **{k: template[k].replace("{plant}", plant) for k in self.FIELDS}}
        entry = self._find(label)
        if entry is None:
            return {**result, "found": False, **{k: t("missing_info", lang) for k in self.FIELDS}}
        text = entry.get("bn", {}) if lang == "bn" else {}
        return {**result, "pathogen": entry.get("pathogen", ""),
                **{k: text.get(k) or entry[k] for k in self.FIELDS}}

    def coverage(self, labels: list[ClassLabel], lang: str = "en") -> list[str]:
        """Return class names that have no database entry (or no text in `lang`)."""
        missing = []
        for l in labels:
            if l.is_healthy:
                continue
            entry = self._find(l)
            if entry is None or (lang == "bn" and "bn" not in entry):
                missing.append(l.raw)
        return missing


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
