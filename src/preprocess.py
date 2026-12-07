"""Dataset preparation pipeline.

Commands
--------
python src/preprocess.py split  [--data-dir PATH]      # scan, de-duplicate, leak-free split
python src/preprocess.py merge  --source PATH --plant Rice   # add an extra dataset

The split step:
1. Detects every class folder automatically (Plant___Disease/ or Plant/Disease/).
2. Drops unreadable and exact-duplicate images (MD5).
3. Groups near-duplicates (same leaf photo, flipped/rotated copies) with an
   orientation-invariant perceptual hash, so a group never spans two splits.
4. Makes a stratified, group-aware 70/15/15 split and writes CSV manifests.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.utils import parse_class_name, save_json, set_seed  # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = True


# ================================================================ scanning
def find_class_folders(data_dir: Path) -> dict[str, Path]:
    """Return {class_name: folder}. Works for both supported layouts."""
    def has_images(folder: Path) -> bool:
        return any(p.suffix.lower() in config.IMAGE_EXTENSIONS for p in folder.iterdir() if p.is_file())

    classes = {}
    for top in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        if has_images(top):
            classes[top.name] = top                                   # Plant___Disease/
        else:
            for sub in sorted(p for p in top.iterdir() if p.is_dir()):
                if has_images(sub):
                    classes[f"{top.name}{config.CLASS_SEPARATOR}{sub.name}"] = sub  # Plant/Disease/
    return classes


def _dhash(img: Image.Image) -> int:
    small = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _hash_image(path: str):
    """MD5 of the bytes + minimum dHash over the 8 flips/rotations."""
    try:
        data = Path(path).read_bytes()
        md5 = hashlib.md5(data).hexdigest()
        with Image.open(path) as img:
            img = img.convert("RGB")
            w, h = img.size
            variants = []
            for rot in (0, 90, 180, 270):
                r = img.rotate(rot, expand=True)
                variants += [r, r.transpose(Image.FLIP_LEFT_RIGHT)]
            phash = min(_dhash(v) for v in variants)
        return path, md5, phash, min(w, h)
    except Exception:
        return path, None, None, 0


def _popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)


def group_near_duplicates(hashes: np.ndarray, max_distance: int) -> np.ndarray:
    """Union-find over images whose perceptual hashes differ by <= max_distance bits."""
    n = len(hashes)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n - 1):
        close = np.nonzero(_popcount(hashes[i + 1:] ^ hashes[i]) <= max_distance)[0] + i + 1
        for j in close:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri
    return np.array([find(i) for i in range(n)])


# ================================================================ split
def build_splits(data_dir: Path, out_dir: Path, workers: int = 4) -> None:
    set_seed()
    classes = find_class_folders(data_dir)
    if not classes:
        raise SystemExit(f"No class folders with images found in {data_dir}")
    print(f"Found {len(classes)} class folders in {data_dir}")

    rows = []
    for name, folder in classes.items():
        for p in folder.iterdir():
            if p.suffix.lower() in config.IMAGE_EXTENSIONS:
                rows.append({"path": str(p.resolve()), "label": name})
    df = pd.DataFrame(rows)
    print(f"Hashing {len(df):,} images (finds corrupt files and duplicates)...")

    with Pool(workers) as pool:
        hashed = pool.map(_hash_image, df["path"].tolist(), chunksize=64)
    hdf = pd.DataFrame(hashed, columns=["path", "md5", "phash", "min_side"])
    df = df.merge(hdf, on="path")

    bad = df["md5"].isna() | (df["min_side"] < config.MIN_IMAGE_SIDE)
    print(f"Removed {bad.sum()} unreadable/too-small images")
    df = df[~bad]

    dup = df.duplicated("md5")
    print(f"Removed {dup.sum()} exact duplicates")
    df = df[~dup].reset_index(drop=True)

    # near-duplicate groups (computed per class; group ids made globally unique)
    df["group"] = -1
    offset = 0
    for name, idx in df.groupby("label").groups.items():
        hashes = np.array([int(h) for h in df.loc[idx, "phash"]], dtype=np.uint64)
        g = group_near_duplicates(hashes, config.NEAR_DUPLICATE_HAMMING)
        df.loc[idx, "group"] = g + offset
        offset += len(idx)
    n_groups = df["group"].nunique()
    print(f"{len(df):,} images in {n_groups:,} unique-leaf groups")

    # optional cap per class (sample whole groups)
    if config.MAX_IMAGES_PER_CLASS:
        keep = []
        for _, cdf in df.groupby("label"):
            groups = cdf["group"].drop_duplicates().sample(frac=1, random_state=config.SEED)
            chosen = cdf[cdf["group"].isin(groups)].copy()
            chosen["order"] = chosen["group"].map({g: i for i, g in enumerate(groups)})
            keep.append(chosen.sort_values("order").head(config.MAX_IMAGES_PER_CLASS))
        df = pd.concat(keep).drop(columns="order").reset_index(drop=True)

    counts = df["label"].value_counts()
    small = counts[counts < config.MIN_IMAGES_PER_CLASS].index.tolist()
    if small:
        print(f"Skipping classes with < {config.MIN_IMAGES_PER_CLASS} images: {small}")
        df = df[~df["label"].isin(small)].reset_index(drop=True)

    class_names = sorted(df["label"].unique())
    df["label_idx"] = df["label"].map({c: i for i, c in enumerate(class_names)})
    labels = [parse_class_name(c) for c in class_names]
    df["plant"] = df["label"].map({l.raw: l.plant for l in labels})
    df["disease"] = df["label"].map({l.raw: l.disease for l in labels})

    # stratified + grouped: test first, then validation from the rest
    def carve(frame: pd.DataFrame, ratio: float):
        k = max(2, round(1 / ratio))
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=config.SEED)
        rest_idx, hold_idx = next(sgkf.split(frame, frame["label_idx"], frame["group"]))
        return frame.iloc[rest_idx], frame.iloc[hold_idx]

    trainval, test = carve(df, config.TEST_RATIO)
    train, val = carve(trainval, config.VAL_RATIO / (config.TRAIN_RATIO + config.VAL_RATIO))

    # leakage checks
    for a_name, a, b_name, b in [("train", train, "val", val), ("train", train, "test", test), ("val", val, "test", test)]:
        assert not set(a["group"]) & set(b["group"]), f"group leakage {a_name}/{b_name}"
        assert not set(a["md5"]) & set(b["md5"]), f"duplicate leakage {a_name}/{b_name}"
    print("Leakage check passed: no image or near-duplicate group is shared between splits")

    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["path", "label", "label_idx", "plant", "disease", "group"]
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[cols].to_csv(out_dir / f"{name}.csv", index=False)
    save_json(class_names, out_dir / "classes.json")

    summary = pd.DataFrame({
        "train": train["label"].value_counts(), "val": val["label"].value_counts(),
        "test": test["label"].value_counts(),
    }).fillna(0).astype(int).sort_index()
    summary.to_csv(out_dir / "split_summary.csv")
    print(summary.to_string())
    print(f"\nTotals  train={len(train):,}  val={len(val):,}  test={len(test):,}  classes={len(class_names)}")
    print(f"Plants: {sorted(df['plant'].unique())}")


# ================================================================ merge extra datasets
def merge_dataset(source: Path, plant: str, dest: Path, rename: dict[str, str] | None = None) -> None:
    """Copy <source>/<Disease>/*.jpg into <dest>/<Plant>___<Disease>/ so extra
    crops (rice, wheat, mango...) join the same pipeline."""
    rename = rename or {}
    n = 0
    for disease_dir in sorted(p for p in source.iterdir() if p.is_dir()):
        disease = rename.get(disease_dir.name, disease_dir.name).replace(" ", "_")
        target = dest / f"{plant.replace(' ', '_')}{config.CLASS_SEPARATOR}{disease}"
        target.mkdir(parents=True, exist_ok=True)
        for img in disease_dir.rglob("*"):
            if img.suffix.lower() in config.IMAGE_EXTENSIONS:
                shutil.copy2(img, target / f"{disease_dir.name}_{img.name}")
                n += 1
        print(f"  {disease_dir.name} -> {target.name}")
    print(f"Copied {n} images. Re-run `python src/preprocess.py split` afterwards.")


# ================================================================ torch dataset
def build_transforms(train: bool):
    size = config.IMAGE_SIZE
    norm = transforms.Normalize(config.NORMALIZE_MEAN, config.NORMALIZE_STD)
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(30),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
            transforms.ToTensor(),
            norm,
        ])
    return transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        norm,
    ])


class LeafDataset(Dataset):
    def __init__(self, csv_path: Path, train: bool):
        self.df = pd.read_csv(csv_path)
        self.tf = build_transforms(train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        with Image.open(row["path"]) as img:
            x = self.tf(img.convert("RGB"))
        return x, int(row["label_idx"])


def make_loaders(splits_dir: Path | None = None, batch_size: int = config.BATCH_SIZE,
                 num_workers: int = config.NUM_WORKERS):
    splits_dir = Path(splits_dir or config.SPLITS_DIR)
    train_ds = LeafDataset(splits_dir / "train.csv", train=True)
    val_ds = LeafDataset(splits_dir / "val.csv", train=False)
    test_ds = LeafDataset(splits_dir / "test.csv", train=False)
    pin = torch.cuda.is_available()

    sampler = None
    if config.BALANCE_STRATEGY == "sampler":
        counts = Counter(train_ds.df["label_idx"])
        weights = train_ds.df["label_idx"].map(lambda c: 1.0 / counts[c]).values
        sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(weights), replacement=True)

    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin,
              persistent_workers=num_workers > 0)
    return (
        DataLoader(train_ds, sampler=sampler, shuffle=sampler is None, drop_last=True, **kw),
        DataLoader(val_ds, shuffle=False, **kw),
        DataLoader(test_ds, shuffle=False, **kw),
    )


# ================================================================ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split", help="scan, clean and split the dataset")
    s.add_argument("--data-dir", type=Path, default=config.DATASET_DIR)
    s.add_argument("--out-dir", type=Path, default=config.SPLITS_DIR)
    s.add_argument("--workers", type=int, default=4)
    m = sub.add_parser("merge", help="copy an extra crop dataset into dataset/raw")
    m.add_argument("--source", type=Path, required=True, help="folder with one sub-folder per disease")
    m.add_argument("--plant", required=True, help="plant name, e.g. Rice")
    m.add_argument("--dest", type=Path, default=config.DATASET_DIR)
    args = ap.parse_args()

    if args.cmd == "split":
        build_splits(args.data_dir, args.out_dir, args.workers)
    else:
        merge_dataset(args.source, args.plant, args.dest)


if __name__ == "__main__":
    main()
