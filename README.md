# 🌱 AI Multi-Plant Disease Detection System

Upload or capture a photo of a plant leaf. The system identifies the **plant**, the **disease** (or **healthy**), shows a **calibrated confidence score**, explains **symptoms, causes, treatment and prevention**, and draws a **Grad-CAM heatmap** of the leaf area that drove the prediction. Photos that don't look like a supported leaf (faces, animals, objects, unsupported crops, blurry shots) are rejected instead of being forced into a disease class.

> Predictions are an AI-based preliminary identification, not a guaranteed agricultural diagnosis. Confirm with a local agricultural extension officer or plant pathologist before treating crops.

**Language:** the app, messages and disease information are in **Bangla (বাংলা) by default**, with English available (`python app.py --lang en`, or `LANGUAGE` in `config.py`). Bangla guide: [`README_BN.md`](README_BN.md).

Built with Python, PyTorch, Torchvision, OpenCV, Pillow, NumPy, Pandas, scikit-learn, Matplotlib and Gradio. Uses a GPU (CUDA or Apple MPS) when available and falls back to CPU automatically.

---

## 1. Architecture

```
User
 ↓  Image upload / camera (Gradio)
Image quality check ── too dark / bright / blurry / small → ask for a better photo
 ↓
Preprocessing (resize 256 → centre-crop 224 → ImageNet normalisation)
 ↓
CNN classifier (EfficientNet-B0, transfer learning)  →  logits + 1280-d feature vector
 ↓
Confidence checking
 ├─ temperature-scaled softmax (calibrated confidence)
 ├─ feature distance to nearest class centroid  ┐ unknown-image
 └─ energy score                                ┘ detection
 ↓
Plant + disease decision (confident / uncertain / unknown)
 ↓
Disease information database (data/disease_information.json)
 ↓
Result + treatment & prevention + Grad-CAM (original | heatmap | overlay)
```

Full diagrams (use case, data flow, system architecture, ER, model workflow) are in [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md) as Mermaid, which GitHub renders automatically.

### Key design decisions

| Area | Choice | Why |
|---|---|---|
| Classes | Detected automatically from dataset folders (`Plant___Disease`) | No hard-coded crop list. Add a folder, re-split, retrain. |
| Model | EfficientNet-B0 (default), MobileNetV3-Large or ResNet-50 | B0 gives the best accuracy per compute and runs fine on ordinary laptops (about 5.3M parameters). MobileNetV3 is fastest for CPU or mobile. |
| Training | 2 stages: frozen backbone (head only), then full fine-tuning | Stable start, then adapts ImageNet features to leaf textures. |
| Imbalance | Weighted random sampler (or class-weighted loss) + label smoothing | PlantVillage ranges from about 150 to 5,500 images per class. |
| Leakage | MD5 de-duplication + orientation-invariant perceptual hash grouping + stratified **group** split | Duplicate and flipped/rotated copies of the same photo never appear in two splits. |
| Confidence | Temperature scaling fitted on validation set | Raw softmax is over-confident; calibrated scores mean "90%" is right about 90% of the time. |
| Unknown images | Feature-centroid distance + energy score + quality checks | Thresholds fitted automatically on validation data (99th percentile). |
| Explainability | Grad-CAM on the last convolutional block | Shows which leaf region influenced the prediction. |
| Knowledge base | JSON, separate from the model | Edit or add disease information without retraining. |

---

## 2. Project structure

```
plant-disease-detection/
├── app.py                      Gradio web app
├── config.py                   all settings (paths, model, thresholds)
├── requirements.txt
├── Dockerfile                  for Render / any Docker host
├── data/
│   └── disease_information.json   62 disease entries for 19 crops (Bangla + English) + healthy template
├── dataset/
│   ├── raw/                    put images here: Plant___Disease/*.jpg
│   └── splits/                 generated train/val/test CSVs + classes.json
├── models/                     best_model.pt (generated)
├── reports/                    metrics, confusion matrix, curves (generated)
├── notebooks/
│   └── train_colab.ipynb       train for free on a Colab GPU
├── src/
│   ├── preprocess.py           scan, clean, de-duplicate, split, augment, data loaders, merge datasets
│   ├── model.py                transfer-learning model, calibration, unknown-image statistics
│   ├── train.py                two-stage training, best-model saving, early stopping
│   ├── evaluate.py             accuracy, precision, recall, F1, confusion matrix, per-plant results
│   ├── predict.py              full prediction pipeline + CLI
│   ├── gradcam.py              Grad-CAM implementation
│   ├── i18n.py                 interface text in Bangla and English
│   └── utils.py                device, seeding, class-name parsing, disease database
├── tests/test_pipeline.py      automated tests (pytest)
├── docs/PROJECT_REPORT.md      academic documentation + diagrams
└── README_BN.md                বাংলা নির্দেশিকা
```

---

## 3. Quick start (local)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
# NVIDIA GPU? install the matching torch build first from https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

### 3.1 Get the dataset

**PlantVillage** (54,303 leaf images, 14 crops, 38 classes), colour version only:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset.git pv
cd pv && git sparse-checkout set raw/color && cd ..
cp -r pv/raw/color/* dataset/raw/        # Windows: xcopy /E pv\raw\color dataset\raw\
```

Use the original PlantVillage, not the "augmented" Kaggle copies: those already contain rotated/colour-shifted duplicates spread across their train and validation folders, which inflates accuracy.

**Adding more crops** (rice, wheat, mango, cotton, banana, guava...). Any dataset laid out as `SOURCE/<Disease>/*.jpg` can be merged:

```bash
python src/preprocess.py merge --source path/to/MangoLeafBD --plant Mango
python src/preprocess.py merge --source path/to/rice_leaf_diseases --plant Rice
```

Good public options: **PlantDoc** (real field photos, helps a lot with real-world robustness; rename its folders to `Plant___Disease`), **MangoLeafBD** (Bangladesh, 8 mango classes), the **UCI Rice Leaf Diseases** set, and Kaggle/Mendeley datasets for wheat, cotton, sugarcane, banana, citrus and guava. Check each dataset's licence before use.

Supported layouts: `dataset/raw/Tomato___Late_blight/*.jpg` or `dataset/raw/Tomato/Late_blight/*.jpg`.

### 3.2 Prepare, train, evaluate

```bash
python src/preprocess.py split        # clean + leak-free 70/15/15 split
python src/train.py                   # trains, saves models/best_model.pt, fits calibration + OOD thresholds
python src/evaluate.py                # writes reports/
python src/evaluate.py --ood-dir path/to/non_leaf_photos   # also measures unknown-image rejection
```

No GPU? Use [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) on a free Colab T4, then download `models/best_model.pt` into your local `models/` folder.

Useful options: `--model mobilenet_v3_large`, `--epochs-finetune 20`, `--batch-size 64`, `--workers 2`. Everything else lives in `config.py`.

### 3.3 Predict

```bash
python src/predict.py leaf.jpg --save-cam reports/cam.png
```

```
Plant: Potato
Condition: Late blight
Status: Diseased
Confidence: 96.4%

Symptoms:
Large, pale green to dark brown, water-soaked patches...
```

(Example format only. Your numbers come from your trained model.)

### 3.4 Run the web app

```bash
python app.py                 # http://127.0.0.1:7860
python app.py --share         # temporary public link
```

---

## 4. Outputs and decision rules

| Situation | What the user sees |
|---|---|
| Quality check fails | "Image is too blurry/dark/... Unable to confidently identify the plant or disease. Please upload a clear image of the affected leaf." |
| Feature distance or energy above the fitted threshold | "This image does not appear to match the supported plant/disease classes." |
| Calibrated confidence < 70% | "Unable to confidently identify...", plus the low-confidence best guess and top-3 list. Treatment advice is hidden. |
| Confident | Plant, condition, healthy/diseased, confidence, symptoms, causes, treatment, prevention, Grad-CAM. |

Tune `CONFIDENCE_THRESHOLD`, `OOD_FEATURE_PERCENTILE` and `OOD_ENERGY_PERCENTILE` in `config.py`. Lower percentiles reject more unknown photos but also more genuine leaves.

---

## 5. Evaluation

`python src/evaluate.py` runs the model on the **held-out test split** and writes:

| File | Contents |
|---|---|
| `reports/evaluation_report.md` | summary tables (paste into your report) |
| `reports/metrics.json` | accuracy, top-3 accuracy, macro and weighted precision/recall/F1, plant-ID accuracy, healthy-vs-diseased accuracy, calibration error before/after, confident-coverage and accuracy-on-confident |
| `reports/classification_report.txt/.csv` | per-class precision, recall, F1, support |
| `reports/per_plant_accuracy.csv` | accuracy per plant species |
| `reports/confusion_matrix.png/.csv` | confusion matrix |
| `reports/training_curves.png` | loss, accuracy and F1 per epoch |
| `reports/ood_results.json` | unknown-image rejection rate and AUROC (with `--ood-dir`) |

No result in this repository is hard-coded. Every number is produced by running the scripts on your data.

---

## 6. Testing procedure

1. **Automated tests:** `pytest -q` (unit tests for class parsing, database coverage of all 38 PlantVillage classes, image-quality checks, plus an end-to-end run on a synthetic dataset: split, train, evaluate, predict, Grad-CAM).
2. **Leakage test:** `preprocess.py split` asserts that no image hash or near-duplicate group appears in two splits, and stops if one does.
3. **Model test:** `evaluate.py` on the unseen test split.
4. **Unknown-image test:** collect 100+ photos of faces, animals, buildings, objects and unsupported plants into a folder; run `evaluate.py --ood-dir that_folder`.
5. **Real-world test:** photograph real leaves (phone camera, field background) and record predictions in a table. PlantVillage images have plain backgrounds, so expect lower accuracy on field photos; report this honestly.
6. **UI test:** upload, camera capture, Clear button, blurry/dark images, a non-plant image, and a healthy leaf.

---

## 7. Adding a new plant or disease

1. Add images as `dataset/raw/<Plant>___<Disease>/` (or use `preprocess.py merge`). Include a `<Plant>___healthy` folder too.
2. Add an entry to `data/disease_information.json` (plant, disease, aliases, symptoms, causes, treatment, prevention). Healthy classes use the shared template automatically.
3. `python src/preprocess.py split && python src/train.py && python src/evaluate.py`.

Add the Bangla text in the entry's `"bn"` object (and the plant's Bangla name in `"plant_names_bn"` for a new crop). Text-only changes to the JSON need **no retraining**: restart the app.

---

## 8. Deployment

- **Local / university demo:** `python app.py`.
- **Hugging Face Spaces (free, easiest):** create a Gradio Space, upload the repo with `models/best_model.pt` (use Git LFS for the model file), and set the app file to `app.py`. Spaces sets the host and port itself.
- **Render (Docker):** push to GitHub with the model file included (Git LFS) or download it at build time, create a Web Service from the repo, Render detects the `Dockerfile` and passes `PORT`. The free tier is CPU-only with limited RAM, so prefer `mobilenet_v3_large` or EfficientNet-B0.
- **Any server:** `docker build -t plant-disease . && docker run -p 7860:7860 plant-disease`.

---

## 9. Limitations

- PlantVillage photos are single leaves on plain backgrounds; accuracy on cluttered field photos is lower. Mixing in PlantDoc or your own field photos is the biggest real-world improvement.
- The model only knows the classes it was trained on; a disease outside that list may be called "uncertain", "unknown", or occasionally a similar-looking known disease.
- One image shows one leaf: multiple simultaneous diseases, nutrient deficiencies and pest damage are not separated unless trained for.
- Treatment information is general guidance. Pesticide availability and legal use differ by country; always follow the product label and local extension advice.
