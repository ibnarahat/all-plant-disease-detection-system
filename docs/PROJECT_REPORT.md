# AI-Based Multi-Plant Disease Detection System

**Final-year project report (template with completed technical sections)**

Student: ____________________  Supervisor: ____________________  Department: ____________________  Year: ______

> How to use this document: all design, method and implementation sections are complete and match the code. Values marked **[fill]** must be copied from the files your own run produces in `reports/` (never typed in by hand or estimated). Diagrams are Mermaid: they render on GitHub, and you can export them as PNG/SVG at https://mermaid.live for Word or PDF.

---

## Abstract

Plant diseases cause major yield losses, and farmers often lack quick access to experts who can identify them. This project builds an AI system that identifies the plant species and its disease, or confirms that it is healthy, from a single photo of a leaf. A convolutional neural network (EfficientNet-B0) pretrained on ImageNet is fine-tuned with transfer learning on the PlantVillage dataset (54,303 images, 14 crops, 38 classes), and the pipeline accepts additional crop datasets without code changes because classes are discovered from the folder structure. To make the system trustworthy, it adds (1) a leak-free data split that keeps duplicate and mirrored copies of the same photograph in one partition, (2) temperature scaling so confidence scores are calibrated, (3) out-of-distribution detection that combines feature-space distance with an energy score so non-leaf or unsupported images are rejected, (4) Grad-CAM heatmaps that show which leaf regions drove the prediction, and (5) a separate knowledge base that gives symptoms, causes, treatment and prevention for each disease. A Gradio web application provides upload and camera input. On the held-out test set the model reached **[fill]%** accuracy and **[fill]** macro F1-score; **[fill]%** of non-leaf images were rejected. Results are presented as preliminary AI identification, not as a guaranteed diagnosis.

**Keywords:** plant disease detection, deep learning, transfer learning, EfficientNet, Grad-CAM, out-of-distribution detection, calibration, precision agriculture.

---

## 1. Introduction

Agriculture supports the livelihoods of a large share of the world's population, and plant diseases reduce both the quantity and the quality of harvests. Early, correct identification lets farmers act before a disease spreads, and reduces unnecessary pesticide use. Traditional identification depends on visual inspection by trained agronomists or laboratory tests, which are slow, costly or unavailable in many rural areas.

Smartphones and deep learning make image-based identification possible: a convolutional neural network (CNN) can learn the visual patterns of lesions, discolouration and mould directly from labelled photographs. Earlier studies on PlantVillage reported very high accuracies on laboratory-style images, but practical systems must also handle uncertain cases, images that are not leaves at all, and users who need to understand and act on a result.

This project designs and implements a complete multi-plant system: data pipeline, model training, evaluation, explainability, unknown-image rejection, a disease knowledge base and a web interface.

## 2. Problem Statement

Farmers and gardeners need a fast, accessible way to find out whether a plant is diseased and what to do about it. Existing image classifiers are often:

1. limited to a single crop (for example only tomato);
2. forced to output one of the known classes even for irrelevant images (a face, an animal, an unsupported crop);
3. over-confident, presenting guesses as certainties;
4. opaque, with no indication of why a prediction was made;
5. evaluated on splits that contain near-duplicate images, which overstates accuracy;
6. disconnected from actionable advice.

The problem is to build a multi-plant disease identification system that is accurate, honest about its uncertainty, able to reject unsupported inputs, explainable, and easy to extend with new plants and diseases.

## 3. Objectives

1. Identify plant species and disease (or healthy status) from a leaf image across all crops in the dataset.
2. Discover classes automatically from the dataset so that no crop is hard-coded.
3. Prepare data with resizing, normalisation, augmentation, class balancing and a leakage-free train/validation/test split.
4. Train a lightweight transfer-learning CNN that runs on ordinary computers, using a GPU when available.
5. Calibrate confidence scores and refuse to answer confidently when uncertain.
6. Detect unknown or out-of-distribution images and poor-quality photos.
7. Explain predictions with Grad-CAM heatmaps.
8. Provide symptoms, causes, treatment and prevention from a knowledge base kept separate from the model.
9. Deliver a user-friendly web interface with upload and camera input, in Bangla (default) and English, so farmers in Bangladesh can use it in their own language.
10. Evaluate with accuracy, precision, recall, F1-score, confusion matrix and per-plant results computed from real test runs.

## 4. Existing System

| Approach | Description | Limitations |
|---|---|---|
| Manual inspection | Farmer or extension officer identifies disease by eye | Requires expertise; slow; experts scarce in rural areas; subjective |
| Laboratory diagnosis | Culturing, microscopy, PCR or ELISA | Accurate but expensive and slow (days); needs samples sent to a lab |
| Rule-based / classical ML | Hand-crafted colour and texture features with SVM or random forest | Features must be designed per disease; poor generalisation |
| Single-crop CNN apps | Deep model trained on one crop (often tomato) | Cannot handle other crops; usually no rejection of irrelevant images; confidence not calibrated; no explanation |

## 5. Proposed System

The proposed system accepts a leaf photo and returns plant, condition, health status, calibrated confidence, disease information and a Grad-CAM explanation. Its main improvements over the existing systems are:

- **Multi-plant and extensible:** classes come from `Plant___Disease` folder names; adding a crop needs only images and a retrain, and disease text needs no retrain.
- **Trustworthy output:** temperature scaling, a confidence threshold, and three rejection paths (image quality, feature distance, energy score).
- **Explainability:** Grad-CAM heatmap and overlay.
- **Rigorous evaluation:** duplicate-aware grouped split and full per-class and per-plant metrics.
- **Actionable:** symptoms, causes, treatment and prevention from a JSON knowledge base.

### 5.1 Use case diagram

```mermaid
flowchart LR
    U((User / Farmer))
    D((Developer / Admin))
    subgraph System["AI Multi-Plant Disease Detection System"]
        UC1([Upload leaf image])
        UC2([Capture image with camera])
        UC3([Detect disease])
        UC4([View plant, condition and confidence])
        UC5([View symptoms, causes, treatment, prevention])
        UC6([View Grad-CAM explanation])
        UC7([Clear and retry])
        UC8([Prepare dataset and split])
        UC9([Train model])
        UC10([Evaluate model])
        UC11([Update disease knowledge base])
    end
    U --> UC1 & UC2 & UC3 & UC4 & UC5 & UC6 & UC7
    D --> UC8 & UC9 & UC10 & UC11
    UC3 -. includes .-> UC4
    UC3 -. includes .-> UC6
```

## 6. Methodology

The project follows an iterative machine-learning development process:

1. **Requirement analysis:** functional requirements (identify plant and disease, explain, reject unknowns) and non-functional ones (runs on CPU, honest uncertainty, extensible).
2. **Data collection:** PlantVillage, optionally augmented with field datasets such as PlantDoc and crop-specific sets (for example MangoLeafBD, rice leaf disease datasets).
3. **Data preparation:** cleaning, duplicate removal, grouping of near-duplicates, stratified group split, augmentation and balancing.
4. **Model development:** transfer learning with a pretrained CNN, two-stage fine-tuning.
5. **Reliability layer:** calibration and out-of-distribution thresholds fitted on the validation set only.
6. **Evaluation:** single final evaluation on the untouched test split, plus unknown-image and real-world tests.
7. **Deployment:** Gradio application, Docker image.

### 6.1 Model workflow diagram

```mermaid
flowchart TD
    A[Raw dataset folders<br/>Plant___Disease] --> B[Scan + detect classes]
    B --> C[Remove corrupt, tiny and exact-duplicate images]
    C --> D[Group near-duplicates<br/>orientation-invariant dHash]
    D --> E[Stratified group split<br/>70 / 15 / 15]
    E --> F[Train set + augmentation<br/>+ weighted sampler]
    E --> G[Validation set]
    E --> H[Test set<br/>untouched until the end]
    F --> I[Stage 1: train new head<br/>backbone frozen]
    I --> J[Stage 2: fine-tune all layers]
    G --> K{Best val macro-F1?}
    J --> K
    K -- yes --> L[Save best_model.pt]
    K -- no, patience exceeded --> M[Early stop]
    L --> N[Fit temperature on validation logits]
    N --> O[Class centroids from train features<br/>OOD thresholds from validation]
    O --> P[Final checkpoint]
    H --> Q[evaluate.py: metrics, confusion matrix,<br/>per-plant accuracy, OOD AUROC]
    P --> Q
```

## 7. Dataset

**Primary dataset: PlantVillage** (Hughes and Salathé, 2015). 54,303 RGB images of single leaves photographed on a plain background, in 38 classes across 14 crops: Apple, Blueberry, Cherry, Corn (maize), Grape, Orange, Peach, Bell pepper, Potato, Raspberry, Soybean, Squash, Strawberry and Tomato. 12 classes are healthy and 26 are diseases.

**Structure:** `Plant → Disease → Images`, stored as folders named `Plant___Disease` (for example `Potato___Late_blight`). The code also accepts `Plant/Disease/` layout.

**Extension datasets (optional):** PlantDoc (Singh et al., 2020) with real field images; crop-specific datasets for rice, wheat, cotton, sugarcane, mango, banana, citrus and guava. They are merged with `python src/preprocess.py merge --source <folder> --plant <Name>`. The knowledge base already contains entries for the common diseases of these crops.

**Class distribution:** **[fill: insert table or bar chart from `dataset/splits/split_summary.csv`]**. PlantVillage is imbalanced (some classes have about 150 images, others over 5,000), which is handled during training.

## 8. Data Preprocessing

| Step | Implementation | Purpose |
|---|---|---|
| Validation | Every file opened with Pillow; unreadable or < 64 px images dropped | Avoid training crashes and garbage inputs |
| Exact de-duplication | MD5 hash of file bytes | Remove identical copies |
| Near-duplicate grouping | 64-bit difference hash, minimum over the 8 flips/rotations, union-find with Hamming distance ≤ 4 | Same photo (or a mirrored/rotated copy) stays in one split |
| Split | `StratifiedGroupKFold`: 15% test, then 15% validation, 70% train | Class proportions preserved, no group shared between splits (asserted in code) |
| Resizing | Train: random resized crop to 224 px (60 to 100% of area). Eval: resize to 256, centre-crop 224 | Fixed CNN input size |
| Normalisation | ImageNet mean and standard deviation | Matches pretrained weights |
| Augmentation (train only) | Horizontal and vertical flip, rotation ±30°, random crop, brightness/contrast/saturation jitter, slight hue shift | Robustness to orientation, framing and lighting |
| Balancing | `WeightedRandomSampler` with weights 1/class count (alternative: class-weighted loss) | Prevent bias toward large classes |

Data leakage prevention is critical: PlantVillage contains repeated images, and many derived datasets contain augmented copies. If copies appear in both training and test sets, test accuracy measures memorisation instead of generalisation.

## 9. Model Architecture

**Backbone:** EfficientNet-B0 (Tan and Le, 2019), pretrained on ImageNet. It scales network depth, width and resolution together and reaches high accuracy with about 5.3 million parameters, so it runs on ordinary laptops. MobileNetV3-Large (Howard et al., 2019) and ResNet-50 (He et al., 2016) are selectable alternatives.

| Layer group | Output | Notes |
|---|---|---|
| Input | 3 × 224 × 224 | normalised RGB |
| EfficientNet-B0 feature blocks (MBConv + squeeze-and-excitation) | 1280 × 7 × 7 | pretrained; Grad-CAM attaches to the last block |
| Global average pooling | 1280 | also used as the feature vector for unknown-image detection |
| Dropout (p = 0.3) | 1280 | regularisation |
| Linear | N classes | N detected automatically from the dataset |
| Softmax with temperature T | N probabilities | T fitted after training |

```mermaid
flowchart LR
    I[Leaf image<br/>224x224x3] --> B[EfficientNet-B0<br/>feature extractor<br/>pretrained]
    B --> CAM[Last conv block<br/>1280x7x7]
    CAM --> P[Global avg pool<br/>1280-d features]
    P --> DR[Dropout 0.3]
    DR --> FC[Linear: 1280 to N]
    FC --> T[Softmax with temperature T]
    T --> OUT[Class probabilities]
    P --> OOD[Distance to class centroids]
    FC --> EN[Energy score]
    CAM -. gradients .-> GC[Grad-CAM heatmap]
```

**Unknown-image detection.** A classifier always outputs a probability distribution over known classes, even for a photo of a face. Three checks stop the system from giving a confident disease answer for such images:

1. **Image quality:** too small, too dark, overexposed, or blurry (variance of the Laplacian below a threshold).
2. **Feature distance:** cosine distance between the image's normalised feature vector and the nearest class centroid (centroids computed on training images). Images far from every class are unknown.
3. **Energy score** (Liu et al., 2020): E(x) = −T · log Σ exp(logit/T). In-distribution images have lower energy.

Thresholds are the 99th percentile of each score on the validation set, so about 1% of genuine validation leaves fall above each threshold. Finally, if the calibrated confidence is below 70%, the system says it cannot confidently identify the image.

**Calibration.** Temperature scaling (Guo et al., 2017) divides logits by a single scalar T fitted on the validation set by minimising negative log-likelihood. It does not change which class is predicted, only how confident the scores are. Expected calibration error (ECE) is reported before and after.

**Explainability.** Grad-CAM (Selvaraju et al., 2017) weights the last convolutional feature maps by the average gradient of the predicted class score, keeps positive values, upsamples to the image size and overlays it as a heatmap.

## 10. Training Process

| Setting | Value |
|---|---|
| Loss | Cross-entropy with label smoothing 0.1 |
| Optimiser | AdamW, weight decay 1e-4 |
| Stage 1 | 3 epochs, backbone frozen, learning rate 1e-3 |
| Stage 2 | up to 12 epochs, all layers, learning rate 1e-4 |
| Schedule | cosine annealing within each stage |
| Batch size | 32 (64 on a GPU with enough memory) |
| Mixed precision | automatic on CUDA GPUs |
| Model selection | best validation macro-F1 |
| Early stopping | 4 epochs without improvement in stage 2 |
| Seed | 42 |
| Hardware used | **[fill: e.g. Google Colab T4 GPU / your laptop CPU]** |
| Training time | **[fill]** |

Training curves are saved to `reports/training_curves.png` **[insert figure]**.

## 11. System Architecture

```mermaid
flowchart TB
    subgraph Presentation["Presentation layer (app.py, Gradio)"]
        UI1[Upload image] 
        UI2[Camera input]
        UI3[Result panel + info tabs + Grad-CAM]
    end
    subgraph Application["Application layer (src/predict.py)"]
        Q[Quality check<br/>OpenCV]
        PRE[Preprocessing<br/>torchvision transforms]
        CLS[Classifier inference<br/>PyTorch]
        CONF[Confidence + OOD check]
        GC[Grad-CAM<br/>src/gradcam.py]
    end
    subgraph Data["Data layer"]
        M[(models/best_model.pt<br/>weights, classes, T,<br/>centroids, thresholds)]
        KB[(data/disease_information.json)]
    end
    subgraph Offline["Offline pipeline"]
        DS[(dataset/raw)] --> SP[preprocess.py] --> TR[train.py] --> M
        M --> EV[evaluate.py] --> R[(reports/)]
    end
    UI1 --> Q
    UI2 --> Q
    Q --> PRE --> CLS --> CONF
    M --> CLS
    CONF --> KB
    CONF --> GC
    KB --> UI3
    GC --> UI3
    CONF --> UI3
```

### 11.1 Data flow diagram: Level 0 (context)

```mermaid
flowchart LR
    U[User] -- leaf image --> S((0. Plant Disease<br/>Detection System))
    S -- plant, condition, confidence,<br/>advice, heatmap or rejection message --> U
    A[Developer] -- dataset, disease information --> S
    S -- trained model, evaluation reports --> A
```

### 11.2 Data flow diagram: Level 1

```mermaid
flowchart LR
    U[User] -- image --> P1((1.0 Check<br/>image quality))
    P1 -- usable image --> P2((2.0 Preprocess))
    P1 -- quality problem --> U
    P2 -- tensor --> P3((3.0 Classify))
    D1[(D1 Trained model)] -- weights --> P3
    P3 -- logits, features --> P4((4.0 Confidence and<br/>unknown check))
    D1 -- T, centroids, thresholds --> P4
    P4 -- unknown / uncertain message --> U
    P4 -- confident class --> P5((5.0 Retrieve<br/>disease info))
    D2[(D2 Disease knowledge base)] -- symptoms, causes,<br/>treatment, prevention --> P5
    P4 -- class index --> P6((6.0 Grad-CAM))
    P5 -- information --> P7((7.0 Format result))
    P6 -- heatmap, overlay --> P7
    P7 -- result --> U
```

### 11.3 ER diagram

The deployed system has no user accounts, so it does not need a relational database. The conceptual data model below describes the knowledge base, the trained model's classes and an optional prediction log (useful if the system is extended to store history).

```mermaid
erDiagram
    PLANT ||--o{ DISEASE_CLASS : has
    DISEASE_CLASS ||--|| DISEASE_INFO : "described by"
    DISEASE_CLASS ||--o{ PREDICTION : "predicted as"
    IMAGE ||--o| PREDICTION : produces
    PLANT {
        string plant_name PK
        string aliases
    }
    DISEASE_CLASS {
        int class_index PK
        string folder_name
        string plant_name FK
        string disease_name
        bool is_healthy
    }
    DISEASE_INFO {
        string plant_name FK
        string disease_name
        string pathogen
        string symptoms
        string causes
        string treatment
        string prevention
    }
    IMAGE {
        string image_id PK
        datetime uploaded_at
        string source "upload or camera"
    }
    PREDICTION {
        string prediction_id PK
        string image_id FK
        int class_index FK
        float confidence
        string status "ok, uncertain, unknown, bad_quality"
    }
```

### 11.4 Sequence of one prediction

```mermaid
sequenceDiagram
    actor User
    participant UI as Gradio UI
    participant P as Predictor
    participant M as CNN model
    participant KB as Knowledge base
    User->>UI: Upload or capture leaf photo
    User->>UI: Click "Detect Disease"
    UI->>P: predict(image)
    P->>P: quality check
    P->>M: forward pass
    M-->>P: logits + features
    P->>P: calibrate, OOD check, threshold
    alt unknown or low quality or uncertain
        P-->>UI: rejection / uncertainty message
    else confident
        P->>KB: lookup(plant, disease)
        KB-->>P: symptoms, causes, treatment, prevention
        P->>M: Grad-CAM backward pass
        P-->>UI: result + heatmaps
    end
    UI-->>User: display result + disclaimer
```

## 12. Implementation

| Module | Responsibility |
|---|---|
| `config.py` | All paths, hyper-parameters and thresholds in one place |
| `src/utils.py` | GPU/CPU selection, seeding, parsing `Plant___Disease` names, knowledge-base lookup with aliases |
| `src/preprocess.py` | Dataset scanning, cleaning, hashing, grouped split, augmentation, data loaders, dataset merging |
| `src/model.py` | `PlantNet` transfer-learning model, checkpoint I/O, temperature scaling, energy and feature-distance scores |
| `src/train.py` | Two-stage training loop, mixed precision, early stopping, history plots, calibration and OOD fitting |
| `src/evaluate.py` | Test-set metrics, classification report, confusion matrix, per-plant accuracy, calibration error, OOD AUROC |
| `src/gradcam.py` | Grad-CAM with forward and gradient hooks; heatmap and overlay rendering with OpenCV |
| `src/predict.py` | End-to-end inference pipeline and command-line interface |
| `src/i18n.py` | All interface text in Bangla and English; Bangla numerals for confidence scores |
| `app.py` | Gradio interface (Bangla by default, `--lang en` for English): upload and camera tabs, result fields, info tabs, Grad-CAM row, clear button, disclaimer |
| `data/disease_information.json` | 62 disease entries for 19 crops in Bangla and English, Bangla plant names, and a healthy template |

Technology stack: Python 3.10+, PyTorch, Torchvision, OpenCV, Pillow, NumPy, Pandas, scikit-learn, Matplotlib, Gradio. Screenshots of the interface: **[insert]**.

## 13. Testing

| Test type | Method | Expected result | Actual |
|---|---|---|---|
| Unit: class parsing | `pytest` | `Corn_(maize)___Common_rust_` gives Corn / Common rust | **[pass/fail]** |
| Unit: knowledge base | `pytest` | all 38 PlantVillage classes have entries | **[pass/fail]** |
| Unit: quality check | `pytest` | dark, blurry and tiny images flagged | **[pass/fail]** |
| Integration | `pytest` end-to-end on synthetic data | split, train, evaluate, predict, Grad-CAM all run | **[pass/fail]** |
| Data leakage | assertion in `preprocess.py split` | no shared hash or group across splits | **[pass/fail]** |
| Model | `evaluate.py` on test split | metrics in Section 15 | see Section 15 |
| Unknown images | `evaluate.py --ood-dir` with faces, animals, objects, buildings | majority rejected | **[fill]%** rejected |
| Real-world | photos of real leaves taken by phone | record each prediction | **[fill table]** |
| UI | manual: upload, camera, clear, bad image, healthy leaf | correct messages shown | **[pass/fail]** |

## 14. Evaluation

Metrics (computed by `src/evaluate.py` on the held-out test split):

- **Accuracy:** fraction of test images predicted correctly.
- **Precision, recall and F1-score per class**, plus macro averages (every class weighted equally, important for an imbalanced dataset) and weighted averages.
- **Confusion matrix** (row-normalised) to see which diseases are confused.
- **Per-plant accuracy** and **plant-identification accuracy** (plant correct, ignoring disease).
- **Healthy vs diseased accuracy.**
- **Top-3 accuracy.**
- **Expected calibration error** before and after temperature scaling.
- **Coverage and selective accuracy:** share of test images that receive a confident answer, and accuracy on those.
- **OOD AUROC** for feature distance, energy and maximum softmax probability (with `--ood-dir`).

## 15. Results

Copy these from `reports/evaluation_report.md` and `reports/metrics.json` after running the evaluation. Do not round up or estimate.

| Metric | Value |
|---|---|
| Test images | [fill] |
| Accuracy | [fill] |
| Top-3 accuracy | [fill] |
| Macro precision / recall / F1 | [fill] / [fill] / [fill] |
| Plant identification accuracy | [fill] |
| Healthy vs diseased accuracy | [fill] |
| ECE before / after calibration | [fill] / [fill] |
| Confident coverage / accuracy on confident | [fill] / [fill] |
| Unknown images rejected | [fill] |

**Per-plant accuracy** (from `reports/per_plant_accuracy.csv`):

| Plant | Test images | Accuracy |
|---|---|---|
| Apple | [fill] | [fill] |
| Potato | [fill] | [fill] |
| Tomato | [fill] | [fill] |
| Corn | [fill] | [fill] |
| Grape | [fill] | [fill] |
| ... | | |

Insert: confusion matrix (`reports/confusion_matrix.png`), training curves, three Grad-CAM examples (one healthy, one diseased, one misclassified) and one rejected unknown image. Discuss the most frequent confusions listed in the report (for example diseases with similar spots on the same crop).

## 16. Limitations

1. PlantVillage images are taken under controlled conditions with plain backgrounds; accuracy on field photographs with soil, hands, multiple leaves and variable light is expected to be lower.
2. The model recognises only trained classes. New diseases, nutrient deficiencies, herbicide damage or multiple simultaneous diseases may be misclassified or rejected.
3. Unknown-image thresholds trade off rejecting genuine leaves against accepting unrelated images; no threshold is perfect.
4. A single image cannot capture symptoms on stems, roots or fruit that experts use for diagnosis.
5. Treatment information is general and must be adapted to local regulations and product availability.
6. Some crops listed in the knowledge base (rice, wheat, cotton and others) require additional datasets before the model can recognise them.

## 17. Future Work

- Train on more field images (PlantDoc, locally collected photos from farmers) and add a leaf detector/segmenter before classification.
- Mobile app with on-device inference (TorchScript or ONNX, quantised MobileNetV3).
- Bangla voice output and voice input for farmers who prefer not to read.
- Severity estimation (percentage of leaf area affected).
- Active learning: let experts confirm or correct predictions and retrain periodically.
- Location- and season-aware advice using weather data.
- Vision transformer backbones and test-time augmentation.

## 18. Conclusion

The project delivers a complete, extensible multi-plant disease identification system. Transfer learning with EfficientNet-B0 gives a compact and accurate classifier, while the leak-free split, calibrated confidence, unknown-image rejection and Grad-CAM explanations make its output more trustworthy than a plain classifier. Because classes are discovered from data and disease knowledge is stored separately, new crops and diseases can be added with minimal effort. The system is a decision-support tool that provides a fast preliminary identification and guidance; final diagnosis should be confirmed by agricultural experts.

## References

1. Hughes, D. P., and Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060.
2. Mohanty, S. P., Hughes, D. P., and Salathé, M. (2016). Using deep learning for image-based plant disease detection. Frontiers in Plant Science, 7, 1419.
3. Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., and Batra, N. (2020). PlantDoc: A dataset for visual plant disease detection. Proceedings of CoDS-COMAD 2020.
4. Tan, M., and Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. ICML.
5. He, K., Zhang, X., Ren, S., and Sun, J. (2016). Deep residual learning for image recognition. CVPR.
6. Howard, A., et al. (2019). Searching for MobileNetV3. ICCV.
7. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV.
8. Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML.
9. Hendrycks, D., and Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. ICLR.
10. Liu, W., Wang, X., Owens, J., and Li, Y. (2020). Energy-based out-of-distribution detection. NeurIPS.
