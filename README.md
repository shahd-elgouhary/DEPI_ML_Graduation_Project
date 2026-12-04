# Road Guardian — Computer Vision Collision Detection Module

Image-based binary collision classification module for **Road Guardian** (`No_Collision` = `0`, `Collision` = `1`) built with PyTorch and Torchvision transfer learning (**ResNet18** baseline, modularly extensible to **MobileNetV2**).

---

## Scope & System Context

Road Guardian consists of three components:
1. **CV Module (this repository):** Analyzes static dashcam/road images to classify `No_Collision` vs `Collision`.
2. **ML/DL Module:** Predicts road accident risk from weather, time, and location.
3. **NLP Module:** Generates readable incident reports combining outputs from the other modules.

> **Important Scope Boundary:** This baseline CV model performs **static image-based binary collision classification** only. It does **not** perform real-time video detection, temporal collision recognition, multi-object tracking, lane departure detection, or dangerous-driving behavior recognition.

---

## Project Structure

```text
DEPI_ML_Graduation_Project/
├── config.py               # Centralized paths, seeds, transforms, and training hyperparameters
├── acquisition.py          # Dataset discovery, kagglehub / Kaggle API download, and layout inspection
├── preprocessing.py        # Image validation, SHA-256 & dHash duplicate detection, stratified group splitting, transforms
├── eda.py                  # Full EDA pipeline, charts, corruption/duplicate reports, and split generation
├── dataset.py              # PyTorch CollisionDataset and train/val/test DataLoader factory
├── models.py               # Modular model builder (ResNet18 / MobileNetV2), checkpointing, and predict_image()
├── train.py                # Smoke-test (500 images) and full-dataset training script
├── evaluate.py             # Held-out test evaluation, confusion matrix, training curves, and safety metrics
├── requirements.txt        # Python dependencies
├── tests/
│   └── test_pipeline.py    # End-to-end verification tests on synthetic data
├── data/raw/               # Extracted original Kaggle dataset (kept unmodified)
├── outputs/
│   ├── eda/                # EDA charts, index, corrupted/duplicate reports, and summary
│   ├── splits/             # Reproducible train.csv, val.csv, test.csv, and split_summary.json
│   ├── smoke_test/         # 500-image pipeline verification artifacts
│   ├── evaluation/         # Confusion matrix, loss/accuracy curves, and test metrics
│   └── logs/               # Training logs and run summaries
└── baseline_cv.pt          # Best full-dataset trained model checkpoint
```

---

## Setup Instructions

### 1. Python Environment
Inspect your environment before installing packages to avoid unnecessary upgrades:
```powershell
python --version
pip install -r requirements.txt
```
> **GPU Note:** The pipeline automatically uses CUDA when `torch.cuda.is_available()` is `True`, and falls back to CPU otherwise.

### 2. Dataset Acquisition (`kagglehub` or Kaggle API)
Dataset: [Car Crash or Collision Prediction Dataset](https://www.kaggle.com/datasets/mdfahimbinamin/car-crash-or-collision-prediction-dataset) (`mdfahimbinamin/car-crash-or-collision-prediction-dataset`).

`acquisition.py` automatically handles dataset download via `kagglehub` (no credentials required for public datasets) and falls back to the `kaggle` CLI API if needed:
```powershell
python acquisition.py
```
If using the `kaggle` CLI fallback:
1. Sign in to Kaggle -> **Account** -> **Settings** -> **API** -> **Create New Token** to download `kaggle.json`.
2. Place `kaggle.json` in `%USERPROFILE%\.kaggle\kaggle.json` (or set `KAGGLE_USERNAME` and `KAGGLE_KEY`).

> **Observed Dataset Layout:** Instead of `Collision/` and `No_Collision/` folders, the downloaded dataset contains two byte-identical subdirectories (`archive/` and `Compressed/`), each with `dataset_database.xlsx` (`10,000` rows: `8,007` `'n'` / `No_Collision`, `1,993` `'y'` / `Collision`) and `dataset/*.jpg`. `acquisition.py` detects and skips the duplicate `Compressed/` mirror automatically and indexes the canonical `archive/` set without modifying any original files.

---

## Execution Workflow

### Step 1: Run EDA & Create Reproducible Splits
Inspects directory layout, validates every image without modifying originals, detects corrupted files, identifies exact (SHA-256) and perceptual (dHash) duplicates, saves charts/reports under `outputs/eda/`, and creates leakage-free stratified 70/15/15 splits under `outputs/splits/`:
```powershell
python eda.py
```

### Step 2: Run the 500-Image Pipeline Smoke Test
Verifies image loading, preprocessing, DataLoaders, forward pass, loss computation, backpropagation, parameter updates, validation, and checkpoint saving/reloading on a balanced subset of up to 500 images:
```powershell
python train.py --smoke-test --epochs 4
```
Smoke-test outputs are saved separately under `outputs/smoke_test/` so `baseline_cv.pt` is never overwritten.

### Step 3: Full-Dataset Baseline Training (ResNet18)
Trains ResNet18 pretrained on ImageNet with `CrossEntropyLoss`, `AdamW`, `ReduceLROnPlateau` scheduling, and early stopping, saving the best checkpoint to `baseline_cv.pt`:
```powershell
python train.py --arch resnet18 --epochs 6 --batch-size 32 --lr 1e-4 --optimizer adamw --patience 3 --num-workers 4
```
To compare **MobileNetV2** later without rewriting the pipeline:
```powershell
python train.py --arch mobilenet_v2 --checkpoint-path mobilenet_v2_cv.pt
```

### Step 4: Evaluate on the Held-Out Test Set
Evaluates `baseline_cv.pt` on `outputs/splits/test.csv` and writes the confusion matrix, loss/accuracy curves, per-class metrics (highlighting `Collision` recall), and classification report under `outputs/evaluation/`:
```powershell
python evaluate.py --checkpoint baseline_cv.pt --num-workers 4
```

### Step 5: Inference Integration Example
```python
from pathlib import Path
from models import predict_image

result = predict_image(Path("path/to/frame.jpg"), checkpoint_path=Path("baseline_cv.pt"))
print(result)
# {'predicted_label': 1, 'predicted_class': 'Collision', 'collision_probability': ..., ...}
```

---

## Automated Verification Tests
Run the synthetic end-to-end test suite:
```powershell
pytest -v
```
