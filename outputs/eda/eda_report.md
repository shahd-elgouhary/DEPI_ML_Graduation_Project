# Road Guardian — Exploratory Data Analysis (EDA) Report

## 1. Dataset Overview
- **Dataset Root:** `D:\Projects\DEPI_ML_Graduation_Project\data\raw`
- **Total Discovered Files:** 10000
- **Total Valid Readable Images:** 10000
- **Corrupted / Unreadable / Unsupported Files:** 0

### Directory Structure
```text
./ (1 files, 1 subdirs)
  versions/ (0 files, 1 subdirs)
    3/ (0 files, 2 subdirs)
      Compressed/ (1 files, 1 subdirs)
        dataset/ (10000 files, 0 subdirs)
      archive/ (1 files, 1 subdirs)
        dataset/ (10000 files, 0 subdirs)
```

## 2. Class Distribution & Imbalance
| Class | Label | All Files | Valid Images | Valid Share |
| --- | --- | ---: | ---: | ---: |
| `No_Collision` | 0 | 8007 | 8007 | 80.07% |
| `Collision` | 1 | 1993 | 1993 | 19.93% |

- **Majority-to-Minority Imbalance Ratio:** 4.0176

## 3. Image Formats & Dimensions
- **PIL Formats:** {'JPEG': 10000}
- **File Extensions:** {'.jpg': 10000}
- **Width (px):** {'min': 1280.0, 'median': 1280.0, 'mean': 1280.0, 'max': 1280.0, 'std': 0.0}
- **Height (px):** {'min': 720.0, 'median': 720.0, 'mean': 720.0, 'max': 720.0, 'std': 0.0}
- **Aspect Ratio (W/H):** {'min': 1.7778, 'median': 1.7778, 'mean': 1.7778, 'max': 1.7778, 'std': 0.0}

## 4. Data Integrity & Duplicate Analysis
- **Exact Duplicate Groups (SHA-256):** 2
- **Extra Exact Duplicate Files:** 2
- **Perceptual Duplicate Groups (dHash <= 4 bits):** 16
- **Extra Perceptual Near-Duplicate Files:** 37
- **Cross-Class Duplicate Clusters:** 4

### Handling Policy
- **Original Files:** Original dataset files are never modified or deleted.
- **Corrupted Files:** Logged in corrupted_images.csv and excluded from train/val/test splits.
- **Exact Duplicates:** Detected via SHA-256; canonical copy retained and extra exact copies logged in duplicates_report.csv and excluded from splits to prevent leakage and metric inflation.
- **Perceptual Duplicates:** Detected via 64-bit dHash (Hamming distance <= 4); grouped via duplicate_group_id so near-duplicate clusters never span multiple splits.

## 5. Generated Artifacts
- `class_distribution.png`
- `image_dimensions.png`
- `aspect_ratio_distribution.png`
- `sample_grid.png`
- `dataset_index.csv`
- `corrupted_images.csv`
- `duplicates_report.csv`
- `eda_summary.json`
