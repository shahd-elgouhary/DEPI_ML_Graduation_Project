"""Centralized configuration for the Road Guardian Computer Vision module."""

from pathlib import Path
import os
import random
from typing import Dict, Tuple

import numpy as np
import torch

# Base paths (resolved dynamically without hardcoded absolute paths)
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
EDA_OUTPUT_DIR: Path = OUTPUTS_DIR / "eda"
SPLITS_OUTPUT_DIR: Path = OUTPUTS_DIR / "splits"
EVAL_OUTPUT_DIR: Path = OUTPUTS_DIR / "evaluation"
SMOKE_TEST_OUTPUT_DIR: Path = OUTPUTS_DIR / "smoke_test"
LOGS_DIR: Path = OUTPUTS_DIR / "logs"

CHECKPOINT_PATH: Path = PROJECT_ROOT / "baseline_cv.pt"
SMOKE_TEST_CHECKPOINT_PATH: Path = SMOKE_TEST_OUTPUT_DIR / "smoke_test_cv.pt"

# Dataset configuration
KAGGLE_DATASET_SLUG: str = (
    "mdfahimbinamin/car-crash-or-collision-prediction-dataset"
)
CLASS_TO_IDX: Dict[str, int] = {
    "No_Collision": 0,
    "Collision": 1,
}
IDX_TO_CLASS: Dict[int, str] = {idx: name for name, idx in CLASS_TO_IDX.items()}
CLASS_NAMES: Tuple[str, ...] = ("No_Collision", "Collision")

SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
)

# Preprocessing & duplicate detection
IMAGE_SIZE: int = 224
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
PERCEPTUAL_HASH_SIZE: int = 8
PERCEPTUAL_HASH_THRESHOLD: int = 4  # Hamming distance <= 4 out of 64 bits

# Reproducibility & splitting
RANDOM_SEED: int = 42
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# Training hyperparameters
DEFAULT_ARCHITECTURE: str = "resnet18"
SUPPORTED_ARCHITECTURES: Tuple[str, ...] = ("resnet18", "mobilenet_v2")
DEFAULT_BATCH_SIZE: int = 32
DEFAULT_EPOCHS: int = 15
DEFAULT_LEARNING_RATE: float = 1e-4
DEFAULT_WEIGHT_DECAY: float = 1e-4
DEFAULT_OPTIMIZER: str = "adamw"
DEFAULT_EARLY_STOPPING_PATIENCE: int = 5
DEFAULT_NUM_WORKERS: int = 0 if os.name == "nt" else 2

# 500-image pipeline verification defaults
SMOKE_TEST_MAX_SAMPLES: int = 500
SMOKE_TEST_EPOCHS: int = 4
SMOKE_TEST_BATCH_SIZE: int = 16


def get_device() -> torch.device:
    """Return CUDA device when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_directories() -> None:
    """Create required workspace directories if they do not exist."""
    for directory in (
        DATA_DIR,
        RAW_DATA_DIR,
        OUTPUTS_DIR,
        EDA_OUTPUT_DIR,
        SPLITS_OUTPUT_DIR,
        EVAL_OUTPUT_DIR,
        SMOKE_TEST_OUTPUT_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
