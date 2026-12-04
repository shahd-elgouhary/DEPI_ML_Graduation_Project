"""PyTorch Dataset and DataLoader utilities for Road Guardian."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from acquisition import acquire_dataset
import config
from preprocessing import (
    build_transforms,
    create_reproducible_splits,
    detect_duplicates,
    resolve_portable_path,
    validate_and_index_dataset,
)

LOGGER = logging.getLogger(__name__)


class CollisionDataset(Dataset):
    """PyTorch Dataset loading dashcam images and binary collision labels."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        transform: Optional[Callable] = None,
        base_dir: Path = config.PROJECT_ROOT,
    ) -> None:
        if "filepath" not in dataframe.columns or "label" not in dataframe.columns:
            raise ValueError("DataFrame must contain 'filepath' and 'label' columns.")
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform
        self.base_dir = base_dir

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.dataframe.iloc[idx]
        img_path = resolve_portable_path(str(row["filepath"]), base_dir=self.base_dir)
        label = int(row["label"])

        if not img_path.is_file():
            raise FileNotFoundError(f"Image file not found: {img_path}")

        try:
            with Image.open(img_path) as img:
                rgb_img = img.convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Failed to read image '{img_path}': {exc}") from exc

        if self.transform is not None:
            tensor = self.transform(rgb_img)
        else:
            _, default_eval = build_transforms()
            tensor = default_eval(rgb_img)

        return tensor, label


def load_split_dataframes(
    splits_dir: Path = config.SPLITS_OUTPUT_DIR,
    dataset_root: Optional[Path] = None,
    seed: int = config.RANDOM_SEED,
) -> Dict[str, pd.DataFrame]:
    """
    Load train/val/test split CSVs from `splits_dir`, or generate them if missing.
    """
    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    test_csv = splits_dir / "test.csv"

    if train_csv.is_file() and val_csv.is_file() and test_csv.is_file():
        LOGGER.info("Loaded existing splits from %s", splits_dir)
        return {
            "train": pd.read_csv(train_csv),
            "val": pd.read_csv(val_csv),
            "test": pd.read_csv(test_csv),
        }

    LOGGER.info("Split CSVs not found in %s; indexing dataset and creating splits.", splits_dir)
    resolved_root = dataset_root if dataset_root is not None else acquire_dataset()
    indexed_df = validate_and_index_dataset(resolved_root)
    indexed_df, _ = detect_duplicates(indexed_df)
    splits, _ = create_reproducible_splits(indexed_df, output_dir=splits_dir, seed=seed)
    return splits


def create_dataloaders(
    splits: Dict[str, pd.DataFrame],
    batch_size: int = config.DEFAULT_BATCH_SIZE,
    image_size: int = config.IMAGE_SIZE,
    mean: Tuple[float, float, float] = config.IMAGENET_MEAN,
    std: Tuple[float, float, float] = config.IMAGENET_STD,
    num_workers: int = config.DEFAULT_NUM_WORKERS,
    base_dir: Path = config.PROJECT_ROOT,
) -> Dict[str, DataLoader]:
    """
    Create PyTorch DataLoaders for train, val, and test splits.
    Augmentation is applied ONLY to training data; validation and test are deterministic.
    """
    train_transform, eval_transform = build_transforms(
        image_size=image_size,
        mean=mean,
        std=std,
    )
    pin_memory = torch.cuda.is_available()

    train_dataset = CollisionDataset(
        splits["train"], transform=train_transform, base_dir=base_dir
    )
    val_dataset = CollisionDataset(
        splits["val"], transform=eval_transform, base_dir=base_dir
    )
    test_dataset = CollisionDataset(
        splits["test"], transform=eval_transform, base_dir=base_dir
    )

    return {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
    }
