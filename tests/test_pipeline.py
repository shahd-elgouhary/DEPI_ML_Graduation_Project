"""End-to-end verification tests for the Road Guardian CV pipeline."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image
import pytest

import config
from dataset import create_dataloaders
from eda import run_eda
from evaluate import evaluate_model
from models import build_model, load_checkpoint, predict_image
from preprocessing import (
    create_reproducible_splits,
    create_smoke_test_splits,
    detect_duplicates,
    validate_and_index_dataset,
)
from train import train_model


def _create_synthetic_dataset(root: Path) -> Path:
    """Create a small realistic synthetic dataset with duplicates and 1 corrupted file."""
    rng = np.random.default_rng(123)
    collision_dir = root / "nested_dataset" / "Collision"
    no_collision_dir = root / "nested_dataset" / "No_Collision"
    collision_dir.mkdir(parents=True, exist_ok=True)
    no_collision_dir.mkdir(parents=True, exist_ok=True)

    # Create 15 distinct images per class with varied sizes and formats
    for i in range(15):
        h = 160 + (i % 4) * 30
        w = 200 + (i % 3) * 40
        arr_c = rng.integers(120, 255, size=(h, w, 3), dtype=np.uint8)
        arr_nc = rng.integers(0, 120, size=(h, w, 3), dtype=np.uint8)
        ext = ".png" if i % 3 == 0 else ".jpg"
        Image.fromarray(arr_c).save(collision_dir / f"col_{i:02d}{ext}")
        Image.fromarray(arr_nc).save(no_collision_dir / f"nocol_{i:02d}{ext}")

    # Add 1 exact duplicate in Collision
    src_bytes = (collision_dir / "col_01.jpg").read_bytes()
    (collision_dir / "col_01_exact_dup.jpg").write_bytes(src_bytes)

    # Add 1 perceptual near-duplicate (1-pixel tweak) in No_Collision
    with Image.open(no_collision_dir / "nocol_02.jpg") as img:
        arr = np.array(img.convert("RGB"))
        arr[0, 0] = [255, 255, 255]
        Image.fromarray(arr).save(no_collision_dir / "nocol_02_near_dup.png")

    # Add 1 corrupted file and 1 unsupported extension
    (collision_dir / "corrupted_bad.jpg").write_bytes(b"not-a-valid-jpeg-stream")
    (no_collision_dir / "notes.txt").write_text("metadata", encoding="utf-8")

    return root


def test_eda_duplicates_corrupted_and_leakage_free_splits(tmp_path: Path) -> None:
    dataset_root = _create_synthetic_dataset(tmp_path / "raw")
    eda_dir = tmp_path / "outputs" / "eda"
    splits_dir = tmp_path / "outputs" / "splits"

    summary = run_eda(
        dataset_root=dataset_root,
        eda_output_dir=eda_dir,
        splits_output_dir=splits_dir,
        create_splits=True,
    )

    # 30 valid distinct + 1 exact dup + 1 near dup = 32 valid; + 1 corrupted + 1 txt = 34 total
    assert summary["total_discovered_files"] == 34
    assert summary["total_valid_images"] == 32
    assert summary["total_corrupted_or_unreadable"] == 2
    assert summary["duplicates"]["exact_duplicate_extra_files"] >= 1

    # Verify required EDA artifacts exist
    for filename in (
        "class_distribution.png",
        "image_dimensions.png",
        "aspect_ratio_distribution.png",
        "sample_grid.png",
        "eda_summary.json",
        "eda_report.md",
        "corrupted_images.csv",
        "duplicates_report.csv",
    ):
        assert (eda_dir / filename).is_file(), f"Missing EDA artifact: {filename}"

    # Verify split files and zero cross-split leakage
    for split_file in ("train.csv", "val.csv", "test.csv", "split_summary.json"):
        assert (splits_dir / split_file).is_file()

    assert summary["split_summary"]["leakage_checks"] == {
        "filepath_disjoint": True,
        "sha256_disjoint": True,
        "duplicate_group_disjoint": True,
    }


def test_smoke_train_evaluate_and_inference(tmp_path: Path) -> None:
    dataset_root = _create_synthetic_dataset(tmp_path / "raw")
    splits_dir = tmp_path / "outputs" / "splits"
    eval_dir = tmp_path / "outputs" / "evaluation"
    log_dir = tmp_path / "outputs" / "logs"
    ckpt_path = tmp_path / "smoke_test.pt"

    indexed = validate_and_index_dataset(dataset_root)
    indexed, _ = detect_duplicates(indexed)
    splits, _ = create_reproducible_splits(indexed, output_dir=splits_dir)

    # Verify DataLoader tensors and RGB 224x224 normalization shape
    smoke_splits = create_smoke_test_splits(
        splits["train"], splits["val"], splits["test"], max_samples=24
    )
    loaders = create_dataloaders(smoke_splits, batch_size=4, num_workers=0)
    batch_x, batch_y = next(iter(loaders["train"]))
    assert batch_x.shape[1:] == (3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    assert set(batch_y.tolist()).issubset({0, 1})

    # Run smoke training (pretrained=False in unit test to avoid network dependency)
    train_summary = train_model(
        architecture="resnet18",
        epochs=3,
        batch_size=4,
        learning_rate=1e-3,
        pretrained=False,
        smoke_test=True,
        max_samples=24,
        checkpoint_path=ckpt_path,
        splits_dir=splits_dir,
        log_dir=log_dir,
    )
    assert ckpt_path.is_file()
    assert train_summary["parameter_update_verified"] is True
    assert train_summary["checkpoint_verified_reload"] is True

    _, payload = load_checkpoint(ckpt_path)
    assert payload["architecture"] == "resnet18"
    assert payload["class_to_idx"] == {"No_Collision": 0, "Collision": 1}
    assert payload["image_size"] == 224

    # Evaluate on held-out test CSV
    eval_metrics = evaluate_model(
        checkpoint_path=ckpt_path,
        test_csv=splits_dir / "test.csv",
        output_dir=eval_dir,
        batch_size=4,
        num_workers=0,
    )
    assert 0.0 <= eval_metrics["accuracy"] <= 1.0
    assert "Collision" in eval_metrics["per_class"]
    for artifact in (
        "confusion_matrix.png",
        "loss_curves.png",
        "accuracy_curves.png",
        "evaluation_metrics.json",
        "evaluation_summary.md",
        "classification_report.txt",
    ):
        assert (eval_dir / artifact).is_file(), f"Missing eval artifact: {artifact}"

    # Verify single-image inference helper
    sample_path = next((dataset_root / "nested_dataset" / "Collision").glob("col_00*"))
    pred = predict_image(sample_path, checkpoint_path=ckpt_path)
    assert pred["predicted_class"] in ("No_Collision", "Collision")
    assert abs(pred["collision_probability"] + pred["no_collision_probability"] - 1.0) < 1e-4


def test_modular_mobilenet_v2_support() -> None:
    model = build_model(architecture="mobilenet_v2", num_classes=2, pretrained=False)
    assert model.classifier[1].out_features == 2
    with pytest.raises(ValueError):
        build_model(architecture="unknown_arch", pretrained=False)
