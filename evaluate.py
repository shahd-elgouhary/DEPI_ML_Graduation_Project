"""Held-out test set evaluation and visualization for Road Guardian."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import CollisionDataset
from models import load_checkpoint
from preprocessing import build_transforms

LOGGER = logging.getLogger(__name__)
sns.set_theme(style="whitegrid", context="notebook")


def _plot_confusion_matrix(
    cm: np.ndarray, class_names: List[str], output_path: Path
) -> None:
    """Plot and save annotated confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    annotations = np.empty_like(cm, dtype=object)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            annotations[r, c] = f"{cm[r, c]}\n({cm_norm[r, c] * 100:.1f}%)"

    sns.heatmap(
        cm,
        annot=annotations,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
    )
    ax.set_title("Road Guardian — Test Set Confusion Matrix", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_training_curves(history: Dict[str, Any], output_dir: Path) -> None:
    """Save training/validation loss and accuracy curves if history is available."""
    epochs = history.get("epoch", [])
    if not epochs:
        LOGGER.warning("No training history found in checkpoint; skipping curve plots.")
        return

    # Loss curves
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["train_loss"], marker="o", label="Train Loss", color="#2563eb")
    ax.plot(epochs, history["val_loss"], marker="s", label="Validation Loss", color="#dc2626")
    ax.set_title("Training vs Validation Loss", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "loss_curves.png", dpi=150)
    plt.close(fig)

    # Accuracy curves
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["train_accuracy"], marker="o", label="Train Accuracy", color="#16a34a")
    ax.plot(epochs, history["val_accuracy"], marker="s", label="Validation Accuracy", color="#ea580c")
    if "val_collision_recall" in history:
        ax.plot(
            epochs,
            history["val_collision_recall"],
            marker="^",
            linestyle="--",
            label="Val Collision Recall",
            color="#7c3aed",
        )
    ax.set_title("Training vs Validation Accuracy", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_curves.png", dpi=150)
    plt.close(fig)


def _write_evaluation_markdown(
    metrics: Dict[str, Any],
    report_text: str,
    output_path: Path,
) -> None:
    """Write a concise, safety-focused evaluation summary report."""
    cm = metrics["confusion_matrix"]
    collision_metrics = metrics["per_class"]["Collision"]
    no_collision_metrics = metrics["per_class"]["No_Collision"]

    lines = [
        "# Road Guardian — Test Set Evaluation Summary",
        "",
        f"- **Checkpoint:** `{metrics['checkpoint_path']}`",
        f"- **Architecture:** `{metrics['architecture']}`",
        f"- **Test Samples:** {metrics['num_test_samples']}",
        "",
        "## Overall Metrics",
        f"- **Accuracy:** {metrics['accuracy']:.4f}",
        f"- **Macro Precision:** {metrics['macro_precision']:.4f}",
        f"- **Macro Recall:** {metrics['macro_recall']:.4f}",
        f"- **Macro F1-Score:** {metrics['macro_f1']:.4f}",
        f"- **Weighted F1-Score:** {metrics['weighted_f1']:.4f}",
        "",
        "## Safety-Critical Focus: `Collision` Class (Label = 1)",
        f"- **Collision Recall (Sensitivity):** {collision_metrics['recall']:.4f}",
        f"- **Collision Precision:** {collision_metrics['precision']:.4f}",
        f"- **Collision F1-Score:** {collision_metrics['f1_score']:.4f}",
        f"- **Missed Collisions (False Negatives):** {metrics['false_negatives']}",
        f"- **False Alarms (False Positives):** {metrics['false_positives']}",
        "",
        "## Per-Class Summary",
        "| Class | Precision | Recall | F1-Score | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| `No_Collision` (0) | {no_collision_metrics['precision']:.4f} | "
        f"{no_collision_metrics['recall']:.4f} | {no_collision_metrics['f1_score']:.4f} | "
        f"{no_collision_metrics['support']} |",
        f"| `Collision` (1) | {collision_metrics['precision']:.4f} | "
        f"{collision_metrics['recall']:.4f} | {collision_metrics['f1_score']:.4f} | "
        f"{collision_metrics['support']} |",
        "",
        "## Confusion Matrix (rows = true, cols = predicted)",
        f"- `[[TN={cm[0][0]}, FP={cm[0][1]}], [FN={cm[1][0]}, TP={cm[1][1]}]]`",
        "",
        "## Classification Report",
        "```text",
        report_text.strip(),
        "```",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


@torch.no_grad()
def evaluate_model(
    checkpoint_path: Path = config.CHECKPOINT_PATH,
    test_csv: Path = config.SPLITS_OUTPUT_DIR / "test.csv",
    output_dir: Path = config.EVAL_OUTPUT_DIR,
    batch_size: int = config.DEFAULT_BATCH_SIZE,
    num_workers: int = config.DEFAULT_NUM_WORKERS,
    base_dir: Path = config.PROJECT_ROOT,
    history_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluate a saved checkpoint on the held-out test split and save artifacts."""
    if not test_csv.is_file():
        raise FileNotFoundError(
            f"Test split CSV not found at {test_csv}. Run EDA/splitting or training first."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    device = config.get_device()
    model, checkpoint = load_checkpoint(checkpoint_path, device=device)

    image_size = int(checkpoint.get("image_size", config.IMAGE_SIZE))
    mean = tuple(checkpoint.get("normalize_mean", config.IMAGENET_MEAN))
    std = tuple(checkpoint.get("normalize_std", config.IMAGENET_STD))
    idx_to_class = {
        int(k): v for k, v in checkpoint.get("idx_to_class", config.IDX_TO_CLASS).items()
    }
    class_names = [idx_to_class[0], idx_to_class[1]]

    _, eval_transform = build_transforms(image_size=image_size, mean=mean, std=std)
    test_df = pd.read_csv(test_csv)
    if test_df.empty:
        raise ValueError(f"Test split CSV is empty: {test_csv}")

    test_dataset = CollisionDataset(test_df, transform=eval_transform, base_dir=base_dir)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    all_targets: List[int] = []
    all_preds: List[int] = []
    all_probs_collision: List[float] = []

    for images, targets in tqdm(test_loader, desc="Evaluate", leave=False):
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)

        all_targets.extend(targets.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_probs_collision.extend(probs[:, 1].cpu().tolist())

    y_true = np.array(all_targets, dtype=int)
    y_pred = np.array(all_preds, dtype=int)

    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    report_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    metrics = {
        "checkpoint_path": str(checkpoint_path),
        "architecture": checkpoint.get("architecture", "unknown"),
        "test_csv": str(test_csv),
        "num_test_samples": int(len(y_true)),
        "accuracy": round(acc, 6),
        "macro_precision": round(float(macro_p), 6),
        "macro_recall": round(float(macro_r), 6),
        "macro_f1": round(float(macro_f1), 6),
        "weighted_precision": round(float(weighted_p), 6),
        "weighted_recall": round(float(weighted_r), 6),
        "weighted_f1": round(float(weighted_f1), 6),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "confusion_matrix": cm.tolist(),
        "per_class": {
            class_names[i]: {
                "label": i,
                "precision": round(float(per_p[i]), 6),
                "recall": round(float(per_r[i]), 6),
                "f1_score": round(float(per_f1[i]), 6),
                "support": int(per_sup[i]),
            }
            for i in range(2)
        },
        "best_val_metrics": checkpoint.get("best_val_metrics", {}),
    }

    # Save predictions table
    pred_df = test_df.copy()
    pred_df["predicted_label"] = y_pred
    pred_df["predicted_class"] = [idx_to_class[int(p)] for p in y_pred]
    pred_df["collision_probability"] = np.round(all_probs_collision, 6)
    pred_df["is_correct"] = pred_df["label"].astype(int) == pred_df["predicted_label"]
    pred_df.to_csv(output_dir / "test_predictions.csv", index=False)

    # Save charts and reports
    _plot_confusion_matrix(cm, class_names, output_dir / "confusion_matrix.png")

    history = checkpoint.get("history", {})
    arch_name = checkpoint.get("architecture", config.DEFAULT_ARCHITECTURE)
    candidate_history_path = history_json or (config.LOGS_DIR / f"training_summary_{arch_name}.json")
    if candidate_history_path.is_file():
        try:
            summary_payload = json.loads(candidate_history_path.read_text(encoding="utf-8"))
            logged_history = summary_payload.get("history", {})
            if len(logged_history.get("epoch", [])) >= len(history.get("epoch", [])):
                history = logged_history
        except Exception as exc:
            LOGGER.warning("Could not load history from %s: %s", candidate_history_path, exc)

    _plot_training_curves(history, output_dir)

    with (output_dir / "evaluation_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    (output_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")
    _write_evaluation_markdown(metrics, report_text, output_dir / "evaluation_summary.md")

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained Road Guardian model checkpoint on the test split."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=config.CHECKPOINT_PATH,
        help="Path to model checkpoint (.pt).",
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=config.SPLITS_OUTPUT_DIR / "test.csv",
        help="Path to held-out test split CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.EVAL_OUTPUT_DIR,
        help="Directory to write evaluation plots and metrics.",
    )
    parser.add_argument("--batch-size", type=int, default=config.DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=config.DEFAULT_NUM_WORKERS)
    parser.add_argument(
        "--history-json",
        type=Path,
        default=None,
        help="Optional training summary JSON containing full epoch history for curve plots.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    try:
        results = evaluate_model(
            checkpoint_path=args.checkpoint,
            test_csv=args.test_csv,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            history_json=args.history_json,
        )
        print(json.dumps(results, indent=2))
    except (FileNotFoundError, RuntimeError, ValueError) as err:
        print(f"[EVALUATION ERROR]\n{err}")
        raise SystemExit(1)
