"""Training pipeline for Road Guardian binary collision detection."""

from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from tqdm import tqdm

import config
from dataset import create_dataloaders, load_split_dataframes
from models import build_model, load_checkpoint, save_checkpoint
from preprocessing import create_smoke_test_splits

LOGGER = logging.getLogger(__name__)


def _configure_file_logger(log_path: Path) -> None:
    """Attach a file handler so training logs are persisted on disk."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        if isinstance(handler, logging.FileHandler) and Path(handler.baseFilename) == log_path.resolve():
            return
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    )
    root_logger.addHandler(file_handler)


def _compute_batch_confusion(
    preds: torch.Tensor, targets: torch.Tensor
) -> Tuple[int, int, int, int]:
    """Return (tp, fp, tn, fn) treating label 1 (Collision) as positive."""
    tp = int(((preds == 1) & (targets == 1)).sum().item())
    fp = int(((preds == 1) & (targets == 0)).sum().item())
    tn = int(((preds == 0) & (targets == 0)).sum().item())
    fn = int(((preds == 0) & (targets == 1)).sum().item())
    return tp, fp, tn, fn


def _run_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    phase: str = "train",
    verify_param_update: bool = False,
) -> Tuple[Dict[str, float], bool]:
    """Run one training or validation epoch and return metrics + param-update flag."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    total_samples = 0
    tp = fp = tn = fn = 0
    params_updated = False

    initial_param_snapshot: Optional[torch.Tensor] = None
    if is_train and verify_param_update:
        for param in model.parameters():
            if param.requires_grad:
                initial_param_snapshot = param.detach().clone()
                break

    progress = tqdm(dataloader, desc=f"{phase:<5}", leave=False)
    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch_idx, (images, targets) in enumerate(progress):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, targets)

            if is_train:
                loss.backward()
                optimizer.step()
                if verify_param_update and batch_idx == 0 and initial_param_snapshot is not None:
                    for param in model.parameters():
                        if param.requires_grad:
                            delta = float((param.detach() - initial_param_snapshot).abs().max().item())
                            params_updated = delta > 0.0
                            break

            batch_size = targets.size(0)
            running_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = torch.argmax(outputs, dim=1)
            btp, bfp, btn, bfn = _compute_batch_confusion(preds, targets)
            tp += btp
            fp += bfp
            tn += btn
            fn += bfn

            current_acc = (tp + tn) / max(total_samples, 1)
            progress.set_postfix(loss=f"{running_loss / max(total_samples, 1):.4f}", acc=f"{current_acc:.4f}")

    avg_loss = running_loss / max(total_samples, 1)
    accuracy = (tp + tn) / max(total_samples, 1)
    collision_precision = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
    collision_recall = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
    collision_f1 = (
        2 * collision_precision * collision_recall / (collision_precision + collision_recall)
        if (collision_precision + collision_recall) > 0
        else 0.0
    )

    metrics = {
        "loss": round(avg_loss, 6),
        "accuracy": round(accuracy, 6),
        "collision_precision": round(collision_precision, 6),
        "collision_recall": round(collision_recall, 6),
        "collision_f1": round(collision_f1, 6),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }
    return metrics, params_updated


def train_model(
    architecture: str = config.DEFAULT_ARCHITECTURE,
    epochs: int = config.DEFAULT_EPOCHS,
    batch_size: int = config.DEFAULT_BATCH_SIZE,
    learning_rate: float = config.DEFAULT_LEARNING_RATE,
    weight_decay: float = config.DEFAULT_WEIGHT_DECAY,
    optimizer_name: str = config.DEFAULT_OPTIMIZER,
    scheduler_name: str = "plateau",
    early_stopping_patience: int = config.DEFAULT_EARLY_STOPPING_PATIENCE,
    num_workers: int = config.DEFAULT_NUM_WORKERS,
    seed: int = config.RANDOM_SEED,
    pretrained: bool = True,
    smoke_test: bool = False,
    max_samples: int = config.SMOKE_TEST_MAX_SAMPLES,
    checkpoint_path: Optional[Path] = None,
    splits_dir: Path = config.SPLITS_OUTPUT_DIR,
    dataset_root: Optional[Path] = None,
    log_dir: Path = config.LOGS_DIR,
) -> Dict[str, Any]:
    """
    Train a Road Guardian classification model and save the best checkpoint.
    Supports both 500-image smoke-test verification and full-dataset training.
    """
    config.ensure_directories()
    config.set_seed(seed)
    device = config.get_device()

    run_mode = "smoke_test" if smoke_test else "full_train"
    target_checkpoint = checkpoint_path or (
        config.SMOKE_TEST_CHECKPOINT_PATH if smoke_test else config.CHECKPOINT_PATH
    )
    _configure_file_logger(log_dir / f"{run_mode}_{architecture}.log")

    LOGGER.info(
        "Starting %s | arch=%s | device=%s | epochs=%d | batch_size=%d | lr=%g | optimizer=%s",
        run_mode,
        architecture,
        device,
        epochs,
        batch_size,
        learning_rate,
        optimizer_name,
    )

    splits = load_split_dataframes(
        splits_dir=splits_dir,
        dataset_root=dataset_root,
        seed=seed,
    )
    if smoke_test:
        splits = create_smoke_test_splits(
            splits["train"],
            splits["val"],
            splits["test"],
            max_samples=max_samples,
            seed=seed,
        )
        LOGGER.info(
            "Smoke-test subset sizes (max %d): train=%d, val=%d, test=%d",
            max_samples,
            len(splits["train"]),
            len(splits["val"]),
            len(splits["test"]),
        )
    else:
        LOGGER.info(
            "Full dataset split sizes: train=%d, val=%d, test=%d",
            len(splits["train"]),
            len(splits["val"]),
            len(splits["test"]),
        )

    dataloaders = create_dataloaders(
        splits,
        batch_size=batch_size,
        image_size=config.IMAGE_SIZE,
        mean=config.IMAGENET_MEAN,
        std=config.IMAGENET_STD,
        num_workers=num_workers,
    )

    model = build_model(
        architecture=architecture,
        num_classes=len(config.CLASS_TO_IDX),
        pretrained=pretrained,
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    opt_key = optimizer_name.lower().strip()
    if opt_key == "adamw":
        optimizer: torch.optim.Optimizer = AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
    elif opt_key == "adam":
        optimizer = Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Use 'adam' or 'adamw'.")

    sched_key = scheduler_name.lower().strip()
    if sched_key == "plateau":
        scheduler: Any = ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )
    elif sched_key == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    else:
        raise ValueError(f"Unsupported scheduler '{scheduler_name}'. Use 'plateau' or 'cosine'.")

    training_config = {
        "run_mode": run_mode,
        "architecture": architecture,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "optimizer": opt_key,
        "scheduler": sched_key,
        "early_stopping_patience": early_stopping_patience,
        "seed": seed,
        "pretrained": pretrained,
        "device": str(device),
        "split_counts": {k: int(len(v)) for k, v in splits.items()},
    }

    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_collision_recall": [],
        "val_collision_f1": [],
        "learning_rate": [],
    }

    best_val_loss = float("inf")
    best_val_metrics: Dict[str, Any] = {}
    best_state_dict = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    parameter_update_verified = False

    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_metrics, updated = _run_epoch(
            model=model,
            dataloader=dataloaders["train"],
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            phase=f"Train E{epoch}",
            verify_param_update=(epoch == 1),
        )
        if epoch == 1:
            parameter_update_verified = updated

        val_metrics, _ = _run_epoch(
            model=model,
            dataloader=dataloaders["val"],
            criterion=criterion,
            device=device,
            optimizer=None,
            phase=f"Val   E{epoch}",
        )

        if sched_key == "plateau":
            scheduler.step(val_metrics["loss"])
        else:
            scheduler.step()

        history["epoch"].append(epoch)
        history["train_loss"].append(train_metrics["loss"])
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_collision_recall"].append(val_metrics["collision_recall"])
        history["val_collision_f1"].append(val_metrics["collision_f1"])
        history["learning_rate"].append(current_lr)

        LOGGER.info(
            "Epoch %02d/%02d | lr=%.2e | train_loss=%.4f train_acc=%.4f | "
            "val_loss=%.4f val_acc=%.4f val_collision_recall=%.4f",
            epoch,
            epochs,
            current_lr,
            train_metrics["loss"],
            train_metrics["accuracy"],
            val_metrics["loss"],
            val_metrics["accuracy"],
            val_metrics["collision_recall"],
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_val_metrics = {
                "best_epoch": epoch,
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_collision_precision": val_metrics["collision_precision"],
                "val_collision_recall": val_metrics["collision_recall"],
                "val_collision_f1": val_metrics["collision_f1"],
            }
            best_state_dict = copy.deepcopy(model.state_dict())
            model.load_state_dict(best_state_dict)
            save_checkpoint(
                checkpoint_path=target_checkpoint,
                model=model,
                architecture=architecture,
                best_val_metrics=best_val_metrics,
                training_config=training_config,
                history=history,
            )
            epochs_without_improvement = 0
            LOGGER.info("Saved new best checkpoint to %s (val_loss=%.4f)", target_checkpoint, best_val_loss)
        else:
            epochs_without_improvement += 1
            if not smoke_test and early_stopping_patience > 0 and epochs_without_improvement >= early_stopping_patience:
                LOGGER.info(
                    "Early stopping triggered after %d epochs without val_loss improvement.",
                    epochs_without_improvement,
                )
                break

    # Persist full training history inside the best checkpoint without altering best weights
    model.load_state_dict(best_state_dict)
    save_checkpoint(
        checkpoint_path=target_checkpoint,
        model=model,
        architecture=architecture,
        best_val_metrics=best_val_metrics,
        training_config=training_config,
        history=history,
    )

    # Verify saved checkpoint reloads cleanly
    reloaded_model, loaded_payload = load_checkpoint(target_checkpoint, device=device)
    del reloaded_model

    run_summary = {
        "run_mode": run_mode,
        "checkpoint_path": str(target_checkpoint),
        "checkpoint_verified_reload": True,
        "checkpoint_keys": sorted(list(loaded_payload.keys())),
        "parameter_update_verified": parameter_update_verified,
        "training_config": training_config,
        "best_val_metrics": best_val_metrics,
        "history": history,
    }

    summary_file = (
        config.SMOKE_TEST_OUTPUT_DIR / "smoke_test_summary.json"
        if smoke_test
        else log_dir / f"training_summary_{architecture}.json"
    )
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    with summary_file.open("w", encoding="utf-8") as fh:
        json.dump(run_summary, fh, indent=2)

    return run_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Road Guardian Collision Detection Model (ResNet18 / MobileNetV2)."
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=config.DEFAULT_ARCHITECTURE,
        choices=list(config.SUPPORTED_ARCHITECTURES),
        help="Model backbone architecture.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=config.DEFAULT_LEARNING_RATE, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=config.DEFAULT_WEIGHT_DECAY, help="Weight decay.")
    parser.add_argument(
        "--optimizer",
        type=str,
        default=config.DEFAULT_OPTIMIZER,
        choices=["adam", "adamw"],
        help="Optimizer choice.",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default="plateau",
        choices=["plateau", "cosine"],
        help="Learning rate scheduler.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=config.DEFAULT_EARLY_STOPPING_PATIENCE,
        help="Early stopping patience in epochs (0 disables early stopping).",
    )
    parser.add_argument("--num-workers", type=int, default=config.DEFAULT_NUM_WORKERS, help="DataLoader workers.")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED, help="Random seed.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretrained weights.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run 500-image pipeline verification (3-5 epochs) without overwriting baseline_cv.pt.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=config.SMOKE_TEST_MAX_SAMPLES,
        help="Maximum samples for --smoke-test mode.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help="Optional custom checkpoint output path.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=config.SPLITS_OUTPUT_DIR,
        help="Directory containing train/val/test CSVs.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional raw dataset directory if splits do not exist yet.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    epochs = args.epochs if args.epochs is not None else (
        config.SMOKE_TEST_EPOCHS if args.smoke_test else config.DEFAULT_EPOCHS
    )
    batch_size = args.batch_size if args.batch_size is not None else (
        config.SMOKE_TEST_BATCH_SIZE if args.smoke_test else config.DEFAULT_BATCH_SIZE
    )
    try:
        summary = train_model(
            architecture=args.arch,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            optimizer_name=args.optimizer,
            scheduler_name=args.scheduler,
            early_stopping_patience=args.patience,
            num_workers=args.num_workers,
            seed=args.seed,
            pretrained=not args.no_pretrained,
            smoke_test=args.smoke_test,
            max_samples=args.max_samples,
            checkpoint_path=args.checkpoint_path,
            splits_dir=args.splits_dir,
            dataset_root=args.data_dir,
        )
        print(json.dumps(summary["best_val_metrics"], indent=2))
    except RuntimeError as err:
        print(f"[TRAINING BLOCKED]\n{err}")
        raise SystemExit(1)
