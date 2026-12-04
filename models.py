"""Modular model factory, checkpoint serialization, and inference API."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from PIL import Image
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V2_Weights, ResNet18_Weights

import config
from preprocessing import build_transforms


def build_model(
    architecture: str = config.DEFAULT_ARCHITECTURE,
    num_classes: int = len(config.CLASS_TO_IDX),
    pretrained: bool = True,
) -> nn.Module:
    """
    Build a transfer-learning image classifier for Road Guardian.
    Supports 'resnet18' (baseline) and 'mobilenet_v2' (modular comparison).
    """
    arch = architecture.lower().strip()

    if arch == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    if arch == "mobilenet_v2":
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(
        f"Unsupported architecture '{architecture}'. "
        f"Supported architectures: {config.SUPPORTED_ARCHITECTURES}"
    )


def save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    architecture: str,
    best_val_metrics: Dict[str, Any],
    training_config: Dict[str, Any],
    history: Optional[Dict[str, Any]] = None,
    class_to_idx: Dict[str, int] = config.CLASS_TO_IDX,
    image_size: int = config.IMAGE_SIZE,
    normalize_mean: Tuple[float, float, float] = config.IMAGENET_MEAN,
    normalize_std: Tuple[float, float, float] = config.IMAGENET_STD,
) -> Path:
    """Save a complete, self-contained model checkpoint."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "architecture": architecture,
        "class_to_idx": dict(class_to_idx),
        "idx_to_class": {idx: name for name, idx in class_to_idx.items()},
        "image_size": int(image_size),
        "normalize_mean": tuple(float(v) for v in normalize_mean),
        "normalize_std": tuple(float(v) for v in normalize_std),
        "training_config": dict(training_config),
        "best_val_metrics": dict(best_val_metrics),
        "history": dict(history) if history is not None else {},
    }
    torch.save(payload, checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    checkpoint_path: Path,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load a saved checkpoint and reconstruct the model in eval mode."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    target_device = device if device is not None else config.get_device()
    checkpoint = torch.load(
        checkpoint_path, map_location=target_device, weights_only=False
    )

    architecture = checkpoint["architecture"]
    class_to_idx = checkpoint["class_to_idx"]
    model = build_model(
        architecture=architecture,
        num_classes=len(class_to_idx),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(target_device)
    model.eval()
    return model, checkpoint


@torch.no_grad()
def predict_image(
    image_input: Union[Path, str, Image.Image],
    checkpoint_path: Path = config.CHECKPOINT_PATH,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Run binary collision classification on a single image for downstream
    integration with Road Guardian's ML/DL and NLP modules.
    """
    target_device = device if device is not None else config.get_device()
    model, checkpoint = load_checkpoint(checkpoint_path, device=target_device)

    image_size = int(checkpoint.get("image_size", config.IMAGE_SIZE))
    mean = tuple(checkpoint.get("normalize_mean", config.IMAGENET_MEAN))
    std = tuple(checkpoint.get("normalize_std", config.IMAGENET_STD))
    idx_to_class = {
        int(k): v for k, v in checkpoint.get("idx_to_class", config.IDX_TO_CLASS).items()
    }

    _, eval_transform = build_transforms(image_size=image_size, mean=mean, std=std)

    if isinstance(image_input, Image.Image):
        rgb_img = image_input.convert("RGB")
    else:
        img_path = Path(image_input)
        if not img_path.is_file():
            raise FileNotFoundError(f"Input image not found: {img_path}")
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")

    tensor = eval_transform(rgb_img).unsqueeze(0).to(target_device)
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    pred_idx = int(torch.argmax(logits, dim=1).item())
    prob_by_class = {
        idx_to_class[i]: round(float(p), 6) for i, p in enumerate(probs)
    }

    return {
        "predicted_label": pred_idx,
        "predicted_class": idx_to_class[pred_idx],
        "collision_probability": prob_by_class.get("Collision", 0.0),
        "no_collision_probability": prob_by_class.get("No_Collision", 0.0),
        "probabilities": prob_by_class,
        "architecture": checkpoint["architecture"],
    }
