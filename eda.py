"""Exploratory Data Analysis (EDA) pipeline for Road Guardian."""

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
from PIL import Image
import seaborn as sns

from acquisition import (
    acquire_dataset,
    discover_labeled_samples,
    inspect_directory_tree,
)
import config
from preprocessing import (
    create_reproducible_splits,
    detect_duplicates,
    resolve_portable_path,
    validate_and_index_dataset,
)

LOGGER = logging.getLogger(__name__)
sns.set_theme(style="whitegrid", context="notebook")


def _plot_class_distribution(df: pd.DataFrame, output_path: Path) -> None:
    """Save bar chart of total vs valid image counts per class."""
    valid_df = df[df["is_valid"].fillna(False)]
    classes = list(config.CLASS_NAMES)
    total_counts = [int((df["class_name"] == c).sum()) for c in classes]
    valid_counts = [int((valid_df["class_name"] == c).sum()) for c in classes]

    x = np.arange(len(classes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars_total = ax.bar(
        x - width / 2, total_counts, width, label="All Discovered Files", color="#64748b"
    )
    bars_valid = ax.bar(
        x + width / 2, valid_counts, width, label="Valid Readable Images", color=["#2563eb", "#dc2626"]
    )

    ax.set_title("Road Guardian Dataset — Class Distribution", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=11)
    ax.set_ylabel("Number of Images", fontsize=11)
    ax.legend()

    total_valid = max(sum(valid_counts), 1)
    for bar, count in zip(bars_total, total_counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(total_counts) * 0.01,
            f"{count}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    for bar, count in zip(bars_valid, valid_counts):
        pct = 100.0 * count / total_valid
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(total_counts) * 0.01,
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_ylim(0, max(total_counts + [1]) * 1.18)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _can_plot_kde(valid_df: pd.DataFrame, column: str) -> bool:
    """Return True only when every class subset has non-zero variance for KDE."""
    if valid_df.empty:
        return False
    for _, grp in valid_df.groupby("class_name"):
        vals = grp[column].dropna()
        if len(vals) < 2 or vals.nunique() <= 1 or float(vals.std(ddof=0)) <= 1e-9:
            return False
    return True


def _plot_image_dimensions(valid_df: pd.DataFrame, output_path: Path) -> None:
    """Save image width and height distributions and width-vs-height scatter plot."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    use_kde_w = _can_plot_kde(valid_df, "width")
    sns.histplot(
        data=valid_df,
        x="width",
        hue="class_name",
        bins=min(30, max(int(valid_df["width"].nunique()), 5)),
        kde=use_kde_w,
        ax=axes[0],
    )
    axes[0].set_title("Image Width Distribution")
    axes[0].set_xlabel("Width (px)")

    use_kde_h = _can_plot_kde(valid_df, "height")
    sns.histplot(
        data=valid_df,
        x="height",
        hue="class_name",
        bins=min(30, max(int(valid_df["height"].nunique()), 5)),
        kde=use_kde_h,
        ax=axes[1],
    )
    axes[1].set_title("Image Height Distribution")
    axes[1].set_xlabel("Height (px)")

    sns.scatterplot(
        data=valid_df.sample(n=min(len(valid_df), 2000), random_state=config.RANDOM_SEED),
        x="width",
        y="height",
        hue="class_name",
        alpha=0.55,
        s=25,
        ax=axes[2],
    )
    axes[2].set_title("Width vs Height")
    axes[2].set_xlabel("Width (px)")
    axes[2].set_ylabel("Height (px)")

    fig.suptitle("Road Guardian Dataset — Image Dimensions", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_aspect_ratios(valid_df: pd.DataFrame, output_path: Path) -> None:
    """Save aspect ratio distribution chart."""
    fig, ax = plt.subplots(figsize=(9, 5))
    use_kde_ar = _can_plot_kde(valid_df, "aspect_ratio")
    sns.histplot(
        data=valid_df,
        x="aspect_ratio",
        hue="class_name",
        bins=min(35, max(int(valid_df["aspect_ratio"].nunique()), 5)),
        kde=use_kde_ar,
        ax=ax,
    )
    median_ar = float(valid_df["aspect_ratio"].median())
    ax.axvline(
        median_ar,
        color="#111827",
        linestyle="--",
        linewidth=1.5,
        label=f"Median Aspect Ratio = {median_ar:.2f}",
    )
    ax.set_title("Road Guardian Dataset — Aspect Ratio (Width / Height)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Aspect Ratio (W / H)")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_sample_grid(
    valid_df: pd.DataFrame,
    output_path: Path,
    samples_per_class: int = 5,
    seed: int = config.RANDOM_SEED,
) -> None:
    """Save a visual grid of representative sample images from both classes."""
    classes = list(config.CLASS_NAMES)
    fig, axes = plt.subplots(
        len(classes),
        samples_per_class,
        figsize=(3.2 * samples_per_class, 3.4 * len(classes)),
    )
    if len(classes) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, cls_name in enumerate(classes):
        cls_df = valid_df[valid_df["class_name"] == cls_name]
        n_pick = min(samples_per_class, len(cls_df))
        picked = (
            cls_df.sample(n=n_pick, random_state=seed)
            if n_pick > 0
            else cls_df.iloc[:0]
        )

        for col_idx in range(samples_per_class):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx >= len(picked):
                continue
            row = picked.iloc[col_idx]
            img_path = resolve_portable_path(str(row["filepath"]))
            try:
                with Image.open(img_path) as img:
                    rgb = img.convert("RGB")
                ax.imshow(rgb)
                ax.set_title(
                    f"{cls_name}\n{int(row['width'])}x{int(row['height'])} ({row['pil_format']})",
                    fontsize=9,
                )
            except Exception as exc:
                ax.text(0.5, 0.5, f"Error:\n{exc}", ha="center", va="center", fontsize=8)

    fig.suptitle(
        "Representative Samples: No_Collision (Top) vs Collision (Bottom)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _build_eda_summary(
    df: pd.DataFrame,
    dup_summary: Dict[str, Any],
    dataset_root: Path,
    tree_lines: List[str],
) -> Dict[str, Any]:
    """Compute structured EDA statistics from indexed DataFrame."""
    valid_df = df[df["is_valid"].fillna(False)]
    corrupted_df = df[~df["is_valid"].fillna(False)]

    class_counts_all = {
        c: int((df["class_name"] == c).sum()) for c in config.CLASS_NAMES
    }
    class_counts_valid = {
        c: int((valid_df["class_name"] == c).sum()) for c in config.CLASS_NAMES
    }

    n_no_col = class_counts_valid["No_Collision"]
    n_col = class_counts_valid["Collision"]
    if min(n_no_col, n_col) > 0:
        imbalance_ratio = round(max(n_no_col, n_col) / min(n_no_col, n_col), 4)
    else:
        imbalance_ratio = None

    format_counts = (
        valid_df["pil_format"].fillna("UNKNOWN").value_counts().to_dict()
        if not valid_df.empty
        else {}
    )
    ext_counts = (
        df["extension"].fillna("<none>").value_counts().to_dict()
        if not df.empty
        else {}
    )

    def _stats(series: pd.Series) -> Dict[str, Optional[float]]:
        if series.empty:
            return {"min": None, "median": None, "mean": None, "max": None, "std": None}
        return {
            "min": round(float(series.min()), 4),
            "median": round(float(series.median()), 4),
            "mean": round(float(series.mean()), 4),
            "max": round(float(series.max()), 4),
            "std": round(float(series.std(ddof=0)), 4),
        }

    return {
        "dataset_root": str(dataset_root),
        "directory_tree": tree_lines,
        "total_discovered_files": int(len(df)),
        "total_valid_images": int(len(valid_df)),
        "total_corrupted_or_unreadable": int(len(corrupted_df)),
        "class_counts_all_files": class_counts_all,
        "class_counts_valid_images": class_counts_valid,
        "class_imbalance_ratio_major_to_minor": imbalance_ratio,
        "image_formats_pil": {str(k): int(v) for k, v in format_counts.items()},
        "file_extensions": {str(k): int(v) for k, v in ext_counts.items()},
        "width_stats": _stats(valid_df["width"]) if not valid_df.empty else _stats(pd.Series(dtype=float)),
        "height_stats": _stats(valid_df["height"]) if not valid_df.empty else _stats(pd.Series(dtype=float)),
        "aspect_ratio_stats": _stats(valid_df["aspect_ratio"]) if not valid_df.empty else _stats(pd.Series(dtype=float)),
        "duplicates": dup_summary,
        "handling_policy": {
            "original_files": "Original dataset files are never modified or deleted.",
            "corrupted_files": "Logged in corrupted_images.csv and excluded from train/val/test splits.",
            "exact_duplicates": (
                "Detected via SHA-256; canonical copy retained and extra exact copies logged "
                "in duplicates_report.csv and excluded from splits to prevent leakage and metric inflation."
            ),
            "perceptual_duplicates": (
                f"Detected via 64-bit dHash (Hamming distance <= {config.PERCEPTUAL_HASH_THRESHOLD}); "
                "grouped via duplicate_group_id so near-duplicate clusters never span multiple splits."
            ),
        },
    }


def _write_eda_markdown_report(summary: Dict[str, Any], output_path: Path) -> None:
    """Write a human-readable Markdown EDA summary report."""
    valid_counts = summary["class_counts_valid_images"]
    total_valid = max(summary["total_valid_images"], 1)
    dups = summary["duplicates"]

    lines = [
        "# Road Guardian — Exploratory Data Analysis (EDA) Report",
        "",
        "## 1. Dataset Overview",
        f"- **Dataset Root:** `{summary['dataset_root']}`",
        f"- **Total Discovered Files:** {summary['total_discovered_files']}",
        f"- **Total Valid Readable Images:** {summary['total_valid_images']}",
        f"- **Corrupted / Unreadable / Unsupported Files:** {summary['total_corrupted_or_unreadable']}",
        "",
        "### Directory Structure",
        "```text",
        *summary["directory_tree"],
        "```",
        "",
        "## 2. Class Distribution & Imbalance",
        "| Class | Label | All Files | Valid Images | Valid Share |",
        "| --- | --- | ---: | ---: | ---: |",
        f"| `No_Collision` | 0 | {summary['class_counts_all_files']['No_Collision']} | "
        f"{valid_counts['No_Collision']} | {100.0 * valid_counts['No_Collision'] / total_valid:.2f}% |",
        f"| `Collision` | 1 | {summary['class_counts_all_files']['Collision']} | "
        f"{valid_counts['Collision']} | {100.0 * valid_counts['Collision'] / total_valid:.2f}% |",
        "",
        f"- **Majority-to-Minority Imbalance Ratio:** {summary['class_imbalance_ratio_major_to_minor']}",
        "",
        "## 3. Image Formats & Dimensions",
        f"- **PIL Formats:** {summary['image_formats_pil']}",
        f"- **File Extensions:** {summary['file_extensions']}",
        f"- **Width (px):** {summary['width_stats']}",
        f"- **Height (px):** {summary['height_stats']}",
        f"- **Aspect Ratio (W/H):** {summary['aspect_ratio_stats']}",
        "",
        "## 4. Data Integrity & Duplicate Analysis",
        f"- **Exact Duplicate Groups (SHA-256):** {dups['exact_duplicate_groups']}",
        f"- **Extra Exact Duplicate Files:** {dups['exact_duplicate_extra_files']}",
        f"- **Perceptual Duplicate Groups (dHash <= {dups['perceptual_threshold_bits']} bits):** {dups['perceptual_duplicate_groups']}",
        f"- **Extra Perceptual Near-Duplicate Files:** {dups['perceptual_duplicate_extra_files']}",
        f"- **Cross-Class Duplicate Clusters:** {dups['cross_class_duplicate_groups']}",
        "",
        "### Handling Policy",
        f"- **Original Files:** {summary['handling_policy']['original_files']}",
        f"- **Corrupted Files:** {summary['handling_policy']['corrupted_files']}",
        f"- **Exact Duplicates:** {summary['handling_policy']['exact_duplicates']}",
        f"- **Perceptual Duplicates:** {summary['handling_policy']['perceptual_duplicates']}",
        "",
        "## 5. Generated Artifacts",
        "- `class_distribution.png`",
        "- `image_dimensions.png`",
        "- `aspect_ratio_distribution.png`",
        "- `sample_grid.png`",
        "- `dataset_index.csv`",
        "- `corrupted_images.csv`",
        "- `duplicates_report.csv`",
        "- `eda_summary.json`",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_eda(
    dataset_root: Optional[Path] = None,
    eda_output_dir: Path = config.EDA_OUTPUT_DIR,
    splits_output_dir: Path = config.SPLITS_OUTPUT_DIR,
    create_splits: bool = True,
    perceptual_threshold: int = config.PERCEPTUAL_HASH_THRESHOLD,
    seed: int = config.RANDOM_SEED,
) -> Dict[str, Any]:
    """Execute full EDA, duplicate/corruption reporting, charts, and optional splits."""
    config.ensure_directories()
    eda_output_dir.mkdir(parents=True, exist_ok=True)

    resolved_root = dataset_root if dataset_root is not None else acquire_dataset()
    tree_lines = inspect_directory_tree(resolved_root)
    _, layout_info = discover_labeled_samples(resolved_root)
    LOGGER.info("Discovered dataset layout: %s", layout_info)

    indexed_df = validate_and_index_dataset(resolved_root)
    indexed_df, dup_summary = detect_duplicates(
        indexed_df, perceptual_threshold=perceptual_threshold
    )

    indexed_df.to_csv(eda_output_dir / "dataset_index.csv", index=False)

    corrupted_df = indexed_df[~indexed_df["is_valid"].fillna(False)].copy()
    corrupted_df.to_csv(eda_output_dir / "corrupted_images.csv", index=False)

    dup_mask = (
        indexed_df["is_exact_duplicate"].fillna(False)
        | indexed_df["is_perceptual_duplicate"].fillna(False)
    )
    duplicates_df = indexed_df[dup_mask].copy()
    duplicates_df.to_csv(eda_output_dir / "duplicates_report.csv", index=False)

    valid_df = indexed_df[indexed_df["is_valid"].fillna(False)].copy()
    _plot_class_distribution(indexed_df, eda_output_dir / "class_distribution.png")
    if not valid_df.empty:
        _plot_image_dimensions(valid_df, eda_output_dir / "image_dimensions.png")
        _plot_aspect_ratios(valid_df, eda_output_dir / "aspect_ratio_distribution.png")
        _plot_sample_grid(valid_df, eda_output_dir / "sample_grid.png", seed=seed)

    summary = _build_eda_summary(indexed_df, dup_summary, resolved_root, tree_lines)
    summary["layout_info"] = layout_info
    with (eda_output_dir / "eda_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    _write_eda_markdown_report(summary, eda_output_dir / "eda_report.md")

    if create_splits and not valid_df.empty:
        _, split_summary = create_reproducible_splits(
            indexed_df,
            output_dir=splits_output_dir,
            seed=seed,
            deduplicate_exact=True,
        )
        summary["split_summary"] = split_summary

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Road Guardian Exploratory Data Analysis and generate reproducible splits."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional path to an already-extracted dataset directory.",
    )
    parser.add_argument(
        "--eda-dir",
        type=Path,
        default=config.EDA_OUTPUT_DIR,
        help="Directory to store EDA charts and reports.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=config.SPLITS_OUTPUT_DIR,
        help="Directory to store reproducible train/val/test CSV splits.",
    )
    parser.add_argument(
        "--skip-splits",
        action="store_true",
        help="Skip generating train/val/test CSV splits after EDA.",
    )
    parser.add_argument(
        "--perceptual-threshold",
        type=int,
        default=config.PERCEPTUAL_HASH_THRESHOLD,
        help="Maximum dHash Hamming distance (bits) to treat images as perceptual duplicates.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    try:
        eda_summary = run_eda(
            dataset_root=args.data_dir,
            eda_output_dir=args.eda_dir,
            splits_output_dir=args.splits_dir,
            create_splits=not args.skip_splits,
            perceptual_threshold=args.perceptual_threshold,
        )
        print(json.dumps(eda_summary, indent=2))
    except RuntimeError as err:
        print(f"[EDA BLOCKED]\n{err}")
        raise SystemExit(1)
