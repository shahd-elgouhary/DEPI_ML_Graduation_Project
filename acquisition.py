"""Dataset acquisition and directory inspection for Road Guardian."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import shutil
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

import config

LOGGER = logging.getLogger(__name__)

# Canonical class folder matching rules (case-insensitive, normalized separators)
_COLLISION_ALIASES = {
    "collision",
    "collisions",
    "crash",
    "crashes",
    "accident",
    "accidents",
}
_NO_COLLISION_ALIASES = {
    "nocollision",
    "noncollision",
    "nocrash",
    "noncrash",
    "noaccident",
    "nonaccident",
    "normal",
    "negative",
}


def normalize_class_dir_name(name: str) -> Optional[str]:
    """Map an arbitrary directory name to a canonical class name if recognized."""
    cleaned = re.sub(r"[\s_\-]+", "", name.strip().lower())
    if cleaned in _NO_COLLISION_ALIASES:
        return "No_Collision"
    if cleaned in _COLLISION_ALIASES:
        return "Collision"
    return None


def inspect_directory_tree(root: Path, max_depth: int = 4) -> List[str]:
    """Return a human-readable summary of subdirectories and file counts."""
    if not root.exists():
        return [f"(missing) {root}"]

    lines: List[str] = []
    for current_root, dirs, files in os.walk(root):
        current_path = Path(current_root)
        rel = current_path.relative_to(root)
        depth = 0 if rel == Path(".") else len(rel.parts)
        if depth > max_depth:
            dirs[:] = []
            continue
        indent = "  " * depth
        label = "." if rel == Path(".") else rel.name
        lines.append(f"{indent}{label}/ ({len(files)} files, {len(dirs)} subdirs)")
        dirs.sort()
    return lines


def discover_class_directories(root: Path) -> Dict[str, List[Path]]:
    """
    Recursively inspect `root` and collect directories corresponding to
    `Collision` and `No_Collision` without assuming a rigid layout.
    """
    discovered: Dict[str, List[Path]] = {"No_Collision": [], "Collision": []}
    if not root.exists():
        return discovered

    for current_root, dirs, _ in os.walk(root):
        current_path = Path(current_root)
        canonical = normalize_class_dir_name(current_path.name)
        if canonical is not None:
            discovered[canonical].append(current_path)
            # Do not descend into nested class folders with the same name
            dirs[:] = []

    for key in discovered:
        discovered[key].sort()
    return discovered


def _normalize_label_value(val: Any) -> Optional[str]:
    """Map tabular collision label values ('y'/'n', 1/0, etc.) to canonical class names."""
    if pd.isna(val):
        return None
    cleaned = re.sub(r"[\s_\-]+", "", str(val).strip().lower())
    if cleaned in {"y", "yes", "1", "true", "collision", "crash", "accident"}:
        return "Collision"
    if cleaned in {"n", "no", "0", "false", "nocollision", "noncollision", "nocrash", "normal"}:
        return "No_Collision"
    return None


def _find_metadata_sources(root: Path) -> List[Tuple[Path, Path]]:
    """
    Locate (metadata_file, image_dir) pairs for datasets organized with
    Excel/CSV label tables (e.g., dataset_database.xlsx + dataset/).
    """
    sources: List[Tuple[Path, Path]] = []
    if not root.exists():
        return sources

    for pattern in ("dataset_database.xlsx", "dataset_database.csv", "*.xlsx", "*.csv"):
        for meta_path in sorted(root.rglob(pattern)):
            if not meta_path.is_file():
                continue
            parent = meta_path.parent
            candidate_img_dirs = [
                parent / "dataset",
                parent / "images",
                parent,
            ]
            img_dir = next(
                (
                    d
                    for d in candidate_img_dirs
                    if d.is_dir() and any(f.is_file() and f.suffix.lower() in config.SUPPORTED_IMAGE_EXTENSIONS for f in d.iterdir())
                ),
                None,
            )
            if img_dir is not None and (meta_path, img_dir) not in sources:
                sources.append((meta_path, img_dir))
    return sources


def discover_labeled_samples(root: Path) -> Tuple[List[Tuple[Path, str]], Dict[str, Any]]:
    """
    Inspect `root` and return `(file_path, canonical_class_name)` pairs along with
    layout metadata. Gracefully handles:
      1) Class-folder layouts (`Collision/` and `No_Collision/`).
      2) Metadata-table layouts (`dataset_database.xlsx` + `dataset/`), deduplicating
         identical mirror folders (such as `archive/` vs `Compressed/`).
    """
    class_dirs = discover_class_directories(root)
    if class_dirs["Collision"] and class_dirs["No_Collision"]:
        samples: List[Tuple[Path, str]] = []
        for class_name in config.CLASS_NAMES:
            seen: set[Path] = set()
            for folder in class_dirs[class_name]:
                for file_path in sorted(folder.rglob("*")):
                    if file_path.is_file():
                        resolved = file_path.resolve()
                        if resolved not in seen:
                            seen.add(resolved)
                            samples.append((resolved, class_name))
        layout_info = {
            "layout_type": "class_directories",
            "class_directories": {k: [str(p) for p in v] for k, v in class_dirs.items()},
            "skipped_mirror_sources": [],
        }
        return samples, layout_info

    meta_sources = _find_metadata_sources(root)
    if meta_sources:
        # Prefer 'archive' over 'Compressed' if both exist and represent identical mirrors
        meta_sources.sort(
            key=lambda pair: (
                0 if "archive" in str(pair[0]).lower() else 1,
                str(pair[0]).lower(),
            )
        )
        primary_meta, primary_img_dir = meta_sources[0]
        primary_df = (
            pd.read_excel(primary_meta)
            if primary_meta.suffix.lower() in {".xlsx", ".xls"}
            else pd.read_csv(primary_meta)
        )

        # Identify subject/filename and label columns flexibly
        cols_lower = {str(c).strip().lower(): c for c in primary_df.columns}
        file_col = next(
            (cols_lower[k] for k in ("subject", "filename", "file", "image", "path") if k in cols_lower),
            primary_df.columns[0],
        )
        label_col = next(
            (cols_lower[k] for k in ("collision", "label", "class", "target") if k in cols_lower),
            primary_df.columns[1],
        )

        skipped_mirrors: List[str] = []
        extra_sources: List[Tuple[Path, Path]] = []
        for other_meta, other_img_dir in meta_sources[1:]:
            other_df = (
                pd.read_excel(other_meta)
                if other_meta.suffix.lower() in {".xlsx", ".xls"}
                else pd.read_csv(other_meta)
            )
            if other_df.equals(primary_df):
                skipped_mirrors.append(
                    f"{other_meta.parent.name}/ (identical mirror of {primary_meta.parent.name}/)"
                )
            else:
                extra_sources.append((other_meta, other_img_dir))

        samples = []
        seen_paths: set[Path] = set()
        for meta_path, img_dir in [(primary_meta, primary_img_dir), *extra_sources]:
            df = (
                pd.read_excel(meta_path)
                if meta_path.suffix.lower() in {".xlsx", ".xls"}
                else pd.read_csv(meta_path)
            )
            for _, row in df.iterrows():
                fname = str(row[file_col]).strip()
                cls_name = _normalize_label_value(row[label_col])
                if cls_name is None:
                    continue
                candidate = (img_dir / fname).resolve()
                if candidate not in seen_paths:
                    seen_paths.add(candidate)
                    samples.append((candidate, cls_name))

        layout_info = {
            "layout_type": "metadata_table",
            "primary_metadata_file": str(primary_meta),
            "primary_image_dir": str(primary_img_dir),
            "skipped_mirror_sources": skipped_mirrors,
        }
        return samples, layout_info

    return [], {"layout_type": "unknown", "skipped_mirror_sources": []}


def has_extracted_dataset(root: Path) -> bool:
    """Return True if `root` contains recognizable labeled samples for both classes."""
    class_dirs = discover_class_directories(root)
    if class_dirs["Collision"] and class_dirs["No_Collision"]:
        collision_files = sum(
            1
            for folder in class_dirs["Collision"]
            for p in folder.rglob("*")
            if p.is_file()
        )
        no_collision_files = sum(
            1
            for folder in class_dirs["No_Collision"]
            for p in folder.rglob("*")
            if p.is_file()
        )
        return collision_files > 0 and no_collision_files > 0

    meta_sources = _find_metadata_sources(root)
    return len(meta_sources) > 0


def find_existing_dataset(
    search_roots: Optional[Sequence[Path]] = None,
) -> Optional[Path]:
    """Search common project locations and kagglehub cache for an existing dataset."""
    kagglehub_cache = (
        Path.home()
        / ".cache"
        / "kagglehub"
        / "datasets"
        / config.KAGGLE_DATASET_SLUG
    )
    candidates = list(search_roots) if search_roots is not None else [
        config.RAW_DATA_DIR,
        config.DATA_DIR,
        config.PROJECT_ROOT / "dataset",
        config.PROJECT_ROOT,
        kagglehub_cache,
    ]
    for candidate in candidates:
        if candidate.exists() and has_extracted_dataset(candidate):
            return candidate
    return None


def check_kaggle_credentials() -> Tuple[bool, str]:
    """
    Verify whether Kaggle API credentials exist in standard locations.
    Never fabricates credentials.
    """
    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    env_key = os.environ.get("KAGGLE_KEY", "").strip()
    if env_user and env_key:
        return True, "Found KAGGLE_USERNAME and KAGGLE_KEY environment variables."

    kaggle_config_dir = os.environ.get("KAGGLE_CONFIG_DIR", "").strip()
    candidate_files = []
    if kaggle_config_dir:
        candidate_files.append(Path(kaggle_config_dir) / "kaggle.json")
    home = Path.home()
    candidate_files.extend(
        [
            home / ".kaggle" / "kaggle.json",
            home / ".config" / "kaggle" / "kaggle.json",
        ]
    )

    for path in candidate_files:
        if path.is_file():
            return True, f"Found Kaggle credentials file at {path}."

    instructions = (
        "Kaggle API credentials were not found.\n"
        "To download the dataset via the Kaggle API:\n"
        "1. Sign in to https://www.kaggle.com -> Account -> Settings -> API -> "
        "'Create New Token' to download kaggle.json.\n"
        f"2. Place kaggle.json at: {home / '.kaggle' / 'kaggle.json'}\n"
        "   OR set environment variables KAGGLE_USERNAME and KAGGLE_KEY.\n"
        "3. Re-run acquisition or place the extracted dataset folders "
        f"(Collision/ and No_Collision/) under: {config.RAW_DATA_DIR}"
    )
    return False, instructions


def _extract_archives_in_dir(target_dir: Path) -> None:
    """Extract any .zip archives inside target_dir if not already extracted."""
    for archive_path in sorted(target_dir.glob("*.zip")):
        LOGGER.info("Extracting archive %s into %s", archive_path.name, target_dir)
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(target_dir)


def acquire_dataset(
    raw_data_dir: Path = config.RAW_DATA_DIR,
    dataset_slug: str = config.KAGGLE_DATASET_SLUG,
    force_download: bool = False,
) -> Path:
    """
    Locate an existing dataset or download and extract it via kagglehub / Kaggle API.
    Keeps original extracted files untouched.
    """
    raw_data_dir.mkdir(parents=True, exist_ok=True)

    if not force_download:
        if has_extracted_dataset(raw_data_dir):
            LOGGER.info("Using existing dataset at %s", raw_data_dir)
            return raw_data_dir
        existing = find_existing_dataset()
        if existing is not None:
            if existing.resolve() != raw_data_dir.resolve():
                LOGGER.info(
                    "Copying cached dataset from %s to %s (originals remain untouched)...",
                    existing,
                    raw_data_dir,
                )
                shutil.copytree(existing, raw_data_dir, dirs_exist_ok=True)
                if has_extracted_dataset(raw_data_dir):
                    return raw_data_dir
            return existing

    # Check if user already placed a zip file manually in raw_data_dir
    if list(raw_data_dir.glob("*.zip")) and not force_download:
        _extract_archives_in_dir(raw_data_dir)
        if has_extracted_dataset(raw_data_dir):
            return raw_data_dir

    # Preferred zero-config path for public datasets: kagglehub
    try:
        import kagglehub  # type: ignore

        LOGGER.info("Downloading '%s' via kagglehub...", dataset_slug)
        downloaded_path = Path(
            kagglehub.dataset_download(
                dataset_slug,
                force_download=force_download,
                output_dir=str(raw_data_dir),
            )
        )
        if has_extracted_dataset(downloaded_path):
            return downloaded_path
        if has_extracted_dataset(raw_data_dir):
            return raw_data_dir
    except ImportError:
        LOGGER.info("kagglehub not installed; falling back to Kaggle API.")
    except Exception as exc:
        LOGGER.warning("kagglehub download attempt failed (%s); falling back to Kaggle API.", exc)

    creds_ok, message = check_kaggle_credentials()
    if not creds_ok:
        raise RuntimeError(message)

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise RuntimeError(
            "Neither 'kagglehub' succeeded nor 'kaggle' is installed. "
            "Install via `pip install kagglehub kaggle`."
        ) from exc

    LOGGER.info("Authenticating Kaggle API and downloading '%s'...", dataset_slug)
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(
        dataset_slug,
        path=str(raw_data_dir),
        unzip=True,
        quiet=False,
    )

    if not has_extracted_dataset(raw_data_dir):
        _extract_archives_in_dir(raw_data_dir)

    if not has_extracted_dataset(raw_data_dir):
        tree = "\n".join(inspect_directory_tree(raw_data_dir))
        raise RuntimeError(
            "Dataset downloaded/extracted, but expected class folders "
            "('Collision' and 'No_Collision') were not detected.\n"
            f"Inspected directory tree under {raw_data_dir}:\n{tree}"
        )

    return raw_data_dir


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        dataset_root = acquire_dataset()
        print(f"Dataset ready at: {dataset_root}")
        print("Directory structure:")
        for line in inspect_directory_tree(dataset_root):
            print(f"  {line}")
        samples, layout_info = discover_labeled_samples(dataset_root)
        print(f"Detected layout: {layout_info}")
        counts = {cls_name: 0 for cls_name in config.CLASS_NAMES}
        for _, cls_name in samples:
            counts[cls_name] += 1
        print(f"Indexed labeled samples: {counts} (total={len(samples)})")
    except RuntimeError as err:
        print(f"[DATASET ACQUISITION BLOCKED]\n{err}")
        raise SystemExit(1)
