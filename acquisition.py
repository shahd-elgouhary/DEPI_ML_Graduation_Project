"""Dataset acquisition and directory inspection for Road Guardian."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import zipfile
from typing import Dict, List, Optional, Sequence, Tuple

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


def has_extracted_dataset(root: Path) -> bool:
    """Return True if `root` already contains non-empty directories for both classes."""
    class_dirs = discover_class_directories(root)
    if not class_dirs["Collision"] or not class_dirs["No_Collision"]:
        return False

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
        existing = find_existing_dataset()
        if existing is not None:
            LOGGER.info("Using existing dataset at %s", existing)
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
        discovered = discover_class_directories(dataset_root)
        for cls_name, dirs in discovered.items():
            print(f"Class '{cls_name}' directories: {[str(d) for d in dirs]}")
    except RuntimeError as err:
        print(f"[DATASET ACQUISITION BLOCKED]\n{err}")
        raise SystemExit(1)
