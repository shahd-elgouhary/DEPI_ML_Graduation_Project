"""Image validation, duplicate detection, stratified splitting, and transforms."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageFile, UnidentifiedImageError
from torchvision import transforms
from tqdm import tqdm

from acquisition import discover_labeled_samples
import config

# Ensure truncated images raise errors during load rather than silently passing
ImageFile.LOAD_TRUNCATED_IMAGES = False

LOGGER = logging.getLogger(__name__)


def to_portable_path(path: Path, base_dir: Path = config.PROJECT_ROOT) -> str:
    """Convert a path to a portable POSIX string relative to project root if possible."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def resolve_portable_path(
    path_str: str, base_dir: Path = config.PROJECT_ROOT
) -> Path:
    """Resolve a stored portable path string back to an existing Path."""
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(
    rgb_image: Image.Image, hash_size: int = config.PERCEPTUAL_HASH_SIZE
) -> str:
    """
    Compute a 64-bit difference hash (dHash) from an RGB PIL image.
    Uses grayscale resizing to (hash_size + 1, hash_size) and horizontal gradient bits.
    """
    gray = rgb_image.convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.LANCZOS
    )
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    hex_len = (hash_size * hash_size) // 4
    return f"{value:0{hex_len}x}"


def _popcount_uint64(arr: np.ndarray) -> np.ndarray:
    """Vectorized bit population count for uint64 NumPy arrays."""
    x = arr.astype(np.uint64, copy=True)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + (
        (x >> np.uint64(2)) & np.uint64(0x3333333333333333)
    )
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint8)


class _UnionFind:
    """Simple disjoint-set structure for grouping exact and perceptual duplicates."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def validate_and_index_dataset(dataset_root: Path) -> pd.DataFrame:
    """
    Scan discovered labeled samples (supporting both class folders and metadata tables),
    validate every file without modifying originals, and return a metadata DataFrame
    covering valid and corrupted/unsupported files.
    """
    labeled_samples, layout_info = discover_labeled_samples(dataset_root)
    if not labeled_samples:
        LOGGER.warning("No labeled samples discovered under %s", dataset_root)
        return pd.DataFrame()

    if layout_info.get("skipped_mirror_sources"):
        LOGGER.info(
            "Skipped duplicate mirror sources during indexing: %s",
            layout_info["skipped_mirror_sources"],
        )

    records: List[Dict[str, Any]] = []
    for file_path, class_name in tqdm(
        labeled_samples, desc="Validating & hashing images", leave=False
    ):
        label = config.CLASS_TO_IDX[class_name]
        ext = file_path.suffix.lower()
        portable = to_portable_path(file_path)
        if not file_path.is_file():
            records.append(
                {
                    "filepath": portable,
                    "filename": file_path.name,
                    "class_name": class_name,
                    "label": label,
                    "extension": ext if ext else "<none>",
                    "is_supported_ext": ext in config.SUPPORTED_IMAGE_EXTENSIONS,
                    "pil_format": None,
                    "width": np.nan,
                    "height": np.nan,
                    "aspect_ratio": np.nan,
                    "mode": None,
                    "file_size_bytes": 0,
                    "is_valid": False,
                    "error_message": "Missing file referenced by dataset index",
                    "sha256": None,
                    "dhash": None,
                }
            )
            continue

        size_bytes = file_path.stat().st_size

        record: Dict[str, Any] = {
            "filepath": portable,
            "filename": file_path.name,
            "class_name": class_name,
            "label": label,
            "extension": ext if ext else "<none>",
            "is_supported_ext": ext in config.SUPPORTED_IMAGE_EXTENSIONS,
            "pil_format": None,
            "width": np.nan,
            "height": np.nan,
            "aspect_ratio": np.nan,
            "mode": None,
            "file_size_bytes": size_bytes,
            "is_valid": False,
            "error_message": "",
            "sha256": None,
            "dhash": None,
        }

        if ext not in config.SUPPORTED_IMAGE_EXTENSIONS:
            record["error_message"] = f"Unsupported file extension: {ext or '<none>'}"
            records.append(record)
            continue

        if size_bytes == 0:
            record["error_message"] = "Empty (0-byte) file"
            records.append(record)
            continue

        try:
            # Pass 1: header & structural verification
            with Image.open(file_path) as img_verify:
                pil_format = img_verify.format
                img_verify.verify()

            # Pass 2: full pixel decoding & RGB conversion
            with Image.open(file_path) as img:
                img.load()
                width, height = img.size
                mode = img.mode
                rgb = img.convert("RGB")
                dhash = compute_dhash(rgb)

            if width <= 0 or height <= 0:
                raise ValueError(f"Invalid dimensions: {width}x{height}")

            record.update(
                {
                    "pil_format": pil_format or ext.lstrip(".").upper(),
                    "width": int(width),
                    "height": int(height),
                    "aspect_ratio": float(width) / float(height),
                    "mode": mode,
                    "is_valid": True,
                    "sha256": compute_sha256(file_path),
                    "dhash": dhash,
                }
            )
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            record["error_message"] = f"{type(exc).__name__}: {exc}"

        records.append(record)

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values(["class_name", "filepath"]).reset_index(drop=True)
        df.insert(0, "image_id", [f"img_{i:06d}" for i in range(len(df))])
    return df


def detect_duplicates(
    df: pd.DataFrame,
    perceptual_threshold: int = config.PERCEPTUAL_HASH_THRESHOLD,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Identify exact (SHA-256) and perceptual (dHash) duplicates among valid images.
    Assigns `duplicate_group_id`, `is_exact_duplicate`, and `is_perceptual_duplicate`.
    """
    result = df.copy()
    result["exact_group_id"] = pd.Series([None] * len(result), dtype="object")
    result["is_exact_duplicate"] = False
    result["duplicate_group_id"] = pd.Series([None] * len(result), dtype="object")
    result["is_perceptual_duplicate"] = False

    valid_mask = result["is_valid"].fillna(False).astype(bool)
    valid_indices = result.index[valid_mask].tolist()
    n_valid = len(valid_indices)

    if n_valid == 0:
        return result, {
            "valid_images": 0,
            "exact_duplicate_groups": 0,
            "exact_duplicate_extra_files": 0,
            "perceptual_duplicate_groups": 0,
            "perceptual_duplicate_extra_files": 0,
            "cross_class_duplicate_groups": 0,
        }

    # 1. Exact duplicates via SHA-256
    sha_to_indices: Dict[str, List[int]] = {}
    for idx in valid_indices:
        sha = str(result.at[idx, "sha256"])
        sha_to_indices.setdefault(sha, []).append(idx)

    exact_dup_groups = 0
    exact_dup_extra = 0
    for group_num, (_, idxs) in enumerate(sha_to_indices.items()):
        gid = f"sha_{group_num:06d}"
        for pos, idx in enumerate(idxs):
            result.at[idx, "exact_group_id"] = gid
            if pos > 0:
                result.at[idx, "is_exact_duplicate"] = True
        if len(idxs) > 1:
            exact_dup_groups += 1
            exact_dup_extra += len(idxs) - 1

    # 2. Perceptual duplicates via chunked pairwise dHash Hamming distance + Union-Find
    uf = _UnionFind(n_valid)
    sha_first_pos: Dict[str, int] = {}
    hashes = np.empty(n_valid, dtype=np.uint64)

    for local_i, df_idx in enumerate(valid_indices):
        sha = str(result.at[df_idx, "sha256"])
        if sha in sha_first_pos:
            uf.union(local_i, sha_first_pos[sha])
        else:
            sha_first_pos[sha] = local_i
        hashes[local_i] = np.uint64(int(str(result.at[df_idx, "dhash"]), 16))

    chunk_size = 512
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        block = hashes[start:end, None]  # (B, 1)
        xor_mat = block ^ hashes[None, start:]  # (B, N - start)
        dists = _popcount_uint64(xor_mat)
        rel_rows, rel_cols = np.where(dists <= perceptual_threshold)
        for r, c in zip(rel_rows.tolist(), rel_cols.tolist()):
            i_global = start + r
            j_global = start + c
            if j_global > i_global:
                uf.union(i_global, j_global)

    root_to_members: Dict[int, List[int]] = {}
    for local_i, df_idx in enumerate(valid_indices):
        root = uf.find(local_i)
        root_to_members.setdefault(root, []).append(df_idx)

    perceptual_groups = 0
    perceptual_extra = 0
    cross_class_groups = 0

    for group_num, (_, member_idxs) in enumerate(sorted(root_to_members.items())):
        gid = f"dup_{group_num:06d}"
        classes_in_group = {result.at[idx, "class_name"] for idx in member_idxs}
        if len(classes_in_group) > 1:
            cross_class_groups += 1
            LOGGER.warning(
                "Duplicate group %s spans multiple classes %s (%d files)",
                gid,
                sorted(classes_in_group),
                len(member_idxs),
            )
        for pos, idx in enumerate(member_idxs):
            result.at[idx, "duplicate_group_id"] = gid
            if pos > 0 and not bool(result.at[idx, "is_exact_duplicate"]):
                result.at[idx, "is_perceptual_duplicate"] = True

        # Count groups with >1 member that are not purely a single exact-hash cluster
        unique_shas = {result.at[idx, "sha256"] for idx in member_idxs}
        if len(member_idxs) > 1 and len(unique_shas) > 1:
            perceptual_groups += 1
            perceptual_extra += len(unique_shas) - 1

    summary = {
        "valid_images": n_valid,
        "exact_duplicate_groups": exact_dup_groups,
        "exact_duplicate_extra_files": exact_dup_extra,
        "perceptual_duplicate_groups": perceptual_groups,
        "perceptual_duplicate_extra_files": perceptual_extra,
        "total_duplicate_clusters": sum(
            1 for members in root_to_members.values() if len(members) > 1
        ),
        "cross_class_duplicate_groups": cross_class_groups,
        "perceptual_threshold_bits": perceptual_threshold,
    }
    return result, summary


def create_reproducible_splits(
    indexed_df: pd.DataFrame,
    output_dir: Path = config.SPLITS_OUTPUT_DIR,
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
    test_ratio: float = config.TEST_RATIO,
    seed: int = config.RANDOM_SEED,
    deduplicate_exact: bool = True,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """
    Create stratified, leakage-free train/val/test splits grouped by `duplicate_group_id`.
    Corrupted images are excluded; exact duplicates can be deduplicated before splitting
    while near-duplicate clusters are always kept together in a single split.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0.")

    output_dir.mkdir(parents=True, exist_ok=True)
    valid_df = indexed_df[indexed_df["is_valid"].fillna(False)].copy()
    if valid_df.empty:
        raise ValueError("No valid images available to split.")

    if "duplicate_group_id" not in valid_df.columns or valid_df["duplicate_group_id"].isna().any():
        valid_df, _ = detect_duplicates(valid_df)

    excluded_exact_df = pd.DataFrame(columns=valid_df.columns)
    if deduplicate_exact and "is_exact_duplicate" in valid_df.columns:
        excluded_exact_df = valid_df[valid_df["is_exact_duplicate"]].copy()
        working_df = valid_df[~valid_df["is_exact_duplicate"]].copy()
    else:
        working_df = valid_df.copy()

    working_df = working_df.reset_index(drop=True)

    # Build group metadata for deterministic stratified group assignment
    split_names = ("train", "val", "test")
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}

    total_class_counts = {
        0: int((working_df["label"] == 0).sum()),
        1: int((working_df["label"] == 1).sum()),
    }
    target_counts = {
        s: {
            0: total_class_counts[0] * ratios[s],
            1: total_class_counts[1] * ratios[s],
        }
        for s in split_names
    }

    groups: List[Dict[str, Any]] = []
    for gid, grp in working_df.groupby("duplicate_group_id", sort=True):
        c0 = int((grp["label"] == 0).sum())
        c1 = int((grp["label"] == 1).sum())
        groups.append(
            {
                "gid": gid,
                "indices": grp.index.tolist(),
                "size": len(grp),
                "c0": c0,
                "c1": c1,
            }
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(groups))
    shuffled_groups = [groups[i] for i in perm]
    # Place larger duplicate clusters first to stabilize proportions
    shuffled_groups.sort(key=lambda g: g["size"], reverse=True)

    assigned_counts = {s: {0: 0, 1: 0} for s in split_names}
    split_indices: Dict[str, List[int]] = {s: [] for s in split_names}

    for grp in shuffled_groups:
        # Choose the split that best reduces remaining normalized class deficit
        best_split = None
        best_score = -float("inf")
        for s in split_names:
            denom0 = max(target_counts[s][0], 1.0)
            denom1 = max(target_counts[s][1], 1.0)
            rem0 = (target_counts[s][0] - assigned_counts[s][0]) / denom0
            rem1 = (target_counts[s][1] - assigned_counts[s][1]) / denom1
            score = grp["c0"] * rem0 + grp["c1"] * rem1
            if score > best_score:
                best_score = score
                best_split = s
        assert best_split is not None
        split_indices[best_split].extend(grp["indices"])
        assigned_counts[best_split][0] += grp["c0"]
        assigned_counts[best_split][1] += grp["c1"]

    splits: Dict[str, pd.DataFrame] = {}
    for s in split_names:
        sdf = (
            working_df.loc[split_indices[s]]
            .sample(frac=1.0, random_state=seed)
            .reset_index(drop=True)
        )
        sdf["split"] = s
        splits[s] = sdf
        sdf.to_csv(output_dir / f"{s}.csv", index=False)

    excluded_exact_df.to_csv(output_dir / "excluded_exact_duplicates.csv", index=False)
    corrupted_df = indexed_df[~indexed_df["is_valid"].fillna(False)].copy()
    corrupted_df.to_csv(output_dir / "excluded_corrupted_images.csv", index=False)

    # Leakage verification assertions
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            assert set(splits[s1]["filepath"]).isdisjoint(set(splits[s2]["filepath"]))
            assert set(splits[s1]["sha256"]).isdisjoint(set(splits[s2]["sha256"]))
            assert set(splits[s1]["duplicate_group_id"]).isdisjoint(
                set(splits[s2]["duplicate_group_id"])
            )

    summary = {
        "seed": seed,
        "deduplicate_exact": deduplicate_exact,
        "total_valid_images": int(len(valid_df)),
        "excluded_exact_duplicates": int(len(excluded_exact_df)),
        "excluded_corrupted_or_unsupported": int(len(corrupted_df)),
        "retained_for_splits": int(len(working_df)),
        "splits": {
            s: {
                "total": int(len(splits[s])),
                "No_Collision": int((splits[s]["label"] == 0).sum()),
                "Collision": int((splits[s]["label"] == 1).sum()),
                "collision_ratio": round(
                    float((splits[s]["label"] == 1).mean()) if len(splits[s]) else 0.0,
                    4,
                ),
            }
            for s in split_names
        },
        "leakage_checks": {
            "filepath_disjoint": True,
            "sha256_disjoint": True,
            "duplicate_group_disjoint": True,
        },
    }
    with (output_dir / "split_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return splits, summary


def create_smoke_test_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    max_samples: int = config.SMOKE_TEST_MAX_SAMPLES,
    seed: int = config.RANDOM_SEED,
) -> Dict[str, pd.DataFrame]:
    """
    Select a balanced, leakage-free subset (up to `max_samples`, default 500)
    from existing train/val/test DataFrames for end-to-end pipeline verification.
    """
    def _sample_balanced(df: pd.DataFrame, target_n: int) -> pd.DataFrame:
        if len(df) <= target_n:
            return df.copy().reset_index(drop=True)
        half = target_n // 2
        c0 = df[df["label"] == 0]
        c1 = df[df["label"] == 1]
        n0 = min(len(c0), half)
        n1 = min(len(c1), target_n - n0)
        if n0 + n1 < target_n:
            extra = min(len(c0) - n0, target_n - (n0 + n1))
            n0 += extra
        parts = [
            c0.sample(n=n0, random_state=seed) if n0 > 0 else c0.iloc[:0],
            c1.sample(n=n1, random_state=seed) if n1 > 0 else c1.iloc[:0],
        ]
        return (
            pd.concat(parts, ignore_index=True)
            .sample(frac=1.0, random_state=seed)
            .reset_index(drop=True)
        )

    total_available = len(train_df) + len(val_df) + len(test_df)
    capped_total = min(max_samples, total_available)

    n_train = max(2, int(round(capped_total * config.TRAIN_RATIO)))
    n_val = max(2, int(round(capped_total * config.VAL_RATIO)))
    n_test = max(2, capped_total - n_train - n_val)

    return {
        "train": _sample_balanced(train_df, min(n_train, len(train_df))),
        "val": _sample_balanced(val_df, min(n_val, len(val_df))),
        "test": _sample_balanced(test_df, min(n_test, len(test_df))),
    }


def build_transforms(
    image_size: int = config.IMAGE_SIZE,
    mean: Tuple[float, float, float] = config.IMAGENET_MEAN,
    std: Tuple[float, float, float] = config.IMAGENET_STD,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Build training (with augmentation) and evaluation (deterministic) transforms.
    Assumes PIL RGB input images.
    """
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.05,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_transform, eval_transform
