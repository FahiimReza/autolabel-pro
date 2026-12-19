from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Tuple, Union

import cv2
import imagehash
import numpy as np
from PIL import Image

from autolabel.ingest.loader import MediaItem
from autolabel.state import StageStatus, StateManager


@dataclass
class FilterSummary:
    total_scanned: int
    accepted: int
    rejected_blur: int
    rejected_duplicate: int
    calibrated_blur_threshold: float


def compute_blur_score(image_path: Path) -> float:
    """Return Laplacian variance; lower values indicate blurrier images."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def calibrate_blur_threshold(scores: List[float], min_floor: float = 15.0) -> float:
    """
    Auto-calibrate blur threshold from dataset distribution using median - 1.5 * IQR,
    bounded below by min_floor so sharp datasets are not over-filtered.
    """
    if not scores:
        return min_floor
    arr = np.asarray(scores, dtype=np.float64)
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    iqr = q75 - q25
    threshold = float(q25 - 1.5 * iqr)
    return max(min_floor, threshold)


def compute_phash(image_path: Path) -> imagehash.ImageHash:
    with Image.open(image_path) as im:
        return imagehash.phash(im)


def filter_and_ingest(
    items: List[MediaItem],
    state: StateManager,
    blur_threshold: Union[Literal["auto"], float] = "auto",
    dedup_hamming_distance: int = 4,
    temporal_min_gap_frames: int = 5,
) -> FilterSummary:
    """
    Register items in SQLite, apply blur + pHash deduplication filters,
    and update each image's status to INGESTED or REJECTED.
    """
    blur_scores: Dict[str, float] = {}
    for item in items:
        state.register_image(
            image_id=item.image_id,
            file_path=str(item.file_path),
            group_id=item.group_id,
            width=item.width,
            height=item.height,
        )
        blur_scores[item.image_id] = compute_blur_score(item.file_path)

    if blur_threshold == "auto":
        effective_blur_thresh = calibrate_blur_threshold(list(blur_scores.values()))
    else:
        effective_blur_thresh = float(blur_threshold)

    # Track kept hashes per group_id: list of (phash, frame_index)
    kept_hashes: Dict[str, List[Tuple[imagehash.ImageHash, int | None]]] = defaultdict(list)

    accepted = 0
    rejected_blur = 0
    rejected_dup = 0

    for item in items:
        score = blur_scores[item.image_id]
        if score < effective_blur_thresh:
            state.update_status(
                item.image_id,
                StageStatus.REJECTED,
                reject_reason=f"blur:{score:.1f}<{effective_blur_thresh:.1f}",
            )
            rejected_blur += 1
            continue

        cur_hash = compute_phash(item.file_path)
        is_dup = False
        for prev_hash, prev_frame_idx in kept_hashes[item.group_id]:
            dist = cur_hash - prev_hash
            if dist <= dedup_hamming_distance:
                # For video frames, keep if enough temporal gap has passed
                if (
                    item.is_video_frame
                    and item.frame_index is not None
                    and prev_frame_idx is not None
                    and abs(item.frame_index - prev_frame_idx) >= temporal_min_gap_frames
                ):
                    continue
                is_dup = True
                break

        if is_dup:
            state.update_status(
                item.image_id,
                StageStatus.REJECTED,
                reject_reason=f"duplicate_phash_dist<={dedup_hamming_distance}",
            )
            rejected_dup += 1
            continue

        kept_hashes[item.group_id].append((cur_hash, item.frame_index))
        state.update_status(item.image_id, StageStatus.INGESTED)
        accepted += 1

    return FilterSummary(
        total_scanned=len(items),
        accepted=accepted,
        rejected_blur=rejected_blur,
        rejected_duplicate=rejected_dup,
        calibrated_blur_threshold=round(effective_blur_thresh, 2),
    )
