from pathlib import Path

import cv2
import numpy as np

from autolabel.ingest.loader import discover_media
from autolabel.ingest.quality_filter import compute_blur_score, filter_and_ingest
from autolabel.state import StageStatus, StateManager


def _write_checkerboard(path: Path, blur_ksize: int = 0) -> None:
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[::8, ::8] = 255
    img[4::8, 4::8] = 200
    if blur_ksize > 0:
        img = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 0)
    cv2.imwrite(str(path), img)


def test_blur_and_dedup_filtering(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw" / "scene_a"
    raw_dir.mkdir(parents=True)
    ws_dir = tmp_path / "workspace"

    sharp_1 = raw_dir / "sharp_1.jpg"
    sharp_dup = raw_dir / "sharp_2_dup.jpg"
    blurry = raw_dir / "blurry.jpg"

    _write_checkerboard(sharp_1, blur_ksize=0)
    _write_checkerboard(sharp_dup, blur_ksize=0)  # Exact duplicate
    _write_checkerboard(blurry, blur_ksize=21)    # Heavily blurred

    assert compute_blur_score(sharp_1) > compute_blur_score(blurry)

    items, corrupted = discover_media(tmp_path / "raw", ws_dir, group_by="source")
    assert len(items) == 3
    assert len(corrupted) == 0
    assert all(i.group_id == "scene_a" for i in items)

    sm = StateManager(ws_dir / "state.db")
    summary = filter_and_ingest(
        items=items,
        state=sm,
        blur_threshold=100.0,
        dedup_hamming_distance=4,
    )

    assert summary.accepted == 1
    assert summary.rejected_blur == 1
    assert summary.rejected_duplicate == 1
    assert len(sm.get_by_status(StageStatus.INGESTED)) == 1
    assert len(sm.get_by_status(StageStatus.REJECTED)) == 2
    sm.close()
