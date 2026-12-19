from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


@dataclass
class MediaItem:
    image_id: str
    file_path: Path
    group_id: str
    width: int
    height: int
    is_video_frame: bool = False
    frame_index: Optional[int] = None


def _make_image_id(path: Path, root: Path) -> str:
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel = path.resolve().as_posix()
    return hashlib.sha1(rel.encode("utf-8")).hexdigest()[:16]


def _assign_group_id(path: Path, input_root: Path, group_by: str) -> str:
    if group_by == "folder":
        return path.parent.name or "root"
    # Default ("source"): immediate subfolder name if nested, otherwise file stem
    try:
        rel_parts = path.resolve().relative_to(input_root.resolve()).parts
        if len(rel_parts) > 1:
            return rel_parts[0]
    except ValueError:
        pass
    return path.parent.name or path.stem


def extract_video_frames(
    video_path: Path,
    out_dir: Path,
    sample_fps: float = 1.0,
) -> List[Tuple[Path, int]]:
    """Extract frames from a video at sample_fps and return (frame_path, frame_idx) pairs."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(native_fps / max(sample_fps, 0.1))))

    video_out = out_dir / video_path.stem
    video_out.mkdir(parents=True, exist_ok=True)

    extracted: List[Tuple[Path, int]] = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            frame_file = video_out / f"{video_path.stem}_f{frame_idx:06d}.jpg"
            if not frame_file.exists():
                cv2.imwrite(str(frame_file), frame)
            extracted.append((frame_file, frame_idx))
        frame_idx += 1

    cap.release()
    return extracted


def discover_media(
    input_dir: Path,
    workspace_dir: Path,
    group_by: str = "source",
    video_fps: float = 1.0,
) -> Tuple[List[MediaItem], List[Tuple[Path, str]]]:
    """
    Scan input_dir for images and videos.
    Returns:
        (valid_items, corrupted_items_with_reason)
    """
    valid_items: List[MediaItem] = []
    corrupted: List[Tuple[Path, str]] = []
    frames_root = workspace_dir / "extracted_frames"

    if not input_dir.exists():
        return valid_items, corrupted

    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()

        if ext in IMAGE_EXTS:
            img = cv2.imread(str(path))
            if img is None:
                corrupted.append((path, "corrupted_or_unreadable_image"))
                continue
            h, w = img.shape[:2]
            group_id = _assign_group_id(path, input_dir, group_by)
            valid_items.append(
                MediaItem(
                    image_id=_make_image_id(path, input_dir),
                    file_path=path,
                    group_id=group_id,
                    width=w,
                    height=h,
                    is_video_frame=False,
                )
            )
        elif ext in VIDEO_EXTS:
            frames = extract_video_frames(path, frames_root, sample_fps=video_fps)
            if not frames:
                corrupted.append((path, "unreadable_video"))
                continue
            group_id = path.stem  # Each video is its own group_id
            for frame_path, f_idx in frames:
                img = cv2.imread(str(frame_path))
                if img is None:
                    corrupted.append((frame_path, "corrupted_extracted_frame"))
                    continue
                h, w = img.shape[:2]
                valid_items.append(
                    MediaItem(
                        image_id=_make_image_id(frame_path, frames_root),
                        file_path=frame_path,
                        group_id=group_id,
                        width=w,
                        height=h,
                        is_video_frame=True,
                        frame_index=f_idx,
                    )
                )

    return valid_items, corrupted
