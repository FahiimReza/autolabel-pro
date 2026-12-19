from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Sequence

import yaml


def _filter_non_held(images: Sequence[Dict[str, Any]], skip_export_hold: bool = True) -> List[Dict[str, Any]]:
    if not skip_export_hold:
        return list(images)
    return [img for img in images if not bool(img.get("export_hold", 0))]


def export_yolo_split(
    split_name: str,
    images: Sequence[Dict[str, Any]],
    annotations_by_image: Dict[str, List[Dict[str, Any]]],
    class_names: Sequence[str],
    output_dir: Path,
    skip_export_hold: bool = True,
) -> int:
    """Export one split ('train' or 'val') in YOLO normalized .txt format."""
    valid_images = _filter_non_held(images, skip_export_hold=skip_export_hold)
    cls_to_id = {name: idx for idx, name in enumerate(class_names)}

    img_out_dir = output_dir / "yolo" / "images" / split_name
    lbl_out_dir = output_dir / "yolo" / "labels" / split_name
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    exported = 0
    for img in valid_images:
        src_path = Path(img["file_path"])
        if not src_path.exists():
            continue

        stem = f"{img['image_id']}_{src_path.stem}"
        dst_img = img_out_dir / f"{stem}{src_path.suffix.lower()}"
        dst_lbl = lbl_out_dir / f"{stem}.txt"

        shutil.copy2(src_path, dst_img)

        lines: List[str] = []
        for ann in annotations_by_image.get(img["image_id"], []):
            cls_name = ann["final_class"]
            if cls_name not in cls_to_id:
                continue
            x1, y1, x2, y2 = ann["bbox"]
            cx = max(0.0, min(1.0, (x1 + x2) / 2.0))
            cy = max(0.0, min(1.0, (y1 + y2) / 2.0))
            bw = max(0.0, min(1.0, x2 - x1))
            bh = max(0.0, min(1.0, y2 - y1))
            if bw <= 0.0 or bh <= 0.0:
                continue
            lines.append(f"{cls_to_id[cls_name]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        dst_lbl.write_text("\n".join(lines), encoding="utf-8")
        exported += 1

    return exported


def write_yolo_data_yaml(class_names: Sequence[str], output_dir: Path) -> Path:
    yolo_root = output_dir / "yolo"
    yolo_root.mkdir(parents=True, exist_ok=True)
    data_yaml = {
        "path": str(yolo_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {idx: name for idx, name in enumerate(class_names)},
    }
    yaml_path = yolo_root / "data.yaml"
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)
    return yaml_path


def export_coco_split(
    split_name: str,
    images: Sequence[Dict[str, Any]],
    annotations_by_image: Dict[str, List[Dict[str, Any]]],
    class_names: Sequence[str],
    output_dir: Path,
    skip_export_hold: bool = True,
) -> Path:
    """Export one split ('train' or 'val') in COCO JSON format (pixel coordinates)."""
    valid_images = _filter_non_held(images, skip_export_hold=skip_export_hold)
    cls_to_id = {name: idx + 1 for idx, name in enumerate(class_names)}

    coco_dir = output_dir / "coco"
    coco_dir.mkdir(parents=True, exist_ok=True)

    coco_images: List[Dict[str, Any]] = []
    coco_anns: List[Dict[str, Any]] = []
    ann_id = 1

    for img_idx, img in enumerate(valid_images, start=1):
        w = int(img["width"])
        h = int(img["height"])
        coco_images.append(
            {
                "id": img_idx,
                "file_name": Path(img["file_path"]).name,
                "width": w,
                "height": h,
                "group_id": img["group_id"],
            }
        )

        for ann in annotations_by_image.get(img["image_id"], []):
            cls_name = ann["final_class"]
            if cls_name not in cls_to_id:
                continue
            x1, y1, x2, y2 = ann["bbox"]
            px = round(x1 * w, 2)
            py = round(y1 * h, 2)
            pw = round((x2 - x1) * w, 2)
            ph = round((y2 - y1) * h, 2)
            if pw <= 0 or ph <= 0:
                continue

            coco_anns.append(
                {
                    "id": ann_id,
                    "image_id": img_idx,
                    "category_id": cls_to_id[cls_name],
                    "bbox": [px, py, pw, ph],
                    "area": round(pw * ph, 2),
                    "iscrowd": int(ann.get("ignore", 0)),
                }
            )
            ann_id += 1

    payload = {
        "images": coco_images,
        "categories": [{"id": idx + 1, "name": name} for idx, name in enumerate(class_names)],
        "annotations": coco_anns,
    }
    out_path = coco_dir / f"instances_{split_name}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path
