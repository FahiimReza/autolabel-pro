from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from autolabel.fusion.tiering import TieredImageResult
from autolabel.state import StateManager


def export_review_queue(
    images: Sequence[Dict[str, Any]],
    tiered_results: Dict[str, TieredImageResult],
    class_names: Sequence[str],
    output_dir: Path,
    target: Literal["cvat", "label_studio", "fiftyone"] = "cvat",
) -> Tuple[Path, int]:
    """
    Export pending review images + audit spot-check images with pre-annotations
    in COCO JSON format (universally importable into CVAT, Label Studio, and FiftyOne).
    """
    queue_dir = output_dir / "review_queue"
    img_dir = queue_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    cls_to_id = {name: idx + 1 for idx, name in enumerate(class_names)}
    coco_images: List[Dict[str, Any]] = []
    coco_anns: List[Dict[str, Any]] = []
    manifest: Dict[str, Dict[str, Any]] = {}
    ls_tasks: List[Dict[str, Any]] = []

    ann_id = 1
    coco_img_id = 1

    for img in images:
        iid = img["image_id"]
        res = tiered_results.get(iid)
        if res is None:
            continue

        needs_review = len(res.review_selected) > 0 or res.audit_flag is not None
        if not needs_review:
            continue

        src_path = Path(img["file_path"])
        if not src_path.exists():
            continue

        dst_name = f"{iid}_{src_path.name}"
        shutil.copy2(src_path, img_dir / dst_name)

        w = int(img["width"])
        h = int(img["height"])
        coco_images.append(
            {
                "id": coco_img_id,
                "file_name": dst_name,
                "width": w,
                "height": h,
            }
        )
        manifest[dst_name] = {
            "image_id": iid,
            "group_id": img["group_id"],
            "hold_reason": res.hold_reason,
            "audit_flag": res.audit_flag,
        }

        # Include both accepted and review_selected boxes as pre-annotations
        pre_anns = res.accepted + res.review_selected
        ls_results: List[Dict[str, Any]] = []

        for ann in pre_anns:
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
                    "image_id": coco_img_id,
                    "category_id": cls_to_id[cls_name],
                    "bbox": [px, py, pw, ph],
                    "area": round(pw * ph, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

            if target == "label_studio":
                ls_results.append(
                    {
                        "from_name": "label",
                        "to_name": "image",
                        "type": "rectanglelabels",
                        "value": {
                            "x": round(x1 * 100.0, 2),
                            "y": round(y1 * 100.0, 2),
                            "width": round((x2 - x1) * 100.0, 2),
                            "height": round((y2 - y1) * 100.0, 2),
                            "rectanglelabels": [cls_name],
                        },
                    }
                )

        if target == "label_studio":
            ls_tasks.append(
                {
                    "data": {"image": f"/data/local-files/?d=review_queue/images/{dst_name}"},
                    "predictions": [{"model_version": "autolabel-pro-v2.3", "result": ls_results}],
                }
            )

        coco_img_id += 1

    coco_payload = {
        "images": coco_images,
        "categories": [{"id": idx + 1, "name": name} for idx, name in enumerate(class_names)],
        "annotations": coco_anns,
    }
    (queue_dir / "annotations.json").write_text(json.dumps(coco_payload, indent=2), encoding="utf-8")
    (queue_dir / "review_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if target == "label_studio":
        (queue_dir / "label_studio_tasks.json").write_text(
            json.dumps(ls_tasks, indent=2), encoding="utf-8"
        )

    return queue_dir, len(coco_images)


def import_review_corrections(
    corrected_coco_json: Path,
    state: StateManager,
    manifest_path: Optional[Path] = None,
    reviewer: str = "local",
) -> int:
    """
    Import human-corrected COCO JSON from CVAT/Label Studio, persist overrides
    in SQLite, and clear EXPORT_HOLD for every reviewed image.
    """
    coco = json.loads(corrected_coco_json.read_text(encoding="utf-8"))
    manifest: Dict[str, Dict[str, Any]] = {}
    if manifest_path and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    cat_id_to_name = {c["id"]: c["name"] for c in coco.get("categories", [])}
    anns_by_coco_img: Dict[int, List[Dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        anns_by_coco_img.setdefault(ann["image_id"], []).append(ann)

    updated = 0
    for img_entry in coco.get("images", []):
        fname = Path(img_entry["file_name"]).name
        w = max(1, int(img_entry["width"]))
        h = max(1, int(img_entry["height"]))

        if fname in manifest:
            pipeline_image_id = manifest[fname]["image_id"]
        else:
            # Fallback: extract prefix before first underscore
            pipeline_image_id = fname.split("_")[0]

        normalized_anns: List[Dict[str, Any]] = []
        for ann in anns_by_coco_img.get(img_entry["id"], []):
            cls_name = cat_id_to_name.get(ann["category_id"])
            if not cls_name:
                continue
            px, py, pw, ph = ann["bbox"]
            x1 = max(0.0, min(1.0, px / w))
            y1 = max(0.0, min(1.0, py / h))
            x2 = max(0.0, min(1.0, (px + pw) / w))
            y2 = max(0.0, min(1.0, (py + ph) / h))
            normalized_anns.append(
                {
                    "final_class": cls_name,
                    "bbox": [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)],
                    "score": 1.0,
                    "source": "human_override",
                }
            )

        state.save_human_override(
            image_id=pipeline_image_id,
            annotations={"annotations": normalized_anns},
            reviewer=reviewer,
        )
        updated += 1

    return updated
