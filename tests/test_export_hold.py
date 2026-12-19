import json
from pathlib import Path

import cv2
import numpy as np

from autolabel.export.exporter import export_coco_split, export_yolo_split, write_yolo_data_yaml


def test_export_refuses_export_hold_images(tmp_path: Path) -> None:
    img_clean = tmp_path / "clean.jpg"
    img_held = tmp_path / "held.jpg"
    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(img_clean), blank)
    cv2.imwrite(str(img_held), blank)

    images = [
        {"image_id": "id_clean", "file_path": str(img_clean), "group_id": "g1", "width": 100, "height": 100, "export_hold": 0},
        {"image_id": "id_held", "file_path": str(img_held), "group_id": "g1", "width": 100, "height": 100, "export_hold": 1},
    ]
    anns = {
        "id_clean": [{"final_class": "person", "bbox": [0.1, 0.1, 0.5, 0.5]}],
        "id_held": [{"final_class": "person", "bbox": [0.2, 0.2, 0.6, 0.6]}],
    }

    out_dir = tmp_path / "out"
    count = export_yolo_split("train", images, anns, ["person"], out_dir, skip_export_hold=True)
    yaml_path = write_yolo_data_yaml(["person"], out_dir)
    coco_path = export_coco_split("train", images, anns, ["person"], out_dir, skip_export_hold=True)

    assert count == 1
    assert yaml_path.exists()
    assert len(list((out_dir / "yolo" / "labels" / "train").glob("*.txt"))) == 1

    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    assert len(coco["images"]) == 1
    assert coco["images"][0]["file_name"] == "clean.jpg"
