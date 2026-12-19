import json
from pathlib import Path

import cv2
import numpy as np

from autolabel.fusion.tiering import TieredImageResult
from autolabel.review.queue import export_review_queue, import_review_corrections
from autolabel.state import StageStatus, StateManager


def test_review_queue_export_and_import_clears_export_hold(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.jpg"
    cv2.imwrite(str(img_path), np.zeros((100, 200, 3), dtype=np.uint8))

    sm = StateManager(tmp_path / "state.db")
    sm.register_image("img_001", str(img_path), "grp_1", width=200, height=100)
    sm.update_status("img_001", StageStatus.TIERED)
    sm.set_export_hold("img_001", hold=True, reason="pending_review:1_boxes")

    assert sm.get_stats()["export_hold_count"] == 1

    images = [{"image_id": "img_001", "file_path": str(img_path), "group_id": "grp_1", "width": 200, "height": 100}]
    tiered = {
        "img_001": TieredImageResult(
            image_id="img_001",
            accepted=[],
            review_selected=[{"final_class": "person", "bbox": [0.1, 0.2, 0.5, 0.8], "score": 0.62}],
            export_hold=True,
            hold_reason="pending_review:1_boxes",
        )
    }

    queue_dir, count = export_review_queue(
        images=images,
        tiered_results=tiered,
        class_names=["person", "vehicle"],
        output_dir=tmp_path / "out",
        target="cvat",
    )
    assert count == 1
    coco_path = queue_dir / "annotations.json"
    manifest_path = queue_dir / "review_manifest.json"
    assert coco_path.exists() and manifest_path.exists()

    # Simulate human reviewer adjusting the box and re-importing
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    coco["annotations"][0]["bbox"] = [20.0, 20.0, 80.0, 60.0]
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    updated = import_review_corrections(coco_path, sm, manifest_path=manifest_path, reviewer="diego")
    assert updated == 1

    stats = sm.get_stats()
    assert stats["export_hold_count"] == 0
    assert stats["human_reviewed_count"] == 1
    assert len(sm.get_exportable_images()) == 1
    sm.close()
