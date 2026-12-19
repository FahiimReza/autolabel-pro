from pathlib import Path

from autolabel.export.reporter import generate_run_report
from autolabel.fusion.tiering import apply_tiering_and_budget


def test_unblock_images_first_and_hold_image_overflow() -> None:
    # img_a has 1 uncertain box; img_b has 4 uncertain boxes; img_c is clean accept; img_d is zero-det.
    # Total boxes = 20 -> 10% budget = 2 boxes.
    # unblock_images_first should pick img_a (1 box) and overflow img_b (4 boxes) -> EXPORT_HOLD.
    detections = {
        "img_a": [
            {"final_class": "person", "bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.60},  # uncertain
            *[{"final_class": "person", "bbox": [0.3, 0.3, 0.4, 0.4], "score": 0.92} for _ in range(4)],
        ],
        "img_b": [
            *[{"final_class": "vehicle", "bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.55} for _ in range(4)],
            *[{"final_class": "vehicle", "bbox": [0.5, 0.5, 0.6, 0.6], "score": 0.95} for _ in range(6)],
        ],
        "img_c": [
            *[{"final_class": "person", "bbox": [0.2, 0.2, 0.4, 0.4], "score": 0.96} for _ in range(5)],
        ],
        "img_d": [],  # zero-det
    }

    results, summary = apply_tiering_and_budget(
        image_ids=["img_a", "img_b", "img_c", "img_d"],
        detections_by_image=detections,
        auto_accept_score=0.85,
        auto_reject_score=0.30,
        review_budget_pct=10.0,
        review_ranking="unblock_images_first",
        overflow_policy="hold_image",
        zero_det_audit_pct=100.0,
        accept_audit_pct=100.0,
    )

    assert len(results["img_a"].review_selected) == 1
    assert results["img_a"].export_hold is True
    assert len(results["img_b"].overflow_boxes) == 4
    assert results["img_b"].export_hold is True
    assert results["img_c"].export_hold is False
    assert results["img_c"].audit_flag == "accept_audit"
    assert results["img_d"].audit_flag == "zero_det_audit"
    assert summary.export_hold_images == 2


def test_ignore_region_overflow_allows_export(tmp_path: Path) -> None:
    detections = {
        "img_1": [
            {"final_class": "person", "bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.55},
            {"final_class": "person", "bbox": [0.3, 0.3, 0.4, 0.4], "score": 0.56},
        ]
    }
    results, summary = apply_tiering_and_budget(
        image_ids=["img_1"],
        detections_by_image=detections,
        auto_accept_score=0.85,
        auto_reject_score=0.30,
        review_budget_pct=0.0,  # forces all uncertain boxes into overflow
        overflow_policy="ignore_region",
    )

    assert results["img_1"].export_hold is False
    assert len(results["img_1"].accepted) == 2
    assert all(b.get("ignore") == 1 for b in results["img_1"].accepted)

    json_p, md_p = generate_run_report("test_proj", summary, tmp_path)
    assert json_p.exists() and md_p.exists()
