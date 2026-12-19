import numpy as np

from autolabel.models.sam3_verifier import compute_mask_geometry_metrics


def test_clean_mask_passes_and_tightens_box() -> None:
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:60, 20:60] = 1  # 40x40 solid square

    res = compute_mask_geometry_metrics(
        mask=mask,
        input_bbox_norm=[0.18, 0.18, 0.62, 0.62],
        independent=True,
        tighten_box=True,
    )
    assert res.passed is True
    assert res.independent is True
    assert res.box_mask_iou >= 0.70
    assert res.largest_component_ratio == 1.0
    assert len(res.polygon) >= 4
    assert res.tight_bbox == [0.2, 0.2, 0.6, 0.6]


def test_fragmented_mask_fails_verification() -> None:
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:20, 10:20] = 1
    mask[40:50, 40:50] = 1
    mask[70:80, 70:80] = 1  # 3 equal disconnected pieces -> largest component = 33%

    res = compute_mask_geometry_metrics(
        mask=mask,
        input_bbox_norm=[0.10, 0.10, 0.80, 0.80],
        min_largest_component=0.80,
    )
    assert res.passed is False
    assert any("fragmented" in r for r in res.fail_reasons)
