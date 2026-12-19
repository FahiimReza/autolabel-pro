from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, List, Sequence

import numpy as np

from autolabel.eval.evaluate import box_iou_matrix


def compute_voter_error_correlation(
    image_ids: Sequence[str],
    gt_by_image: Dict[str, List[Dict[str, Any]]],
    preds_by_model: Dict[str, Dict[str, List[Dict[str, Any]]]],
    iou_threshold: float = 0.50,
) -> Dict[str, float]:
    """
    For every ground-truth object, record whether each detector missed it (1 = miss, 0 = hit).
    Returns Pearson correlation of miss vectors for each pair of detectors.
    High correlation (> 0.7) indicates shared blind spots.
    """
    model_names = sorted(preds_by_model.keys())
    miss_vectors: Dict[str, List[int]] = {m: [] for m in model_names}

    for img_id in image_ids:
        gts = gt_by_image.get(img_id, [])
        for gt in gts:
            gt_box = np.asarray([gt["bbox"]], dtype=np.float32)
            gt_cls = gt["class_name"]

            for m in model_names:
                preds = [
                    p["bbox"]
                    for p in preds_by_model[m].get(img_id, [])
                    if p["class_name"] == gt_cls
                ]
                if not preds:
                    miss_vectors[m].append(1)
                    continue
                ious = box_iou_matrix(gt_box, np.asarray(preds, dtype=np.float32))[0]
                miss_vectors[m].append(0 if float(np.max(ious)) >= iou_threshold else 1)

    correlations: Dict[str, float] = {}
    for m1, m2 in combinations(model_names, 2):
        v1 = np.asarray(miss_vectors[m1], dtype=np.float64)
        v2 = np.asarray(miss_vectors[m2], dtype=np.float64)
        if len(v1) < 2 or np.std(v1) == 0 or np.std(v2) == 0:
            corr = 0.0
        else:
            corr = float(np.corrcoef(v1, v2)[0, 1])
        correlations[f"{m1}_vs_{m2}"] = round(corr, 4)

    return correlations
