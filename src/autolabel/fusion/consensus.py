from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from ensemble_boxes import weighted_boxes_fusion

from autolabel.eval.evaluate import box_iou_matrix


@dataclass
class FusedDetection:
    image_id: str
    prompt_class: str
    final_class: str
    bbox: List[float]                # normalized [x1, y1, x2, y2]
    fused_score: float
    n_agree: int
    iou_spread: float                # std of IoUs among contributing model boxes
    model_probs: Dict[str, float]    # per-model calibrated prob (0.0 if absent)


def fuse_image_detections(
    image_id: str,
    detections_by_model: Dict[str, List[Dict]],
    model_weights: Dict[str, float],
    ontology_map: Dict[str, str],
    iou_threshold: float = 0.55,
    min_models_agree: int = 2,
    solo_override_prob: float = 0.90,
    min_box_area_ratio: float = 0.001,
    max_box_area_ratio: float = 0.90,
) -> List[FusedDetection]:
    """
    Fuse multi-model detections for one image using Weighted Boxes Fusion (WBF)
    on prompt classes, enforce agreement voting + geometry filters, then map
    to final ontology classes.
    """
    model_names = sorted(detections_by_model.keys())
    if not model_names:
        return []

    prompt_classes = sorted(
        {d["prompt_class"] for dets in detections_by_model.values() for d in dets}
    )
    if not prompt_classes:
        return []
    cls_to_id = {c: i for i, c in enumerate(prompt_classes)}
    id_to_cls = {i: c for c, i in cls_to_id.items()}

    boxes_list: List[List[List[float]]] = []
    scores_list: List[List[float]] = []
    labels_list: List[List[int]] = []
    weights: List[float] = []

    for m in model_names:
        m_boxes, m_scores, m_labels = [], [], []
        for d in detections_by_model[m]:
            m_boxes.append([float(x) for x in d["bbox"]])
            m_scores.append(float(d["score"]))
            m_labels.append(cls_to_id[d["prompt_class"]])
        boxes_list.append(m_boxes)
        scores_list.append(m_scores)
        labels_list.append(m_labels)
        weights.append(float(model_weights.get(m, 1.0)))

    if all(len(b) == 0 for b in boxes_list):
        return []

    fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
        boxes_list,
        scores_list,
        labels_list,
        weights=weights,
        iou_thr=iou_threshold,
        skip_box_thr=0.0,
    )

    results: List[FusedDetection] = []
    for box, f_score, label_id in zip(fused_boxes, fused_scores, fused_labels):
        p_cls = id_to_cls[int(label_id)]
        x1, y1, x2, y2 = [float(np.clip(v, 0.0, 1.0)) for v in box]
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)

        if area < min_box_area_ratio or area > max_box_area_ratio:
            continue

        # Determine which models agreed with this fused box
        model_probs: Dict[str, float] = {m: 0.0 for m in model_names}
        agree_ious: List[float] = []
        fused_arr = np.asarray([[x1, y1, x2, y2]], dtype=np.float32)

        for m in model_names:
            same_cls = [d for d in detections_by_model[m] if d["prompt_class"] == p_cls]
            if not same_cls:
                continue
            cand_boxes = np.asarray([d["bbox"] for d in same_cls], dtype=np.float32)
            ious = box_iou_matrix(fused_arr, cand_boxes)[0]
            best_idx = int(np.argmax(ious))
            if ious[best_idx] >= iou_threshold:
                model_probs[m] = float(same_cls[best_idx]["score"])
                agree_ious.append(float(ious[best_idx]))

        n_agree = sum(1 for p in model_probs.values() if p > 0.0)
        max_single_prob = max(model_probs.values(), default=0.0)

        if n_agree < min_models_agree and max_single_prob < solo_override_prob:
            continue

        # Weighted average across agreeing models only (avoids 2-of-3 WBF compression)
        agree_num = sum(
            model_probs[m] * float(model_weights.get(m, 1.0))
            for m in model_names
            if model_probs[m] > 0.0
        )
        agree_den = sum(
            float(model_weights.get(m, 1.0))
            for m in model_names
            if model_probs[m] > 0.0
        )
        effective_score = float(agree_num / agree_den) if agree_den > 0.0 else float(f_score)
        if n_agree >= 2:
            effective_score = min(0.99, effective_score + 0.05 * (n_agree - 1))

        iou_spread = float(np.std(agree_ious)) if len(agree_ious) > 1 else 0.0
        final_cls = ontology_map.get(p_cls, p_cls)

        results.append(
            FusedDetection(
                image_id=image_id,
                prompt_class=p_cls,
                final_class=final_cls,
                bbox=[x1, y1, x2, y2],
                fused_score=round(effective_score, 4),
                n_agree=n_agree,
                iou_spread=round(iou_spread, 4),
                model_probs=model_probs,
            )
        )

    return results
