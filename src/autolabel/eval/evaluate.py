from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from autolabel.eval.bootstrap import grouped_bootstrap_ci


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) [x1, y1, x2, y2] arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute binary mask IoU."""
    inter = np.logical_and(mask_a > 0, mask_b > 0).sum()
    union = np.logical_or(mask_a > 0, mask_b > 0).sum()
    return float(inter / union) if union > 0 else 0.0


def build_grouped_stratified_folds(
    image_ids: Sequence[str],
    group_map: Dict[str, str],
    gt_by_image: Dict[str, List[Dict[str, Any]]],
    n_splits: int = 5,
) -> Dict[str, int]:
    """
    Assign each image to a fold using StratifiedGroupKFold.
    Each image is stratified by its rarest ground-truth class so rare classes
    are spread evenly across folds without leaking group_id.
    """
    class_counts: Counter[str] = Counter()
    for img_id in image_ids:
        for ann in gt_by_image.get(img_id, []):
            class_counts[str(ann["class_name"])] += 1

    y_labels: List[str] = []
    groups: List[str] = []
    for img_id in image_ids:
        anns = gt_by_image.get(img_id, [])
        if not anns:
            y_labels.append("__background__")
        else:
            rarest = min((str(a["class_name"]) for a in anns), key=lambda c: class_counts[c])
            y_labels.append(rarest)
        groups.append(group_map[img_id])

    unique_groups = len(set(groups))
    effective_splits = min(n_splits, unique_groups)
    if effective_splits < 2:
        return {img_id: 0 for img_id in image_ids}

    sgkf = StratifiedGroupKFold(n_splits=effective_splits)
    fold_map: Dict[str, int] = {}
    X_dummy = np.zeros(len(image_ids))

    for fold_idx, (_, val_idx) in enumerate(sgkf.split(X_dummy, y_labels, groups)):
        for i in val_idx:
            fold_map[image_ids[i]] = fold_idx

    return fold_map


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """101-point COCO-style interpolated Average Precision."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    recall_thresholds = np.linspace(0.0, 1.0, 101)
    ap = np.mean([mpre[mrec >= t].max() if np.any(mrec >= t) else 0.0 for t in recall_thresholds])
    return float(ap)


def evaluate_class_at_iou(
    image_ids: Sequence[str],
    gt_by_image: Dict[str, List[Dict[str, Any]]],
    pred_by_image: Dict[str, List[Dict[str, Any]]],
    class_name: str,
    iou_threshold: float = 0.50,
) -> Dict[str, float]:
    """Compute precision, recall, and AP for a single class at a given IoU threshold."""
    gt_count = 0
    gt_matched: Dict[Tuple[int, str], np.ndarray] = {}
    gt_boxes_map: Dict[Tuple[int, str], np.ndarray] = {}
    all_preds: List[Tuple[float, int, str, List[float]]] = []

    # Use positional index so bootstrap-duplicated image_ids are tracked independently
    for pos_idx, img_id in enumerate(image_ids):
        gts = [g["bbox"] for g in gt_by_image.get(img_id, []) if g["class_name"] == class_name]
        gt_count += len(gts)
        gt_boxes_map[(pos_idx, img_id)] = np.asarray(gts, dtype=np.float32).reshape(-1, 4)
        gt_matched[(pos_idx, img_id)] = np.zeros(len(gts), dtype=bool)

        for p in pred_by_image.get(img_id, []):
            if p["class_name"] == class_name:
                all_preds.append((float(p["score"]), pos_idx, img_id, p["bbox"]))

    if gt_count == 0 and not all_preds:
        return {"precision": 1.0, "recall": 1.0, "ap": 1.0}
    if gt_count == 0 or not all_preds:
        return {"precision": 0.0, "recall": 0.0, "ap": 0.0}

    all_preds.sort(key=lambda x: x[0], reverse=True)
    tp = np.zeros(len(all_preds), dtype=np.float32)
    fp = np.zeros(len(all_preds), dtype=np.float32)

    for idx, (_, pos_idx, img_id, bbox) in enumerate(all_preds):
        gt_boxes = gt_boxes_map[(pos_idx, img_id)]
        if len(gt_boxes) == 0:
            fp[idx] = 1.0
            continue

        ious = box_iou_matrix(np.asarray([bbox], dtype=np.float32), gt_boxes)[0]
        best_j = int(np.argmax(ious))
        if ious[best_j] >= iou_threshold and not gt_matched[(pos_idx, img_id)][best_j]:
            tp[idx] = 1.0
            gt_matched[(pos_idx, img_id)][best_j] = True
        else:
            fp[idx] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / max(gt_count, 1)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

    return {
        "precision": float(precisions[-1]),
        "recall": float(recalls[-1]),
        "ap": _compute_ap(recalls, precisions),
    }


def evaluate_dataset(
    image_ids: Sequence[str],
    group_map: Dict[str, str],
    gt_by_image: Dict[str, List[Dict[str, Any]]],
    pred_by_image: Dict[str, List[Dict[str, Any]]],
    classes: Sequence[str],
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluate per-class precision, recall, AP@50, mAP@50, and mAP@50:95
    with grouped 95% bootstrap confidence intervals.
    """
    iou_thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]

    def _score_subset(sub_ids: List[str]) -> Dict[str, float]:
        flat: Dict[str, float] = {}
        ap50_list: List[float] = []
        ap50_95_list: List[float] = []

        for cls in classes:
            res50 = evaluate_class_at_iou(sub_ids, gt_by_image, pred_by_image, cls, iou_threshold=0.50)
            flat[f"{cls}/precision"] = res50["precision"]
            flat[f"{cls}/recall"] = res50["recall"]
            flat[f"{cls}/ap50"] = res50["ap"]
            ap50_list.append(res50["ap"])

            aps = [res50["ap"]] + [
                evaluate_class_at_iou(sub_ids, gt_by_image, pred_by_image, cls, iou_threshold=t)["ap"]
                for t in iou_thresholds[1:]
            ]
            cls_ap50_95 = float(np.mean(aps))
            flat[f"{cls}/ap50_95"] = cls_ap50_95
            ap50_95_list.append(cls_ap50_95)

        flat["mAP50"] = float(np.mean(ap50_list)) if ap50_list else 0.0
        flat["mAP50_95"] = float(np.mean(ap50_95_list)) if ap50_95_list else 0.0
        return flat

    ci_results = grouped_bootstrap_ci(
        image_ids=image_ids,
        group_map=group_map,
        metric_fn=_score_subset,
        n_samples=bootstrap_samples,
        ci=0.95,
        seed=seed,
    )

    return {
        metric: {"value": round(val, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}
        for metric, (val, lo, hi) in ci_results.items()
    }


def load_eval_json(path: Path) -> Tuple[List[str], Dict[str, str], Dict[str, List[Dict[str, Any]]]]:
    """
    Load standardized evaluation JSON:
    {
      "images": [{"image_id": "...", "group_id": "..."}],
      "annotations": {"img_1": [{"class_name": "person", "bbox": [x1,y1,x2,y2], "score": 0.9}]}
    }
    """
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    image_ids = [img["image_id"] for img in data["images"]]
    group_map = {img["image_id"]: img["group_id"] for img in data["images"]}
    return image_ids, group_map, data["annotations"]
