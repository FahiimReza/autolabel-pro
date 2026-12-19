from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Sequence, Tuple

import numpy as np


@dataclass
class TieredImageResult:
    image_id: str
    accepted: List[Dict[str, Any]] = field(default_factory=list)
    review_selected: List[Dict[str, Any]] = field(default_factory=list)
    overflow_boxes: List[Dict[str, Any]] = field(default_factory=list)
    rejected: List[Dict[str, Any]] = field(default_factory=list)
    export_hold: bool = False
    hold_reason: str | None = None
    audit_flag: str | None = None  # "zero_det_audit" | "accept_audit" | None


@dataclass
class TieringSummary:
    total_images: int
    total_boxes: int
    accepted_boxes: int
    review_boxes_selected: int
    overflow_boxes: int
    rejected_boxes: int
    export_hold_images: int
    zero_det_audit_images: int
    accept_audit_images: int
    review_queue_image_ids: List[str]


def _box_uncertainty(score: float, mid: float) -> float:
    """Higher value means closer to the decision midpoint (more uncertain)."""
    return 1.0 - abs(score - mid)


def apply_tiering_and_budget(
    image_ids: Sequence[str],
    detections_by_image: Dict[str, List[Dict[str, Any]]],
    auto_accept_score: float = 0.85,
    auto_reject_score: float = 0.30,
    review_budget_pct: float = 5.0,
    review_ranking: Literal["unblock_images_first", "box_uncertainty"] = "unblock_images_first",
    overflow_policy: Literal["hold_image", "ignore_region"] = "hold_image",
    zero_det_audit_pct: float = 5.0,
    accept_audit_pct: float = 2.0,
    max_boxes_per_image: int | None = None,
    seed: int = 42,
) -> Tuple[Dict[str, TieredImageResult], TieringSummary]:
    """
    Partition scored detections into ACCEPT / REVIEW / REJECT, enforce the
    review budget using either image-unblocking or box-uncertainty ranking,
    apply overflow policy (hold_image -> EXPORT_HOLD, ignore_region -> ignore=1),
    and sample zero-detection and auto-accept audit images.
    """
    if auto_reject_score >= auto_accept_score:
        raise ValueError("auto_reject_score must be less than auto_accept_score.")

    results: Dict[str, TieredImageResult] = {}
    review_candidates_by_image: Dict[str, List[Dict[str, Any]]] = {}
    total_boxes = 0

    # Step 1: Initial score-based split per image
    for img_id in image_ids:
        dets = list(detections_by_image.get(img_id, []))
        if max_boxes_per_image is not None and len(dets) > max_boxes_per_image:
            dets.sort(key=lambda d: float(d.get("score", 0.0)), reverse=True)
            dets = dets[:max_boxes_per_image]

        total_boxes += len(dets)
        res = TieredImageResult(image_id=img_id)
        rev_list: List[Dict[str, Any]] = []

        for d in dets:
            score = float(d.get("score", 0.0))
            if score >= auto_accept_score:
                res.accepted.append(d)
            elif score <= auto_reject_score:
                res.rejected.append(d)
            else:
                rev_list.append(d)

        results[img_id] = res
        if rev_list:
            review_candidates_by_image[img_id] = rev_list

    # Step 2: Enforce review budget
    budget_boxes = int(round(total_boxes * (review_budget_pct / 100.0)))
    if review_budget_pct > 0.0 and total_boxes > 0:
        budget_boxes = max(1, budget_boxes)

    mid = (auto_accept_score + auto_reject_score) / 2.0
    selected_boxes = 0

    if review_ranking == "unblock_images_first":
        # Prioritize images with the fewest uncertain boxes so each review unit
        # unblocks the maximum number of clean images for export.
        ordered_imgs = sorted(
            review_candidates_by_image.keys(),
            key=lambda iid: (
                len(review_candidates_by_image[iid]),
                -max(_box_uncertainty(float(d.get("score", 0.0)), mid) for d in review_candidates_by_image[iid]),
            ),
        )
        for iid in ordered_imgs:
            cands = review_candidates_by_image[iid]
            if selected_boxes + len(cands) <= budget_boxes or (selected_boxes == 0 and budget_boxes > 0):
                results[iid].review_selected.extend(cands)
                selected_boxes += len(cands)
            else:
                results[iid].overflow_boxes.extend(cands)
    else:
        # Global box-level uncertainty ranking
        flat_cands: List[Tuple[float, str, Dict[str, Any]]] = []
        for iid, cands in review_candidates_by_image.items():
            for d in cands:
                flat_cands.append((_box_uncertainty(float(d.get("score", 0.0)), mid), iid, d))
        flat_cands.sort(key=lambda x: x[0], reverse=True)

        for _, iid, d in flat_cands:
            if selected_boxes < budget_boxes:
                results[iid].review_selected.append(d)
                selected_boxes += 1
            else:
                results[iid].overflow_boxes.append(d)

    # Step 3: Apply EXPORT_HOLD / overflow policy
    review_queue_ids: List[str] = []
    for iid in image_ids:
        res = results[iid]
        has_review = len(res.review_selected) > 0
        has_overflow = len(res.overflow_boxes) > 0

        if has_review:
            review_queue_ids.append(iid)
            res.export_hold = True
            res.hold_reason = f"pending_review:{len(res.review_selected)}_boxes"

        if has_overflow:
            if overflow_policy == "hold_image":
                res.export_hold = True
                prev = f"{res.hold_reason}+" if res.hold_reason else ""
                res.hold_reason = f"{prev}review_overflow:{len(res.overflow_boxes)}_boxes"
            elif overflow_policy == "ignore_region":
                for box in res.overflow_boxes:
                    ignored = dict(box)
                    ignored["ignore"] = 1
                    res.accepted.append(ignored)

    # Step 4: Audit sampling (zero-detection + auto-accept spot-checks)
    rng = np.random.default_rng(seed)

    zero_det_ids = [
        iid
        for iid in image_ids
        if not results[iid].accepted and not results[iid].review_selected and not results[iid].overflow_boxes
    ]
    n_zero_audit = int(round(len(zero_det_ids) * (zero_det_audit_pct / 100.0)))
    if zero_det_audit_pct > 0.0 and zero_det_ids:
        n_zero_audit = max(1, min(len(zero_det_ids), n_zero_audit))
    zero_sampled = list(rng.choice(zero_det_ids, size=n_zero_audit, replace=False)) if n_zero_audit > 0 else []
    for iid in zero_sampled:
        results[iid].audit_flag = "zero_det_audit"

    clean_accept_ids = [
        iid
        for iid in image_ids
        if results[iid].accepted and not results[iid].export_hold
    ]
    n_acc_audit = int(round(len(clean_accept_ids) * (accept_audit_pct / 100.0)))
    if accept_audit_pct > 0.0 and clean_accept_ids:
        n_acc_audit = max(1, min(len(clean_accept_ids), n_acc_audit))
    acc_sampled = list(rng.choice(clean_accept_ids, size=n_acc_audit, replace=False)) if n_acc_audit > 0 else []
    for iid in acc_sampled:
        results[iid].audit_flag = "accept_audit"

    summary = TieringSummary(
        total_images=len(image_ids),
        total_boxes=total_boxes,
        accepted_boxes=sum(len(r.accepted) for r in results.values()),
        review_boxes_selected=sum(len(r.review_selected) for r in results.values()),
        overflow_boxes=sum(len(r.overflow_boxes) for r in results.values()),
        rejected_boxes=sum(len(r.rejected) for r in results.values()),
        export_hold_images=sum(1 for r in results.values() if r.export_hold),
        zero_det_audit_images=len(zero_sampled),
        accept_audit_images=len(acc_sampled),
        review_queue_image_ids=review_queue_ids,
    )
    return results, summary
