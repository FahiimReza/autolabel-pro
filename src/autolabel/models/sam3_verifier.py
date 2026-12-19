from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch


@dataclass
class VerificationResult:
    passed: bool
    independent: bool                 # False if mask was reused from Stage 4 SAM 3
    box_mask_iou: float
    mask_area_ratio: float
    largest_component_ratio: float
    tight_bbox: List[float]           # normalized [x1, y1, x2, y2]
    polygon: List[List[float]]        # normalized [[x, y], ...]
    fail_reasons: List[str]


def compute_mask_geometry_metrics(
    mask: np.ndarray,
    input_bbox_norm: List[float],
    min_box_mask_iou: float = 0.70,
    min_mask_area_ratio: float = 0.30,
    min_largest_component: float = 0.80,
    independent: bool = True,
    tighten_box: bool = True,
    simplify_epsilon: float = 0.002,
) -> VerificationResult:
    """
    Evaluate geometric quality of a binary mask against its prompt box.
    Pure NumPy/OpenCV so it can be unit-tested without GPU weights.
    """
    h, w = mask.shape[:2]
    binary = (mask > 0).astype(np.uint8)
    mask_pixels = int(binary.sum())

    x1, y1, x2, y2 = [float(np.clip(v, 0.0, 1.0)) for v in input_bbox_norm]
    px1, py1, px2, py2 = int(round(x1 * w)), int(round(y1 * h)), int(round(x2 * w)), int(round(y2 * h))
    box_area_px = max(1, (px2 - px1) * (py2 - py1))

    if mask_pixels == 0:
        return VerificationResult(
            passed=False,
            independent=independent,
            box_mask_iou=0.0,
            mask_area_ratio=0.0,
            largest_component_ratio=0.0,
            tight_bbox=[x1, y1, x2, y2],
            polygon=[],
            fail_reasons=["empty_mask"],
        )

    # 1. Tight bounding box from mask
    ys, xs = np.where(binary > 0)
    mx1, my1, mx2, my2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    tight_norm = [
        float(np.clip(mx1 / w, 0.0, 1.0)),
        float(np.clip(my1 / h, 0.0, 1.0)),
        float(np.clip(mx2 / w, 0.0, 1.0)),
        float(np.clip(my2 / h, 0.0, 1.0)),
    ]

    # Box-to-mask-tight-box IoU
    ix1, iy1 = max(x1, tight_norm[0]), max(y1, tight_norm[1])
    ix2, iy2 = min(x2, tight_norm[2]), min(y2, tight_norm[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_in = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_mk = max(0.0, tight_norm[2] - tight_norm[0]) * max(0.0, tight_norm[3] - tight_norm[1])
    union = area_in + area_mk - inter
    box_mask_iou = float(inter / union) if union > 0 else 0.0

    # 2. Mask area ratio relative to input box
    mask_area_ratio = float(mask_pixels / box_area_px)

    # 3. Fragmentation check (largest connected component)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels > 1:
        largest_cc = int(stats[1:, cv2.CC_STAT_AREA].max())
        largest_comp_ratio = float(largest_cc / mask_pixels)
    else:
        largest_comp_ratio = 0.0

    # 4. Simplified polygon from largest contour
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygon: List[List[float]] = []
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        peri = cv2.arcLength(largest_contour, True)
        approx = cv2.approxPolyDP(largest_contour, simplify_epsilon * peri, True)
        polygon = [
            [float(np.clip(pt[0][0] / w, 0.0, 1.0)), float(np.clip(pt[0][1] / h, 0.0, 1.0))]
            for pt in approx
        ]

    fail_reasons: List[str] = []
    if box_mask_iou < min_box_mask_iou:
        fail_reasons.append(f"box_mask_iou:{box_mask_iou:.3f}<{min_box_mask_iou}")
    if mask_area_ratio < min_mask_area_ratio:
        fail_reasons.append(f"mask_area_ratio:{mask_area_ratio:.3f}<{min_mask_area_ratio}")
    if largest_comp_ratio < min_largest_component:
        fail_reasons.append(f"fragmented:{largest_comp_ratio:.3f}<{min_largest_component}")

    final_box = tight_norm if (tighten_box and not fail_reasons) else [x1, y1, x2, y2]

    return VerificationResult(
        passed=len(fail_reasons) == 0,
        independent=independent,
        box_mask_iou=round(box_mask_iou, 4),
        mask_area_ratio=round(mask_area_ratio, 4),
        largest_component_ratio=round(largest_comp_ratio, 4),
        tight_bbox=final_box,
        polygon=polygon,
        fail_reasons=fail_reasons,
    )


class SAM3Verifier:
    """
    Box-prompted SAM 3 mask refiner and geometric verifier.
    Enforces the anti-circularity rule: reuses Stage 4 masks if provided.
    """

    def __init__(
        self,
        weights: str = "sam3.pt",
        device: str = "cuda:0",
        fp16: bool = True,
        min_box_mask_iou: float = 0.70,
        min_mask_area_ratio: float = 0.30,
        min_largest_component: float = 0.80,
        tighten_boxes: bool = True,
        reuse_stage4_masks: bool = True,
        imgsz: int = 1008,
    ) -> None:
        self.weights = weights
        self.device = device if torch.cuda.is_available() else "cpu"
        self.fp16 = fp16 and self.device.startswith("cuda")
        self.min_box_mask_iou = min_box_mask_iou
        self.min_mask_area_ratio = min_mask_area_ratio
        self.min_largest_component = min_largest_component
        self.tighten_boxes = tighten_boxes
        self.reuse_stage4_masks = reuse_stage4_masks
        self.imgsz = imgsz
        self.model = None

    def load(self) -> None:
        from ultralytics import SAM

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.model = SAM(self.weights)

    def _extract_masks_for_boxes(
        self,
        image_path: Path,
        pixel_boxes: List[List[float]],
        img_w: int,
        img_h: int,
    ) -> List[np.ndarray]:
        """Run SAM 3 box-prompt inference and return one (H, W) binary mask per box."""
        if not pixel_boxes:
            return []
        if self.model is None:
            raise RuntimeError("Call load() before verify_boxes().")

        out_masks: List[np.ndarray] = []
        with torch.no_grad():
            for pbox in pixel_boxes:
                preds = self.model.predict(
                    source=str(image_path),
                    bboxes=[pbox],
                    imgsz=self.imgsz,
                    device=self.device,
                    half=self.fp16,
                    verbose=False,
                )
                mask_arr: Optional[np.ndarray] = None
                if preds and getattr(preds[0], "masks", None) is not None and preds[0].masks.data is not None:
                    data = preds[0].masks.data
                    if len(data) > 0:
                        # Combine if multiple sub-masks are returned for a single box prompt
                        combined = (data.detach().cpu().numpy() > 0.5).any(axis=0).astype(np.uint8)
                        mask_arr = cv2.resize(combined, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

                if mask_arr is None:
                    mask_arr = np.zeros((img_h, img_w), dtype=np.uint8)
                out_masks.append(mask_arr)

        return out_masks

    def verify_boxes(
        self,
        image_path: Path,
        boxes_norm: List[List[float]],
        reused_masks: Optional[Dict[int, np.ndarray]] = None,
    ) -> List[VerificationResult]:
        """Run SAM 3 on boxes without reused masks and evaluate geometric checks."""
        if not boxes_norm:
            return []

        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Unable to read image: {image_path}")
        h, w = img.shape[:2]

        reused = reused_masks or {}
        results: List[Optional[VerificationResult]] = [None] * len(boxes_norm)

        infer_indices: List[int] = []
        infer_pixel_boxes: List[List[float]] = []

        for idx, box in enumerate(boxes_norm):
            norm_box = [float(np.clip(v, 0.0, 1.0)) for v in box]
            if self.reuse_stage4_masks and idx in reused:
                results[idx] = compute_mask_geometry_metrics(
                    mask=reused[idx],
                    input_bbox_norm=norm_box,
                    min_box_mask_iou=self.min_box_mask_iou,
                    min_mask_area_ratio=self.min_mask_area_ratio,
                    min_largest_component=self.min_largest_component,
                    independent=False,
                    tighten_box=self.tighten_boxes,
                )
            else:
                infer_indices.append(idx)
                px1 = max(0.0, min(float(w), norm_box[0] * w))
                py1 = max(0.0, min(float(h), norm_box[1] * h))
                px2 = max(px1 + 1.0, min(float(w), norm_box[2] * w))
                py2 = max(py1 + 1.0, min(float(h), norm_box[3] * h))
                infer_pixel_boxes.append([px1, py1, px2, py2])

        if infer_indices:
            masks = self._extract_masks_for_boxes(image_path, infer_pixel_boxes, w, h)
            for local_i, orig_idx in enumerate(infer_indices):
                results[orig_idx] = compute_mask_geometry_metrics(
                    mask=masks[local_i],
                    input_bbox_norm=boxes_norm[orig_idx],
                    min_box_mask_iou=self.min_box_mask_iou,
                    min_mask_area_ratio=self.min_mask_area_ratio,
                    min_largest_component=self.min_largest_component,
                    independent=True,
                    tighten_box=self.tighten_boxes,
                )

        return [r for r in results if r is not None]

    def unload(self) -> float:
        peak = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0
        if self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        return peak
