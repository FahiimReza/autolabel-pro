from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import torch
from ultralytics import YOLOE

from autolabel.models.base import BaseDetector, DetectionRecord


class YOLOERunner(BaseDetector):
    model_name = "yoloe"

    def __init__(
        self,
        weights: str,
        conf_threshold: float = 0.20,
        device: str = "cuda:0",
        fp16: bool = True,
    ) -> None:
        super().__init__(device=device, fp16=fp16)
        self.weights = weights
        self.conf_threshold = conf_threshold
        self._prompts: List[str] = []
        self._prompt_lookup: Dict[str, str] = {}

    def load(self, prompts: Sequence[str], prompt_lookup: Dict[str, str]) -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._prompts = list(prompts)
        self._prompt_lookup = dict(prompt_lookup)
        self.model = YOLOE(self.weights)
        self.model.set_classes(self._prompts, self.model.get_text_pe(self._prompts))

    def predict(self, image_id: str, image_path: Path) -> List[DetectionRecord]:
        if self.model is None:
            raise RuntimeError("Call load() before predict().")

        results = self.model.predict(
            source=str(image_path),
            conf=self.conf_threshold,
            device=self.device,
            half=self.fp16,
            verbose=False,
        )
        records: List[DetectionRecord] = []
        if not results:
            return records

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return records

        xyxyn = boxes.xyxyn.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        cls_ids = boxes.cls.detach().cpu().numpy().astype(int)

        for (x1, y1, x2, y2), score, cid in zip(xyxyn, confs, cls_ids):
            if 0 <= cid < len(self._prompts):
                prompt_text = self._prompts[cid]
                prompt_class = self._prompt_lookup.get(prompt_text, prompt_text)
                records.append(
                    DetectionRecord(
                        image_id=image_id,
                        model_name=self.model_name,
                        prompt_class=prompt_class,
                        score=float(score),
                        x1=float(max(0.0, min(1.0, x1))),
                        y1=float(max(0.0, min(1.0, y1))),
                        x2=float(max(0.0, min(1.0, x2))),
                        y2=float(max(0.0, min(1.0, y2))),
                    )
                )
        return records
