from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from autolabel.models.base import BaseDetector, DetectionRecord


class OWLv2Runner(BaseDetector):
    model_name = "owlv2"

    def __init__(
        self,
        model_id: str = "google/owlv2-base-patch16-ensemble",
        conf_threshold: float = 0.20,
        device: str = "cuda:0",
        fp16: bool = True,
    ) -> None:
        super().__init__(device=device, fp16=fp16)
        self.model_id = model_id
        self.conf_threshold = conf_threshold
        self._prompts: List[str] = []
        self._prompt_lookup: Dict[str, str] = {}

    def load(self, prompts: Sequence[str], prompt_lookup: Dict[str, str]) -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._prompts = list(prompts)
        self._prompt_lookup = dict(prompt_lookup)

        dtype = torch.float16 if self.fp16 else torch.float32
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.model_id, dtype=dtype
        ).to(self.device)
        self.model.eval()

    def predict(self, image_id: str, image_path: Path) -> List[DetectionRecord]:
        if self.model is None or self.processor is None:
            raise RuntimeError("Call load() before predict().")

        image = Image.open(image_path).convert("RGB")
        w, h = image.size
        records: List[DetectionRecord] = []

        post_fn = (
            getattr(self.processor, "post_process_grounded_object_detection", None)
            or getattr(self.processor, "post_process_object_detection", None)
            or self.processor.image_processor.post_process_object_detection
        )

        with torch.no_grad():
            inputs = self.processor(
                text=[self._prompts], images=image, return_tensors="pt"
            ).to(self.device)
            if self.fp16:
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)

            outputs = self.model(**inputs)
            target_sizes = torch.tensor([(h, w)], device=self.device)
            results = post_fn(
                outputs=outputs,
                target_sizes=target_sizes,
                threshold=self.conf_threshold,
            )[0]

            boxes = results["boxes"].detach().cpu().numpy()
            scores = results["scores"].detach().cpu().numpy()
            labels = results["labels"].detach().cpu().numpy().astype(int)

            for (x1, y1, x2, y2), score, cid in zip(boxes, scores, labels):
                if 0 <= cid < len(self._prompts):
                    prompt_text = self._prompts[cid]
                    prompt_class = self._prompt_lookup.get(prompt_text, prompt_text)
                    records.append(
                        DetectionRecord(
                            image_id=image_id,
                            model_name=self.model_name,
                            prompt_class=prompt_class,
                            score=float(score),
                            x1=float(max(0.0, min(1.0, x1 / w))),
                            y1=float(max(0.0, min(1.0, y1 / h))),
                            x2=float(max(0.0, min(1.0, x2 / w))),
                            y2=float(max(0.0, min(1.0, y2 / h))),
                        )
                    )
        return records
