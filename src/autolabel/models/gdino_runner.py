from __future__ import annotations

import inspect
from pathlib import Path
from typing import Dict, List, Sequence

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from autolabel.models.base import BaseDetector, DetectionRecord


def _chunk_prompts(prompts: Sequence[str], max_tokens: int) -> List[List[str]]:
    """Split prompts into chunks that safely fit under max_tokens (approx 2 words/token budget)."""
    chunks: List[List[str]] = []
    current: List[str] = []
    est_tokens = 0
    for p in prompts:
        p_tokens = len(p.split()) + 2  # account for punctuation/subwords
        if current and est_tokens + p_tokens > max_tokens:
            chunks.append(current)
            current = [p]
            est_tokens = p_tokens
        else:
            current.append(p)
            est_tokens += p_tokens
    if current:
        chunks.append(current)
    return chunks


class GroundingDINORunner(BaseDetector):
    model_name = "grounding_dino"

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-base",
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
        max_prompt_tokens: int = 200,
        device: str = "cuda:0",
        fp16: bool = True,
    ) -> None:
        super().__init__(device=device, fp16=fp16)
        self.model_id = model_id
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.max_prompt_tokens = max_prompt_tokens
        self._prompt_chunks: List[List[str]] = []
        self._prompt_lookup: Dict[str, str] = {}

    def load(self, prompts: Sequence[str], prompt_lookup: Dict[str, str]) -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._prompt_chunks = _chunk_prompts(prompts, self.max_prompt_tokens)
        self._prompt_lookup = dict(prompt_lookup)

        dtype = torch.float16 if self.fp16 else torch.float32
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.model_id, dtype=dtype
        ).to(self.device)
        self.model.eval()

    def _resolve_label(self, raw_label: str) -> str | None:
        clean = raw_label.strip().lower()
        if clean in self._prompt_lookup:
            return self._prompt_lookup[clean]
        # Fallback: match if a known prompt is contained in the returned phrase
        for prompt_text, prompt_class in self._prompt_lookup.items():
            if prompt_text in clean:
                return prompt_class
        return None

    def predict(self, image_id: str, image_path: Path) -> List[DetectionRecord]:
        if self.model is None or self.processor is None:
            raise RuntimeError("Call load() before predict().")

        image = Image.open(image_path).convert("RGB")
        w, h = image.size
        records: List[DetectionRecord] = []

        post_fn = self.processor.post_process_grounded_object_detection
        params = inspect.signature(post_fn).parameters
        thresh_key = "threshold" if "threshold" in params else "box_threshold"

        with torch.no_grad():
            for chunk in self._prompt_chunks:
                text_query = ". ".join(chunk) + "."
                inputs = self.processor(images=image, text=text_query, return_tensors="pt").to(self.device)
                if self.fp16:
                    inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)

                outputs = self.model(**inputs)
                results = post_fn(
                    outputs,
                    inputs.input_ids,
                    **{thresh_key: self.box_threshold},
                    text_threshold=self.text_threshold,
                    target_sizes=[(h, w)],
                )[0]

                boxes = results["boxes"].detach().cpu().numpy()
                scores = results["scores"].detach().cpu().numpy()
                labels = results.get("text_labels", results.get("labels", []))

                for (x1, y1, x2, y2), score, lbl in zip(boxes, scores, labels):
                    prompt_class = self._resolve_label(str(lbl))
                    if prompt_class is None:
                        continue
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
