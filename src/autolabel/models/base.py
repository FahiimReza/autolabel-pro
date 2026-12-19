from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd
import torch


@dataclass
class DetectionRecord:
    image_id: str
    model_name: str
    prompt_class: str
    score: float
    x1: float  # normalized [0, 1]
    y1: float
    x2: float
    y2: float


def build_prompt_lookup(ontology_classes: Dict[str, object]) -> tuple[List[str], Dict[str, str]]:
    """
    Flatten ontology prompt variants into a unique prompt list and a lowercase
    lookup mapping prompt_text -> prompt_class (e.g., 'pedestrian' -> 'person').
    """
    prompts: List[str] = []
    lookup: Dict[str, str] = {}
    for prompt_class, cfg in ontology_classes.items():
        for p in cfg.prompts:
            clean = p.strip().lower()
            if clean not in lookup:
                prompts.append(clean)
                lookup[clean] = prompt_class
    return prompts, lookup


def save_predictions_parquet(records: Sequence[DetectionRecord], out_path: Path) -> Path:
    """Persist stage predictions as a compact Parquet file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if records:
        df = pd.DataFrame([asdict(r) for r in records])
    else:
        df = pd.DataFrame(
            columns=["image_id", "model_name", "prompt_class", "score", "x1", "y1", "x2", "y2"]
        )
    df.to_parquet(out_path, index=False)
    return out_path


class BaseDetector(ABC):
    """Abstract base class enforcing strict sequential VRAM lifecycle."""

    model_name: str = "base"

    def __init__(self, device: str = "cuda:0", fp16: bool = True) -> None:
        self.device = device if torch.cuda.is_available() else "cpu"
        self.fp16 = fp16 and self.device.startswith("cuda")
        self.model = None
        self.processor = None

    @abstractmethod
    def load(self, prompts: Sequence[str], prompt_lookup: Dict[str, str]) -> None:
        """Load weights onto self.device."""

    @abstractmethod
    def predict(self, image_id: str, image_path: Path) -> List[DetectionRecord]:
        """Run inference on one image and return normalized DetectionRecords."""

    def peak_vram_gb(self) -> float:
        if not torch.cuda.is_available():
            return 0.0
        return round(torch.cuda.max_memory_allocated() / (1024**3), 3)

    def unload(self) -> float:
        """Release model from GPU, clear CUDA cache, and return peak VRAM in GB."""
        peak = self.peak_vram_gb()
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        return peak
