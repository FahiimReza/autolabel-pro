from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch


@dataclass
class SelfTrainRoundResult:
    round_idx: int
    weights_path: Path
    map50: float
    map50_95: float
    peak_vram_gb: float


def run_self_training_round(
    data_yaml: Path,
    base_model: str,
    project_dir: Path,
    round_idx: int = 1,
    epochs: int = 30,
    imgsz: int = 640,
    batch: int = 8,
    device: str = "cuda:0",
    fp16: bool = True,
) -> SelfTrainRoundResult:
    """
    Train one self-training round (e.g. YOLO11m) on the clean exported YOLO dataset,
    then release GPU memory cleanly for 12GB VRAM hardware.
    """
    from ultralytics import YOLO

    if not data_yaml.exists():
        raise FileNotFoundError(f"YOLO data.yaml not found: {data_yaml}")

    use_device = device if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model = YOLO(base_model)
    run_name = f"selftrain_round_{round_idx}"

    try:
        results = model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=use_device,
            amp=fp16 and use_device.startswith("cuda"),
            project=str(project_dir / "selftrain_runs"),
            name=run_name,
            exist_ok=True,
            verbose=False,
        )
        metrics_dict: Dict[str, float] = getattr(results, "results_dict", {}) or {}
        map50 = float(metrics_dict.get("metrics/mAP50(B)", 0.0))
        map50_95 = float(metrics_dict.get("metrics/mAP50-95(B)", 0.0))
        best_weights = Path(model.trainer.best)
    finally:
        peak_vram = (
            round(torch.cuda.max_memory_allocated() / (1024**3), 3)
            if torch.cuda.is_available()
            else 0.0
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    return SelfTrainRoundResult(
        round_idx=round_idx,
        weights_path=best_weights,
        map50=round(map50, 4),
        map50_95=round(map50_95, 4),
        peak_vram_gb=peak_vram,
    )


def run_self_training_loop(
    data_yaml: Path,
    base_model: str,
    project_dir: Path,
    max_rounds: int = 2,
    epochs: int = 30,
    imgsz: int = 640,
    batch: int = 8,
    device: str = "cuda:0",
    fp16: bool = True,
    min_delta: float = 0.005,
) -> List[SelfTrainRoundResult]:
    """Run up to max_rounds of self-training, stopping early if mAP50 plateaus."""
    history: List[SelfTrainRoundResult] = []
    current_weights = base_model

    for r in range(1, max_rounds + 1):
        res = run_self_training_round(
            data_yaml=data_yaml,
            base_model=current_weights,
            project_dir=project_dir,
            round_idx=r,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            fp16=fp16,
        )
        history.append(res)
        current_weights = str(res.weights_path)

        if len(history) >= 2 and (res.map50 - history[-2].map50) < min_delta:
            break

    return history
