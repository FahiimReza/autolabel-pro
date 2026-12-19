from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Union

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class ProjectConfig(BaseModel):
    name: str
    input_dir: Path
    output_dir: Path
    workspace_dir: Path
    gold_dir: Path
    gold_mask_dir: Path
    device: str = "cuda:0"
    fp16: bool = True


class OntologyClassConfig(BaseModel):
    prompts: List[str] = Field(min_length=1)
    final: str


class OntologyConfig(BaseModel):
    classes: Dict[str, OntologyClassConfig] = Field(min_length=1)


class IngestConfig(BaseModel):
    blur_threshold: Union[Literal["auto"], float] = "auto"
    dedup_hamming_distance: int = Field(default=4, ge=0)
    temporal_min_gap_frames: int = Field(default=5, ge=1)
    group_by: Literal["source", "folder", "embedding_cluster"] = "source"


class GoldConfig(BaseModel):
    target_images: int = Field(default=400, ge=50)
    cv_folds: int = Field(default=5, ge=2)
    final_test_fold: bool = True
    mask_subset_images: int = Field(default=75, ge=0)
    bootstrap_samples: int = Field(default=1000, ge=100)
    bootstrap_by: Literal["group_id"] = "group_id"


class YOLOEConfig(BaseModel):
    enabled: bool = True
    weights: str
    conf_threshold: float = Field(default=0.20, ge=0.0, le=1.0)


class GroundingDINOConfig(BaseModel):
    enabled: bool = True
    model_id: str
    box_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    text_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    max_prompt_tokens: int = Field(default=200, ge=32)


class DetectorCConfig(BaseModel):
    enabled: bool = True
    backend: Literal["owlv2", "sam3_concept"] = "owlv2"
    model_id: str
    conf_threshold: float = Field(default=0.20, ge=0.0, le=1.0)


class SAM3VerifierConfig(BaseModel):
    enabled: bool = True
    weights: str
    tighten_boxes: bool = True
    save_polygons: bool = True
    reuse_stage4_masks: bool = True


class CropVerifierConfig(BaseModel):
    enabled: bool = False
    model_id: str
    margin_ratio: float = Field(default=0.10, ge=0.0, le=0.5)


class ModelsConfig(BaseModel):
    yoloe: YOLOEConfig
    grounding_dino: GroundingDINOConfig
    detector_c: DetectorCConfig
    sam3_verifier: SAM3VerifierConfig
    crop_verifier: CropVerifierConfig


class CalibrationConfig(BaseModel):
    method: Literal["platt", "temperature", "isotonic"] = "platt"
    per_class: bool = True
    min_class_samples: int = Field(default=50, ge=10)
    fallback: Literal["global"] = "global"


class ConsensusConfig(BaseModel):
    fuse_before_ontology_mapping: bool = True
    iou_threshold: float = Field(default=0.55, ge=0.1, le=0.95)
    min_models_agree: int = Field(default=2, ge=1, le=3)
    solo_override_prob: float = Field(default=0.90, ge=0.5, le=1.0)
    model_weights: Union[Literal["tuned"], Dict[str, float]] = "tuned"
    min_box_area_ratio: float = Field(default=0.001, ge=0.0, le=0.5)
    max_box_area_ratio: float = Field(default=0.90, ge=0.1, le=1.0)


class VerificationConfig(BaseModel):
    min_box_mask_iou: float = Field(default=0.70, ge=0.1, le=1.0)
    min_mask_area_ratio: float = Field(default=0.30, ge=0.05, le=1.0)
    min_largest_component: float = Field(default=0.80, ge=0.1, le=1.0)


class CombinerConfig(BaseModel):
    type: Literal["logistic"] = "logistic"
    regularization_c: float = Field(default=1.0, gt=0.0)
    features: List[str]
    fit_with: Literal["nested_grouped_cv"] = "nested_grouped_cv"


class TieringConfig(BaseModel):
    target_precision: float = Field(default=0.95, ge=0.5, le=1.0)
    auto_accept_score: Union[Literal["tuned"], float] = "tuned"
    auto_reject_score: Union[Literal["tuned"], float] = "tuned"
    review_budget_pct: float = Field(default=5.0, ge=0.0, le=100.0)
    review_ranking: Literal["unblock_images_first", "box_uncertainty"] = "unblock_images_first"
    overflow_policy: Literal["hold_image", "ignore_region"] = "hold_image"
    yolo_mask_ignore_pixels: bool = False
    zero_det_audit_pct: float = Field(default=5.0, ge=0.0, le=100.0)
    accept_audit_pct: float = Field(default=2.0, ge=0.0, le=100.0)
    min_recall_floor: float = Field(default=0.80, ge=0.0, le=1.0)
    max_boxes_per_image: Union[Literal["auto"], int] = "auto"

    @model_validator(mode="after")
    def validate_thresholds(self) -> "TieringConfig":
        if isinstance(self.auto_accept_score, float) and isinstance(self.auto_reject_score, float):
            if self.auto_reject_score >= self.auto_accept_score:
                raise ValueError("auto_reject_score must be less than auto_accept_score")
        return self


class SplitConfig(BaseModel):
    train_val_split: float = Field(default=0.85, gt=0.1, lt=0.99)
    group_by: Literal["group_id"] = "group_id"


class ExportConfig(BaseModel):
    formats: List[Literal["yolo", "coco"]] = Field(min_length=1)
    audit_sample_count: int = Field(default=25, ge=0)
    review_target: Literal["cvat", "label_studio", "fiftyone"] = "cvat"
    skip_export_hold: bool = True


class SelfTrainConfig(BaseModel):
    enabled: bool = True
    model: str
    max_rounds: int = Field(default=2, ge=1, le=5)


class PipelineConfig(BaseModel):
    project: ProjectConfig
    ontology: OntologyConfig
    ingest: IngestConfig
    gold: GoldConfig
    models: ModelsConfig
    calibration: CalibrationConfig
    consensus: ConsensusConfig
    verification: VerificationConfig
    combiner: CombinerConfig
    tiering: TieringConfig
    split: SplitConfig
    export: ExportConfig
    selftrain: SelfTrainConfig

    @field_validator("models")
    @classmethod
    def ensure_at_least_one_detector(cls, v: ModelsConfig) -> ModelsConfig:
        if not any([v.yoloe.enabled, v.grounding_dino.enabled, v.detector_c.enabled]):
            raise ValueError("At least one detector must be enabled.")
        return v


def load_config(path: str | Path) -> PipelineConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return PipelineConfig.model_validate(raw)
