from autolabel.fusion.consensus import fuse_image_detections


def test_wbf_agreement_solo_override_and_ontology_mapping() -> None:
    detections_by_model = {
        "yoloe": [
            {"prompt_class": "car", "bbox": [0.10, 0.10, 0.40, 0.40], "score": 0.75},
            {"prompt_class": "person", "bbox": [0.60, 0.60, 0.70, 0.80], "score": 0.95},  # solo override
            {"prompt_class": "car", "bbox": [0.80, 0.10, 0.90, 0.20], "score": 0.50},    # solo, should drop
        ],
        "grounding_dino": [
            {"prompt_class": "car", "bbox": [0.11, 0.11, 0.41, 0.41], "score": 0.70},
        ],
        "owlv2": [],
    }
    ontology_map = {"car": "vehicle", "person": "person"}
    weights = {"yoloe": 1.0, "grounding_dino": 1.2, "owlv2": 1.0}

    fused = fuse_image_detections(
        image_id="img_1",
        detections_by_model=detections_by_model,
        model_weights=weights,
        ontology_map=ontology_map,
        iou_threshold=0.55,
        min_models_agree=2,
        solo_override_prob=0.90,
    )

    assert len(fused) == 2
    by_final = {d.final_class: d for d in fused}
    assert "vehicle" in by_final and by_final["vehicle"].n_agree == 2
    assert "person" in by_final and by_final["person"].n_agree == 1
