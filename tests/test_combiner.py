import numpy as np

from autolabel.fusion.combiner import DetectionCombiner


def test_oof_combiner_separates_true_and_false_detections() -> None:
    rng = np.random.default_rng(7)
    records = []
    labels = []
    groups = []

    for i in range(60):
        is_tp = i >= 30
        records.append(
            {
                "model_probs": {
                    "yoloe": float(rng.uniform(0.75, 0.95) if is_tp else rng.uniform(0.10, 0.35)),
                    "grounding_dino": float(rng.uniform(0.70, 0.95) if is_tp else rng.uniform(0.10, 0.35)),
                    "owlv2": float(rng.uniform(0.65, 0.90) if is_tp else 0.0),
                },
                "n_agree": 3 if is_tp else 1,
                "iou_spread": 0.02 if is_tp else 0.20,
                "box_mask_iou": 0.90 if is_tp else 0.40,
                "mask_area_ratio": 0.75 if is_tp else 0.20,
                "largest_component_ratio": 0.98 if is_tp else 0.50,
                "crop_prob": 0.90 if is_tp else 0.20,
                "box_area": 0.12,
                "final_class": "person" if i % 2 == 0 else "vehicle",
            }
        )
        labels.append(1 if is_tp else 0)
        groups.append(f"grp_{i % 6}")

    combiner = DetectionCombiner(
        model_names=["yoloe", "grounding_dino", "owlv2"],
        class_names=["person", "vehicle"],
    )
    oof_probs = combiner.fit_oof_and_evaluate(records, labels, groups, n_splits=5)

    assert len(oof_probs) == 60
    assert float(np.mean(oof_probs[30:])) > 0.85
    assert float(np.mean(oof_probs[:30])) < 0.15

    live_probs = combiner.predict_proba(records[:2])
    assert live_probs.shape == (2,)
    assert np.all((live_probs >= 0.0) & (live_probs <= 1.0))
