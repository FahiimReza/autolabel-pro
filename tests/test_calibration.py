import numpy as np

from autolabel.fusion.calibration import MultiModelCalibrator


def test_platt_calibration_and_rare_class_fallback() -> None:
    rng = np.random.default_rng(0)
    # 60 samples for 'person' (>= 50 -> per-class), 10 samples for 'plate' (< 50 -> global fallback)
    scores_person = np.concatenate([rng.uniform(0.1, 0.4, 30), rng.uniform(0.6, 0.9, 30)])
    labels_person = np.concatenate([np.zeros(30, dtype=int), np.ones(30, dtype=int)])
    scores_plate = np.concatenate([rng.uniform(0.1, 0.4, 5), rng.uniform(0.6, 0.9, 5)])
    labels_plate = np.concatenate([np.zeros(5, dtype=int), np.ones(5, dtype=int)])

    cal = MultiModelCalibrator(method="platt", per_class=True, min_class_samples=50)
    cal.fit(
        model_name="yoloe",
        scores=np.concatenate([scores_person, scores_plate]),
        labels=np.concatenate([labels_person, labels_plate]),
        classes=["person"] * 60 + ["plate"] * 10,
    )

    assert ("yoloe", "person") in cal.class_calibrators
    assert ("yoloe", "plate") not in cal.class_calibrators
    assert ("yoloe", "plate") in cal.fallback_classes

    # Higher raw score should produce higher calibrated probability
    p_low = cal.transform_one("yoloe", "person", 0.15)
    p_high = cal.transform_one("yoloe", "person", 0.85)
    assert p_high > p_low

    # Rare class falls back cleanly without NaN
    p_rare = cal.transform_one("yoloe", "plate", 0.85)
    assert 0.0 <= p_rare <= 1.0
