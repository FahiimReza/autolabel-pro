from autolabel.eval.evaluate import build_grouped_stratified_folds, evaluate_dataset


def test_grouped_folds_have_no_group_leakage() -> None:
    image_ids = [f"img_{i}" for i in range(10)]
    group_map = {f"img_{i}": f"grp_{i // 2}" for i in range(10)}  # 5 groups of 2 images
    gt = {
        img_id: [{"class_name": "person" if i % 2 == 0 else "vehicle", "bbox": [0.1, 0.1, 0.5, 0.5]}]
        for i, img_id in enumerate(image_ids)
    }

    folds = build_grouped_stratified_folds(image_ids, group_map, gt, n_splits=5)

    # Every group must map to exactly one fold
    group_to_folds = {}
    for img_id, fold in folds.items():
        g = group_map[img_id]
        group_to_folds.setdefault(g, set()).add(fold)

    assert all(len(fset) == 1 for fset in group_to_folds.values())


def test_evaluate_dataset_perfect_predictions() -> None:
    image_ids = ["img_1", "img_2", "img_3", "img_4"]
    group_map = {"img_1": "g1", "img_2": "g2", "img_3": "g3", "img_4": "g4"}
    gt = {
        "img_1": [{"class_name": "person", "bbox": [0.1, 0.1, 0.4, 0.4]}],
        "img_2": [{"class_name": "vehicle", "bbox": [0.2, 0.2, 0.6, 0.6]}],
        "img_3": [{"class_name": "person", "bbox": [0.3, 0.3, 0.7, 0.7]}],
        "img_4": [{"class_name": "vehicle", "bbox": [0.1, 0.1, 0.5, 0.5]}],
    }
    preds = {
        k: [{**ann, "score": 0.95} for ann in anns]
        for k, anns in gt.items()
    }

    res = evaluate_dataset(
        image_ids=image_ids,
        group_map=group_map,
        gt_by_image=gt,
        pred_by_image=preds,
        classes=["person", "vehicle"],
        bootstrap_samples=50,
    )

    assert res["mAP50"]["value"] == 1.0
    assert res["mAP50_95"]["value"] == 1.0
    assert res["person/recall"]["value"] == 1.0
    assert res["vehicle/precision"]["value"] == 1.0
