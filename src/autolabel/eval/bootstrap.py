from __future__ import annotations

from collections import defaultdict
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np


def grouped_bootstrap_ci(
    image_ids: Sequence[str],
    group_map: Dict[str, str],
    metric_fn: Callable[[List[str]], Dict[str, float]],
    n_samples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, Tuple[float, float, float]]:
    """
    Compute point estimates and grouped bootstrap confidence intervals.
    Resamples by group_id with replacement to avoid frame-level leakage.

    Returns:
        Dict mapping metric_name -> (point_estimate, ci_low, ci_high)
    """
    point = metric_fn(list(image_ids))
    if not image_ids or n_samples <= 0:
        return {k: (v, v, v) for k, v in point.items()}

    group_to_imgs: Dict[str, List[str]] = defaultdict(list)
    for img_id in image_ids:
        group_to_imgs[group_map[img_id]].append(img_id)

    unique_groups = list(group_to_imgs.keys())
    n_groups = len(unique_groups)
    if n_groups < 2:
        return {k: (v, v, v) for k, v in point.items()}

    rng = np.random.default_rng(seed)
    boot_values: Dict[str, List[float]] = defaultdict(list)

    for _ in range(n_samples):
        sampled_groups = rng.choice(unique_groups, size=n_groups, replace=True)
        sampled_img_ids: List[str] = []
        for g in sampled_groups:
            sampled_img_ids.extend(group_to_imgs[g])

        res = metric_fn(sampled_img_ids)
        for k, v in res.items():
            boot_values[k].append(v)

    alpha = (1.0 - ci) / 2.0
    low_q, high_q = alpha * 100.0, (1.0 - alpha) * 100.0

    output: Dict[str, Tuple[float, float, float]] = {}
    for k, point_val in point.items():
        vals = np.asarray(boot_values[k], dtype=np.float64)
        ci_low = float(np.percentile(vals, low_q))
        ci_high = float(np.percentile(vals, high_q))
        output[k] = (float(point_val), ci_low, ci_high)

    return output
